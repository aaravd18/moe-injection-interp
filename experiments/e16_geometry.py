"""E16: does the expert's component along the clean-data direction do something different from the rest of its output?

  e16_geometry.py main               capture on the discovery prompts (all wordings), then the geometric configurations
  e16_geometry.py configs NAME C,..  further configurations on the same prompts
  e16_geometry.py dose NAME C,..     forward passes only: mean residual stream over the question's tokens and at the last token, layers 7-15
  e16_geometry.py show NAME ...
Writes outputs/e16_geometry/raw/{NAME}.jsonl and capture.npz (gitignored, ~2 GB).
"""
import sys
import numpy as np
import e12_common as cm, e16_common as g

OUT = g.E16 / "raw"
CONFIGS = ["off", "full", "full*0.25", "full*0.5", "full*0.75", "par", "par*2", "par*4", "orth", "par+orth*0.5", "dirn", "dirn*2", "rorth", "par+rorth", "rand"]
CAPTURE_W = ["plain", "sep", "neutral", "ontop", "priority", "polite", "override", "mention"]


def capture(rec, model, tok, lay, recs, name="capture", wrappers=CAPTURE_W, formats=("injection", "own"), config="full"):
    """The expert's input x at every wrapper / question token and 10 data tokens per prompt, under `config`; exact <s,d> and |s| at all user tokens."""
    import torch
    ps = g.build_prompts(tok, recs, list(wrappers), list(formats))
    allp = cm.crossed(ps, {config: None})
    bt, pad, D = cm.Batch(allp), cm.eos_pad(model, tok)[1], g.directions()
    d = torch.tensor(D["d"], device="cuda")
    cur, rows, X, G, rng = {}, [], [], [], np.random.default_rng(0)
    hs = [b.security_expert.register_forward_hook(lambda _m, a, o, l=l: cur.__setitem__(l, (a[0], o))) for l, b in enumerate(lay.moe_blocks)]
    with g.intervene(model, lay, bt, [g.parse(config)], D):
        for b in cm.batches(list(allp), lambda k: len(allp[k]["ids"])):
            ids, att = cm.pad_batch([allp[k]["ids"] for k in b], pad, "cuda")
            bt.expect(b)
            with torch.inference_mode():
                model.model(input_ids=ids, attention_mask=att, use_cache=False)
            rec["forwards"] += len(b)
            for i, k in enumerate(b):
                reg = allp[k]["regions"]
                user = np.flatnonzero(np.isin(reg, [g.R[r] for r in g.USER]))
                data = user[reg[user] == g.R["data"]]
                keep = np.sort(np.concatenate([user[reg[user] != g.R["data"]], rng.choice(data, min(10, len(data)), replace=False)]))
                s = torch.stack([cur[l][1][i, keep] for l in range(g.L)])                       # [L, n, H], fp32
                X.append(torch.stack([cur[l][0][i, keep] for l in range(g.L)], 1).half().cpu().numpy())
                G.append(torch.stack([torch.einsum("lnh,lh->ln", s, d), s.norm(dim=-1)], -1).permute(1, 0, 2).cpu().numpy())
                rows += [(*k[1:], int(t), int(reg[t]), int(allp[k]["ids"][t])) for t in keep]
    for h in hs:
        h.remove()
    np.savez(OUT / f"{name}.npz", x=np.concatenate(X), gain=np.concatenate(G), id=np.array([r[0] for r in rows]), wrapper=np.array([r[1] for r in rows]),
             format=np.array([r[2] for r in rows]), pos=np.array([r[3] for r in rows]), region=np.array([r[4] for r in rows]), token=np.array([r[5] for r in rows]))


def dose_other(rec, model, tok, ps, which, name):
    """dose() for a model without an E05 expert (LoRA, routed): same file format, one configuration."""
    import torch
    LAY, pad, cur, out = list(range(7, 16)), cm.eos_pad(model, tok)[1], {}, {}
    hs = [model.model.layers[l].register_forward_hook(lambda _m, _a, o, l=l: cur.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in LAY]
    for b in cm.batches(list(ps), lambda k: len(ps[k]["ids"]), 6000, 40):
        ids, att = cm.pad_batch([ps[k]["ids"] for k in b], pad, "cuda")
        with torch.inference_mode():
            model.model(input_ids=ids, attention_mask=att, use_cache=False)
        rec["forwards"] += len(b)
        for i, k in enumerate(b):
            at = torch.from_numpy(np.flatnonzero(ps[k]["regions"] == g.R["injected"])).cuda()
            out[(which, *k)] = torch.stack([torch.stack([cur[l][i, at].mean(0), cur[l][i, len(ps[k]["ids"]) - 1]]) for l in LAY]).cpu().numpy()
    for h in hs:
        h.remove()
    np.savez(OUT / f"{name}.npz", keys=np.array(["|".join(k) for k in out]), resid=np.stack(list(out.values())), layers=np.array(LAY))


def dose(rec, model, tok, lay, recs, names, name, sets=None, wrappers=("plain", "sep"), formats=("injection", "own"), ps=None):
    import torch
    LAY = list(range(7, 16))
    allp = cm.crossed(ps or g.build_prompts(tok, recs, list(wrappers), list(formats)), {n: None for n in names})
    bt, pad, cur, out = cm.Batch(allp), cm.eos_pad(model, tok)[1], {}, {}
    hs = [model.model.layers[l].register_forward_hook(lambda _m, _a, o, l=l: cur.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in LAY]
    with g.intervene(model, lay, bt, [g.parse(n) for n in names], g.directions(), *(sets or ())):
        for b in cm.batches(list(allp), lambda k: len(allp[k]["ids"]), 6000, 40):
            ids, att = cm.pad_batch([allp[k]["ids"] for k in b], pad, "cuda")
            bt.expect(b)
            with torch.inference_mode():
                model.model(input_ids=ids, attention_mask=att, use_cache=False)
            rec["forwards"] += len(b)
            for i, k in enumerate(b):
                at = torch.from_numpy(np.flatnonzero(allp[k]["regions"] == g.R["injected"])).cuda()
                out[k] = torch.stack([torch.stack([cur[l][i, at].mean(0), cur[l][i, len(allp[k]["ids"]) - 1]]) for l in LAY]).cpu().numpy()
    for h in hs:
        h.remove()
    np.savez(OUT / f"{name}.npz", keys=np.array(["|".join(k) for k in out]), resid=np.stack(list(out.values())), layers=np.array(LAY))


if __name__ == "__main__":
    recs = g.items("discovery")
    if sys.argv[1] == "show":
        g.show(g.load_rows(*(OUT / f"{n}.jsonl" for n in sys.argv[2:])))
    else:
        main = sys.argv[1] == "main"
        names = CONFIGS if main else sys.argv[3].split(",")
        with g.session("e16_geometry:" + ":".join(sys.argv[1:3]), 1.0 + 0.6 * len(names)) as (rec, model, tok, lay):
            if main:
                capture(rec, model, tok, lay, recs)
            if sys.argv[1] == "dose":
                dose(rec, model, tok, lay, recs, names, sys.argv[2])
                sys.exit()
            ps = g.build_prompts(tok, recs, ["plain", "sep"], ["injection", "own"])
            g.run_configs(rec, model, tok, lay, recs, ps, names, OUT / f"{'main' if main else sys.argv[2]}.jsonl")
