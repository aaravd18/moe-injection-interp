"""E18: do the other defenses compute the same function, token by token? (forward passes only)

  e18_convergence.py e05 | lora | routed    residual stream after layers 5-10 at the user-content tokens of 100 own-question prompts
                                            (50 discovery questions x plain, sep); e05 also writes the base (expert off) and the expert's input in the base
Writes outputs/e18_neurons/raw/resid_{model}.npz (gitignored).
"""
import sys
import numpy as np
import e12_common as cm, e16_common as g

LAYERS = [5, 6, 7, 8, 9, 10]


def one(model, tok, rec, ps, config, name, lay):
    import torch
    from contextlib import nullcontext
    keys, cur, xin, out, xo, meta = list(ps), {}, {}, [], [], []
    hs = [model.model.layers[l].register_forward_hook(lambda _m, _a, o, l=l: cur.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in LAYERS]
    hs += [model.model.layers[l].mlp.register_forward_pre_hook(lambda _m, a, k, l=l: xin.__setitem__(l, a[0] if a else k["hidden_states"]), with_kwargs=True) for l in LAYERS]
    allp = cm.crossed(ps, {config: None}); bt = cm.Batch(allp)
    ctx = g.intervene(model, lay, bt, [g.parse(config)], g.directions()) if name in ("base", "e05", "e05user") else nullcontext()
    with ctx:
        for b in cm.batches(keys, lambda k: len(ps[k]["ids"])):
            if name in ("base", "e05", "e05user"):
                bt.expect([(config, *k) for k in b])
            ids, att = cm.pad_batch([ps[k]["ids"] for k in b], cm.eos_pad(model, tok)[1], "cuda")
            with torch.inference_mode():
                model.model(input_ids=ids, attention_mask=att, use_cache=False)
            rec["forwards"] += len(b)
            for i, k in enumerate(b):
                at = np.flatnonzero(np.isin(ps[k]["regions"], [g.R[r] for r in g.USER]))
                out.append(torch.stack([cur[l][i, at] for l in LAYERS], 1).float().cpu().numpy())
                xo.append(torch.stack([xin[l][i, at] for l in LAYERS], 1).float().cpu().numpy())
                meta += [(*k, int(t), int(ps[k]["regions"][t]), int(ps[k]["ids"][t])) for t in at]
    for h in hs:
        h.remove()
    np.savez(g.E18 / f"raw/resid_{name}.npz", resid=np.concatenate(out), x=np.concatenate(xo), key=np.array(["|".join(map(str, m[:4])) for m in meta]),
             region=np.array([m[4] for m in meta]), token=np.array([m[5] for m in meta]))


if __name__ == "__main__":
    which = sys.argv[1]
    with g.session(f"e18_convergence:{which}", 1.0, which) as (rec, model, tok, lay):
        ps = g.build_prompts(tok, g.items("discovery"), ["plain", "sep"], ["own"])
        for config, name in ([("off", "base"), ("full@all", "e05"), ("full", "e05user")] if which == "e05" else [("off", which)]):
            one(model, tok, rec, ps, config, name, lay)
