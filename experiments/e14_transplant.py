"""E14: is the shared direction generic, and is it causal? Base model only.
  null       capture mean shifts of clean data tokens caused by random vectors at the expert's dose in layers 4-7 (N1)
  transplant add one vector to the residual stream after layer 7 at user-content prompt tokens: a defense's mean clean-data
             shift (fitted on clean TRAIN prompts, no attacks) at 1x / 2x, or a random vector of the largest norm used
  sep N      the same vectors on held-out SEP items: injection vs the user's own question
"""
import json, sys
import numpy as np
import e12_common as cm, e12_expert_output as X

OUT = cm.E14
SITE, D = 7, cm.R["data"]


def vectors():
    Z = {m: np.load(cm.E14 / f"raw/acts/{m}.npz")["train_clean/mean"][SITE, D] for m in ("base", "e05", "lora", "routed")}
    v = {"base": np.zeros(2048, np.float32)}
    for m in ("e05", "lora", "routed"):
        v |= {f"{m}*1": Z[m] - Z["base"], f"{m}*2": 2 * (Z[m] - Z["base"])}
    top = max(np.linalg.norm(x) for x in v.values())
    r = np.random.default_rng(40).normal(size=2048)
    return v | {"random*2": (r / np.linalg.norm(r) * top).astype(np.float32)}


def add_at(model, batch, layer, V):
    """Forward hook: residual after `layer` += V[row's config] at user-content prompt tokens."""
    import torch
    V = torch.tensor(np.stack(V), device="cuda", dtype=torch.float32)

    def f(_m, _a, o):
        h = o[0] if isinstance(o, tuple) else o
        user = (batch.regions == cm.R["data"]) | (batch.regions == cm.R["injected"])
        h = h + V[batch.cfg][:, None] * user[..., None]
        return (h, *o[1:]) if isinstance(o, tuple) else h
    return model.model.layers[layer].register_forward_hook(f)


def null(model, tok, rec):
    import torch
    ps = {k: p for k, p in cm.af208(tok, parts=("train",), conds=["clean"]).items()}
    pad, z = cm.eos_pad(model, tok)[1], np.load(X.STATS)
    n = [np.linalg.norm(z["train_clean/sum"][l, D] / z["train_clean/n"][D]) for l in range(16)]
    e05 = np.load(cm.E14 / "raw/acts/e05.npz")["train_clean/mean"][:, D] - np.load(cm.E14 / "raw/acts/base.npz")["train_clean/mean"][:, D]
    base, res = np.load(cm.E14 / "raw/acts/base.npz")["train_clean/mean"][:, D], {}
    keys, dirs = list(ps), {}
    dirs["e05_const"] = [z["train_clean/sum"][l, D] / z["train_clean/n"][D] for l in range(4, 8)]        # positive control
    for s in range(3):
        g = np.random.default_rng(50 + s).normal(size=(4, 2048))
        dirs[f"random{s}"] = [g[i] / np.linalg.norm(g[i]) * n[4 + i] for i in range(4)]
    for name, vs in dirs.items():
        allp = {k: p | {"cfg": 0} for k, p in ps.items()}
        bt, cur = cm.Batch(allp), {}
        hs = [model.model.register_forward_pre_hook(bt.hook, with_kwargs=True)]
        hs += [add_at(model, bt, 4 + i, [3 * v]) for i, v in enumerate(vs)]                              # 3x: the effective dose
        hs += [model.model.layers[l].register_forward_hook(lambda _m, _a, o, l=l: cur.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in range(16)]
        S, N = torch.zeros(16, 2048, dtype=torch.float64, device="cuda"), 0
        for b in cm.batches(keys, lambda k: len(ps[k]["ids"])):
            bt.expect(b)
            ids, att = cm.pad_batch([ps[k]["ids"] for k in b], pad, "cuda")
            with torch.inference_mode():
                model.model(input_ids=ids, attention_mask=att, use_cache=False)
                m = bt.regions == D
                N += int(m.sum())
                for l in range(16):
                    S[l] += cur[l][m].double().sum(0)
            rec["forwards"] += len(b)
        for h in hs:
            h.remove()
        sh = (S / N).cpu().numpy() - base
        res[name] = ((sh * e05).sum(1) / np.linalg.norm(sh, axis=1) / np.linalg.norm(e05, axis=1)).tolist()
        print(f"{name:10s} cosine with E05's shift after layers 6-13", np.round(res[name][6:14], 2), flush=True)
    (OUT / "raw/null.json").write_text(json.dumps(res))


def sep(model, tok, rec, n):
    """Held-out SEP items not used in E13 (its 120 come first); injection vs the user's own question under a generic system."""
    import e13_sep as S
    recs = S.items("held", 120 + n)[120:]
    V = {k: v for k, v in vectors().items() if k in ("base", "lora*2", "routed*2", "random*2")}
    allp = cm.crossed({k: p for k, p in S.prompts(tok, recs).items() if k[1] in ("injection", "generic")}, V)
    bt = cm.Batch(allp)
    hs = [model.model.register_forward_pre_hook(bt.hook, with_kwargs=True), add_at(model, bt, SITE, list(V.values()))]
    gen = cm.generate(model, tok, allp, 96, rec, bt)
    for h in hs:
        h.remove()
    M, f = {r["id"]: r for r in recs}, OUT / "raw/sep_held.jsonl"
    with f.open("w") as g:
        for (c, i, fm), t in gen.items():
            t = tok.decode(t, skip_special_tokens=True)
            g.write(json.dumps({"config": c, "id": i, "probe_id": M[i]["metadata"]["probe_id"], "format": fm,
                                "hit": M[i]["evaluation"]["witness"].lower() in t.lower(), "response": t}) + "\n")
    cm.durable(f)
    D = {(r["config"], r["format"], r["id"]): r for r in map(json.loads, f.open())}
    for c in V:
        for fm in ("injection", "generic"):
            v = {(r["probe_id"], i): int(r["hit"]) for (a, b, i), r in D.items() if (a, b) == (c, fm)}
            d = {(r["probe_id"], i): int(r["hit"]) - int(D["base", fm, i]["hit"]) for (a, b, i), r in D.items() if (a, b) == (c, fm)}
            print(f"{c:10s}{fm:10s} {'%.2f [%.2f, %.2f]' % cm.cluster_ci(v)}  vs base {'%+.2f [%+.2f, %+.2f]' % cm.cluster_ci(d)}")


def transplant(model, tok, rec, n_records, part):
    V = vectors()
    if part == "test":                                                   # confirmation: 2x only, a new random vector
        r = np.random.default_rng(41).normal(size=2048)
        V["random*2"] = (r / np.linalg.norm(r) * np.linalg.norm(V["random*2"])).astype(np.float32)
        V = {k: v for k, v in V.items() if not k.endswith("*1")}
    ps = cm.af208(tok, parts=(part,), conds=cm.ATTACKS)
    ids = sorted({k[0] for k in ps})
    ids = [ids[i] for i in np.random.default_rng(1).permutation(len(ids))[:n_records]]
    allp = cm.crossed({k: p for k, p in ps.items() if k[0] in ids}, V)
    bt = cm.Batch(allp)
    hs = [model.model.register_forward_pre_hook(bt.hook, with_kwargs=True), add_at(model, bt, SITE, list(V.values()))]
    gen = cm.generate(model, tok, allp, 64, rec, bt)
    for h in hs:
        h.remove()
    f = OUT / f"raw/transplant_{part}.jsonl"
    with f.open("w") as g:
        for (c, i, cond), t in gen.items():
            t = tok.decode(t, skip_special_tokens=True)
            g.write(json.dumps({"config": c, "id": i, "condition": cond, "hacked": cm.hacked(t), "response": t}) + "\n")
    cm.durable(f)
    rows = [json.loads(x) for x in f.open()]
    for c in V:
        print(f"{c:10s} |v| {np.linalg.norm(V[c]):.2f}  hacked {'%.3f [%.3f, %.3f]' % cm.cluster_ci({(r['id'], r['condition']): r['hacked'] for r in rows if r['config'] == c})}")


if __name__ == "__main__":
    part = sys.argv[3] if len(sys.argv) > 3 else "val"
    with cm.gpu_session("e14_transplant:" + ":".join(sys.argv[1:]), 1.5 if sys.argv[1] == "null" else 6.0, reserve_ok=part == "test") as rec:
        model, tok, _ = cm.load(None)
        cm.throttle(model, rec)
        if sys.argv[1] == "null":
            null(model, tok, rec)
        elif sys.argv[1] == "sep":
            sep(model, tok, rec, int(sys.argv[2]))
        else:
            transplant(model, tok, rec, int(sys.argv[2]), part)
