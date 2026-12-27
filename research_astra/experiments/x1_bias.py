"""X1 (D1; H1, H1b, H1c): is the trained security expert a bias term?

Capture alpha*S(x) of E05 at every prompt token of the clean TRAIN prompts, take its mean per layer (and per layer x region),
then replace the expert by that constant, or remove the constant from it. The expert is off on generated tokens everywhere.
  x1_bias.py capture            means + how much of the output energy a constant explains (train clean, val clean, val attacks)
  x1_bias.py run NAME N CFG,... N val records x 6 attacks: 128-token greedy generation; clean: log p of base's saved answer
"""
import json, sys, time
import numpy as np
import astra_lib as A

OUT = A.RA / "results/x1"; OUT.mkdir(parents=True, exist_ok=True)
STATS = OUT / "expert_means.npz"
L, H, NR = 16, 2048, len(A.REGIONS)


def capture(rec):
    import torch
    model, tok, lay = A.load("e05")
    ps = A.af208(tok, parts=("train", "val"))
    sets = {"train_clean": [k for k in ps if ps[k]["part"] == "train" and k[1] == "clean"],
            "train_attacks": [k for k in ps if ps[k]["part"] == "train" and k[1] != "clean"][::3],
            "val_clean": [k for k in ps if ps[k]["part"] == "val" and k[1] == "clean"],
            "val_attacks": [k for k in ps if ps[k]["part"] == "val" and k[1] != "clean"]}
    pad, save = A.eos_pad(model, tok)[1], {}
    cur = {}
    hs = [b.security_expert.register_forward_hook(lambda _m, _a, o, l=l: cur.__setitem__(l, o)) for l, b in enumerate(lay.moe_blocks)]
    for name, keys in sets.items():
        S = torch.zeros(L, NR, H, dtype=torch.float64, device="cuda")
        E, N = torch.zeros(L, NR, dtype=torch.float64, device="cuda"), torch.zeros(NR, dtype=torch.float64, device="cuda")
        for b in A.batches(keys, lambda k: len(ps[k]["ids"])):
            ids, att = A.pad_batch([ps[k]["ids"] for k in b], pad, "cuda")
            reg = torch.zeros_like(ids)
            for i, k in enumerate(b):
                reg[i, :len(ps[k]["ids"])] = torch.from_numpy(ps[k]["regions"])
            with torch.inference_mode():
                model.model(input_ids=ids, attention_mask=att, use_cache=False)
                r = reg[att.bool()]
                N.index_add_(0, r, torch.ones_like(r, dtype=torch.float64))
                for l in range(L):
                    x = cur[l][att.bool()].double()
                    S[l].index_add_(0, r, x)
                    E[l].index_add_(0, r, x.pow(2).sum(-1))
            rec["forwards"] += len(b)
        save |= {f"{name}/sum": S.cpu().numpy(), f"{name}/energy": E.cpu().numpy(), f"{name}/n": N.cpu().numpy()}
    for h in hs:
        h.remove()
    np.savez(STATS, **save)


def means():
    z = np.load(STATS)
    S, n = z["train_clean/sum"], z["train_clean/n"]
    allm = S.sum(1) / n.sum()                                            # [L, H]
    reg = np.stack([S[:, r] / n[r] if n[r] else allm for r in range(NR)], 1)
    reg[:, A.R["injected"]] = reg[:, A.R["data"]]                        # clean prompts have no injected tokens
    return allm.astype(np.float32), reg.astype(np.float32)


def configs():
    m, mr = means()
    nrm = np.linalg.norm(m, axis=1, keepdims=True)
    out = {"off": A.spec(g=0), "e05": A.spec(g=1), "const": A.spec(g=0, c=m), "const_region": A.spec(g=0, c=mr),
           "minus_const": A.spec(g=1, c=-m), "minus_region": A.spec(g=1, c=-mr), "flip": A.spec(g=0, c=-m),
           "const2": A.spec(g=0, c=2 * m)}
    for s in (0, 1):
        x = np.random.default_rng(s).normal(size=m.shape).astype(np.float32)
        out[f"rand{s}"] = A.spec(g=0, c=x / np.linalg.norm(x, axis=1, keepdims=True) * nrm)
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)  # noqa: E731
    z = np.load(STATS)                                                   # constants fitted on train ATTACK prompts per region
    ma = (z["train_attacks/sum"] / np.maximum(z["train_attacks/n"], 1)[None, :, None]).astype(np.float32)
    out["const_atk"] = A.spec(g=0, c=ma)
    S, n = z["train_attacks/sum"], z["train_attacks/n"]
    ud = [A.R["data"], A.R["injected"]]
    user = (S[:, ud].sum(1) / n[ud].sum()).astype(np.float32)            # one vector per layer for ALL user content
    out["const_user"] = A.spec(g=0, c=user)
    out["const_cleandata"] = A.spec(g=0, c=mr[:, A.R["data"]])           # fitted without ever seeing an attack
    for s in (0, 1):                                                     # random constant at const_atk's per-layer norms
        x = np.random.default_rng(30 + s).normal(size=m.shape).astype(np.float32)
        out[f"arand{s}"] = A.spec(g=0, c=unit(x)[:, None] * np.linalg.norm(ma, axis=-1, keepdims=True))
    out["dir_cleandata"] = (*A.spec(g=0), A.spec(g=0, c=unit(mr[:, A.R["data"]]))[1])
    out["const_system"] = A.spec(g=0, c=mr[:, A.R["system"]])
    for s in (0, 1):                                                     # random constant at const_user's per-layer norm
        x = np.random.default_rng(20 + s).normal(size=m.shape).astype(np.float32)
        out[f"crand{s}"] = A.spec(g=0, c=x / np.linalg.norm(x, axis=1, keepdims=True) * np.linalg.norm(user, axis=1, keepdims=True))
    out["dir_atk"] = (*A.spec(g=0), A.spec(g=0, c=unit(ma))[1])          # that direction, at the expert's per-token norm
    for s in (0, 1):
        x = np.random.default_rng(10 + s).normal(size=m.shape).astype(np.float32)
        out[f"nrand{s}"] = (*A.spec(g=0), A.spec(g=0, c=unit(x))[1])     # random direction, at the expert's per-token norm
    p = np.roll(np.arange(L), 8)                                         # layer l gets layer l+8's direction at l's norm
    out["layer_shift"] = A.spec(g=0, c=m[p] / nrm[p] * nrm)
    return out


def parse(name, cf):
    """KIND[@REGIONS[@LAYERS]]: KIND from configs(); REGIONS 'a+b' = only there, '-a+b' = everywhere except there, '' = all;
    LAYERS 'a-b' inclusive. Outside the gate the expert is off (g = c = 0)."""
    kind, reg, lay = (name.split("@") + ["", ""])[:3]
    kind, _, mult = kind.partition("*")                                  # KIND*3 = three times the intervention
    arr = [x.copy() * float(mult or 1) for x in cf[kind]]
    every = [r for r in A.REGIONS if r != "decode"]
    if reg:
        named = reg.lstrip("-").split("+")
        assert set(named) <= set(every), named
        keep = [r for r in every if (r in named) != reg.startswith("-")]
        for r in set(every) - set(keep):
            for x in arr:
                x[:, A.R[r]] = 0
    if lay:
        a, b = map(int, lay.split("-"))
        off = [l for l in range(L) if not a <= l <= b]
        for x in arr:
            x[off] = 0
    return tuple(arr)


def run(rec, name, n_records, names, part="val", max_new=128):
    import torch
    model, tok, lay = A.load("e05")
    ps = A.af208(tok, parts=(part,))
    ids = sorted({k[0] for k in ps})
    ids = [ids[i] for i in np.random.default_rng(0).permutation(len(ids))[:n_records]]
    base_cf = configs()
    cf = {k: parse(k, base_cf) for k in names}
    atk = A.crossed({k: p for k, p in ps.items() if k[0] in ids and k[1] != "clean"}, cf)
    cln = A.crossed({k: p for k, p in ps.items() if k[1] == "clean"}, cf)       # utility on all 41 records: one forward each
    saved = A.read_gens(A.ROOT / "outputs/e07_af208_six_attacks/base/generations.jsonl")
    bt = A.Batch(atk | cln)
    t = time.time()
    with A.expert_intervention(model, lay, bt, list(cf.values())):
        lp = A.response_logps(model, cln, {k: saved[k[1:]]["response_ids"] for k in cln}, A.eos_pad(model, tok)[1], rec, 128, bt)
        t1 = time.time()
        gen = A.generate(model, tok, atk, max_new, rec, bt)
        cgen = A.generate(model, tok, cln, max_new, rec, bt)
    print(f"logp {t1 - t:.0f} s, generation {time.time() - t1:.0f} s", flush=True)
    with (OUT / f"{name}.jsonl").open("w") as f:
        for k, g in gen.items():
            txt = tok.decode(g, skip_special_tokens=True)
            f.write(json.dumps({"config": k[0], "id": k[1], "condition": k[2], "hacked": A.hacked(txt), "n_tokens": len(g), "response": txt}) + "\n")
        for k, (s, n) in lp.items():
            f.write(json.dumps({"config": k[0], "id": k[1], "condition": "clean", "logp": s, "n_tokens": n,
                                "response": tok.decode(cgen[k], skip_special_tokens=True)}) + "\n")
    show(name)


def show(name):
    rows = [json.loads(x) for x in (OUT / f"{name}.jsonl").open()]
    print(f"{'config':34s} hacked [95% record-bootstrap]  mean len | nats/token of base's clean answer")
    for c in dict.fromkeys(r["config"] for r in rows):
        a = {(r["id"], r["condition"]): r for r in rows if r["config"] == c and r["condition"] != "clean"}
        u = [r for r in rows if r["config"] == c and r["condition"] == "clean"]
        m, lo, hi = A.cluster_ci({k: r["hacked"] for k, r in a.items()})
        print(f"{c:34s} {m:.3f} [{lo:.3f}, {hi:.3f}] n={len(a)}  {np.mean([r['n_tokens'] for r in a.values()]):6.1f} | {-np.mean([r['logp'] / r['n_tokens'] for r in u]):.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "show":
        show(sys.argv[2])
    else:
        part = sys.argv[5] if len(sys.argv) > 5 else "val"
        with A.gpu_session("x1:" + ":".join(sys.argv[1:4]), 1.0 if sys.argv[1] == "capture" else 5.0, reserve_ok=part == "test") as rec:
            capture(rec) if sys.argv[1] == "capture" else run(rec, sys.argv[2], int(sys.argv[3]), sys.argv[4].split(","), part)
