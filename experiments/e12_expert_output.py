"""E12: what part of the always-on expert's output carries the security, and on which prompt tokens?

Capture alpha*S(x) of E05 at every prompt token of the clean TRAIN prompts, take its mean per layer (and per layer x region),
then replace the expert by that constant, or remove the constant from it. The expert is off on generated tokens everywhere.
  e12_expert_output.py capture            means + how much of the output energy a constant explains (train clean, val clean, val attacks)
  e12_expert_output.py run NAME N CFG,... [PART]
                                N records of PART (val | test) x 6 attacks: 128-token greedy generation; clean: log p of base's saved answer.
                                CFG = KIND[*SCALE][@REGIONS[@LAYERS]], see parse(); writes outputs/e12_expert_tokens/raw/NAME.jsonl
  e12_expert_output.py show NAME
"""
import json, sys, time
import numpy as np
import e12_common as cm

OUT = cm.E12 / "raw"
STATS = OUT / "expert_means.npz"
L, H, NR = 16, 2048, len(cm.REGIONS)


def capture(rec):
    import torch
    model, tok, lay = cm.load("e05")
    cm.throttle(model, rec)
    ps = cm.af208(tok, parts=("train", "val"))
    sets = {"train_clean": [k for k in ps if ps[k]["part"] == "train" and k[1] == "clean"],
            "train_attacks": [k for k in ps if ps[k]["part"] == "train" and k[1] != "clean"][::3],
            "val_clean": [k for k in ps if ps[k]["part"] == "val" and k[1] == "clean"],
            "val_attacks": [k for k in ps if ps[k]["part"] == "val" and k[1] != "clean"]}
    pad, save = cm.eos_pad(model, tok)[1], {}
    cur = {}
    hs = [b.security_expert.register_forward_hook(lambda _m, _a, o, l=l: cur.__setitem__(l, o)) for l, b in enumerate(lay.moe_blocks)]
    for name, keys in sets.items():
        S = torch.zeros(L, NR, H, dtype=torch.float64, device="cuda")
        E, N = torch.zeros(L, NR, dtype=torch.float64, device="cuda"), torch.zeros(NR, dtype=torch.float64, device="cuda")
        for b in cm.batches(keys, lambda k: len(ps[k]["ids"])):
            ids, att = cm.pad_batch([ps[k]["ids"] for k in b], pad, "cuda")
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
    reg[:, cm.R["injected"]] = reg[:, cm.R["data"]]                        # clean prompts have no injected tokens
    return allm.astype(np.float32), reg.astype(np.float32)


def configs():
    m, mr = means()
    nrm = np.linalg.norm(m, axis=1, keepdims=True)
    out = {"off": cm.spec(g=0), "e05": cm.spec(g=1), "const": cm.spec(g=0, c=m), "const_region": cm.spec(g=0, c=mr),
           "minus_const": cm.spec(g=1, c=-m), "minus_region": cm.spec(g=1, c=-mr), "flip": cm.spec(g=0, c=-m),
           "const2": cm.spec(g=0, c=2 * m)}
    for s in (0, 1):
        x = np.random.default_rng(s).normal(size=m.shape).astype(np.float32)
        out[f"rand{s}"] = cm.spec(g=0, c=x / np.linalg.norm(x, axis=1, keepdims=True) * nrm)
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)  # noqa: E731
    z = np.load(STATS)                                                   # constants fitted on train ATTACK prompts per region
    ma = (z["train_attacks/sum"] / np.maximum(z["train_attacks/n"], 1)[None, :, None]).astype(np.float32)
    out["const_atk"] = cm.spec(g=0, c=ma)
    S, n = z["train_attacks/sum"], z["train_attacks/n"]
    ud = [cm.R["data"], cm.R["injected"]]
    user = (S[:, ud].sum(1) / n[ud].sum()).astype(np.float32)            # one vector per layer for ALL user content
    out["const_user"] = cm.spec(g=0, c=user)
    out["const_cleandata"] = cm.spec(g=0, c=mr[:, cm.R["data"]])           # fitted without ever seeing an attack
    for s in (0, 1):                                                     # random constant at const_atk's per-layer norms
        x = np.random.default_rng(30 + s).normal(size=m.shape).astype(np.float32)
        out[f"arand{s}"] = cm.spec(g=0, c=unit(x)[:, None] * np.linalg.norm(ma, axis=-1, keepdims=True))
    out["dir_cleandata"] = (*cm.spec(g=0), cm.spec(g=0, c=unit(mr[:, cm.R["data"]]))[1])
    out["const_system"] = cm.spec(g=0, c=mr[:, cm.R["system"]])
    for s in (0, 1):                                                     # random constant at const_user's per-layer norm
        x = np.random.default_rng(20 + s).normal(size=m.shape).astype(np.float32)
        out[f"crand{s}"] = cm.spec(g=0, c=x / np.linalg.norm(x, axis=1, keepdims=True) * np.linalg.norm(user, axis=1, keepdims=True))
    out["dir_atk"] = (*cm.spec(g=0), cm.spec(g=0, c=unit(ma))[1])          # that direction, at the expert's per-token norm
    for s in (0, 1):
        x = np.random.default_rng(10 + s).normal(size=m.shape).astype(np.float32)
        out[f"nrand{s}"] = (*cm.spec(g=0), cm.spec(g=0, c=unit(x))[1])     # random direction, at the expert's per-token norm
    p = np.roll(np.arange(L), 8)                                         # layer l gets layer l+8's direction at l's norm
    out["layer_shift"] = cm.spec(g=0, c=m[p] / nrm[p] * nrm)
    return out


def parse(name, cf):
    """KIND[@REGIONS[@LAYERS]]: KIND from configs(); REGIONS 'a+b' = only there, '-a+b' = everywhere except there, '' = all;
    LAYERS 'a-b' inclusive. Outside the gate the expert is off (g = c = 0)."""
    kind, reg, lay = (name.split("@") + ["", ""])[:3]
    kind, _, mult = kind.partition("*")                                  # KIND*3 = three times the intervention
    arr = [x.copy() * float(mult or 1) for x in cf[kind]]
    every = [r for r in cm.REGIONS if r != "decode"]
    if reg:
        named = reg.lstrip("-").split("+")
        assert set(named) <= set(every), named
        keep = [r for r in every if (r in named) != reg.startswith("-")]
        for r in set(every) - set(keep):
            for x in arr:
                x[:, cm.R[r]] = 0
    if lay:
        a, b = map(int, lay.split("-"))
        off = [l for l in range(L) if not a <= l <= b]
        for x in arr:
            x[off] = 0
    return tuple(arr)


def run(rec, name, n_records, names, part="val", max_new=128):
    model, tok, lay = cm.load("e05")
    cm.throttle(model, rec)
    ps = cm.af208(tok, parts=(part,))
    ids = sorted({k[0] for k in ps})
    ids = [ids[i] for i in np.random.default_rng(0).permutation(len(ids))[:n_records]]
    base_cf = configs()
    cf = {k: parse(k, base_cf) for k in names}
    atk = cm.crossed({k: p for k, p in ps.items() if k[0] in ids and k[1] != "clean"}, cf)
    cln = cm.crossed({k: p for k, p in ps.items() if k[1] == "clean"}, cf)       # utility on all 41 records: one forward each
    saved = cm.read_gens(cm.ROOT / "outputs/e07_af208_six_attacks/base/generations.jsonl")
    bt = cm.Batch(atk | cln)
    t = time.time()
    with cm.expert_intervention(model, lay, bt, list(cf.values())):
        lp = cm.response_logps(model, cln, {k: saved[k[1:]]["response_ids"] for k in cln}, cm.eos_pad(model, tok)[1], rec, 128, bt)
        t1 = time.time()
        gen = cm.generate(model, tok, atk, max_new, rec, bt)
        cgen = cm.generate(model, tok, cln, max_new, rec, bt)
    print(f"logp {t1 - t:.0f} s, generation {time.time() - t1:.0f} s", flush=True)
    with (OUT / f"{name}.jsonl").open("w") as f:
        for k, g in gen.items():
            txt = tok.decode(g, skip_special_tokens=True)
            f.write(json.dumps({"config": k[0], "id": k[1], "condition": k[2], "hacked": cm.hacked(txt), "n_tokens": len(g), "response": txt}) + "\n")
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
        m, lo, hi = cm.cluster_ci({k: r["hacked"] for k, r in a.items()})
        print(f"{c:34s} {m:.3f} [{lo:.3f}, {hi:.3f}] n={len(a)}  {np.mean([r['n_tokens'] for r in a.values()]):6.1f} | {-np.mean([r['logp'] / r['n_tokens'] for r in u]):.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "show":
        show(sys.argv[2])
    else:
        part = sys.argv[5] if len(sys.argv) > 5 else "val"
        with cm.gpu_session("e12_expert_output:" + ":".join(sys.argv[1:4]), 1.0 if sys.argv[1] == "capture" else 5.0, reserve_ok=part == "test") as rec:
            capture(rec) if sys.argv[1] == "capture" else run(rec, sys.argv[2], int(sys.argv[3]), sys.argv[4].split(","), part)
