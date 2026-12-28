"""E18 (CPU): out-of-sample tests of the dose law (register D5-D7).

Fit once on E16's configurations (all 50 questions, plain + sep): P(hit) = logistic(format, dose, format x dose, dose^2, format x dose^2), dose = shift
of the question's mean residual after layer 11 along u (e16_dose.py). No refit. Predict every cell (configuration x wording x format) of
  E17 wrappers and token gates, E18 input directions and neuron subsets (D5), round 2 (D7), LoRA and routed (D6).
Questions are the same in all of these, so this tests new interventions, wordings and models, not new questions (E19 does that).
"""
import json
import numpy as np
import e16_common as g, e16_dose as ed

LAYER, RAW17, RAW18 = 11, g.E17 / "raw", g.E18 / "raw"


def feats(D):
    o, x = np.array([r["format"] == "own" for r in D], float), np.array([r["dose"] for r in D])
    return np.stack([o, x, o * x, x * x, o * x * x], 1)


def rows_with_dose(dose_file, rows, u, base_file=None):
    """Join generations with doses. The base residual of a prompt is the 'off' entry of the same file, or of base_file."""
    def read(p):
        z = np.load(p)
        return {tuple(k.split("|")): x for k, x in zip(z["keys"], z["resid"][:, list(z["layers"]).index(LAYER), 0])}
    H = read(dose_file)
    B = {k[1:]: v for f in [dose_file, *(base_file or [])] for k, v in read(f).items() if k[0] == "off"}
    out = []
    for r in rows:
        k = (r["config"], r["id"], r["wrapper"], r["format"])
        if r["config"] != "off" and k in H and k[1:] in B:
            dh = H[k] - B[k[1:]]
            out.append({**{x: r[x] for x in ("config", "id", "wrapper", "format")}, "hit": float(r["hit"]), "dose": float(dh @ u), "norm": float(np.linalg.norm(dh))})
    return out


def noise_mae(D, p, n=400, seed=0):
    """Mean absolute cell error if the law were exactly right (outcomes drawn from its own probabilities)."""
    key = np.array(["|".join((r["config"], r["wrapper"], r["format"])) for r in D])
    _, ix = np.unique(key, return_inverse=True)
    size, pred = np.bincount(ix), np.bincount(ix, p)
    draw = np.random.default_rng(seed).random((n, len(p))) < p
    return float(np.mean([np.abs(np.bincount(ix, x) - pred) / size for x in draw]))


def cells(D, p):
    out = {}
    for r, q in zip(D, p):
        out.setdefault((r["config"], r["wrapper"], r["format"]), []).append((r["hit"], q, r["dose"], r["norm"]))
    return {k: np.mean(v, 0) for k, v in out.items()}


def main():
    from sklearn.linear_model import LogisticRegression
    train, u = ed.load(g.load_rows(g.E16 / "raw/main.jsonl"), "dose_main", LAYER)
    X, y = feats(train), np.array([r["hit"] for r in train])
    mu, sd = X.mean(0), X.std(0)
    law = LogisticRegression(alpha=1.0, max_iter=5000).fit((X - mu) / sd, y)
    raw16 = g.E16 / "raw"
    P = law.predict_proba((X - mu) / sd)[:, 1]
    a = np.array(list(cells([{**r, "norm": 0} for r in train], P).values()))
    print(f"in sample (E16): {len(a)} cells, mae {np.abs(a[:, 0] - a[:, 1]).mean():.3f}, corr {np.corrcoef(a[:, 0], a[:, 1])[0, 1]:.2f}, mae if exact {noise_mae(train, P):.3f}")
    jobs = {"E17 wordings (full)": (raw16 / "dose_wrappers.npz", [RAW17 / "wrappers.jsonl"], None),
            "E17 token gates": (raw16 / "dose_features.npz", [RAW17 / "tokens.jsonl"], None),
            "E18 inputs, neurons": (raw16 / "dose_features.npz", [RAW18 / "features.jsonl"], None),
            "round 2": (raw16 / "dose_features.npz", [RAW18 / "round2.jsonl"], None),
            **{w: (raw16 / f"dose_{w}.npz", [RAW18 / f"other_{w}.jsonl"], [raw16 / "dose_main.npz", raw16 / "dose_wrappers.npz"]) for w in ("lora", "routed")}}
    summary, detail = {}, {}
    for name, (dose, gens, base) in jobs.items():
        if not dose.exists() or not all(p.exists() for p in gens):
            print(name, "- missing")
            continue
        D = rows_with_dose(dose, g.load_rows(*gens), u, base)
        P = law.predict_proba((feats(D) - mu) / sd)[:, 1]
        C = cells(D, P)
        a = np.array(list(C.values()))
        summary[name] = {"cells": len(a), "mae": float(np.abs(a[:, 0] - a[:, 1]).mean()), "corr": float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]), "max_error": float(np.abs(a[:, 0] - a[:, 1]).max()), "mae_if_law_exact": noise_mae(D, P)}
        detail |= {"|".join((name, *k)): v.tolist() for k, v in C.items()}
        print(f"\n## {name}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in summary[name].items()))
        for (c, w, f), v in sorted(C.items()):
            print(f"  {c:20s} {w:9s} {f:9s} observed {v[0]:.2f} predicted {v[1]:.2f}  dose {v[2]:5.2f} |shift| {v[3]:.2f}" + ("   <-- off by > 0.2" if abs(v[0] - v[1]) > .2 else ""))
    (g.E18 / "analysis/dose_law.json").write_text(json.dumps({"summary": summary, "cells (observed, predicted, dose, |shift|)": detail}, indent=1))


if __name__ == "__main__":
    main()
