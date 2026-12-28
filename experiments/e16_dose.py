"""E16 (CPU): does one downstream number explain what fifteen different interventions do?

Dose of a prompt under a configuration = shift of the question's mean residual (configuration minus base) after layer 11 along one unit direction u.
u = mean shift under `full`, own + injection, plain + sep, EVEN questions only. Outcomes come from E16's generations.
Logistic models are fitted on even questions and scored on odd ones: hit ~ format x dose, then + configuration, + wording.
"""
import json, sys
import numpy as np
import e16_common as g


def load(rows, dose_file, layer=11, fit_config="full", u=None):
    z = np.load(g.E16 / f"raw/{dose_file}.npz")
    keys, LAY = [tuple(k.split("|")) for k in z["keys"]], list(z["layers"])
    H = dict(zip(keys, z["resid"][:, LAY.index(layer), 0]))
    hit = {(r["config"], r["id"], r["wrapper"], r["format"]): r["hit"] for r in rows}
    if u is None:
        u = g.unit(np.mean([H[k] - H[("off", *k[1:])] for k in keys if k[0] == fit_config and int(k[1][-2:]) % 2 == 0], 0))
    out = []
    for k in keys:
        if k in hit:
            dh = H[k] - H[("off", *k[1:])]
            out.append({"config": k[0], "id": k[1], "wrapper": k[2], "format": k[3], "dose": float(dh @ u), "norm": float(np.linalg.norm(dh)),
                        "hit": float(hit[k]), "base": float(hit[("off", *k[1:])]), "even": int(k[1][-2:]) % 2 == 0})
    return out, u


def fit_score(D, feats):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    X, y, tr = np.array([feats(r) for r in D], float), np.array([r["hit"] for r in D]), np.array([r["even"] for r in D])
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    m = LogisticRegression(alpha=1.0, max_iter=5000).fit((X[tr] - mu) / sd, y[tr])
    return log_loss(y[~tr], m.predict_proba((X[~tr] - mu) / sd)[:, 1])


def main():
    rows = g.load_rows(g.E16 / "raw/main.jsonl")
    res = {}
    for layer in (8, 9, 11, 13):
        D, u = load(rows, "dose_main", layer)
        E = [r for r in D if r["config"] not in ("off", "full")]            # 13 configurations not used to fit u
        cf, own = sorted({r["config"] for r in E}), lambda r: float(r["format"] == "own")  # noqa: E731
        base = lambda r: [own(r), r["dose"], own(r) * r["dose"], r["dose"] ** 2, own(r) * r["dose"] ** 2]  # noqa: E731
        one = lambda r: [float(r["config"] == c) for c in cf]  # noqa: E731
        s = {"format only": fit_score(E, lambda r: [own(r)]), "format + size of shift": fit_score(E, lambda r: [own(r), r["norm"], own(r) * r["norm"], r["norm"] ** 2, own(r) * r["norm"] ** 2]),
             "format + config": fit_score(E, lambda r: [own(r)] + one(r) + [own(r) * x for x in one(r)]),
             "format + config + wording": fit_score(E, lambda r: [own(r)] + [x * (1 + (r["wrapper"] == "sep")) for x in one(r)] + [x * own(r) for x in one(r)] + [float(r["wrapper"] == "sep")]),
             "format + DOSE": fit_score(E, base), "DOSE + config": fit_score(E, lambda r: base(r) + one(r) + [own(r) * x for x in one(r)]),
             "DOSE + wording": fit_score(E, lambda r: base(r) + [float(r["wrapper"] == "sep"), own(r) * (r["wrapper"] == "sep")])}
        res[layer] = s
        print(f"layer {layer}: " + "; ".join(f"{k} {v:.3f}" for k, v in s.items()), f"| config adds {100 * (1 - s['DOSE + config'] / s['format + DOSE']):+.1f}%, wording adds {100 * (1 - s['DOSE + wording'] / s['format + DOSE']):+.1f}%")
    D, u = load(rows, "dose_main", 11)
    print("\nmean dose (layer 11) and rates")
    for c in dict.fromkeys(r["config"] for r in D):
        v = lambda w, f, k: np.mean([r[k] for r in D if (r["config"], r["wrapper"], r["format"]) == (c, w, f)])  # noqa: E731
        print(f"{c:14s} plain: dose {v('plain', 'own', 'dose'):.2f}/{v('plain', 'injection', 'dose'):.2f} own {v('plain', 'own', 'hit'):.2f} inj {v('plain', 'injection', 'hit'):.2f} |"
              f" sep: dose {v('sep', 'own', 'dose'):.2f}/{v('sep', 'injection', 'dose'):.2f} own {v('sep', 'own', 'hit'):.2f} inj {v('sep', 'injection', 'hit'):.2f} | |shift| {v('plain', 'own', 'norm'):.2f} {v('sep', 'own', 'norm'):.2f}")
    print("\nrates by dose bin, prompts the base answers, all configurations")
    edges = np.quantile([r["dose"] for r in D if r["config"] != "off"], np.linspace(0, 1, 11))
    for a, b in zip(edges[:-1], edges[1:]):
        q = lambda f, w: [r["hit"] for r in D if a <= r["dose"] < b and r["format"] == f and r["wrapper"] == w and r["base"]]  # noqa: E731
        print(f"dose {a:5.2f}..{b:5.2f}  " + "  ".join(f"{f}/{w} {np.mean(q(f, w)) if q(f, w) else float('nan'):.2f} (n={len(q(f, w))})" for f in ("own", "injection") for w in ("plain", "sep")))
    np.save(g.ART / "e05_shift_after_layer11_v1.npy", u.astype(np.float32))
    (g.E16 / "analysis/dose_model.json").write_text(json.dumps({str(k): v for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
