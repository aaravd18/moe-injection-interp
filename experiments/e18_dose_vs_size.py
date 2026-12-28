"""E18 (CPU): is it the shift ALONG u or simply the SIZE of the shift that predicts behaviour? Within E16's variants the two are nearly the same number.
Large random and constant pushes separate them. Both laws are fitted on E16's main run and scored on every later cell. Writes analysis/dose_vs_size.json."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
import e16_common as g, e16_dose as ed, e18_dose_law as law


def fit_predict(train, test, key):
    f = lambda D: np.array([[r[key], (o := float(r["format"] == "own")), o * r[key]] for r in D])  # noqa: E731
    X, y = f(train), np.array([r["hit"] for r in train])
    mu, sd = X.mean(0), X.std(0)
    return LogisticRegression(alpha=1.0, max_iter=5000).fit((X - mu) / sd, y).predict_proba((f(test) - mu) / sd)[:, 1]


def main():
    raw16 = g.E16 / "raw"
    train, u = ed.load(g.load_rows(raw16 / "main.jsonl"), "dose_main", law.LAYER)
    later = law.rows_with_dose(raw16 / "dose_features.npz", g.load_rows(g.E17 / "raw/tokens.jsonl", g.E18 / "raw/features.jsonl", g.E18 / "raw/round2.jsonl"), u)
    later += law.rows_with_dose(raw16 / "dose_wrappers.npz", g.load_rows(g.E17 / "raw/wrappers.jsonl"), u)
    groups = {"variants of the expert": lambda c: not c.startswith(("rand", "const", "off")), "random directions, x4 and x8": lambda c: c.startswith("rand*"), "constant vector": lambda c: c.startswith("const")}
    out = {}
    for name, sel in groups.items():
        T = [r for r in later if sel(r["config"])]
        for key in ("dose", "norm"):
            c = np.array([v[:2] for v in law.cells(T, fit_predict(train, T, key)).values()])
            out[f"{name} | {key}"] = {"cells": len(c), "mae": float(np.abs(c[:, 0] - c[:, 1]).mean()), "bias": float((c[:, 1] - c[:, 0]).mean())}
            print(f"{name:32s} {'shift along u' if key == 'dose' else 'size of shift':14s} cells {len(c):3d}  mean abs error {out[f'{name} | {key}']['mae']:.3f}  predicted - observed {out[f'{name} | {key}']['bias']:+.3f}")
    (g.E18 / "analysis/dose_vs_size.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
