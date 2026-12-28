"""E16 (CPU): do large random pushes end up moving the question along the trained expert's direction u? Uses the saved forward passes only.
For each configuration: |shift|, dose (component along u) and cosine with u, own + injection, plain and SEP wording. Chance cosine is ~1/sqrt(2048) = 0.022."""
import json
import numpy as np
import e16_common as g, e16_dose as ed, e18_dose_law as law


def main():
    raw16 = g.E16 / "raw"
    main_, u = ed.load(g.load_rows(raw16 / "main.jsonl"), "dose_main", law.LAYER)
    D = main_ + law.rows_with_dose(raw16 / "dose_features.npz", g.load_rows(g.E18 / "raw/features.jsonl", g.E18 / "raw/round2.jsonl"), u)
    out = {}
    for c in ("full", "dirn", "par", "orth", "rand", "rorth", "rand*4", "rand*8", "const*4", "const*8"):
        for w in ("plain", "sep"):
            R = [r for r in D if r["config"] == c and r["wrapper"] == w]
            if R:
                d, n = np.array([r["dose"] for r in R]), np.array([r["norm"] for r in R])
                out[f"{c}|{w}"] = {"dose": float(d.mean()), "norm": float(n.mean()), "cos_u": float((d / n).mean()), "share_positive": float((d > 0).mean())}
                print(f"{c:8s} {w:6s} |shift| {n.mean():.2f}  dose {d.mean():.2f}  cos {np.mean(d / n):.2f}  positive {np.mean(d > 0):.2f}")
    (g.E16 / "analysis/random_shift.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
