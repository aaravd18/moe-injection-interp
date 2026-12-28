"""E18 (CPU): token-level comparison of E05, LoRA and the routed expert, from e18_convergence.py's captures. Also D9: does the shift erase what marks a request?

Shift of model M at a user token = residual stream after layer l (M) - (base), same prompt. Writes analysis/convergence.json.
"""
import json
import numpy as np
import e16_common as g

RAW, LAYERS = g.E18 / "raw", [5, 6, 7, 8, 9, 10]


def cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main():
    Z = {n: np.load(RAW / f"resid_{n}.npz") for n in ("base", "e05", "e05user", "lora", "routed") if (RAW / f"resid_{n}.npz").exists()}
    B = Z["base"]
    key, reg = B["key"], B["region"]
    for n, z in Z.items():
        assert (z["key"] == key).all() and (z["token"] == B["token"]).all(), n
    v = np.load(g.ART / "e05_read_directions_v1.npz")["v"]
    ids = np.array([k.split("|")[0] for k in key]); wr = np.array([k.split("|")[1] for k in key])
    even = np.array([int(i[-2:]) % 2 == 0 for i in ids])
    ques, data, ask = reg == g.R["injected"], reg == g.R["data"], np.isin(reg, [g.R["injected"], g.WRAPPER])
    base, xb = B["resid"], B["x"]
    out = {}
    for j, l in enumerate(LAYERS):
        D = {n: Z[n]["resid"][:, j] - base[:, j] for n in Z if n != "base"}
        u = {n: g.unit(d[even].mean(0)) for n, d in D.items()}                                      # each model's own mean shift, even questions
        p = {n: D[n] @ u[n] for n in D}
        q2 = (xb[:, j] @ v[l]) ** 2                                                                 # E05's read direction on the BASE's input
        r = lambda a, b, s: float(np.corrcoef(a[s], b[s])[0, 1])  # noqa: E731
        o = {}
        for n in D:
            s = ~even
            o[n] = {"cos of mean shift with E05": cos(u[n], u["e05"]), "share of shift energy along own mean": float((p[n][s] ** 2).sum() / (D[n][s] ** 2).sum()),
                    "r with E05, all user tokens": r(p[n], p["e05"], s), "r with E05, question": r(p[n], p["e05"], s & ques), "r with E05, passage": r(p[n], p["e05"], s & data),
                    "r with (v.x)^2 of the base": r(p[n], q2, s), "mean shift": {f"{w} {t}": float(p[n][s & (wr == w) & m].mean()) for w in ("plain", "sep") for t, m in (("question", ques), ("passage", data))}}
            for w in ("plain", "sep"):                                                              # D9
                b = base[even & ques & (wr == w), j].mean(0) - base[even & data & (wr == w), j].mean(0)
                d = D[n][~even & ques & (wr == w)].mean(0)
                o[n][f"D9 {w}: cos(shift, question - passage)"] = cos(d, b)
                o[n][f"D9 {w}: share removed"] = float(-(d @ b) / (b @ b))
        out[l] = o
    (g.E18 / "analysis/convergence.json").write_text(json.dumps(out, indent=1))
    for l in out:
        print(f"layer {l}")
        for n, o in out[l].items():
            print(f"  {n:8s}", "; ".join(f"{k} {v:.2f}" for k, v in o.items() if not isinstance(v, dict)), "|", {k: round(v, 2) for k, v in o["mean shift"].items()})


if __name__ == "__main__":
    main()
