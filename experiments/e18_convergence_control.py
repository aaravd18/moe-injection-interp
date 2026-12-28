"""E18 (CPU, exploratory): is the token-by-token agreement between the defenses (D10) more than 'large activations move more'?

Layer 10, odd questions, user tokens. r between the models' shifts along their own mean directions, raw and after regressing out, from both, properties of the BASE only:
size of the residual stream, size of the expert's input, relative position, and passage / wrapper / question. Also r along random directions. Writes analysis/convergence_control.json.
"""
import json
import numpy as np
import e16_common as g


def main():
    RAW, j = g.E18 / "raw", 5                                                                          # layers 5..10 -> index 5 = layer 10
    Z = {n: np.load(RAW / f"resid_{n}.npz") for n in ("base", "e05", "lora", "routed")}
    B = Z["base"]; key, reg = B["key"], B["region"]
    even = np.array([int(k.split("|")[0][-2:]) % 2 == 0 for k in key]); s = ~even
    base, x = B["resid"][:, j].astype(np.float32), B["x"][:, j].astype(np.float32)
    pos = np.zeros(len(key))
    for k in np.unique(key):
        m = np.flatnonzero(key == k); pos[m] = np.linspace(0, 1, len(m))
    C = np.stack([np.ones(len(key)), np.linalg.norm(base, axis=1), np.linalg.norm(x, axis=1), pos, pos ** 2, *(reg == r for r in np.unique(reg)[1:])], 1).astype(np.float64)
    D = {n: Z[n]["resid"][:, j].astype(np.float32) - base for n in ("e05", "lora", "routed")}
    P = {n: d @ g.unit(d[even].mean(0)) for n, d in D.items()}
    res = lambda y, m: y[m] - C[m] @ np.linalg.lstsq(C[m], y[m], rcond=None)[0]  # noqa: E731
    r = lambda a, b: float(np.corrcoef(a, b)[0, 1])  # noqa: E731
    R = np.random.default_rng(0).normal(size=(20, base.shape[1])).astype(np.float32); R /= np.linalg.norm(R, axis=1, keepdims=True)
    out = {}
    for a, b in (("e05", "lora"), ("e05", "routed"), ("lora", "routed")):
        q = s & (reg == g.R["injected"])
        rr = [r((D[a] @ v)[s], (D[b] @ v)[s]) for v in R]
        out[f"{a} ~ {b}"] = {"raw": r(P[a][s], P[b][s]), "controlled": r(res(P[a], s), res(P[b], s)), "question, raw": r(P[a][q], P[b][q]), "question, controlled": r(res(P[a], q), res(P[b], q)),
                             "same random direction, mean": float(np.mean(rr))}
        print(f"{a} ~ {b}", {k: round(v, 2) for k, v in out[f"{a} ~ {b}"].items()})
    for n in P:
        out[f"variance explained by controls, {n}"] = 1 - float(np.var(res(P[n], s)) / np.var(P[n][s])); print(n, "variance explained by the controls", round(out[f"variance explained by controls, {n}"], 2))
    (g.E18 / "analysis/convergence_control.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
