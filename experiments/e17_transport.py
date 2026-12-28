"""E17 (CPU): where does the shift of the question's tokens come from?

1. by wording: what the expert writes on the question's own tokens, against the total shift.
2. by source (SEP wording): the shift when the expert acts on part of the user's tokens only, and for the same constant push on every user token.

direct = | sum over layers 0..11 of the expert's mean write on the question's tokens, along d_l (E16 capture) |: what a pure residual sum would give.
shift  = | mean shift of the question's residual after layer 11 (configuration full minus base) |. Own-question prompts.
Only the part of each write along d_l is stored in the capture; `norm_bound` = sum of |s_l| is an upper bound on any direct write.
"""
import json
import numpy as np
import e16_common as g


def main():
    z = np.load(g.E16 / "raw/capture.npz")
    G, reg, W, F, d = z["gain"], z["region"], z["wrapper"], z["format"], g.directions()["d"]
    H, lay = {}, None
    for f in ("dose_main", "dose_wrappers"):
        y = np.load(g.E16 / f"raw/{f}.npz"); lay = list(y["layers"])
        H |= {tuple(k.split("|")): v for k, v in zip(y["keys"], y["resid"][:, :, 0])}
    out = {}
    for w in ("plain", "polite", "mention", "neutral", "ontop", "priority", "sep", "override"):
        s = (reg == g.R["injected"]) & (W == w) & (F == "own")
        a = lambda L: float(np.linalg.norm((G[s][:, :L + 1, 0].mean(0)[:, None] * d[:L + 1]).sum(0)))  # noqa: E731
        ks = [k[1:] for k in H if k[0] == "full" and k[2] == w and k[3] == "own"]
        sh = {int(L): float(np.linalg.norm(np.mean([H[("full", *k)][lay.index(L)] - H[("off", *k)][lay.index(L)] for k in ks], 0))) for L in lay}
        out[w] = {"direct": a(11), "norm_bound": float(G[s][:, :12, 1].mean(0).sum()), "shift": sh[11], "by_layer": {L: [a(L), v] for L, v in sh.items()}}
        print(f"{w:9s} direct {out[w]['direct']:.2f} (bound {out[w]['norm_bound']:.2f})  shift {sh[11]:.2f}  x{sh[11] / out[w]['direct']:.1f}")
    src = {}
    for f, cs in (("dose_main", ["full"]), ("dose_features", ["full@data", "full@question", "full@notwrapper", "full@wrapper", "const*2", "const*4", "const*8"])):
        y = np.load(g.E16 / f"raw/{f}.npz"); L = list(y["layers"]).index(11)
        R = {tuple(k.split("|")): v for k, v in zip(y["keys"], y["resid"][:, L, 0])}
        for c in cs:
            for w in ("plain", "sep"):
                src[c, w] = np.mean([R[k] - R[("off", *k[1:])] for k in R if k[0] == c and k[2] == w and k[3] == "own"], 0)
    n = np.linalg.norm
    full, both = src["full", "sep"], src["full@wrapper", "sep"] + src["full@notwrapper", "sep"]
    out["by source, sep"] = {c: {"shift": float(n(v)), "share of the full shift": float(v @ full / (full @ full))} for (c, w), v in src.items() if w == "sep" and c.startswith("full")}
    out["wrapper-only + everything-else, sep"] = {"norm / full": float(n(both) / n(full)), "cosine with full": float(both @ full / n(both) / n(full))}
    m = float(n(g.directions()["m"][:12].sum(0)))
    out["constant push"] = {c: {w: float(n(src[c, w])) for w in ("plain", "sep")} | {"summed write": m * float(c[6:])} for c in ("const*2", "const*4", "const*8")}
    print(json.dumps({k: out[k] for k in ("by source, sep", "wrapper-only + everything-else, sep", "constant push")}, indent=1))
    (g.E17 / "analysis/transport.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
