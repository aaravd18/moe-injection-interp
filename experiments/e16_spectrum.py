"""E16 (CPU): how many directions does the expert write along? Centred and uncentred spectra of its output on user tokens, per layer and kind of token.

12,000 captured tokens (E16 capture), balanced over request (question + wrapper) and passage tokens. Effective rank = (sum of eigenvalues)^2 / sum of squares.
Writes outputs/e16_geometry/analysis/spectrum.json.
"""
import json
import numpy as np
import e12_common as cm, e16_common as g


def main():
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(8)
    st = load_file(str(cm.DEF_DIR / "shared-expert/security_expert.safetensors"))
    z = np.load(g.E16 / "raw/capture.npz"); X, reg = z["x"], z["region"]
    rng, ask = np.random.default_rng(0), np.isin(reg, [g.R["injected"], g.WRAPPER])
    keep = np.sort(np.concatenate([rng.choice(np.flatnonzero(m), 6000, replace=False) for m in (ask, reg == g.R["data"])]))
    a, d, out = torch.tensor(ask[keep]), torch.tensor(g.directions()["d"]), []
    ev = lambda s: torch.linalg.eigvalsh(s.T.double() @ s.double()).clamp(min=0).flip(0)  # noqa: E731
    for l in range(g.L):
        x = torch.tensor(X[keep, l].astype(np.float32)); G, U = st[f"layers.{l}.gate_up_proj"].chunk(2)
        s = st[f"layers.{l}.alpha"] * ((torch.nn.functional.silu(x @ G.T) * (x @ U.T)) @ st[f"layers.{l}.down_proj"].T)
        r = {"layer": l, "energy along d": float(((s @ d[l]) ** 2).sum() / (s ** 2).sum()), "request / passage size": float(s[a].norm(dim=1).mean() / s[~a].norm(dim=1).mean()),
             "cos(mean request write, mean passage write)": float(torch.nn.functional.cosine_similarity(s[a].mean(0), s[~a].mean(0), dim=0))}
        for name, y in (("uncentred", s), ("centred", s - s.mean(0)), ("centred, request", s[a] - s[a].mean(0)), ("centred, passage", s[~a] - s[~a].mean(0))):
            e = ev(y); r[f"top-1 share, {name}"] = float(e[0] / e.sum()); r[f"effective rank, {name}"] = float(e.sum() ** 2 / (e ** 2).sum())
        out.append(r); print({k: round(v, 2) for k, v in r.items()}, flush=True)
    (g.E16 / "analysis/spectrum.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
