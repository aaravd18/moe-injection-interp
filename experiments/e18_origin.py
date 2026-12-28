"""E18 (CPU): where does the read direction come from? Splits the expert's trained input weights into the random initialisation (seed 42, regenerated) and the
learned change, and removes or keeps the change along v only.

gain = projection of the expert's output on d, evaluated on 12,000 captured user tokens (E16 capture); relative to the trained expert on question / wrapper tokens.
Writes outputs/e18_neurons/analysis/origin.json.
"""
import json
import numpy as np
import e12_common as cm, e16_common as g


def auroc(s, y):
    r = np.empty(len(s)); r[np.argsort(s)] = np.arange(len(s)); n = y.sum()
    return float((r[y].sum() - n * (n - 1) / 2) / (n * (~y).sum()))


def main():
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(8)
    F = torch.nn.functional
    st = load_file(str(cm.DEF_DIR / "shared-expert/security_expert.safetensors"))
    a = np.load(g.ART / "e05_read_directions_v1.npz"); V, d = torch.tensor(a["v"]), torch.tensor(a["d"])
    gen = torch.Generator("cpu").manual_seed(42)
    W0 = [torch.randn(2 * g.NN, g.H, generator=gen) * 0.02 for _ in range(g.L)]
    z = np.load(g.E16 / "raw/capture.npz"); X, reg = z["x"], z["region"]
    keep = np.sort(np.random.default_rng(0).choice(len(reg), 12000, replace=False))
    ask, data, out = np.isin(reg[keep], [g.R["injected"], g.WRAPPER]), reg[keep] == g.R["data"], []
    for l in range(3, 13):
        x = torch.tensor(X[keep, l].astype(np.float32)); W = st[f"layers.{l}.gate_up_proj"]; v = V[l]
        wd = st[f"layers.{l}.alpha"] * (d[l] @ st[f"layers.{l}.down_proj"])

        def gain(W):
            G, U = W.chunk(2)
            return ((F.silu(x @ G.T) * (x @ U.T)) @ wd).numpy()
        dW = W - W0[l]; one = (dW @ v)[:, None] * v; t = gain(W)
        rel = lambda y: [float(y[ask].mean() / t[ask].mean()), float(np.corrcoef(y, t)[0, 1])]  # noqa: E731
        md = x[torch.tensor(ask)].mean(0) - x[torch.tensor(data)].mean(0)
        r = {"layer": l, "corr with regenerated init": float(np.corrcoef(W.flatten()[:200000], W0[l].flatten()[:200000])[0, 1]), "change / init (norm)": float(dW.norm() / W0[l].norm()),
             "init input weights only [share of gain, r]": rel(gain(W0[l])), "init + change along v": rel(gain(W0[l] + one)), "without the change along v": rel(gain(W - one)),
             "share of |change|^2 along v": float((one ** 2).sum() / (dW ** 2).sum()), "AUROC request vs passage token, v.x": auroc((x @ v).numpy(), ask),
             "AUROC, difference of means (upper reference, fitted on the same tokens)": auroc((x @ md).numpy(), ask), "cos(v, difference of means)": float(F.cosine_similarity(v, md, dim=0))}
        out.append(r); print({k: (np.round(v_, 2).tolist() if not isinstance(v_, int) else v_) for k, v_ in r.items()}, flush=True)
    (g.E18 / "analysis/origin.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
