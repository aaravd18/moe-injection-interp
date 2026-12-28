"""E18 (CPU part): the expert's read directions, from its weights, and neuron sets, from half of the discovery questions.

For one layer, s(x) = alpha * W_down [silu(Gx) * Ux] and its write along d is  <s, d> = sum_j wd_j silu(g_j.x)(u_j.x),  wd = alpha * W_down^T d.
|g_j.x| is small (median 0.3), so silu(z) ~ z/2 + z^2/4 and to leading order <s, d> = x^T Q x with Q = sym(1/2 G^T diag(wd) U). The read direction v is
the eigenvector of Q with the largest |eigenvalue|: weights only, no prompts (d itself is the mean output on clean training data, E12).

  e18_features.py        -> artifacts/directions/e05_read_directions_v1.npz, outputs/e18_neurons/raw/{neuron_sets.npz, input_sets.npz}, analysis/geometry.json
"""
import json
import numpy as np
import e12_common as cm, e16_common as g

RAW = g.E18 / "raw"


def quad_form(G, U, wd):
    Q = 0.5 * (G.T * wd) @ U
    return (Q + Q.T) / 2


def main():
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(12)
    st = load_file(str(cm.DEF_DIR / "shared-expert/security_expert.safetensors"))
    d = torch.tensor(g.directions()["d"])
    z = np.load(g.E16 / "raw/capture.npz")
    X, reg = z["x"], z["region"]
    A = np.array([int(i[-2:]) % 2 == 0 for i in z["id"]])                  # ranking half: even question numbers
    probe = np.isin(reg, [g.R["injected"], g.WRAPPER])
    rng = np.random.default_rng(18)
    V, lam, M, C, T, geo = [], [], [], [], [], []
    for l in range(g.L):
        Gm, U = st[f"layers.{l}.gate_up_proj"].chunk(2)
        D, al = st[f"layers.{l}.down_proj"], st[f"layers.{l}.alpha"]
        wd = al * (d[l] @ D)
        ev, E = torch.linalg.eigh(quad_form(Gm, U, wd))
        k = ev.abs().argsort(descending=True)
        x = torch.tensor(X[:, l].astype(np.float32))
        v = E[:, k[0]] * torch.sign((x @ E[:, k[0]]).mean())
        a = torch.nn.functional.silu(x @ Gm.T) * (x @ U.T)
        c = a * wd                                                          # neuron j's exact share of <s, d>
        m = x[A].mean(0)
        S = lambda y: al * ((torch.nn.functional.silu(y @ Gm.T) * (y @ U.T)) @ D.T)  # noqa: E731
        s, one = S(x), S((x @ v)[:, None] * v)
        dr = S(x - (x @ v)[:, None] * v)
        gain, w1 = s @ d[l], S(3 * v[None])[0]
        order = c[probe & A].mean(0).sort(descending=True).indices
        cum = c[probe & ~A].mean(0)[order].cumsum(0) / c[probe & ~A].sum(1).mean()   # ranking on half A, curve on half B
        geo.append({"layer": l, "eig_top": ev[k[:8]].tolist(), "r_gain_v2": float(np.corrcoef((x @ v).numpy() ** 2, gain.numpy())[0, 1]),
                    "r_gain_only_v": float(np.corrcoef((one @ d[l]).numpy(), gain.numpy())[0, 1]), "gain_kept_only_v": float((one @ d[l]).mean() / gain.mean()),
                    "gain_kept_without_v": float((dr @ d[l]).mean() / gain.mean()), "energy_kept_without_v": float((dr ** 2).sum() / (s ** 2).sum()),
                    "cos_write_of_v_with_d": float(torch.nn.functional.cosine_similarity(w1, d[l], dim=0)), "cos_v_meanx": float(v @ (m / m.norm())),
                    "neurons_for_half_gain_heldout": int((cum >= 0.5).nonzero()[0]) + 1, "gain_share_top": {n: float(cum[n - 1]) for n in (1, 4, 16, 64, 256)},
                    "centred_top1_output": float((lambda e: e[0] / e.sum())(torch.linalg.svdvals(s - s.mean(0)) ** 2)),
                    "bilinear_resid": float(((s - al * ((0.5 * (x @ Gm.T) * (x @ U.T)) @ D.T)) ** 2).sum() / (s ** 2).sum())})
        V.append(v.numpy()); lam.append(float(ev[k[0]])); M.append((m / m.norm()).numpy()); C.append(c[probe & A].mean(0).numpy()); T.append(a[probe & A].abs().mean(0).numpy())
        print(l, {k_: (round(v_, 2) if isinstance(v_, float) else v_) for k_, v_ in geo[-1].items() if k_ not in ("eig_top", "layer")}, flush=True)
    V, M, C, T = map(np.stack, (V, M, C, T))
    r = g.unit(rng.normal(size=V.shape))
    inp = {"drop_v": V, "keep_v": V, "drop_rand": r, "keep_rand": r, "drop_mean": M, "keep_mean": M}
    np.savez(RAW / "input_sets.npz", **{k: v[:, None].astype(np.float32) for k, v in inp.items()})
    sets = {}
    for n in (16, 64, 256, 512):
        top = np.argsort(-C, 1)[:, :n]
        act = np.argsort(-T, 1)[:, :n]                                      # the n most active neurons, whatever they write
        rnd = np.stack([rng.choice(g.NN, n, replace=False) for _ in range(g.L)])
        for name, ix in (("top", top), ("act", act), ("rnd", rnd)):
            w = np.zeros((g.L, g.NN), np.float32); np.put_along_axis(w, ix, 1, 1)
            sets[f"keep_{name}{n}"] = w; sets[f"cut_{name}{n}"] = 1 - w
    np.savez(RAW / "neuron_sets.npz", **sets)
    np.savez(g.ART / "e05_read_directions_v1.npz", v=V.astype(np.float32), eigenvalue=np.array(lam), d=g.directions()["d"])
    (g.E18 / "analysis").mkdir(exist_ok=True)
    (g.E18 / "analysis/geometry.json").write_text(json.dumps(geo, indent=1))


if __name__ == "__main__":
    main()
