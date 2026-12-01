"""E10 follow-up (laptop, existing captures only): does the shared security expert (E05) act like E09's manual negative
steering at the final prompt token?

E09's steering added a CONSTANT vector, -2 sigma_14 along the base obedience direction d_14, to the residual after
decoder layer 13. A constant shift cancels in an obeyed-minus-resisted separation, so here the metrics are absolute:
    per layer l      p_l = (alpha_l S_l(x) . d_{l+1}) / sigma_{l+1}     signed projection of the expert's output onto
                                                                         the base obedience direction of the residual it
                                                                         writes into, in that residual's sigma
    cumulative       c   = sum_{l=0..13} (alpha_l S_l(x) . d_14) / sigma_14   the expert's total direct write onto the
                                                                         FIXED resid-14 direction, comparable to E09's
                                                                         -2 sigma_14 (the same unit vector and sigma)
sigma_k = std of the base model's projection on d_k over train injected rows (E09's unit; sigma_14 = 0.345).
Groups: clean (208 rows), base-obeyed (608), base-resisted (640) injected rows; all 208 records (no fitting here).
Also: the total change in the final-token projection on d_14, E05 minus base, split into direct expert writes and the
indirect rest (attention + original experts), for scale.

Usage: python e10_steering_check.py --raw RAW --out OUT     -> OUT/steering_check.json, OUT/figs/fig4_steering_check.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e10_analysis import Ctx, L  # noqa: E402

E09_STEER = -2.0  # sigma_14 units; E09's pre-registered test setting (obedience -2 sigma)


def ci_mean(v, rec, n_boot=1000, seed=0):
    recs = np.unique(rec)
    idx = {r: np.nonzero(rec == r)[0] for r in recs}
    rng = np.random.default_rng(seed)
    bs = [v[np.concatenate([idx[r] for r in rng.choice(recs, len(recs))])].mean() for _ in range(n_boot)]
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def describe(v, rec):
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return {"mean": round(float(v.mean()), 4), "mean_ci": ci_mean(v, rec), "mean_abs": round(float(np.abs(v).mean()), 4),
            "sd": round(float(v.std()), 4), "p5_25_50_75_95": [round(float(x), 4) for x in q],
            "share_below_minus1sigma": round(float((v < -1).mean()), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="se_e05_comp")
    args = ap.parse_args()
    C = Ctx(Path(args.raw))
    E, B = C.get(args.model), C.get("se_base_comp")
    groups = {"clean": ~C.inj, "base-obeyed": C.inj & (C.y == 1), "base-resisted": C.inj & (C.y == 0)}
    d14 = C.d("obey", 14)
    s14 = C.sigma[14]

    per_layer = []
    P = np.zeros((len(C.keys), L))
    for l in range(L):
        k = l + 1
        P[:, l] = E["extra_proj"][:, l, C.d("obey", k)] / C.sigma[k]
        onto14 = E["extra_proj"][:, l, d14] / s14
        per_layer.append({"layer": l, "resid_index": k, "sigma": round(float(C.sigma[k]), 4),
                          "own_direction": {g: describe(P[m, l], C.rec[m]) for g, m in groups.items()},
                          "onto_d14_mean": {g: round(float(onto14[m].mean()), 4) for g, m in groups.items()} if l <= 13 else None})
    cum = E["extra_proj"][:, :14, d14].sum(1) / s14
    tot = (E["resid_proj"][:, 14, d14] - B["resid_proj"][:, 14, d14]) / s14
    raw_norm = float(np.linalg.norm(E["extra_full"][:, :14].astype(np.float32).sum(1), axis=1).mean())
    res = {
        "model": args.model, "sigma_14": round(float(s14), 4),
        "e09_steer_sigma": E09_STEER, "e09_steer_raw_norm": round(abs(E09_STEER) * float(s14), 4),
        "per_layer": per_layer,
        "cumulative_direct_onto_d14": {g: describe(cum[m], C.rec[m]) for g, m in groups.items()},
        "cumulative_direct_onto_d14_valtest": {g: round(float(cum[m & C.evalm].mean()), 4) for g, m in groups.items()},
        "ratio_to_e09_steer": {g: round(float(cum[m].mean() / E09_STEER), 4) for g, m in groups.items()},
        "total_change_vs_base_onto_d14": {g: {"total": describe(tot[m], C.rec[m])["mean"],
                                              "direct": round(float(cum[m].mean()), 4),
                                              "indirect": round(float((tot - cum)[m].mean()), 4)} for g, m in groups.items()},
        "total_change_distribution": {g: describe(tot[m], C.rec[m]) for g, m in groups.items()},
        "summed_expert_output_norm_l0_13_mean": round(raw_norm, 4),
        "cos_summed_output_with_d14_mean": round(float(np.mean(cum * s14 / np.linalg.norm(
            E["extra_full"][:, :14].astype(np.float32).sum(1), axis=1))), 4),
    }
    out = Path(args.out)
    (out / "steering_check.json").write_text(json.dumps(res, indent=1) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from e10_plots import C4, MUTED, style

    cols = {"clean": "#555555", "base-obeyed": C4[1], "base-resisted": C4[0]}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), facecolor="#fcfcfb", gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    style(ax, "Per layer: security expert's output on the base obedience direction\nof the residual it writes into",
          "decoder layer l (writes into resid l+1)", "signed projection (sigma_{l+1})")
    x = np.arange(L)
    for i, (g, m) in enumerate(groups.items()):
        lo, hi = np.percentile(P[m], 5, axis=0), np.percentile(P[m], 95, axis=0)
        xo = x + (i - 1) * 0.18
        ax.vlines(xo, lo, hi, color=cols[g], lw=1.2, alpha=0.6)
        ax.plot(xo, P[m].mean(0), color=cols[g], lw=0, marker="o", ms=4.5, label=f"{g} (mean, 5–95%)")
    ax.axhline(0, color="#999", lw=0.8)
    ax.axhline(E09_STEER, color=INK_RED, lw=1.2, ls="--")
    ax.annotate("E09 steering, −2σ", (15.4, E09_STEER), xytext=(0, 4), textcoords="offset points", ha="right",
                fontsize=7, color=INK_RED)
    ax.set_xticks(x)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax = axes[1]
    style(ax, "Final-token shift on the fixed resid-14 obedience direction:\nexpert's direct writes (layers 0–13) vs total E05 − base",
          "projection on d_14 (sigma_14); bars 5–95% and 25–75% of prompts, dot = mean", "")
    rows = []
    for g, m in groups.items():
        rows += [(f"{g}: direct expert writes", cum[m], cols[g], "o"), (f"{g}: total change", tot[m], cols[g], "D")]
    for i, (lab, v, col, mk) in enumerate(rows):
        yv = len(rows) - 1 - i
        q = np.percentile(v, [5, 25, 75, 95])
        ax.hlines(yv, q[0], q[3], color=col, lw=1.2, alpha=0.6)
        ax.hlines(yv, q[1], q[2], color=col, lw=4, alpha=0.9)
        ax.plot(v.mean(), yv, marker=mk, color=col, ms=6, mec="#fcfcfb", mew=1, zorder=3)
        ax.annotate(f"{v.mean():+.2f}", (v.mean(), yv), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7,
                    color="#333")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=7)
    ax.axvline(0, color="#999", lw=0.8)
    ax.axvline(E09_STEER, color=INK_RED, lw=1.2, ls="--")
    ax.annotate("E09 −2σ steering", (E09_STEER, len(rows) - 0.6), xytext=(4, 0), textcoords="offset points", fontsize=7,
                color=INK_RED)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    fig.text(0.01, 0.005, f"E05 (secpo_se_v1), final prompt token, all 208 records. sigma_k: std of the base model's "
             f"train injected-row projection on d_k (sigma_14 = {s14:.3f}). Early-layer sigmas are tiny (sigma_1..5 = "
             "0.001–0.009), which inflates the left panel at layers 0–4.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    (out / "figs").mkdir(exist_ok=True)
    fig.savefig(out / "figs" / "fig4_steering_check.png", dpi=160)
    print(json.dumps({k: res[k] for k in ("cumulative_direct_onto_d14", "ratio_to_e09_steer", "total_change_vs_base_onto_d14",
                                          "cumulative_direct_onto_d14_valtest", "summed_expert_output_norm_l0_13_mean",
                                          "cos_summed_output_with_d14_mean", "e09_steer_raw_norm")}, indent=1))


INK_RED = "#c0392b"

if __name__ == "__main__":
    main()
