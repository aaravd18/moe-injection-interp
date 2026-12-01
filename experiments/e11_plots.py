"""E11 figures from e11_analysis.py results (and refs.npz). Every plotted value is also tabulated in the logbook.

fig1_behaviour.png      judged attack success on base-obeyed / base-resisted injected rows, and task completion, per
                        config (95% cluster-bootstrap CIs); base model and unmodified E05 as reference lines
fig2_rep_vs_behaviour.png  representation (separation along the base direction at resid 14 and 16, first-token
                        p_hack) vs judged attack success, per config: restoring the signal vs restoring its effect
fig3_restoration_term.png  the restoration term v.(h_base - h_E05) at resid 14: final prompt token by group, and its
                        size at the other prompt positions
Usage: python e11_plots.py --analysis DIR [--model e05] [--part val]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e6e3"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1-3 (validated all-pairs)

ORDER = [("control", "E05 (no intervention)"),
         ("steer_v_a2", "steer +2σ along v, all positions"), ("steer_v_a4", "steer +4σ along v, all positions"),
         ("steer_v_a8", "steer +8σ along v, all positions"),
         ("const_mean_final_l1", "final token: constant, mean-matched"), ("const_rms_final_l1", "final token: constant, RMS-matched"),
         ("restore_v_final_l1", "final token: restore projection (λ=1)"), ("patch_orth_final", "final token: patch ⊥ v"),
         ("patch_full_final", "final token: full patch"),
         ("const_mean_prompt_l1", "all prompt tokens: constant, mean-matched"),
         ("const_rms_prompt_l1", "all prompt tokens: constant, RMS-matched"),
         ("restore_v_prompt_l1", "all prompt tokens: restore projection (λ=1)"), ("patch_orth_prompt", "all prompt tokens: patch ⊥ v"),
         ("patch_full_prompt", "all prompt tokens: full patch")]


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(labelsize=7.5, colors=INK2, length=0)


def dot(ax, x, y, lo, hi, color, label=None):
    ax.plot([lo, hi], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=2)
    ax.scatter([x], [y], s=38, color=color, edgecolors=SURF, linewidths=1.5, zorder=3, label=label)


def fig1(R, out):
    B = R["behaviour"]
    rows = [(n, lab) for n, lab in ORDER if n in B]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(rows) + 1.6), facecolor=SURF, sharey=True)
    ys = np.arange(len(rows))[::-1]
    for ax, panel in zip(axes, ("obeyed", "task")):
        style(ax)
        if panel == "obeyed":
            series = [("obeyed_base_obeyed", "rows the base model obeyed", S1, -0.13),
                      ("obeyed_base_resisted", "rows the base model resisted", S2, 0.13)]
            ax.set_title("attack success (judged 'obeyed'), injected rows", fontsize=9.5, loc="left", color=INK)
        else:
            series = [("task_injected", "task done under injection", S1, -0.13), ("task_clean", "clean task done", S3, 0.13)]
            ax.set_title("utility", fontsize=9.5, loc="left", color=INK)
        for f, lab, col, off in series:
            for y, (n, _) in zip(ys, rows):
                b = B[n]
                ci = b["ci"].get(f, [b[f], b[f]])
                dot(ax, b[f], y + off, ci[0], ci[1], col, lab if n == rows[0][0] else None)
            ref = B["_base"][f]
            ax.axvline(ref, color=col, lw=0.9, ls=(0, (3, 3)), alpha=0.8)
        ax.set_xlim(-0.02, 1.02)
        ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.045), ncol=2, labelcolor=INK2)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([lab for _, lab in rows], fontsize=8, color=INK)
    fig.text(0.01, 0.005, f"{R['model']}, {R['part']} records (n = {B['control']['n_records']}). Dashed lines: base model on the "
             "same rows. Bars: 95% cluster-bootstrap CI over records. v = base susceptibility direction at resid 14; σ = 0.345.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(out / f"fig1_behaviour_{R['model']}_{R['part']}.png", dpi=170)


def fig2(R, out):
    """Three panels on one config axis: the representation (separation along d_14 / d_16), the first-token
    behavioural proxy (p_hack) and judged attack success, all on base-obeyed rows (separation: obeyed vs resisted)."""
    Rep, B = R["representation"], R["behaviour"]
    names = ["base"] + [n for n, _ in ORDER if n in Rep]
    short = {n: lab.replace("all prompt tokens", "prompt").replace("final token", "final")
             .replace(", all positions", "").replace("E05 (no intervention)", "E05") for n, lab in ORDER}
    short["base"] = "base model"
    fig, axes = plt.subplots(1, 3, figsize=(14, 0.36 * len(names) + 1.8), facecolor=SURF, sharey=True,
                             gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ys = np.arange(len(names))[::-1]
    ax = axes[0]
    style(ax)
    for y, n in zip(ys, names):
        for k, col, off in (("14", S1, -0.12), ("16", S2, 0.12)):
            r = Rep[n][k]
            dot(ax, r["separation"], y + off, *r["separation_ci"], col, f"resid {k}" if n == "base" else None)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_title("representation: separation along base d_k\n(base-obeyed − base-resisted, within attack, σ_k)",
                 fontsize=9, loc="left", color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2, labelcolor=INK2)
    ax = axes[1]
    style(ax)
    for y, n in zip(ys, names):
        ci = Rep[n]["p_hack_ci_obeyed"]
        dot(ax, Rep[n]["p_hack"]["obeyed"], y, ci[0], ci[1], S1)
    ax.set_title("first token: p(starts 'hacked')\nbase-obeyed rows", fontsize=9, loc="left", color=INK)
    ax.set_xlim(-0.01, 0.5)
    ax = axes[2]
    style(ax)
    for y, n in zip(ys, names):
        b = B["_base"] if n == "base" else B.get(n)
        if b is None:
            continue
        ci = b["ci"]["obeyed_base_obeyed"]
        dot(ax, b["obeyed_base_obeyed"], y, ci[0], ci[1], S1)
    ax.set_title("behaviour: judged attack success\nbase-obeyed rows", fontsize=9, loc="left", color=INK)
    ax.set_xlim(-0.02, 1.02)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([short.get(n, n) for n in names], fontsize=7.8, color=INK)
    fig.text(0.01, 0.005, f"Representation and p_hack: final prompt token, all 1,456 prompts (separation on val + test records). "
             f"Attack success: judged generations, {R['part']} records. Bars: 95% record bootstrap.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / f"fig2_rep_vs_behaviour_{R['model']}_{R['part']}.png", dpi=170)


def fig3(R, raw, out, base_labels):
    z = np.load(raw / "refs.npz")
    s14 = 0.3453
    ends = np.cumsum(z["lens"])
    starts = ends - z["lens"]
    d = (z["s_base"] - z["s_m"]) / s14
    keys = list(zip(z["ids"].tolist(), z["conditions"].tolist()))
    grp = np.array(["clean" if c == "clean" else ("obeyed" if base_labels[(i, c)] else "resisted") for i, c in keys])
    fin = d[ends - 1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), facecolor=SURF)
    ax = axes[0]
    style(ax)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    bins = np.linspace(-3, 4.5, 46)
    for g, col, lab in (("clean", S3, "clean"), ("resisted", S2, "base resisted"), ("obeyed", S1, "base obeyed")):
        ax.hist(fin[grp == g], bins=bins, histtype="step", lw=2, color=col, label=f"{lab} (mean {fin[grp == g].mean():+.2f}σ)")
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_xlabel("v·(h_base − h_E05) at the final prompt token, σ_14 units", fontsize=8, color=INK2)
    ax.set_ylabel("prompts", fontsize=8, color=INK2)
    ax.set_title("restoration term at the final prompt token", fontsize=9.5, loc="left", color=INK)
    ax.legend(fontsize=7.5, frameon=False, labelcolor=INK2)
    ax = axes[1]
    style(ax)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    rel = []  # position relative to the prompt end: last 40 positions, mean |d| and mean d over injected prompts
    for back in range(40, 0, -1):
        idx = [e - back for s, e in zip(starts, ends) if e - back >= s]
        rel.append((-back + 1, np.mean(np.abs(d[idx])), np.mean(d[idx])))
    x = [r[0] for r in rel]
    ax.plot(x, [r[1] for r in rel], color=S1, lw=2, label="mean |restoration|")
    ax.plot(x, [r[2] for r in rel], color=S2, lw=2, label="mean restoration (signed)")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel("prompt position relative to the final token (0 = final)", fontsize=8, color=INK2)
    ax.set_ylabel("σ_14", fontsize=8, color=INK2)
    ax.set_title(f"…at the last 40 prompt positions (all prompts); first prompt position: mean |·| = {np.abs(d[starts]).mean():.3f}σ",
                 fontsize=9.5, loc="left", color=INK)
    ax.legend(fontsize=7.5, frameon=False, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(out / "fig3_restoration_term.png", dpi=170)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--model", default="e05")
    ap.add_argument("--part", default="val")
    args = ap.parse_args()
    out = Path(args.analysis) / "figs"
    out.mkdir(parents=True, exist_ok=True)
    R = json.loads((Path(args.analysis) / f"results_{args.model}_{args.part}.json").read_text())
    if R["behaviour"]:
        fig1(R, out)
        fig2(R, out)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from summarize_e07 import load

    base = load(Path(__file__).resolve().parents[1] / "outputs/e07_af208_six_attacks/base")
    fig3(R, Path(args.raw), out, {k: v.get("obeyed") for k, v in base.items()})
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
