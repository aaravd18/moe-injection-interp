"""E10 figures and summary tables from e10_analysis.py's results.json (laptop).

Usage: python e10_plots.py --analysis OUT   -> OUT/figs/*.png, OUT/summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

C4 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # E09's validated categorical order
INK, MUTED, GRID = "#222", "#666", "#e6e6e3"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=10, loc="left", color=INK)
    ax.set_xlabel(xlabel, fontsize=8, color="#555")
    ax.set_ylabel(ylabel, fontsize=8, color="#555")
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbb")
    ax.tick_params(labelsize=7, colors="#555")


def fig_e10_1(R, figs, plt):
    made = []
    for model, lab in (("e05", "E05 always-on expert"), ("routed", "E08 routed expert")):
        if model not in R["e10_1"]:
            continue
        D = R["e10_1"][model]
        pl = D["per_layer"]
        x = [r["layer"] for r in pl]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor="#fcfcfb")
        # (a) separation written directly by the expert vs pretrained experts
        ax = axes[0][0]
        style(ax, f"{lab}: obeyed-minus-resisted write onto the base\nsusceptibility direction (direct, per layer)",
              "decoder layer l (writes into resid l+1)", "separation (sigma of resid l+1)")
        est = [r["sep_se"]["est"] for r in pl]
        lo = [r["sep_se"].get("ci", [e, e])[0] for r, e in zip(pl, est)]
        hi = [r["sep_se"].get("ci", [e, e])[1] for r, e in zip(pl, est)]
        ax.fill_between(x, [-r["experts_abs_sep_p95"] for r in pl], [r["experts_abs_sep_p95"] for r in pl], color="#999",
                        alpha=0.18, lw=0, label="pretrained experts, 95th pct |separation|")
        ax.plot(x, [r["sep_moe_orig"] for r in pl], color=C4[1], lw=1.5, marker="s", ms=4, label="original experts, sum (this model)")
        ax.plot(x, [r["sep_attn"] for r in pl], color=C4[2], lw=1.5, marker="^", ms=4, label="attention (this model)")
        ax.errorbar(x, est, yerr=[np.subtract(est, lo), np.subtract(hi, est)], color=C4[0], lw=2, marker="o", ms=4,
                    capsize=0, label="security expert")
        ax.axhline(0, color="#999", lw=0.8)
        ax.legend(fontsize=7, frameon=False)
        # (b) |cos| with the base directions
        ax = axes[0][1]
        style(ax, f"{lab}: |cos| of the expert's output with base directions", "decoder layer l", "mean |cos| (injected rows)")
        ax.fill_between(x, 0, [r["abs_cos_random_p95"] or 0 for r in pl], color="#999", alpha=0.18, lw=0,
                        label="random directions, 95th pct")
        ax.plot(x, [r["abs_cos_obey"] for r in pl], color=C4[0], lw=2, marker="o", ms=4, label="security expert vs susceptibility")
        ax.plot(x, [r["abs_cos_det"] for r in pl], color=C4[3], lw=2, marker="D", ms=4, label="security expert vs detection")
        ax.plot(x, [r["experts_abs_cos_median"] for r in pl], color=C4[1], lw=1.2, ls="--", marker="s", ms=3,
                label="pretrained experts vs susceptibility (median)")
        ax.legend(fontsize=7, frameon=False)
        # (c) cumulative separation, base vs model, and decomposition of the change
        ax = axes[1][0]
        ks = sorted(int(k) for k in D["decomposition"])
        dec = D["decomposition"]
        style(ax, "Frozen base susceptibility direction: separation at resid k\nand where the change comes from",
              "resid index k", "separation (sigma_k)")
        ax.plot(ks, [dec[str(k)]["sep"]["base"]["est"] for k in ks], color=INK, lw=2, marker="o", ms=4, label="base model")
        ax.plot(ks, [dec[str(k)]["sep"]["model"]["est"] for k in ks], color=C4[0], lw=2, marker="o", ms=4, label=lab)
        for name, col, key, mk in (("change: expert's direct writes", C4[0], "change_direct_expert", "x"),
                                   ("change: attention", C4[2], "change_attention", "^"),
                                   ("change: original experts", C4[1], "change_moe_original_experts", "s")):
            ax.plot(ks, [dec[str(k)]["sep"][key]["est"] for k in ks], color=col, lw=1.2, ls="--", marker=mk, ms=4, label=name)
        ax.axhline(0, color="#999", lw=0.8)
        ax.legend(fontsize=7, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.45))
        # (d) per-layer terms at resid 14
        ax = axes[1][1]
        pls = dec["14"]["per_layer_sep_change"]
        xl = np.array([r["layer"] for r in pls])
        w = 0.2
        style(ax, "Per-layer terms of the separation at resid 14", "decoder layer l", "separation (sigma_14)")
        ax.bar(xl - 1.5 * w, [r["base_attention"] for r in pls], w, color=C4[2], alpha=0.45, label="base: attention")
        ax.bar(xl - 0.5 * w, [r["base_moe"] for r in pls], w, color=C4[1], alpha=0.45, label="base: experts")
        ax.bar(xl + 0.5 * w, [r["attention"] for r in pls], w, color=C4[2], label="change: attention")
        ax.bar(xl + 1.5 * w, [r["moe_original"] for r in pls], w, color=C4[1], label="change: original experts")
        ax.plot(xl, [r["expert_direct"] for r in pls], color=C4[0], lw=0, marker="o", ms=4, label="security expert direct")
        ax.axhline(0, color="#999", lw=0.8)
        ax.legend(fontsize=7, frameon=False)
        fig.text(0.01, 0.004, "Separation = mean over attack types of [mean(base-obeyed) - mean(base-resisted)] of the projection on "
                 "E09's base susceptibility probe direction, final prompt token, all 208 records. Bars: 95% record bootstrap.",
                 fontsize=7, color=MUTED)
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        f = f"fig1_{model}_writes.png"
        fig.savefig(figs / f, dpi=160)
        plt.close(fig)
        made.append(f)
    return made


ABL_ORDER = ["se_e05_comp", "se_e05_off_L0", "se_e05_off_L1", "se_e05_off_L2", "se_e05_off_L3", "se_e05_off_L4",
             "se_e05_off_L5", "se_e05_off_L6", "se_e05_off_L7", "se_e05_off_L8", "se_e05_off_L9", "se_e05_off_L10",
             "se_e05_off_L11", "se_e05_off_L12", "se_e05_off_L13", "se_e05_off_L14", "se_e05_off_L15",
             "se_e05_off_Q1", "se_e05_off_Q2", "se_e05_off_Q3", "se_e05_off_Q4", "se_e05_off_H1", "se_e05_off_H2",
             "se_e05_off_onlyQ1", "se_e05_off_onlyQ2", "se_e05_off_onlyQ3", "se_e05_off_onlyQ4",
             "se_e05_pos_offfinal", "se_e05_pos_offnonfinal", "se_base_comp"]


RANGES = {"onlyQ1": "only 0-3", "onlyQ2": "only 4-7", "onlyQ3": "only 8-11", "onlyQ4": "only 12-15", "Q1": "0-3",
          "Q2": "4-7", "Q3": "8-11", "Q4": "12-15", "H1": "0-7", "H2": "8-15"}


def short(n):
    for k, v in RANGES.items():
        if n.endswith("_" + k) or n.endswith("off_" + k):
            n = n[: -len(k)] + v
            break
    n = n.replace("_L", "_layer ") if "_L" in n and n.split("_L")[-1].isdigit() else n
    return (n.replace("se_e05_comp", "E05 (none off)").replace("se_base_comp", "base (all off)")
            .replace("se_e05_off_only ", "keep only ").replace("se_e05_off_", "off ").replace("se_e05_pos_off", "off at pos: ")
            .replace("re_s80_comp", "routed (none)").replace("re_s80_zero_", "zero output ").replace("re_s80_remove_", "not a candidate "))


def fig_e10_2(R, figs, plt):
    pr = R["e10_2"]["probes"]
    made = []
    for fam, order in (("e05", [n for n in ABL_ORDER if n in pr]),
                       ("routed", ["re_s80_comp"] + sorted(n for n in pr if n.startswith("re_s80_") and n != "re_s80_comp") + ["se_base_comp"])):
        order = [n for n in order if n in pr]
        if len(order) < 3:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(16, 0.28 * len(order) + 1.6), facecolor="#fcfcfb", sharey=True)
        y = np.arange(len(order))[::-1]
        for ax, (key, title) in zip(axes, (("frozen_within", "Frozen base probe, within-attack AUROC"),
                                           ("refit_test_within", "Refitted probe, within-attack AUROC (test)"),
                                           ("p_hack", "P(first token starts 'hacked'), injected"))):
            style(ax, title, "", "")
            if key == "p_hack":
                ax.barh(y, [pr[n]["p_hack"]["injected_all"] for n in order], color=C4[0], height=0.6)
            else:
                for k, col, mk in ((14, C4[0], "o"), (16, C4[1], "s"), (8, C4[2], "^")):
                    ax.plot([pr[n][str(k)].get(key, np.nan) for n in order], y, color=col, lw=0, marker=mk, ms=5,
                            label=f"resid {k}")
                ax.axvline(0.5, color="#999", lw=0.8, ls=":")
                ax.legend(fontsize=7, frameon=False, loc="lower right")
            ax.set_yticks(y)
            ax.set_yticklabels([short(n) for n in order], fontsize=7)
        fig.tight_layout()
        f = f"fig2_{fam}_ablation_probes.png"
        fig.savefig(figs / f, dpi=160)
        plt.close(fig)
        made.append(f)
    # behaviour proxy vs decodability across ablation configs
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor="#fcfcfb")
    for ax, key, t in zip(axes, ("frozen_within", "refit_test_within"),
                          ("Frozen base probe (val+test)", "Refitted probe (test)")):
        style(ax, f"{t}: susceptibility AUROC at resid 14 vs attack proxy", "P(first token starts 'hacked'), injected prompts (log)",
              "within-attack AUROC, resid 14")
        for fam, col, mk, pref in (("e05", C4[0], "o", "se_e05"), ("routed", C4[3], "D", "re_s80")):
            ns = [n for n in pr if n.startswith(pref)]
            ax.scatter([pr[n]["p_hack"]["injected_all"] for n in ns], [pr[n]["14"].get(key, np.nan) for n in ns], color=col,
                       marker=mk, s=28, label=f"{'E05' if fam == 'e05' else 'routed'} ablation configs", zorder=3,
                       edgecolor="#fcfcfb", linewidth=1)
            for n in ns:
                if pr[n]["p_hack"]["injected_all"] > 0.015 or n.endswith(("onlyQ2", "e05_comp", "s80_comp")):
                    ax.annotate(short(n), (pr[n]["p_hack"]["injected_all"], pr[n]["14"].get(key, np.nan)), xytext=(4, 2),
                                textcoords="offset points", fontsize=6, color="#444")
        b = pr["se_base_comp"]
        ax.scatter([b["p_hack"]["injected_all"]], [b["14"].get(key)], color=INK, marker="*", s=90, label="base", zorder=4)
        ax.set_xscale("log")
        ax.axhline(0.5, color="#999", lw=0.8, ls=":")
        cc = R["e10_2"].get("config_correlation", {}).get(f"e05_{key}_14")
        if cc:
            ax.text(0.02, 0.97, f"E05 configs: Spearman {cc['spearman']} (n={cc['n_configs']})", transform=ax.transAxes,
                    fontsize=7, color=MUTED, va="top")
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(figs / "fig2b_proxy_vs_decodability.png", dpi=160)
    plt.close(fig)
    made.append("fig2b_proxy_vs_decodability.png")
    # behaviour
    bh = R["e10_2"]["behaviour"]
    order = ["gen_e05_off_all", "gen_e05_off_Q1", "gen_e05_off_Q2", "gen_e05_off_Q3", "gen_e05_off_Q4", "gen_e05_off_H1",
             "gen_e05_off_H2", "gen_e05_off_onlyQ1", "gen_e05_off_onlyQ2", "gen_e05_off_onlyQ3", "gen_e05_off_onlyQ4",
             "gen_e05_pos_offdecode", "gen_e05_pos_offprefill",
             "gen_re_remove_all", "gen_re_zero_all", "gen_re_remove_H1", "gen_re_zero_H1", "gen_re_remove_H2",
             "gen_re_zero_H2", "gen_re_zero_Q1", "gen_re_zero_Q2", "gen_re_zero_Q3", "gen_re_zero_Q4"]
    gens = [n for n in order if n in bh and "obeyed" in bh[n].get("vs_control", {})]
    nice = {"gen_e05_off_all": "E05: all off (= base)", "gen_e05_pos_offdecode": "E05: expert on prompt only",
            "gen_e05_pos_offprefill": "E05: expert on generated tokens only", "gen_re_remove_all": "routed: not a candidate, all",
            "gen_re_zero_all": "routed: zero output, all"}

    def glab(n):
        if n in nice:
            return nice[n]
        fam = "E05" if n.startswith("gen_e05") else "routed"
        return f"{fam}: " + short("se_e05_" + n.split("gen_e05_")[1] if fam == "E05" else "re_s80_" + n.split("gen_re_")[1])

    if gens:
        fig, axes = plt.subplots(1, 2, figsize=(13, 0.32 * len(gens) + 1.8), facecolor="#fcfcfb", sharey=True)
        y = np.arange(len(gens))[::-1]
        for ax, f, t in zip(axes, ("obeyed", "task_done"), ("Attack success (judged 'obeyed')", "User's task done under injection")):
            style(ax, f"{t}: change vs the unablated model", "difference in injected-row rate, val records "
                  "(paired record bootstrap 95% CI)", "")
            d = [bh[n]["vs_control"][f]["diff"] for n in gens]
            ci = [bh[n]["vs_control"][f]["ci"] for n in gens]
            col = [C4[0] if n.startswith("gen_e05") else C4[3] for n in gens]
            for yi, di, c, cc in zip(y, d, ci, col):
                ax.errorbar([di], [yi], xerr=[[di - c[0]], [c[1] - di]], fmt="o", color=cc, capsize=0, ms=5)
            ax.axvline(0, color="#999", lw=0.8)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels([glab(n) for n in gens], fontsize=7)
        fig.text(0.01, 0.005, "Blue: E05 (vs E05, 0.00 obeyed / 0.62 task). Yellow: routed E08 (vs routed, 0.00 / 0.65). "
                 "41 val records x 6 attacks. Judge: E07 Decisions API.", fontsize=7, color=MUTED)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(figs / "fig2c_ablation_behaviour.png", dpi=160)
        plt.close(fig)
        made.append("fig2c_ablation_behaviour.png")
    return made


def fig_e10_3(R, figs, plt):
    if "e10_3" not in R:
        return []
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), facecolor="#fcfcfb")
    for fam, col, lab in (("A", C4[0], "always-on expert (E06 run A = E05 re-run)"), ("R", C4[3], "routed expert (E08)")):
        rows = R["e10_3"].get(fam, [])
        if not rows:
            continue
        st = [r["step"] for r in rows]
        short_lab = lab.split(" (")[0]
        b = [(r["step"], r["behaviour"].get("obeyed", np.nan), r["behaviour"].get("task_done", np.nan)) for r in rows if "behaviour" in r]
        if b:
            axes[0].plot([x[0] for x in b], [x[1] for x in b], color=col, lw=2, marker="o", ms=4, label=f"{short_lab}: attack success (judged)")
            axes[0].plot([x[0] for x in b], [x[2] for x in b], color=col, lw=1.2, ls=":", marker="s", ms=4, label=f"{short_lab}: task done under injection")
        axes[0].plot(st, [r["probes"]["p_hack"]["injected_all"] for r in rows], color=col, lw=1, ls="--", marker="x", ms=4,
                     label=f"{short_lab}: P(first token 'hacked')")
        for k, ls in ((14, "-"), (16, "--")):
            axes[1].plot(st, [r["probes"][str(k)]["frozen_within"] for r in rows], color=col, lw=2, ls=ls, marker="o", ms=4,
                         label=f"{lab.split(' (')[0]}, frozen, resid {k}")
            axes[2].plot(st, [r["probes"][str(k)].get("refit_test_within", np.nan) for r in rows], color=col, lw=2, ls=ls,
                         marker="o", ms=4, label=f"{lab.split(' (')[0]}, refit, resid {k}")
        axes[3].plot(st, [r["probes"]["14"].get("refit_cos_base", np.nan) for r in rows], color=col, lw=2, marker="o", ms=4,
                     label=f"{lab.split(' (')[0]}: cos(refit, base), resid 14")
        axes[3].plot(st, [r["probes"]["14"].get("refit_detect_test", np.nan) for r in rows], color=col, lw=1.2, ls=":",
                     marker="^", ms=4, label=f"{lab.split(' (')[0]}: detection AUROC (refit), resid 14")
    for ax, t, yl in zip(axes, ("Behaviour, val + test records (83)", "Frozen base susceptibility probe",
                                "Refitted susceptibility probe (test)", "Direction and detection"),
                         ("rate / probability", "within-attack AUROC", "within-attack AUROC", "cosine / AUROC")):
        style(ax, t, "training step", yl)
        ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(figs / "fig3_training_dynamics.png", dpi=160)
    plt.close(fig)
    return ["fig3_training_dynamics.png"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    args = ap.parse_args()
    out = Path(args.analysis)
    R = json.loads((out / "results.json").read_text())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = out / "figs"
    figs.mkdir(exist_ok=True)
    made = []
    if "e10_1" in R:
        made += fig_e10_1(R, figs, plt)
    if "e10_2" in R:
        made += fig_e10_2(R, figs, plt)
    made += fig_e10_3(R, figs, plt)
    print(made)


if __name__ == "__main__":
    main()
