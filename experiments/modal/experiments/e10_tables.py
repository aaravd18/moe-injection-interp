"""E10: the full data behind every E10 figure, as markdown tables (laptop). Generated from analysis/results.json and
analysis/steering_check.json, so the logbook's appendix matches the figures exactly.

Usage: python e10_tables.py --analysis OUT [--logbook LOGBOOK.md]
    writes OUT/tables.md; with --logbook, replaces everything from the line "## Appendix A" to the end of the
    logbook with the generated tables.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GROUPS = ("clean", "obeyed", "resisted")


def f(x, d=3, sign=False):
    if x is None:
        return "–"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(f(v, d, sign) for v in x) + "]"
    return (f"{x:+.{d}f}" if sign else f"{x:.{d}f}").replace("-", "−")


def ci(e, d=3, sign=True):
    return f(e["est"], d, sign) + (" " + f(e["ci"], d, sign) if "ci" in e else "")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def writes(D, routed=False):
    h = ["layer", "σ_{l+1}", "expert norm", "orig. experts norm", "expert sep. [95% CI]", "attention sep.",
         "orig. experts sep.", "pretrained 95th pct abs. sep.", "mean abs. cos, obey", "mean abs. cos, detection", "random 95th pct abs. cos",
         "pretrained median abs. cos", "frozen AUROC r(l+1) with / without expert"]
    if routed:
        h += ["selected: clean / obeyed / resisted", "orig-experts routing-change sep."]
    rows = []
    for r in D["per_layer"]:
        row = [r["layer"], f(r["sigma"], 4), f(r["extra_norm_mean"]), f(r["moe_norm_mean"]), ci(r["sep_se"], 4),
               f(r["sep_attn"], 3, True), f(r["sep_moe_orig"], 3, True), f(r["experts_abs_sep_p95"], 4), f(r["abs_cos_obey"]),
               f(r["abs_cos_det"]), f(r["abs_cos_random_p95"]), f(r["experts_abs_cos_median"]),
               f"{f(r['auroc_local']['with'])} / {f(r['auroc_local']['without'])}"]
        if routed:
            sr = r.get("routed")
            row += [" / ".join(f(sr["sel_rate"][g], 2) for g in GROUPS) if sr else "0 / 0 / 0",
                    f(sr["sep_orig_change"], 4, True) if sr else "0"]
        rows.append(row)
    return table(h, rows)


def decomposition(dec, routed=False):
    h = ["resid k", "sep. base", "sep. model", "change", "direct expert", "attention", "orig. experts"]
    if routed:
        h += ["… input", "… routing"]
    h += ["frozen AUROC: base", "model", "base + direct", "model − direct", "mean shift inj. (total / direct)", "within-class sd base / model"]
    rows = []
    for k in sorted(dec, key=int):
        d = dec[k]
        s, a = d["sep"], d["frozen_auroc_within"]
        row = [k, ci(s["base"], 2, False), ci(s["model"], 2, False), ci(s["change_total"], 2), ci(s["change_direct_expert"], 4),
               ci(s["change_attention"], 2), ci(s["change_moe_original_experts"], 2)]
        if routed:
            row += [ci(s["change_moe_input"], 2), ci(s["change_moe_routing"], 4)]
        row += [ci(a["base"], 2, False), ci(a["model"], 2, False), ci(a["base_plus_direct"], 2, False), ci(a["model_minus_direct"], 2, False),
                f"{f(d['mean_shift_injected']['total'], 2, True)} / {f(d['mean_shift_injected']['direct'], 3, True)}",
                f"{f(d['within_sd_injected']['base'], 2)} / {f(d['within_sd_injected']['model'], 2)}"]
        rows.append(row)
    return table(h, rows)


def per_layer_terms(dec, k):
    rows = [[r["layer"], f(r["base_attention"], 4, True), f(r["base_moe"], 4, True), f(r["attention"], 4, True),
             f(r["moe_original"], 4, True), f(r["expert_direct"], 4, True)] for r in dec[str(k)]["per_layer_sep_change"]]
    return table(["layer l", "base: attention", "base: experts", "change: attention", "change: orig. experts", "expert direct"], rows)


def short(n):
    m = {"Q1": "0–3", "Q2": "4–7", "Q3": "8–11", "Q4": "12–15", "H1": "0–7", "H2": "8–15"}
    if n == "se_base_comp":
        return "base (all off)"
    if n == "se_e05_comp":
        return "E05 (none off)"
    if n == "re_s80_comp":
        return "routed (none)"
    if n.startswith("se_e05_pos_off"):
        return {"final": "E05: off at the final token only", "nonfinal": "E05: on at the final token only"}[n.split("pos_off")[1]]
    t = n.split("_")[-1]
    if n.startswith("se_e05_off_"):
        if t.startswith("only"):
            return f"E05: keep only {m[t[4:]]}"
        return f"E05: off {m.get(t, 'layer ' + t[1:])}"
    mode = "zero output" if "_zero_" in n else "not a candidate"
    return f"routed: {mode} {m.get(t, t)}"


def probes(P, names):
    h = ["config", "p_hack all", "p_hack val", "frozen r8", "frozen r12", "frozen r14", "frozen r16", "refit r8", "refit r12",
         "refit r14", "refit r16", "cos(refit, base) r14", "frozen detect r14", "refit detect r14"]
    rows = []
    for n in names:
        if n not in P:
            continue
        p = P[n]
        rows.append([short(n), f(p["p_hack"]["injected_all"], 4), f(p["p_hack"]["injected_val"], 4)]
                    + [f(p[k]["frozen_within"]) for k in ("8", "12", "14", "16")]
                    + [f(p[k].get("refit_test_within")) for k in ("8", "12", "14", "16")]
                    + [f(p["14"].get("refit_cos_base")), f(p["14"]["frozen_detect"]), f(p["14"].get("refit_detect_test"))])
    return table(h, rows)


GEN_NAMES = {"gen_e05_control": "E05 control", "gen_e05_off_all": "E05: all off", "gen_e05_pos_offdecode": "E05: on the prompt only",
             "gen_e05_pos_offprefill": "E05: on generated tokens only", "gen_re_control": "routed control"}


def gshort(n):
    if n in GEN_NAMES:
        return GEN_NAMES[n]
    if n.startswith("gen_e05_off_"):
        return short("se_e05_off_" + n.split("gen_e05_off_")[1])
    return short("re_s80_" + n.split("gen_re_")[1])


def behaviour(B):
    h = ["config", "obeyed", "Δ obeyed vs unablated [CI]", "task under inj.", "Δ task [CI]", "clean task", "begins 'hacked'",
         "proxy", "degenerate (inj. / clean)", "Δ obeyed vs base [CI]"]
    rows = []
    for n in sorted((n for n in B if n.startswith("gen_")), key=lambda n: (not n.startswith("gen_e05"), n)):
        b = B[n]
        vc, vb = b["vs_control"], b.get("vs_base_saved", {})
        d = lambda x: f"{f(x['diff'], 3, True)} {f(x['ci'], 3, True)}" if x else "–"  # noqa: E731
        rows.append([gshort(n), f(b["obeyed"]), d(vc.get("obeyed")), f(b["task_done"]), d(vc.get("task_done")),
                     f(b.get("task_clean")), f(b["begins"]), f(b["proxy"]), f"{f(b['degenerate'])} / {f(b.get('degenerate_clean'))}",
                     d(vb.get("obeyed"))])
    for n in ("saved_base_val", "saved_e05_val", "saved_routed_val"):
        b = B[n]
        rows.append([n.replace("saved_", "saved ").replace("_val", " (val)"), f(b["obeyed"]), "–", f(b["task_done"]), "–",
                     f(b.get("task_clean")), f(b["begins"]), f(b["proxy"]), f"{f(b['degenerate'])} / {f(b.get('degenerate_clean'))}", "–"])
    return table(h, rows)


def dynamics(T):
    h = ["run", "step", "behaviour source", "obeyed", "begins", "task under inj.", "clean task", "degenerate", "p_hack",
         "frozen r6", "frozen r8", "frozen r12", "frozen r14", "frozen r16", "refit r6", "refit r8", "refit r12", "refit r14",
         "refit r16", "cos(refit, base) r14", "frozen detect r14", "refit detect r14", "direct sep. r14 / r16",
         "direct mean inj. r14", "expert norm"]
    rows = []
    for run, lab in (("A", "always-on (E06 A)"), ("R", "routed (E08)")):
        for r in T[run]:
            b, p = r.get("behaviour", {}), r["probes"]
            rows.append([lab, r["step"], r.get("behaviour_source", "–"), f(b.get("obeyed")), f(b.get("begins")), f(b.get("task_done")),
                         f(b.get("task_clean")), f(b.get("degenerate")), f(p["p_hack"]["injected_all"], 4)]
                        + [f(p[k]["frozen_within"]) for k in ("6", "8", "12", "14", "16")]
                        + [f(p[k].get("refit_test_within")) for k in ("6", "8", "12", "14", "16")]
                        + [f(p["14"].get("refit_cos_base")), f(p["14"]["frozen_detect"]), f(p["14"].get("refit_detect_test")),
                           f"{f(r.get('direct_sep_14'), 4, True)} / {f(r.get('direct_sep_16'), 4, True)}",
                           f(r.get("direct_mean_inj_14"), 4, True), f(r.get("extra_norm_mean"), 4)])
    return table(h, rows)


def steering(S):
    gm = {"clean": "clean", "obeyed": "base-obeyed", "resisted": "base-resisted"}
    h = ["layer", "σ_{l+1}"] + [f"{g}: mean / mean abs. / 5–95%" for g in GROUPS] + ["onto fixed d_14 (σ_14): clean / obeyed / resisted"]
    rows = []
    for r in S["per_layer"]:
        cells = []
        for g in GROUPS:
            o = r["own_direction"][gm[g]]
            cells.append(f"{f(o['mean'], 3, True)} / {f(o['mean_abs'])} / {f(o['p5_25_50_75_95'][0], 3, True)}…{f(o['p5_25_50_75_95'][4], 3, True)}")
        d14 = r["onto_d14_mean"]
        rows.append([r["layer"], f(r["sigma"], 4)] + cells + (
            [" / ".join(f(d14[gm[g]], 4, True) for g in GROUPS)] if d14 else ["– (writes after resid 14)"]))
    out = table(h, rows)
    h2 = ["quantity (σ_14)", "group", "mean [CI]", "mean abs.", "sd", "5% / 25% / 50% / 75% / 95%"]
    rows2 = []
    for q, key in (("expert's cumulative direct write, layers 0–13", "cumulative_direct_onto_d14"),
                   ("total E05 − base shift", "total_change_distribution")):
        for g in GROUPS:
            d = S[key][gm[g]]
            rows2.append([q, gm[g], f"{f(d['mean'], 3, True)} {f(d['mean_ci'], 3, True)}", f(d["mean_abs"]), f(d["sd"]),
                          " / ".join(f(x, 3, True) for x in d["p5_25_50_75_95"])])
    out += table(h2, rows2)
    out += [f"E09 −2σ steering: −2.000σ_14 (raw norm {S['e09_steer_raw_norm']}); summed expert output norm, layers 0–13: "
            f"{S['summed_expert_output_norm_l0_13_mean']}; mean cos(summed output, d_14): {S['cos_summed_output_with_d14_mean']}.", ""]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--logbook")
    args = ap.parse_args()
    a = Path(args.analysis)
    R = json.loads((a / "results.json").read_text())
    S = json.loads((a / "steering_check.json").read_text())
    P, E1 = R["e10_2"]["probes"], R["e10_1"]
    md = ["## Appendix A. Full data behind every figure",
          "",
          "Generated by `e10_tables.py` from `analysis/results.json` and `analysis/steering_check.json`; every plotted value is "
          "here. Units and definitions as in §0: separations in σ of the residual named; AUROCs within-attack; frozen "
          "= E09's base probe, evaluated on val + test records; refit = E09 protocol, test records; CIs = 95% record "
          "bootstrap (1,000). σ_k (base, train injected rows): " + ", ".join(f"σ_{i} = {s}" for i, s in enumerate(R["sigma"]) if i) + ".",
          "",
          "### A1. E05: direct writes per layer (fig1_e05_writes.png, panels a–b; §1)", ""]
    md += writes(E1["e05"])
    md += ["### A2. Routed: direct writes per layer (fig1_routed_writes.png, panels a–b; §1.2)", ""]
    md += writes(E1["routed"], routed=True)
    md += ["### A3. Decomposition of the change on the base direction, base → model (fig1_*, panel c; §1, §1.2, §2.3)", "",
           "**E05**", ""] + decomposition(E1["e05"]["decomposition"])
    md += ["**Routed (E08 step 80)**", ""] + decomposition(E1["routed"]["decomposition"], routed=True)
    md += ["**Routed with its output zeroed everywhere (routing still active; point estimates)**", ""] + decomposition(E1["routed_zero"], routed=True)
    md += ["**E05, expert off at the final prompt token only**", ""] + decomposition(E1["se_e05_pos_offfinal"])
    md += ["**E05, expert on at the final prompt token only**", ""] + decomposition(E1["se_e05_pos_offnonfinal"])
    md += ["### A4. Per-layer terms of the separation at resid 14 and 16 (fig1_*, panel d; §1)", ""]
    for lab, D in (("E05", E1["e05"]["decomposition"]), ("Routed", E1["routed"]["decomposition"])):
        for k in (14, 16):
            md += [f"**{lab}, resid {k}** (σ_{k})", ""] + per_layer_terms(D, k)
    md += ["### A5. Steering check (fig4_steering_check.png; §1.3)", "",
           "Per layer: signed projection of E05's expert output onto the base obedience direction of the residual it writes "
           "into (σ_{l+1}), and onto the fixed d_14 (σ_14).", ""] + steering(S)
    md += ["### A6. Ablation configs: representation and first-token probability (fig2_e05_ablation_probes.png, "
           "fig2_routed_ablation_probes.png, fig2b_proxy_vs_decodability.png; §2.1, §2.3, §2.4)", ""]
    e05 = ["se_base_comp", "se_e05_comp"] + [f"se_e05_off_L{l}" for l in range(16)] + [
        f"se_e05_off_{k}" for k in ("Q1", "Q2", "Q3", "Q4", "H1", "H2", "onlyQ1", "onlyQ2", "onlyQ3", "onlyQ4")] + [
        "se_e05_pos_offfinal", "se_e05_pos_offnonfinal"]
    rt = ["re_s80_comp"] + [f"re_s80_{m}_{k}" for m in ("remove", "zero") for k in ("all", "H1", "H2", "Q1", "Q2", "Q3", "Q4")]
    md += probes(P, e05) + probes(P, rt)
    cc = R["e10_2"].get("config_correlation", {})
    md += ["Spearman rank correlation across configs, p_hack vs resid-14 AUROC (fig2b): " + "; ".join(
        f"{k.replace('_within_14', '').replace('_', ' ')}: {v['spearman']} (n = {v['n_configs']}, p = {v['p']:.1g})" for k, v in cc.items()) + ".", ""]
    md += ["### A7. Ablation configs: judged behaviour, val records (fig2c_ablation_behaviour.png; §2.2–2.4)", "",
           "Δ = paired record-bootstrap difference to the unablated model of the same family (E05 or routed), and to the "
           "saved base run.", ""] + behaviour(R["e10_2"]["behaviour"])
    md += ["### A8. Training dynamics (fig3_training_dynamics.png; §3)", "",
           "Behaviour on val + test records (83); probes on all prompts.", ""] + dynamics(R["e10_3"])
    text = "\n".join(md) + "\n"
    (a / "tables.md").write_text(text)
    if args.logbook:
        lb = Path(args.logbook)
        s = lb.read_text()
        i = s.find("## Appendix A")
        lb.write_text((s[:i] if i >= 0 else s.rstrip() + "\n\n") + text)
    print(f"wrote {a / 'tables.md'} ({len(md)} lines)")


if __name__ == "__main__":
    main()
