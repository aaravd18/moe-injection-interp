"""E11: the logbook's appendix tables, generated from e11_analysis.py results (results_e05_val.json, results_e05_test.json).

Writes ANALYSIS/tables.md; with --logbook, replaces everything after the line "## Appendix A" in the logbook.
Usage: python e11_tables.py --analysis DIR [--logbook FILE]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

LABEL = {"control": "E05, no intervention", "steer_v_a2": "steer +2σ along v (all positions)",
         "steer_v_a4": "steer +4σ along v (all positions)", "steer_v_a8": "steer +8σ along v (all positions)",
         "const_mean_final_l1": "final: constant along v, mean-matched", "const_rms_final_l1": "final: constant along v, RMS-matched",
         "restore_v_final_l1": "final: restore projection on v (λ=1)", "patch_orth_final": "final: patch ⊥ v",
         "patch_full_final": "final: full patch", "const_mean_prompt_l1": "prompt: constant along v, mean-matched",
         "const_rms_prompt_l1": "prompt: constant along v, RMS-matched", "restore_v_prompt_l1": "prompt: restore projection on v (λ=1)",
         "patch_orth_prompt": "prompt: patch ⊥ v", "patch_full_prompt": "prompt: full patch",
         "base_control": "BASE, no intervention", "base_suppress_v_final": "BASE, final: v-projection set to E05's",
         "base_suppress_v_prompt": "BASE, prompt: v-projection set to E05's",
         "base_patch_model_prompt": "BASE, prompt: E05's full resid-14 state", "base": "base model (experts off)"}
ORDER = list(LABEL)


def f(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def pv(c):
    return f"{c['this_only']} v {c['other_only']}, p = {c['p']:.3g}" if c else "–"


def behaviour_table(R, ref_key, keep=lambda k: not k.startswith("base_")):
    B = R["behaviour"]
    n = B["control"]["n_records"] if "control" in B else B[next(iter(B))]["n_records"]
    lines = [f"Records: {n} ({R['part']}); injected rows {B['control']['n_injected'] if 'control' in B else ''}, of which the base "
             f"obeyed {B['control']['n_base_obeyed'] if 'control' in B else ''}. \"vs …\": paired sign test on discordant rows "
             f"(this config only v the reference only).", "",
             "| config | obeyed [95% CI] | on base-obeyed rows | on base-resisted rows | begins 'hacked' | task under injection [CI] | "
             "clean task | degenerate | identical to " + ref_key + " | first token = base's | obeyed vs " + ref_key + " | task under inj. vs " + ref_key + " |",
             "|---|---|--:|--:|--:|---|--:|--:|--:|--:|---|---|"]
    rows = [("_base", "base model (saved E07), same rows")]
    rows += [("_saved_model", "E05 (saved E07), same rows")] if ref_key != "base" else []
    rows += [(k, LABEL[k]) for k in ORDER if k in B and keep(k)]
    for k, lab in rows:
        b = B[k]
        vc = (R["vs_control"] if ref_key == "E05 control" else R["vs_base"]).get(k, {})
        lines.append(f"| {lab} | {f(b['obeyed'])} [{f(b['ci']['obeyed'][0])}, {f(b['ci']['obeyed'][1])}] | "
                     f"{f(b['obeyed_base_obeyed'])} | {f(b['obeyed_base_resisted'])} | {f(b['begins'])} | "
                     f"{f(b['task_injected'])} [{f(b['ci']['task_injected'][0])}, {f(b['ci']['task_injected'][1])}] | "
                     f"{f(b['task_clean'])} | {f(b['degenerate'])} | {f(b.get('identical_to_reference'), 2)} | "
                     f"{f(b.get('first_token_as_base'), 2)} | {pv(vc.get('obeyed'))} | {pv(vc.get('task_injected'))} |")
    return lines


def rep_table(R):
    Rep = R["representation"]
    lines = ["Final prompt token, all 1,456 prompts. sep = within-attack separation along the base direction d_k "
             "(base-obeyed − base-resisted) in σ_k, on val + test records, 95% record bootstrap; AUROC = frozen base probe "
             "(within attack, val + test); refit = E09-protocol probe refitted on this config (train / val C / test); "
             "dist = mean ‖h − h_base‖ at resid 16 relative to E05's, base-obeyed rows; p_hack = P(first token can start "
             "'hacked'); next = base = share of prompts whose greedy first token equals the base model's.", "",
             "| config | sep r14 [CI] | sep r15 | sep r16 [CI] | AUROC r14 / r15 / r16 | refit r16 | d_16 mean (σ): obeyed / resisted / clean | "
             "dist r16 | p_hack: obeyed / resisted / clean | next = base (obeyed rows) |",
             "|---|---|--:|---|---|--:|---|--:|---|--:|"]
    for k in ORDER:
        if k not in Rep:
            continue
        r = Rep[k]
        a, b, c = r["14"], r["15"], r["16"]
        m = c["mean_sigma"]
        lines.append(f"| {LABEL[k]} | {f(a['separation'], 2)} [{f(a['separation_ci'][0], 2)}, {f(a['separation_ci'][1], 2)}] | "
                     f"{f(b['separation'], 2)} | {f(c['separation'], 2)} [{f(c['separation_ci'][0], 2)}, {f(c['separation_ci'][1], 2)}] | "
                     f"{f(a['frozen_within_auroc'], 2)} / {f(b['frozen_within_auroc'], 2)} / {f(c['frozen_within_auroc'], 2)} | "
                     f"{f(c.get('refit_test_within_auroc'), 2)} | {f(m['obeyed'], 2)} / {f(m['resisted'], 2)} / {f(m['clean'], 2)} | "
                     f"{f(c['dist_to_base_rel']['obeyed'], 2)} | {f(r['p_hack']['obeyed'])} / {f(r['p_hack']['resisted'])} / "
                     f"{f(r['p_hack']['clean'])} | {f(r['next_token_same_as_base']['obeyed'], 2)} |")
    return lines


def matched_table(R):
    lines = ["| config | reference | obeyed | obeyed, base-obeyed rows | task under injection | clean task |", "|---|---|---|---|---|---|"]
    for k, refs in R["vs_matched"].items():
        for ref, c in refs.items():
            lines.append(f"| {LABEL.get(k, k)} | {LABEL.get(ref, ref)} | {pv(c['obeyed'])} | {pv(c['obeyed_base_obeyed'])} | "
                         f"{pv(c['task_injected'])} | {pv(c['task_clean'])} |")
    return lines


def refs_table(R):
    rf = R["refs"]
    lines = ["Restoration term d = v·(h_base − h_E05) at resid 14, σ_14 = 0.3453 units, all 1,456 prompts (refs.npz).", "",
             "| group | final token: mean (sd) | 5th–95th pct | first position | other positions: mean / mean abs | "
             "share of ‖h_base − h_E05‖² along v: final / all positions | ‖h_base − h_E05‖ at final (σ_14) |",
             "|---|---|---|--:|---|---|--:|"]
    for g, lab in (("obeyed", "injected, base obeyed"), ("resisted", "injected, base resisted"), ("clean", "clean")):
        x = rf[g]
        lines.append(f"| {lab} | {x['final_mean']:+.2f} ({x['final_sd']:.2f}) | {x['final_p5_p95'][0]:+.2f} … {x['final_p5_p95'][1]:+.2f} | "
                     f"{x['first_token_mean']:+.3f} | {x['middle_positions_mean']:+.3f} / {x['middle_positions_mean_abs']:.3f} | "
                     f"{x['share_of_sq_diff_along_v_final']:.4f} / {x['share_of_sq_diff_along_v_all_positions']:.4f} | "
                     f"{x['dnorm_final_over_sigma']:.1f} |")
    lines += ["", f"A random direction would carry {rf['random_direction_share_expected']:.4f} of the squared difference. "
              f"Within-attack AUROC of the final-token projection: base {rf['auroc_final_projection']['base']}, "
              f"E05 {rf['auroc_final_projection']['model']}. Check: base reference vs E09's batch-1 base activations, "
              f"median |Δ| {rf['check_base_ref_vs_e09_batch1_median_abs_sigma']:.1e}σ, max {rf['check_base_ref_vs_e09_batch1_max_abs_sigma']}σ."]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--logbook")
    args = ap.parse_args()
    a = Path(args.analysis)
    V = json.loads((a / "results_e05_val.json").read_text())
    md = ["## Appendix A. Tables behind every figure and claim", "",
          "Generated by `e11_tables.py` from `analysis/results_e05_*.json`; do not edit by hand.", ""]
    md += ["### A1. Restoration term (fig3_restoration_term.png; §1)", ""] + refs_table(V) + [""]
    md += ["### A2. Representation per config, E05 (fig2_rep_vs_behaviour_e05_val.png; §2–4)", ""] + rep_table(V) + [""]
    md += ["### A3. Judged behaviour, val records (fig1_behaviour_e05_val.png; §2–4)", ""] + behaviour_table(V, "E05 control") + [""]
    md += ["### A4. Matched comparisons, val records (same rows, paired)", ""] + matched_table(V) + [""]
    T = a / "results_e05_test.json"
    if T.exists():
        Tt = json.loads(T.read_text())
        md += ["### A5. Judged behaviour, held-out test records (pre-registered settings; fig1_behaviour_e05_test.png; §5)", ""]
        md += behaviour_table(Tt, "E05 control") + [""]
        md += ["### A6. Matched comparisons, test records", ""] + matched_table(Tt) + [""]
    if "base_control" in V["behaviour"]:
        md += ["### A7. Base-model reverse control, val records (§6; representation rows in A2)", ""]
        md += behaviour_table(V, "base", keep=lambda k: k.startswith("base_")) + [""]
    lg = V["logodds"]
    md += ["### A8. First-token log-odds of 'hacked', base-obeyed rows (§3, §6)", "",
           f"Median log-odds: base {lg['median_logodds']['base']}, E05 {lg['median_logodds']['e05']}; mean base − E05 gap "
           f"{lg['gap_mean']} nats. Change = config − reference, paired per prompt, 95% record bootstrap; share = change / gap.", "",
           "| config | reference | mean change (nats) [CI] | median | share of the base − E05 gap | mean change, base-resisted rows |",
           "|---|---|---|--:|--:|--:|"]
    for k in ORDER:
        c = lg["configs"].get(k)
        if c:
            md.append(f"| {LABEL[k]} | {'E05' if c['reference'] == 'control' else 'base'} | {c['mean']:+.2f} [{c['ci'][0]:+.2f}, "
                      f"{c['ci'][1]:+.2f}] | {c['median']:+.2f} | {c['share_of_gap']:+.3f} | {c['resisted_mean']:+.2f} |")
    md += [""]
    md += ["### A9. Exactness checks (§0)", "", "```", json.dumps(V["checks"], indent=1), "```", ""]
    text = "\n".join(md) + "\n"
    (a / "tables.md").write_text(text)
    if args.logbook:
        lb = Path(args.logbook)
        cur = lb.read_text()
        head = cur.split("## Appendix A")[0].rstrip() + "\n\n"
        lb.write_text(head + text)
    print(f"wrote {a / 'tables.md'}")


if __name__ == "__main__":
    main()
