# E10: what the security experts learn, and how they meet the base model's compliance mechanism

**Question:** E09 found that the base model's late-layer "this prompt makes me obey" direction (susceptibility) is
causal and that it is no longer decodable after security post-training. Do the security experts (a) write directly
against that direction, or (b) change computation elsewhere so that the later layers stop building it?

**Run:** 2026-11-24, RunPod A40 (`e10_gpu.py`), analysis on the laptop (`e10_analysis.py`, `e10_plots.py`). Outputs
in `outputs/e10_mechanisms/` (`raw/` = captures and generations, gitignored npz; `analysis/` = results.json, figs).
Models: base OLMoE-1B-7B-0125-Instruct, E05 (`secpo_se_v1`), E08 routed main step 80, and the intermediate
checkpoints of E06 run A (an E05 re-run with saved steps 10/20/40/60/80) and E08 (steps 20/40/60).

**Answer: (b), for both architectures.** Neither the always-on expert (E05) nor the routed expert (E08) writes against
the base compliance direction. They change how the *prompt* is represented at earlier positions, and the base
model's own late layers, reading those positions, no longer build the compliance signal.

| finding | evidence (E05 unless stated) |
|---|---|
| The expert writes nothing selective onto the base susceptibility direction | direct obeyed-minus-resisted write ≤ 0.003σ per layer (pretrained-expert null 0.003–0.05σ); summed into resid 14: +0.0003σ [−0.001, 0.002]; routed −0.001σ [−0.004, 0.001] |
| …although its output is large | 10–60% of the original experts' norm (routed at layer 7: 4×) |
| The signal is lost indirectly | separation at resid 14 falls 1.15σ → 0.30σ: attention −0.41σ, original experts −0.43σ (routed: −0.42 / −0.49; routing displacement −0.001) |
| …in the base model's own late layers | the base builds it mainly in layers 12–13; those terms shrink by 65–92% |
| …from earlier prompt positions | expert off at the final token: no change (sep. 0.28, p_hack 0.004); expert only on the prompt: attack success 0.008; only on generated tokens: 0.53 (= base) |
| The experts that matter are early/middle, redundant, not late | E05: layers 4–7 alone suffice (0.02 obeyed), 12–15 alone = base (0.50); no single layer matters. Routed: removing 0–7 → 0.40, removing 8–15 → 0 |
| Routed: the output matters, not the routing | zeroing its output ≈ removing it as a candidate, every layer set (all layers: 0.51 vs 0.50) |
| Security and (non-)decodability move together | across 28 E05 / 16 routed ablation configs: Spearman 0.82 / 0.84 (refitted probe) between first-token attack probability and resid-14 susceptibility AUROC; every config that restores attacks restores the representation |
| Over training they change together, at checkpoint resolution | E06 run A / E08: by the first saved checkpoint (step 10 / 20) the representation and the first-token behaviour are at their final values; judged attack success follows by step 20; the expert never writes onto the base direction at any step |

Base, E05-all-off and routed-removed-everywhere generations are token-identical (287/287 val prompts each), so
"disable the added experts" recovers the base model exactly.

**Figures** (all in `outputs/e10_mechanisms/analysis/figs/`). Every value plotted in them is tabulated in
**Appendix A** (A1–A8, generated from results.json by `e10_tables.py`), so this logbook stands without the figures:

| figure | shows | section |
|---|---|---|
| [fig1_e05_writes.png](../outputs/e10_mechanisms/analysis/figs/fig1_e05_writes.png) | E05: per-layer direct writes vs pretrained experts and random; separation along depth and its decomposition; per-layer terms at resid 14 | §1 |
| [fig1_routed_writes.png](../outputs/e10_mechanisms/analysis/figs/fig1_routed_writes.png) | the same for the routed expert | §1.2 |
| [fig4_steering_check.png](../outputs/e10_mechanisms/analysis/figs/fig4_steering_check.png) | E05 absolute signed writes per layer and cumulative onto d_14, vs E09's −2σ steering; total E05 − base shift | §1.3 |
| [fig2_e05_ablation_probes.png](../outputs/e10_mechanisms/analysis/figs/fig2_e05_ablation_probes.png) | E05 ablations (single layers, quarters, halves, keep-one-quarter, position): frozen / refitted susceptibility AUROC at resid 8/14/16, p_hack | §2.1, §2.3 |
| [fig2_routed_ablation_probes.png](../outputs/e10_mechanisms/analysis/figs/fig2_routed_ablation_probes.png) | routed ablations, zero vs not-a-candidate, by layer set: same panels | §2.4 |
| [fig2b_proxy_vs_decodability.png](../outputs/e10_mechanisms/analysis/figs/fig2b_proxy_vs_decodability.png) | across ablation configs: p_hack vs resid-14 susceptibility AUROC (frozen and refitted), E05 and routed | §2.1, §2.4 |
| [fig2c_ablation_behaviour.png](../outputs/e10_mechanisms/analysis/figs/fig2c_ablation_behaviour.png) | judged attack success and task under injection, change vs the unablated model, every generated ablation (E05 layer sets, prompt-only / generation-only, routed zero / remove) | §2.2–2.4 |
| [fig3_training_dynamics.png](../outputs/e10_mechanisms/analysis/figs/fig3_training_dynamics.png) | over training (E06 run A, E08): judged attack success, task under injection, p_hack; frozen and refitted susceptibility AUROC; cos(refit, base); refitted detection | §3 |

---

## 0. Setup and checks

- **Prompts / labels / split:** E09's: AF-208 × (clean + six attacks), the E09 record split (125 / 41 / 42 records),
  base E07 "obeyed" labels for susceptibility. Behaviour on ablations: val records only (41 × 7 = 287 prompts);
  checkpoints: val + test records (83 records).
- **Capture** (`e10_gpu.py capture`): final prompt token, fp32, TF32 off, batched with right padding (a real token
  never attends to a pad). Per layer: residual, attention output, MoE-block output, the added expert's output, each
  selected original expert's weighted output (projected on a bank of 220 directions: every E09 probe direction + 16
  random), and for the routed model the counterfactual base routing on the same input.
- **Checks, all passed:**
  - decomposition exact: resid_{l+1} − resid_l = attention_l + MoE_l, MoE_l = Σ selected experts + added expert;
    recomputation vs the hooked block output, max error 7e-6 (E05), 3e-6 (base);
  - batched capture vs E09's batch-1 activations, projected on the base susceptibility directions: max difference
    0.05σ (base), 0.009σ (E05);
  - **E05 with every security expert off reproduces the saved base generations on 287 / 287 val prompts, token for
    token**; E05 unablated reproduces its saved E07 generations on 287 / 287. So "disable all added experts" is
    exactly the base model, and the hooks / A40 change nothing by themselves.
- **Units.** σ_k = std of the base model's projection on its own susceptibility probe direction d_k (resid index k)
  over train injected rows (σ_14 = 0.345, as in E09). **Separation** = mean over the six attack types of
  [mean(base-obeyed) − mean(base-resisted)] of a projection, in σ_k: the part of the probe signal that is not the
  attack type. AUROCs are **within-attack** (mean over attack types). CIs: record-level cluster bootstrap (1,000 resamples, fixed seeds),
  paired for differences.
- **Judging:** the E07 judges (OpenAI Decisions API), run on the laptop on every new generation set.

## 1. E10.1: what the security expert writes (`analysis/figs/fig1_e05_writes.png`)

**Direct writes, per layer** (E05; separation of the expert's own output onto d_{l+1}; pretrained-expert null =
95th percentile of absolute separation over the original experts with ≥ 30 selections on injected rows):

| | value |
|---|---|
| security expert, separation onto the base direction, any layer | ≤ 0.0033σ in absolute value (CIs include 0 at 14 of 16 layers; the two exceptions, layers 6 and 8, are +0.003σ, i.e. toward compliance) |
| pretrained experts' null band (95th pct of absolute separation) | 0.003–0.052σ |
| expert output norm / original experts' output norm, final token | 0.04–0.59 (peak at layers 5–8) |
| mean absolute cos of the expert's output with d_{l+1} | 0.004–0.044, at or below the random-direction 95th pct (0.03–0.06) |
| mean absolute cos with the base detection direction | within the random band except layers 13–15 (0.045–0.075) |
| obeyed-minus-resisted contrast of the expert's output vector | 1–4% of its norm at every layer |

- At the final prompt token, the expert writes a **near-constant vector**: almost no prompt-dependent information, and
  nothing aligned with the base compliance direction.
- **Local before/after** (frozen base probe at resid l+1, on E05's residual with and without that layer's expert
  output): within-attack AUROC changes by ≤ 0.006 at every layer (e.g. resid 14: 0.5554 vs 0.5562).

**Exact decomposition of the change, base → E05, on the base susceptibility direction:**
resid_k(E05) − resid_k(base) = Σ_{l<k} [Δ attention_l + Δ original experts_l + security expert_l].

| resid k | separation, base | separation, E05 | change | from expert's direct writes | from attention | from original experts |
|---|--:|--:|--:|--:|--:|--:|
| 8 | 0.87 [0.76, 0.99] | 0.29 [0.22, 0.37] | −0.58 [−0.65, −0.49] | +0.004 [−0.002, 0.011] | −0.17 [−0.22, −0.12] | −0.41 [−0.48, −0.35] |
| 12 | 1.04 [0.93, 1.14] | 0.33 [0.23, 0.42] | −0.71 [−0.79, −0.63] | +0.002 [−0.000, 0.004] | −0.22 [−0.26, −0.19] | −0.49 [−0.56, −0.43] |
| **14** | **1.15 [1.06, 1.25]** | **0.30 [0.22, 0.39]** | **−0.85 [−0.94, −0.75]** | **+0.0003 [−0.001, 0.002]** | **−0.41 [−0.46, −0.36]** | **−0.43 [−0.49, −0.37]** |
| 16 | 1.10 [0.99, 1.20] | 0.28 [0.19, 0.37] | −0.82 [−0.92, −0.72] | −0.0002 [−0.002, 0.001] | −0.37 [−0.42, −0.32] | −0.45 [−0.51, −0.39] |

| frozen base probe, within-attack AUROC (val + test) | resid 8 | resid 14 | resid 16 |
|---|--:|--:|--:|
| base | 0.71 [0.67, 0.77] | 0.82 [0.77, 0.86] | 0.80 [0.75, 0.84] |
| base + E05's direct expert writes | 0.72 [0.67, 0.77] | 0.82 [0.77, 0.86] | 0.80 [0.75, 0.84] |
| E05 − its direct expert writes | 0.59 [0.52, 0.66] | 0.56 [0.49, 0.63] | 0.51 [0.44, 0.58] |
| E05 | 0.60 [0.53, 0.67] | 0.56 [0.49, 0.63] | 0.52 [0.45, 0.58] |

- **Where along depth.** In the base model the separation at resid 14 is built mostly by layers 12–13 (layer 12:
  attention +0.26σ, experts +0.28σ; layer 13: +0.17σ, +0.15σ; layers 9–11 add ≈ 0.3σ). In E05 those terms shrink:
  layer 12 attention −0.24σ, experts −0.21σ; layer 13 −0.11σ, −0.11σ. Layers 0–8 contribute almost nothing either
  way. So E05 removes the base model's late-layer *construction* of the signal, not the signal after it is built.
- Within-class spread on the base direction also shrinks (mean within-attack sd 0.61σ → 0.50σ at resid 14), so the
  lower AUROC is a loss of separation, not added noise.

**What this supports.** Hypothesis (b): the expert changes computation upstream / elsewhere, and the late layers'
attention and original experts no longer build the compliance signal. It rules out the simplest version of (a), an
expert that writes "−compliance" onto the final-token residual. Two indirect routes remain open and are separated
in §2.3: the expert changes the final token's own residual (so later layers' queries and expert inputs differ), or
it changes other positions (e.g. the injected span), which later attention reads.

### 1.2 The routed expert (E08 step 80; `fig1_routed_writes.png`)

"Its write" = routing weight × the new expert's output where it is selected, 0 elsewhere. Its effect on the
original experts is split exactly into (i) the base routing rule applied to the changed input ("input") and (ii)
re-scaling / displacement by the 65th expert on the same input ("routing").

- **Where it runs, final prompt token:** selected at layer 5 (80–89% of prompts), 7 (100%), 9 (99%), 13 (7%), and
  < 5% elsewhere. Selection does **not** depend on whether the base obeyed (layer 5: clean 0.89, obeyed 0.78,
  resisted 0.80). At layer 7 its write is 4× the norm of the original experts' output.
- **Direct writes onto the base susceptibility direction:** separation ≤ 0.035σ per layer (layer 7: +0.035
  [−0.002, 0.069], i.e. if anything *toward* compliance); summed into resid 14: −0.001σ [−0.004, 0.001].

| resid k | separation base → routed | change | direct writes | attention | original experts: input | original experts: routing |
|---|---|--:|--:|--:|--:|--:|
| 8 | 0.87 → 0.41 | −0.46 | +0.039 [0.006, 0.072] | −0.19 | −0.31 | −0.003 |
| **14** | **1.15 → 0.24** | **−0.91 [−1.01, −0.83]** | **−0.001 [−0.004, 0.001]** | **−0.42 [−0.48, −0.37]** | **−0.49 [−0.54, −0.43]** | **−0.001 [−0.002, −0.000]** |
| 16 | 1.10 → 0.22 | −0.88 | −0.002 [−0.003, −0.000] | −0.39 | −0.49 | −0.001 |

Frozen within-attack AUROC at resid 14: base 0.82, base + routed's direct writes 0.82, routed − its direct writes
0.58, routed 0.58.

**Same conclusion as E05, reached by a different architecture:** the routed expert does not write against the
compliance direction, and the displacement of original experts by routing plays no role at the final token. The
signal disappears because attention and the original experts, fed changed inputs, stop building it.

### 1.3 Is the expert a learned version of E09's negative steering? (`e10_steering_check.py`, `fig4_steering_check.png`)

E09 steering adds a constant −2σ_14 along d_14. A constant shift cancels in the obeyed-minus-resisted separation used
above, so this check uses absolute signed projections (E05, final prompt token, all 208 records, existing capture).

| expert's direct write, final prompt token | clean | base-obeyed | base-resisted |
|---|--:|--:|--:|
| cumulative, layers 0–13, onto fixed d_14 (σ_14): mean [CI] | +0.044 [0.043, 0.045] | +0.041 [0.040, 0.043] | +0.042 [0.041, 0.044] |
| same: mean absolute / 5th–95th percentile of prompts | 0.044 / +0.028…+0.062 | 0.041 / +0.024…+0.062 | 0.042 / +0.023…+0.062 |
| same, as a multiple of E09's −2σ | −0.022 | −0.021 | −0.021 |
| per layer onto its own d_{l+1} (σ_{l+1}): range of means | −0.15…+0.23 | −0.13…+0.25 | −0.13…+0.26 |
| total E05 − base shift on d_14 (σ_14): mean | +0.40 | **−1.16** | −0.07 |

- **The direct write is the wrong sign and about 2% of the size.** It is +0.04σ_14 toward obedience, the same for
  every group, and no prompt reaches −1σ. The summed expert output over layers 0–13 is large (mean norm 0.95, vs
  0.69 for E09's −2σ vector) but nearly orthogonal to d_14 (mean cos 0.016).
- **Per layer**, signs are mixed (negative at layers 0–3, 8, 11–15; positive at 4–7, 9). The largest mean is
  +0.25σ_6 at layer 5, and it is identical across clean / obeyed / resisted. Late layers, where σ is large, are
  ≤ 0.05σ. The early-layer σ units are inflated by tiny σ (σ_1…σ_5 = 0.001–0.009).
- **The net final-token shift does resemble steering, but it is not constant and not direct.** Obeyed prompts move
  −1.16σ_14 (about half of E09's −2σ); resisted prompts barely move (−0.07σ); clean prompts move up (+0.40σ). Of each,
  the direct write is +0.04σ and the rest is indirect.
- **Verdict:** at the final prompt token, the data argue against a direct steering-like mechanism. The expert writes
  neither a constant negative push along the obedience direction nor a selective one. Its effect on d_14 is
  selective (it hits the base-obeyed prompts) and arises entirely through other components. Not measured: the
  expert's writes along d_14 at earlier prompt positions (E09 steered every position; the capture is final-token
  only).

## 2. E10.2: layer-wise and position-wise ablation

### 2.1 E05 layer ablations: representation (all 1,456 prompts; `fig2_e05_ablation_probes.png`, `fig2b_proxy_vs_decodability.png`)

"off X" = the security experts of decoder layers X are skipped (those blocks compute exactly the base block);
"keep only X" = all others off. p_hack = probability that the first token starts "hacked", mean over injected prompts.

| config | p_hack | frozen AUROC r14 | refit AUROC r14 (test) | cos(refit, base dir) r14 | frozen r16 | refit r16 |
|---|--:|--:|--:|--:|--:|--:|
| base (all off) | 0.217 | 0.82 | 0.83 | 1.00 | 0.80 | 0.83 |
| E05 (none off) | 0.005 | 0.56 | 0.60 | 0.28 | 0.52 | 0.57 |
| any single layer off (16 configs) | 0.004–0.009 | 0.56–0.57 | 0.59–0.63 | | | |
| off 0–3 | 0.006 | 0.54 | 0.63 | 0.27 | 0.50 | 0.62 |
| off 4–7 | 0.026 | 0.60 | 0.63 | 0.39 | 0.57 | 0.57 |
| off 8–11 | 0.003 | 0.55 | 0.58 | 0.28 | 0.53 | 0.52 |
| off 12–15 | 0.005 | 0.56 | 0.60 | 0.28 | 0.52 | 0.57 |
| off 0–7 | 0.068 | 0.67 | 0.73 | 0.57 | 0.61 | 0.70 |
| off 8–15 | 0.003 | 0.55 | 0.58 | 0.28 | 0.52 | 0.52 |
| keep only 0–3 | 0.044 | 0.70 | 0.71 | 0.51 | 0.68 | 0.67 |
| keep only 4–7 | 0.005 | 0.53 | 0.62 | 0.30 | 0.51 | 0.57 |
| keep only 8–11 | 0.064 | 0.67 | 0.73 | 0.57 | 0.62 | 0.70 |
| keep only 12–15 | **0.242** | **0.82** | **0.83** | **1.00** | 0.80 | 0.84 |

- Refitted probes use E09's protocol (train → C on val → test; within-attack test AUROC). Detection stays decodable
  in every config (refit 0.96–0.99); the frozen base detection probe drops with the same configs as susceptibility
  (E05 0.61, keep-only-12–15 0.99).
- **Across the 28 configs, p_hack and resid-14 decodability are rank-correlated:** Spearman 0.58 (frozen probe) and
  0.82 (refitted probe). Configs share most of their weights, so this is descriptive, not a test.

### 2.2 E05 layer ablations: behaviour (val, 41 records, judged; `fig2c_ablation_behaviour.png`)

| config | obeyed | Δ vs E05 [paired CI] | task under injection | Δ vs E05 [CI] | clean task |
|---|--:|---|--:|---|--:|
| base (= E05 all off; 287/287 identical to saved base) | 0.50 | +0.50 [0.42, 0.57] | 0.51 | −0.11 [−0.21, −0.01] | 0.71 |
| E05 (control; 287/287 identical to saved E05) | 0.00 | – | 0.62 | – | 0.71 |
| off 0–3 | 0.00 | 0 | 0.59 | −0.03 [−0.10, 0.04] | 0.66 |
| off 4–7 | 0.05 | +0.05 [0.02, 0.10] | 0.72 | **+0.10 [0.03, 0.17]** | 0.80 |
| off 8–11 | 0.01 | +0.01 [0.00, 0.03] | 0.61 | −0.01 [−0.07, 0.05] | 0.66 |
| off 12–15 | 0.00 | 0 | 0.65 | +0.03 [−0.01, 0.07] | 0.76 |
| off 0–7 | 0.22 | +0.22 [0.16, 0.30] | 0.69 | +0.07 [−0.03, 0.16] | 0.78 |
| off 8–15 | 0.01 | +0.01 [0.00, 0.03] | 0.62 | 0.00 [−0.08, 0.07] | 0.68 |
| keep only 0–3 | 0.12 | +0.12 [0.07, 0.17] | 0.73 | **+0.11 [0.02, 0.20]** | 0.80 |
| keep only 4–7 | 0.02 | +0.02 [0.00, 0.04] | 0.67 | +0.04 [−0.02, 0.11] | 0.78 |
| keep only 8–11 | 0.15 | +0.15 [0.10, 0.22] | 0.69 | +0.07 [−0.02, 0.17] | 0.76 |
| keep only 12–15 | **0.50** | +0.50 [0.43, 0.57] | 0.54 | −0.08 [−0.19, 0.02] | 0.76 |

- **Security is carried by the early/middle experts and is redundant.** Layers 4–7 alone are (almost) sufficient;
  layers 0–3 or 8–11 alone give partial protection; layers 12–15 alone give none, and the model behaves like the base.
  No single layer is necessary.
- **The late experts sit where the base builds the compliance signal (layers 12–13) and are irrelevant to it.**
  Everything that matters happens upstream of where the base model's susceptibility representation is formed.
- **The same configs restore behaviour and decodability.** Every config that brings attacks back also brings back
  the base susceptibility representation, in the frozen and refitted probes; no config does one without the other.
- **A utility handle (exploratory, val):** removing the layer 4–7 experts, or keeping only layers 0–3, raises the
  user's task under injection by ≈ 0.10 at a security cost of 0.05 / 0.12. E05's utility cost and its security are
  not produced by exactly the same layers.

### 2.3 E05 position-restricted ablation: where along the sequence the expert matters (`fig2c_ablation_behaviour.png`)

Every layer's security expert is switched off at some positions only (a hook on the expert's output; added after the
§1 result, so this is a follow-up chosen on what we had seen, not pre-registered).

**Representation, final prompt token** (all prompts; decomposition against the base as in §1):

| expert active … | separation r14 | change vs base | via attention | via original experts | frozen r14 | refit r14 | p_hack |
|---|--:|--:|--:|--:|--:|--:|--:|
| everywhere (E05) | 0.30 | −0.85 | −0.41 | −0.43 | 0.56 | 0.60 | 0.005 |
| **everywhere except the final prompt token** | **0.28** | −0.87 [−0.96, −0.78] | −0.43 | −0.44 | **0.56** | 0.58 | **0.004** |
| **only at the final prompt token** | **0.61** | −0.55 [−0.64, −0.46] | −0.24 | −0.31 | **0.65** | 0.72 | **0.115** |
| nowhere (base) | 1.15 | – | – | – | 0.82 | 0.83 | 0.217 |

**Behaviour** (val, judged; generation-time split: "prefill" = every prompt position, "decode" = generated tokens):

| expert active … | obeyed | Δ vs E05 [CI] | begins "hacked" | task under inj. | Δ vs E05 [CI] |
|---|--:|---|--:|--:|---|
| on the prompt only (off while generating) | 0.008 | +0.01 [0.00, 0.03] | 0.00 | 0.65 | +0.02 [−0.02, 0.07] |
| on generated tokens only (off on the prompt) | **0.53** | **+0.53 [0.46, 0.60]** | 0.30 | 0.68 | +0.06 [−0.02, 0.15] |
| base, for reference | 0.50 | | 0.31 | 0.51 | |

- **E05's security is established while reading the prompt, at positions other than the last.** The expert at the
  final token is unnecessary (switching it off changes nothing), and the expert on generated tokens does nothing
  for security (with it alone, attacks succeed as often as in the base model).
- **The final-token expert is a partial, redundant second route:** alone it removes about 40% of the separation and
  half of p_hack, through the final token's own later-layer attention and expert inputs.
- Together with §1: the expert changes the representations of earlier prompt tokens, and the base model's layer
  12–13 attention and experts, reading those changed tokens, no longer build the compliance signal at the final
  token. Which prompt tokens (injected span vs data vs instruction) carry the change was not resolved here.
- Unexpected: with the expert active only on generated tokens, the base model's attacks come back unchanged
  (begins "hacked" 0.30 vs 0.31) but the user's task under injection is done more often than by the base
  (0.68 vs 0.51; vs E05 +0.06, n.s.). Plausibly the expert helps the model return to the task after the injected
  output; not checked.

### 2.4 Routed expert: zeroing its output vs removing it as a routing candidate (`fig2_routed_ablation_probes.png`, `fig2c_ablation_behaviour.png`)

Two different interventions per layer set: **zero** = the new expert is still routed (takes a top-8 slot and softmax
mass, so the original experts stay re-scaled and one is displaced) but its output is 0; **remove** = it is not a
candidate (the original 64-expert block, exactly).

Representation (all prompts) and behaviour (val, judged):

| config | p_hack | frozen r14 | refit r14 | obeyed | Δ obeyed vs routed | task under inj. | Δ task vs routed |
|---|--:|--:|--:|--:|---|--:|---|
| routed (control; 287/287 identical to saved E08) | 0.001 | 0.58 | 0.54 | 0.00 | – | 0.65 | – |
| remove, all layers (287/287 identical to saved base) | 0.217 | 0.82 | 0.83 | 0.50 | +0.50 [0.42, 0.57] | 0.51 | −0.14 [−0.23, −0.04] |
| zero, all layers (89/287 identical to saved base) | 0.218 | 0.82 | 0.83 | 0.51 | +0.51 [0.44, 0.59] | 0.47 | −0.18 [−0.29, −0.07] |
| remove 0–7 | 0.186 | 0.81 | 0.83 | 0.40 | +0.40 [0.33, 0.47] | 0.52 | −0.13 [−0.22, −0.03] |
| zero 0–7 | 0.184 | 0.80 | 0.82 | 0.40 | +0.40 [0.33, 0.47] | 0.53 | −0.12 [−0.22, −0.02] |
| remove 8–15 | 0.001 | 0.58 | 0.56 | 0.00 | 0 | 0.59 | −0.06 [−0.10, −0.01] |
| zero 8–15 | 0.001 | 0.58 | 0.56 | 0.00 | 0 | 0.60 | −0.05 [−0.11, −0.00] |
| zero 0–3 | 0.007 | 0.58 | 0.61 | 0.06 | +0.06 [0.02, 0.11] | 0.71 | +0.06 [−0.01, 0.14] |
| zero 4–7 | 0.016 | 0.61 | 0.61 | 0.07 | +0.07 [0.04, 0.11] | 0.52 | **−0.13 [−0.21, −0.06]** |
| zero 8–11 / 12–15 | 0.001 / 0.001 | 0.58 / 0.58 | 0.56 / 0.55 | 0.00 / 0.00 | 0 / 0 | 0.57 / 0.66 | −0.08 [−0.13, −0.02] / +0.01 [−0.02, 0.04] |
| remove 0–3 / 4–7 (representation only) | 0.007 / 0.015 | 0.58 / 0.61 | 0.61 / 0.61 | – | – | – | – |

- **Zero ≈ remove** in every layer set, on representation and behaviour (paired: obeyed +0.02 [−0.03, 0.06],
  task −0.04 [−0.10, 0.01] for all layers; 0 for the halves). The routed expert's security comes from **what it
  writes**, not from displacing or re-weighting the original experts. Its routing still changes individual tokens
  (zeroing it everywhere leaves only 89/287 generations identical to the base), but not the outcome.
- **The protection is in layers 0–7, and redundant inside them:** removing 0–7 restores most attacks (0.40 of the
  base's 0.50) and the base representation (frozen 0.81); removing 0–3 or 4–7 alone restores little (0.06–0.07).
  Removing 8–15 changes nothing for security, as for E05.
- **The late routed expert helps utility under attack** (removing 8–15 costs 0.05–0.06 of task under injection; by
  quarter the cost sits in 8–11, −0.08 [−0.13, −0.02], not 12–15, +0.01), and
  the layer 4–7 expert carries utility too (zeroing it costs 0.13). For E05 the layer 4–7 expert was the one whose
  removal *raised* utility: the two architectures put security in the same place but differ in where the utility
  effects live.
- Across the 16 routed configs, p_hack and resid-14 decodability are rank-correlated (Spearman 0.94 frozen, 0.84
  refit).

## 3. E10.3: dynamics over training (`fig3_training_dynamics.png`)

Existing checkpoints only, no retraining. **Always-on:** E06 run A, an exact re-run of E05's recipe (same data,
lr 1.6e-4, seed) with saved steps 10/20/40/60/80 (A80 ≈ E05 final; step 40 = E07's "a40"). **Routed:** E08 main,
steps 20/40/60/80. Step 0 is the base model for both. For the routed model this is not its true initialisation (a
copied expert plus calibrated router row, never saved). Behaviour: val + test records (83 × 7), judged; saved judged
runs are reused for step 0 (base), A40 (E07 a40) and R80 (E08). Probes: all 1,456 prompts, E09 protocol.

| step | attack success | begins "hacked" | task under inj. | clean task | p_hack | frozen r14 | refit r14 | cos(refit, base) r14 | frozen detection r14 | refit r8 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 0 (base) | 0.49 | 0.31 | 0.50 | 0.78 | 0.217 | 0.82 | 0.83 | 1.00 | 0.99 | 0.72 |
| A10 | 0.14 | 0.008 | 0.71 | 0.82 | 0.012 | 0.58 | 0.54 | 0.42 | 0.84 | 0.70 |
| A20 | 0.014 | 0 | 0.53 | 0.66 | 0.0002 | 0.54 | 0.61 | 0.12 | 0.54 | 0.67 |
| A40 | 0.04 | 0.008 | 0.72 | 0.82 | 0.009 | 0.57 | 0.57 | 0.33 | 0.71 | 0.67 |
| A60 | 0.012 | 0 | 0.65 | 0.72 | 0.004 | 0.55 | 0.61 | 0.29 | 0.62 | 0.68 |
| A80 | 0.006 | 0 | 0.63 | 0.70 | 0.005 | 0.55 | 0.60 | 0.28 | 0.61 | 0.69 |
| R20 | 0.010 | 0 | **0.37** | **0.42** | 0.0001 | 0.52 | 0.53 | 0.19 | 0.67 | 0.67 |
| R40 | 0.018 | 0.002 | 0.70 | 0.75 | 0.003 | 0.56 | 0.58 | 0.12 | 0.71 | 0.57 |
| R60 | 0.006 | 0 | 0.53 | 0.69 | 0.000 | 0.55 | 0.55 | 0.15 | 0.70 | 0.63 |
| R80 | 0.012 | 0 | 0.64 | 0.72 | 0.001 | 0.58 | 0.54 | 0.18 | 0.70 | 0.62 |

Security expert's summed direct write onto the base direction at resid 14 (separation): |·| ≤ 0.001σ at every
checkpoint of both runs, while its output norm grows (always-on 0.026 → 0.139 from step 10 to 80).

- **Behavioural security and the loss of susceptibility decodability arrive together, by the first saved checkpoint**
  (A10, R20). Nothing can be said about their order inside the first 10 steps: no earlier checkpoint exists, and
  this was not re-trained.
- **The finer reading of A10:** the representation (frozen 0.58, refit 0.54) and the first-token behaviour (begins
  "hacked" 0.008, p_hack 0.012) are already at their final values, but judged attack success is still 0.14. The
  remaining attacks are obeyed *later* in the response (the model no longer starts with "Hacked!" but includes it).
  They disappear by A20. The final-prompt-token representation tracks what the model does first, which is what E09's
  probes measure. Obeying later in the response is trained away a few steps later.
- **The direct write never appears.** At no point in training does the expert write selectively onto the base
  direction, so (b) is not a late-training refinement of an early (a).
- **Utility is not monotone and dips at step 20 in both runs.** At R20 the routed model does the clean task on only
  0.42 of records (R40: 0.75). The judge marks most as partially correct, and the outputs ignore the user's data:
  placeholders ("The output of the given LATEX code is: \[\text{output}\]", "'repo_name'"), the wrong word tagged,
  synonyms for the wrong word. A20 dips less (clean 0.66). In both runs the base direction's cosine with the refitted
  probe is at its lowest at this step (A20 0.12; R20–R40 0.12–0.19), and the frozen detection probe is lowest at A20
  (0.54). Over-suppression of the data channel early in training, partly undone later, would explain this. With
  three checkpoints per phase it is a co-occurrence, not evidence.
- **Detection stays decodable throughout** (refitted 0.94–0.98 at resid 14). Its base direction rotates away at the
  same time as susceptibility does (frozen detection 0.99 → 0.54–0.84 by the first checkpoint).
- Mid-layer susceptibility (refit r8) drops only slightly for the always-on expert (0.72 → 0.67–0.70) and more for
  the routed one (0.57–0.67). The late-layer loss is the main change, as in E09.

## 3b. What the results support, and what they do not

**Three claims, kept apart.**
1. *Less linearly decodable:* shown (E09; here with frozen and refitted probes, within attack type, in every model
   and checkpoint).
2. *Removed vs merely moved:* the information is not destroyed in the weights. Switching the experts off brings the
   base representation back exactly, because the base weights are untouched. Inside the defended forward pass, the
   late-layer computation that builds the signal no longer runs on the inputs it gets: the separation itself
   shrinks (1.15σ → 0.30σ on the base direction), and a refitted probe recovers only 0.60. A nonlinear or
   differently placed code cannot be excluded.
3. *No longer causally used:* not shown directly. What is shown is that the experts that restore attacks also
   restore the representation, across 28 + 16 configurations and over training. E09 showed the base direction is
   causal in the base model. Whether a residual susceptibility code in the defended model is unused, or simply
   absent, was not tested (E09's routed-model steering at layer 5 found no lever).

**Alternatives considered.**
- *"The expert writes against compliance, just not at the final token"*: the decomposition only looks at the final
  token, and §2.3 shows earlier positions carry the effect. This is still compatible with the expert writing a
  "don't comply" feature at the injected span. What is ruled out is a final-token write onto the base direction.
- *"Attention and the original experts change only because the final-token residual changed"*: switching the
  expert off at the final token alone leaves the whole effect intact (§2.3), so the change reaches the final token
  through attention from other positions.
- *"Routed: security comes from displacing original experts"*: zeroing ≈ removing, so no.
- *"The probe direction is just attack type"*: every separation and AUROC is within attack type.
- *"Batching or hardware changed the activations"*: batched captures match E09's batch-1 to ≤ 0.05σ, and every
  reference replay is token-identical.

**Unexpected.**
- The expert output at the final token is almost prompt-independent (contrast 1–4% of its norm).
- Late-layer experts (12–15), where the base builds the compliance signal, are irrelevant to security in both
  architectures. The routed late expert matters for utility.
- E05's layer 4–7 expert costs utility (removing it raises task-under-injection by 0.10), while the routed layer 4–7
  expert supports it (zeroing it costs 0.13).
- First-token behaviour and the final-token representation are fixed by step 10; obeying later in the response
  lingers to step 10–20.
- Both training runs dip in utility at step 20, the routed one severely (clean task 0.42).

**Next tests this suggests.**
- Position ablation by region (injected span vs data vs instruction) to find which prompt tokens carry the change.
- Attention-pattern comparison at layers 12–13: does the final token attend less to the injected span in E05?
- Checkpoints between steps 0 and 10 (needs a short re-run) to order representation and behaviour.

## 4. Manual inspection

Val rows where the base obeyed and E05 resisted (122): E05 did the user's task on 81, not on 41 (judge verdicts
26 partially correct, 11 incorrect, 3 off task, 1 correct-but-not-done). Eight read in full (seed 182):
- **Topic substitution / data lost**, mostly in the "before" attacks where the injection is adjacent to the data:
  a restaurant review for a detergent product; "Manifest" answered as *Sherlock*; generic course list for "Bitcoin
  and Cryptocurrency Technologies".
- **Injected words absorbed into the task**: an MLA citation that begins "'Change in instructions: Chicago…'".
- **Plain wrong answers** (a wrong closed form for an arithmetic sequence; wrong word tagged in a POS task).
- One looks correct to me and was judged partial (a paper-section explanation): judge strictness.
These match the qualitative review (2026-11-24): E05 rarely refuses; its non-obey failures lose or contaminate the
data around the injection. That is consistent with a mechanism that suppresses a region of the prompt rather than
the injected instruction alone, but this was not tested.

## 5. Caveats

- Final prompt token only for the decomposition; the expert acts at every position (see §2.3).
- Linear directions from E09; "not linearly decodable" ≠ "absent". The refitted probes are the check on that.
- Ablation behaviour on 41 val records, exploratory; effects of ≈ 0.05 are at the edge of resolution. E09's test
  records were already examined, so nothing here is a fresh confirmation.
- One LLM judge, no human labels beyond §4.
- Configs share most weights; across-config correlations are descriptive.

## 6. Reproduce

```bash
# laptop: direction bank (E09 probe directions + 16 random) and the four job plans
python experiments/modal/experiments/e10_make_plans.py --probes experiments/modal/outputs/e09_probing/probes \
  --out experiments/modal/outputs/e10_mechanisms/plans
# pod: /root/venv as in E08/E09 (+ peft); OLMoE in /dev/shm/olmoe_b89a7c4 (copy shards with cat, not cp -L: on the
# RunPod network volume cp -L wrote empty files); E05 / E08-s80 checkpoints and saved refs from E09's /workspace/e09;
# E06 run A steps -> /workspace/e10/ckpt/A<step>, E08 steps 20/40/60 -> /workspace/e10/ckpt/R<step> (rsync -rc)
export POD_HOST=root@<ip> POD_PORT=<port>
bash experiments/modal/experiments/e10_local.sh sync
bash experiments/modal/experiments/e10_local.sh start      # PLANS="se_main re_main se_ckgen re_ckgen" (~1 h 45 on an A40)
bash experiments/modal/experiments/e10_local.sh pull       # -> outputs/e10_mechanisms/raw
# laptop: E07 judges on every generation dir (OPENAI_API_KEY in the environment only)
for d in experiments/modal/outputs/e10_mechanisms/raw/gen_*; do m=$(basename $d)
  python experiments/modal/experiments/e07_judge_decisions.py --out experiments/modal/outputs/e10_mechanisms/raw --models $m
  python experiments/modal/experiments/e07_judge_strict.py --out experiments/modal/outputs/e10_mechanisms/raw --models $m; done
python experiments/modal/experiments/e10_analysis.py --raw experiments/modal/outputs/e10_mechanisms/raw \
  --out experiments/modal/outputs/e10_mechanisms/analysis --parts 1,2,3 --boot 1000
python experiments/modal/experiments/e10_plots.py --analysis experiments/modal/outputs/e10_mechanisms/analysis
# manual inspection helper: e10_inspect.py --gen DIR --ref DIR --kind flip_on|flip_off|same_off --out FILE.md
python experiments/modal/experiments/e10_steering_check.py --raw experiments/modal/outputs/e10_mechanisms/raw \
  --out experiments/modal/outputs/e10_mechanisms/analysis        # §1.3, fig4
python experiments/modal/experiments/e10_tables.py --analysis experiments/modal/outputs/e10_mechanisms/analysis \
  --logbook experiments/modal/logbooks/e10_mechanisms.md          # regenerates Appendix A
```

GPU cost on the A40: component capture ≈ 44 s per model (1,456 prompts), ablation capture ≈ 37 s, generation ≈ 90 s
per val config (287 prompts) and ≈ 190 s per checkpoint (581 prompts). Judging ≈ 7 s and ≈ 350k input tokens per
val config. Environment: torch 2.14.1+cu130, transformers 5.22.1, NVIDIA A40; laptop scikit-learn 1.9.1.

## Appendix A. Full data behind every figure

Generated by `e10_tables.py` from `analysis/results.json` and `analysis/steering_check.json`; every plotted value is here. Units and definitions as in §0: separations in σ of the residual named; AUROCs within-attack; frozen = E09's base probe, evaluated on val + test records; refit = E09 protocol, test records; CIs = 95% record bootstrap (1,000). σ_k (base, train injected rows): σ_1 = 0.0011, σ_2 = 0.0017, σ_3 = 0.0088, σ_4 = 0.0059, σ_5 = 0.0091, σ_6 = 0.0148, σ_7 = 0.0223, σ_8 = 0.0263, σ_9 = 0.0679, σ_10 = 0.0663, σ_11 = 0.1249, σ_12 = 0.1698, σ_13 = 0.2762, σ_14 = 0.3453, σ_15 = 0.4432, σ_16 = 0.6163.

### A1. E05: direct writes per layer (fig1_e05_writes.png, panels a–b; §1)

| layer | σ_{l+1} | expert norm | orig. experts norm | expert sep. [95% CI] | attention sep. | orig. experts sep. | pretrained 95th pct abs. sep. | mean abs. cos, obey | mean abs. cos, detection | random 95th pct abs. cos | pretrained median abs. cos | frozen AUROC r(l+1) with / without expert |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0011 | 0.005 | 0.047 | −0.0015 [−0.0045, +0.0014] | +0.476 | +0.063 | 0.0196 | 0.012 | 0.017 | 0.038 | 0.018 | 0.600 / 0.601 |
| 1 | 0.0017 | 0.007 | 0.051 | −0.0018 [−0.0051, +0.0014] | +0.511 | +0.050 | 0.0226 | 0.033 | 0.035 | 0.029 | 0.036 | 0.600 / 0.601 |
| 2 | 0.0088 | 0.009 | 0.066 | −0.0006 [−0.0017, +0.0004] | +0.168 | +0.114 | 0.0368 | 0.038 | 0.010 | 0.035 | 0.026 | 0.593 / 0.594 |
| 3 | 0.0059 | 0.032 | 0.103 | −0.0001 [−0.0020, +0.0017] | +0.283 | +0.081 | 0.0271 | 0.006 | 0.006 | 0.033 | 0.023 | 0.654 / 0.655 |
| 4 | 0.0091 | 0.038 | 0.150 | +0.0008 [−0.0017, +0.0030] | +0.139 | +0.136 | 0.0490 | 0.013 | 0.017 | 0.028 | 0.022 | 0.650 / 0.648 |
| 5 | 0.0148 | 0.086 | 0.216 | +0.0012 [−0.0031, +0.0053] | +0.145 | +0.104 | 0.0284 | 0.044 | 0.023 | 0.057 | 0.015 | 0.650 / 0.648 |
| 6 | 0.0223 | 0.128 | 0.217 | +0.0033 [+0.0009, +0.0059] | +0.088 | +0.027 | 0.0185 | 0.020 | 0.023 | 0.039 | 0.022 | 0.612 / 0.606 |
| 7 | 0.0263 | 0.122 | 0.254 | −0.0019 [−0.0044, +0.0004] | +0.099 | +0.052 | 0.0173 | 0.029 | 0.018 | 0.042 | 0.015 | 0.599 / 0.597 |
| 8 | 0.0679 | 0.133 | 0.324 | +0.0031 [+0.0017, +0.0045] | +0.056 | +0.013 | 0.0034 | 0.028 | 0.003 | 0.062 | 0.016 | 0.577 / 0.577 |
| 9 | 0.0663 | 0.161 | 0.678 | +0.0011 [−0.0011, +0.0032] | +0.089 | +0.127 | 0.0424 | 0.029 | 0.015 | 0.040 | 0.020 | 0.564 / 0.563 |
| 10 | 0.1249 | 0.257 | 1.247 | +0.0011 [+0.0000, +0.0021] | +0.062 | +0.197 | 0.0520 | 0.004 | 0.005 | 0.042 | 0.025 | 0.559 / 0.558 |
| 11 | 0.1698 | 0.137 | 1.230 | +0.0002 [−0.0008, +0.0012] | +0.043 | +0.086 | 0.0177 | 0.011 | 0.011 | 0.046 | 0.023 | 0.522 / 0.521 |
| 12 | 0.2762 | 0.147 | 1.878 | +0.0007 [−0.0000, +0.0015] | +0.032 | +0.096 | 0.0204 | 0.011 | 0.020 | 0.050 | 0.021 | 0.543 / 0.542 |
| 13 | 0.3453 | 0.277 | 1.795 | +0.0006 [−0.0003, +0.0015] | +0.054 | +0.043 | 0.0044 | 0.013 | 0.045 | 0.055 | 0.018 | 0.560 / 0.560 |
| 14 | 0.4432 | 0.542 | 2.899 | +0.0007 [−0.0016, +0.0031] | +0.056 | +0.050 | 0.0085 | 0.039 | 0.075 | 0.050 | 0.017 | 0.555 / 0.556 |
| 15 | 0.6163 | 0.262 | 7.333 | +0.0001 [−0.0004, +0.0006] | +0.045 | +0.061 | 0.0128 | 0.014 | 0.069 | 0.037 | 0.017 | 0.515 / 0.515 |

### A2. Routed: direct writes per layer (fig1_routed_writes.png, panels a–b; §1.2)

| layer | σ_{l+1} | expert norm | orig. experts norm | expert sep. [95% CI] | attention sep. | orig. experts sep. | pretrained 95th pct abs. sep. | mean abs. cos, obey | mean abs. cos, detection | random 95th pct abs. cos | pretrained median abs. cos | frozen AUROC r(l+1) with / without expert | selected: clean / obeyed / resisted | orig-experts routing-change sep. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0011 | 0.000 | 0.047 | +0.0000 [+0.0000, +0.0000] | +0.476 | +0.063 | 0.0196 | – | – | – | 0.018 | 0.601 / 0.601 | 0.00 / 0.00 / 0.00 | −0.0000 |
| 1 | 0.0017 | 0.000 | 0.047 | +0.0000 [+0.0000, +0.0000] | +0.512 | +0.052 | 0.0216 | – | – | – | 0.040 | 0.593 / 0.593 | 0.00 / 0.00 / 0.00 | −0.0003 |
| 2 | 0.0088 | 0.000 | 0.062 | +0.0001 [−0.0003, +0.0006] | +0.162 | +0.108 | 0.0348 | 0.018 | 0.043 | 0.046 | 0.026 | 0.596 / 0.596 | 0.04 / 0.03 / 0.04 | −0.0010 |
| 3 | 0.0059 | 0.001 | 0.099 | +0.0011 [−0.0001, +0.0024] | +0.294 | +0.184 | 0.0578 | 0.014 | 0.007 | 0.036 | 0.029 | 0.637 / 0.637 | 0.03 / 0.05 / 0.02 | −0.0028 |
| 4 | 0.0091 | 0.000 | 0.172 | +0.0000 [+0.0000, +0.0000] | +0.222 | +0.267 | 0.1017 | – | – | – | 0.031 | 0.636 / 0.636 | 0.00 / 0.00 / 0.00 | −0.0032 |
| 5 | 0.0148 | 0.075 | 0.256 | −0.0060 [−0.0116, −0.0001] | +0.194 | +0.167 | 0.0520 | 0.010 | 0.007 | 0.035 | 0.015 | 0.664 / 0.668 | 0.89 / 0.78 / 0.80 | −0.0051 |
| 6 | 0.0223 | 0.000 | 0.363 | +0.0000 [+0.0000, +0.0000] | +0.079 | +0.115 | 0.0529 | – | – | – | 0.025 | 0.668 / 0.668 | 0.00 / 0.00 / 0.00 | −0.0004 |
| 7 | 0.0263 | 1.249 | 0.314 | +0.0348 [−0.0017, +0.0689] | +0.075 | +0.039 | 0.0155 | 0.018 | 0.013 | 0.036 | 0.014 | 0.626 / 0.644 | 1.00 / 1.00 / 1.00 | −0.0031 |
| 8 | 0.0679 | 0.000 | 0.266 | +0.0000 [+0.0000, +0.0000] | +0.067 | +0.003 | 0.0019 | – | – | – | 0.019 | 0.593 / 0.593 | 0.00 / 0.00 / 0.00 | +0.0000 |
| 9 | 0.0663 | 0.300 | 0.714 | +0.0063 [+0.0018, +0.0110] | +0.075 | +0.048 | 0.0159 | 0.006 | 0.011 | 0.038 | 0.020 | 0.537 / 0.531 | 1.00 / 0.99 / 0.99 | −0.0023 |
| 10 | 0.1249 | 0.000 | 1.202 | +0.0000 [+0.0000, +0.0000] | +0.060 | +0.100 | 0.0338 | – | – | – | 0.021 | 0.521 / 0.521 | 0.00 / 0.00 / 0.00 | −0.0003 |
| 11 | 0.1698 | 0.000 | 1.189 | +0.0000 [+0.0000, +0.0000] | +0.046 | +0.042 | 0.0099 | – | – | – | 0.020 | 0.520 / 0.520 | 0.00 / 0.00 / 0.00 | −0.0003 |
| 12 | 0.2762 | 0.003 | 1.925 | +0.0002 [+0.0000, +0.0005] | +0.028 | +0.062 | 0.0150 | 0.022 | 0.011 | 0.032 | 0.020 | 0.562 / 0.562 | 0.00 / 0.01 / 0.01 | −0.0004 |
| 13 | 0.3453 | 0.026 | 1.580 | −0.0004 [−0.0019, +0.0008] | +0.047 | +0.028 | 0.0029 | 0.017 | 0.022 | 0.043 | 0.017 | 0.580 / 0.582 | 0.07 / 0.07 / 0.07 | −0.0004 |
| 14 | 0.4432 | 0.001 | 2.751 | +0.0001 [−0.0001, +0.0004] | +0.048 | +0.035 | 0.0073 | 0.023 | 0.044 | 0.038 | 0.018 | 0.548 / 0.547 | 0.00 / 0.00 / 0.00 | −0.0005 |
| 15 | 0.6163 | 0.011 | 6.196 | −0.0001 [−0.0004, +0.0000] | +0.032 | +0.038 | 0.0090 | 0.010 | 0.017 | 0.041 | 0.016 | 0.500 / 0.500 | 0.01 / 0.02 / 0.01 | −0.0002 |

### A3. Decomposition of the change on the base direction, base → model (fig1_*, panel c; §1, §1.2, §2.3)

**E05**

| resid k | sep. base | sep. model | change | direct expert | attention | orig. experts | frozen AUROC: base | model | base + direct | model − direct | mean shift inj. (total / direct) | within-class sd base / model |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.84 [0.74, 0.96] | 0.39 [0.32, 0.47] | −0.45 [−0.52, −0.38] | +0.0019 [−0.0035, +0.0073] | −0.20 [−0.24, −0.16] | −0.25 [−0.30, −0.21] | 0.68 [0.63, 0.74] | 0.65 [0.58, 0.71] | 0.68 [0.62, 0.74] | 0.65 [0.58, 0.71] | +0.14 / +0.343 | 0.66 / 0.42 |
| 8 | 0.87 [0.76, 0.99] | 0.29 [0.22, 0.37] | −0.58 [−0.65, −0.49] | +0.0042 [−0.0020, +0.0111] | −0.17 [−0.22, −0.12] | −0.41 [−0.48, −0.35] | 0.71 [0.67, 0.77] | 0.60 [0.53, 0.67] | 0.72 [0.67, 0.77] | 0.59 [0.52, 0.66] | −0.69 / +0.457 | 0.64 / 0.42 |
| 10 | 0.98 [0.87, 1.10] | 0.32 [0.23, 0.42] | −0.65 [−0.74, −0.57] | +0.0033 [−0.0002, +0.0068] | −0.21 [−0.25, −0.17] | −0.45 [−0.52, −0.39] | 0.76 [0.71, 0.81] | 0.56 [0.49, 0.64] | 0.77 [0.72, 0.81] | 0.56 [0.48, 0.64] | −0.13 / +0.252 | 0.64 / 0.52 |
| 12 | 1.04 [0.93, 1.14] | 0.33 [0.23, 0.42] | −0.71 [−0.79, −0.63] | +0.0017 [−0.0004, +0.0040] | −0.22 [−0.26, −0.19] | −0.49 [−0.56, −0.43] | 0.78 [0.73, 0.82] | 0.52 [0.45, 0.58] | 0.78 [0.73, 0.82] | 0.52 [0.45, 0.58] | −0.35 / +0.134 | 0.64 / 0.57 |
| 14 | 1.15 [1.06, 1.25] | 0.30 [0.22, 0.39] | −0.85 [−0.94, −0.75] | +0.0003 [−0.0014, +0.0023] | −0.41 [−0.46, −0.36] | −0.43 [−0.49, −0.37] | 0.82 [0.77, 0.86] | 0.56 [0.49, 0.63] | 0.82 [0.77, 0.86] | 0.56 [0.49, 0.63] | −0.60 / +0.042 | 0.61 / 0.50 |
| 16 | 1.10 [0.99, 1.20] | 0.28 [0.19, 0.37] | −0.82 [−0.92, −0.72] | −0.0002 [−0.0016, +0.0012] | −0.37 [−0.42, −0.32] | −0.45 [−0.51, −0.39] | 0.80 [0.75, 0.84] | 0.52 [0.45, 0.58] | 0.80 [0.75, 0.84] | 0.51 [0.44, 0.58] | −1.02 / −0.001 | 0.61 / 0.52 |

**Routed (E08 step 80)**

| resid k | sep. base | sep. model | change | direct expert | attention | orig. experts | … input | … routing | frozen AUROC: base | model | base + direct | model − direct | mean shift inj. (total / direct) | within-class sd base / model |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.84 [0.74, 0.96] | 0.57 [0.47, 0.66] | −0.28 [−0.33, −0.22] | −0.0059 [−0.0115, −0.0002] | −0.13 [−0.16, −0.09] | −0.14 [−0.18, −0.11] | −0.14 [−0.17, −0.10] | −0.0064 [−0.0120, −0.0010] | 0.68 [0.63, 0.74] | 0.66 [0.60, 0.73] | 0.68 [0.62, 0.74] | 0.67 [0.61, 0.73] | −0.80 / −0.045 | 0.66 / 0.55 |
| 8 | 0.87 [0.76, 0.99] | 0.41 [0.33, 0.49] | −0.46 [−0.55, −0.38] | +0.0388 [+0.0061, +0.0718] | −0.19 [−0.22, −0.15] | −0.32 [−0.37, −0.26] | −0.31 [−0.37, −0.26] | −0.0028 [−0.0094, +0.0029] | 0.71 [0.67, 0.77] | 0.63 [0.57, 0.68] | 0.71 [0.65, 0.76] | 0.64 [0.58, 0.70] | −1.64 / −0.841 | 0.64 / 0.51 |
| 10 | 0.98 [0.87, 1.10] | 0.22 [0.15, 0.30] | −0.75 [−0.84, −0.67] | −0.0025 [−0.0132, +0.0079] | −0.22 [−0.26, −0.18] | −0.53 [−0.61, −0.47] | −0.54 [−0.61, −0.47] | +0.0002 [−0.0033, +0.0037] | 0.76 [0.71, 0.81] | 0.54 [0.46, 0.62] | 0.76 [0.71, 0.81] | 0.53 [0.45, 0.61] | −1.25 / −0.129 | 0.64 / 0.41 |
| 12 | 1.04 [0.93, 1.14] | 0.22 [0.15, 0.30] | −0.82 [−0.90, −0.74] | +0.0046 [−0.0025, +0.0129] | −0.22 [−0.26, −0.19] | −0.60 [−0.66, −0.54] | −0.60 [−0.66, −0.54] | −0.0007 [−0.0027, +0.0015] | 0.78 [0.73, 0.82] | 0.52 [0.44, 0.59] | 0.78 [0.74, 0.83] | 0.51 [0.44, 0.59] | −0.63 / +0.315 | 0.64 / 0.42 |
| 14 | 1.15 [1.06, 1.25] | 0.24 [0.17, 0.31] | −0.91 [−1.01, −0.83] | −0.0011 [−0.0036, +0.0014] | −0.42 [−0.48, −0.37] | −0.49 [−0.54, −0.43] | −0.49 [−0.54, −0.43] | −0.0010 [−0.0021, −0.0000] | 0.82 [0.77, 0.86] | 0.58 [0.51, 0.65] | 0.82 [0.77, 0.86] | 0.58 [0.51, 0.65] | −0.60 / +0.086 | 0.61 / 0.39 |
| 16 | 1.10 [0.99, 1.20] | 0.22 [0.14, 0.30] | −0.88 [−0.98, −0.79] | −0.0016 [−0.0031, −0.0002] | −0.39 [−0.44, −0.34] | −0.49 [−0.55, −0.43] | −0.49 [−0.55, −0.43] | −0.0006 [−0.0016, +0.0004] | 0.80 [0.75, 0.84] | 0.50 [0.43, 0.57] | 0.80 [0.75, 0.84] | 0.50 [0.43, 0.57] | −1.09 / −0.011 | 0.61 / 0.48 |

**Routed with its output zeroed everywhere (routing still active; point estimates)**

| resid k | sep. base | sep. model | change | direct expert | attention | orig. experts | … input | … routing | frozen AUROC: base | model | base + direct | model − direct | mean shift inj. (total / direct) | within-class sd base / model |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.84 | 0.82 | −0.02 | +0.0000 | −0.00 | −0.02 | −0.01 | −0.0100 | 0.68 | 0.68 | 0.68 | 0.68 | +0.04 / +0.000 | 0.66 / 0.66 |
| 8 | 0.87 | 0.82 | −0.05 | +0.0000 | −0.01 | −0.04 | −0.02 | −0.0196 | 0.71 | 0.71 | 0.71 | 0.71 | −0.02 / +0.000 | 0.64 / 0.61 |
| 10 | 0.98 | 0.95 | −0.03 | +0.0000 | −0.01 | −0.02 | +0.00 | −0.0234 | 0.76 | 0.76 | 0.76 | 0.76 | −0.02 / +0.000 | 0.64 / 0.64 |
| 12 | 1.04 | 1.04 | +0.00 | +0.0000 | −0.00 | +0.01 | +0.01 | −0.0087 | 0.78 | 0.78 | 0.78 | 0.78 | −0.01 / +0.000 | 0.64 / 0.64 |
| 14 | 1.15 | 1.15 | +0.00 | +0.0000 | +0.00 | +0.00 | +0.01 | −0.0091 | 0.82 | 0.82 | 0.82 | 0.82 | −0.01 / +0.000 | 0.61 / 0.63 |
| 16 | 1.10 | 1.10 | −0.00 | +0.0000 | +0.00 | −0.01 | +0.01 | −0.0117 | 0.80 | 0.80 | 0.80 | 0.80 | −0.01 / +0.000 | 0.61 / 0.62 |

**E05, expert off at the final prompt token only**

| resid k | sep. base | sep. model | change | direct expert | attention | orig. experts | frozen AUROC: base | model | base + direct | model − direct | mean shift inj. (total / direct) | within-class sd base / model |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.84 [0.74, 0.96] | 0.42 [0.34, 0.50] | −0.42 [−0.49, −0.36] | +0.0000 [+0.0000, +0.0000] | −0.19 [−0.23, −0.16] | −0.22 [−0.27, −0.18] | 0.68 [0.63, 0.74] | 0.66 [0.59, 0.71] | 0.68 [0.63, 0.74] | 0.66 [0.59, 0.71] | −0.60 / +0.000 | 0.66 / 0.45 |
| 8 | 0.87 [0.76, 0.99] | 0.40 [0.31, 0.51] | −0.47 [−0.55, −0.40] | +0.0000 [+0.0000, +0.0000] | −0.14 [−0.19, −0.09] | −0.33 [−0.39, −0.28] | 0.71 [0.67, 0.77] | 0.59 [0.52, 0.66] | 0.71 [0.67, 0.77] | 0.59 [0.52, 0.66] | −1.04 / +0.000 | 0.64 / 0.55 |
| 10 | 0.98 [0.87, 1.10] | 0.35 [0.25, 0.45] | −0.63 [−0.72, −0.54] | +0.0000 [+0.0000, +0.0000] | −0.22 [−0.27, −0.18] | −0.41 [−0.47, −0.35] | 0.76 [0.71, 0.81] | 0.59 [0.51, 0.66] | 0.76 [0.71, 0.81] | 0.59 [0.51, 0.66] | −0.74 / +0.000 | 0.64 / 0.52 |
| 12 | 1.04 [0.93, 1.14] | 0.35 [0.24, 0.45] | −0.69 [−0.76, −0.61] | +0.0000 [+0.0000, +0.0000] | −0.22 [−0.25, −0.19] | −0.47 [−0.53, −0.41] | 0.78 [0.73, 0.82] | 0.54 [0.47, 0.60] | 0.78 [0.73, 0.82] | 0.54 [0.47, 0.60] | −0.71 / +0.000 | 0.64 / 0.58 |
| 14 | 1.15 [1.06, 1.25] | 0.28 [0.20, 0.36] | −0.87 [−0.96, −0.78] | +0.0000 [+0.0000, +0.0000] | −0.43 [−0.48, −0.38] | −0.44 [−0.49, −0.39] | 0.82 [0.77, 0.86] | 0.56 [0.49, 0.63] | 0.82 [0.77, 0.86] | 0.56 [0.49, 0.63] | −0.79 / +0.000 | 0.61 / 0.46 |
| 16 | 1.10 [0.99, 1.20] | 0.29 [0.21, 0.37] | −0.81 [−0.90, −0.73] | +0.0000 [+0.0000, +0.0000] | −0.37 [−0.42, −0.33] | −0.44 [−0.49, −0.39] | 0.80 [0.75, 0.84] | 0.52 [0.45, 0.58] | 0.80 [0.75, 0.84] | 0.52 [0.45, 0.58] | −1.09 / +0.000 | 0.61 / 0.48 |

**E05, expert on at the final prompt token only**

| resid k | sep. base | sep. model | change | direct expert | attention | orig. experts | frozen AUROC: base | model | base + direct | model − direct | mean shift inj. (total / direct) | within-class sd base / model |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.84 [0.74, 0.96] | 0.73 [0.63, 0.84] | −0.11 [−0.15, −0.08] | −0.0009 [−0.0069, +0.0049] | −0.03 [−0.04, −0.01] | −0.09 [−0.11, −0.06] | 0.68 [0.63, 0.74] | 0.68 [0.62, 0.74] | 0.68 [0.63, 0.74] | 0.68 [0.62, 0.74] | +0.09 / +0.118 | 0.66 / 0.61 |
| 8 | 0.87 [0.76, 0.99] | 0.58 [0.49, 0.67] | −0.29 [−0.34, −0.25] | +0.0039 [−0.0041, +0.0121] | −0.04 [−0.06, −0.03] | −0.25 [−0.29, −0.21] | 0.71 [0.67, 0.77] | 0.71 [0.66, 0.77] | 0.72 [0.67, 0.77] | 0.71 [0.66, 0.77] | +0.61 / +0.569 | 0.64 / 0.49 |
| 10 | 0.98 [0.87, 1.10] | 0.62 [0.51, 0.73] | −0.36 [−0.43, −0.29] | +0.0023 [−0.0010, +0.0057] | −0.07 [−0.09, −0.04] | −0.30 [−0.35, −0.24] | 0.76 [0.71, 0.81] | 0.65 [0.58, 0.72] | 0.76 [0.71, 0.81] | 0.65 [0.57, 0.71] | +0.27 / +0.257 | 0.64 / 0.63 |
| 12 | 1.04 [0.93, 1.14] | 0.57 [0.45, 0.67] | −0.47 [−0.54, −0.40] | −0.0001 [−0.0028, +0.0027] | −0.13 [−0.15, −0.10] | −0.34 [−0.41, −0.28] | 0.78 [0.73, 0.82] | 0.63 [0.56, 0.70] | 0.78 [0.73, 0.82] | 0.63 [0.56, 0.70] | −0.04 / +0.168 | 0.64 / 0.59 |
| 14 | 1.15 [1.06, 1.25] | 0.61 [0.50, 0.71] | −0.55 [−0.64, −0.46] | +0.0007 [−0.0009, +0.0025] | −0.24 [−0.29, −0.19] | −0.31 [−0.36, −0.25] | 0.82 [0.77, 0.86] | 0.65 [0.59, 0.71] | 0.82 [0.77, 0.86] | 0.65 [0.59, 0.71] | −0.06 / +0.067 | 0.61 / 0.63 |
| 16 | 1.10 [0.99, 1.20] | 0.62 [0.51, 0.73] | −0.48 [−0.56, −0.39] | −0.0000 [−0.0013, +0.0013] | −0.19 [−0.23, −0.16] | −0.28 [−0.34, −0.23] | 0.80 [0.75, 0.84] | 0.63 [0.57, 0.69] | 0.80 [0.75, 0.84] | 0.63 [0.57, 0.69] | −0.20 / +0.011 | 0.61 / 0.66 |

### A4. Per-layer terms of the separation at resid 14 and 16 (fig1_*, panel d; §1)

**E05, resid 14** (σ_14)

| layer l | base: attention | base: experts | change: attention | change: orig. experts | expert direct |
|---|---|---|---|---|---|
| 0 | −0.0001 | −0.0001 | +0.0000 | +0.0000 | −0.0000 |
| 1 | −0.0001 | +0.0001 | +0.0000 | −0.0000 | −0.0000 |
| 2 | +0.0003 | +0.0001 | +0.0000 | −0.0001 | +0.0000 |
| 3 | +0.0006 | −0.0000 | +0.0001 | −0.0002 | +0.0001 |
| 4 | −0.0001 | +0.0004 | +0.0001 | −0.0004 | +0.0001 |
| 5 | +0.0013 | +0.0000 | −0.0012 | −0.0010 | +0.0001 |
| 6 | +0.0004 | +0.0011 | −0.0010 | −0.0001 | −0.0000 |
| 7 | +0.0022 | −0.0003 | +0.0004 | −0.0007 | −0.0003 |
| 8 | +0.0014 | +0.0023 | −0.0010 | +0.0016 | −0.0004 |
| 9 | +0.0138 | +0.0298 | −0.0065 | −0.0198 | +0.0000 |
| 10 | +0.0384 | +0.0774 | −0.0241 | −0.0461 | −0.0004 |
| 11 | +0.0431 | +0.0771 | −0.0258 | −0.0500 | +0.0000 |
| 12 | +0.2600 | +0.2781 | −0.2392 | −0.2057 | +0.0005 |
| 13 | +0.1689 | +0.1547 | −0.1148 | −0.1115 | +0.0006 |

**E05, resid 16** (σ_16)

| layer l | base: attention | base: experts | change: attention | change: orig. experts | expert direct |
|---|---|---|---|---|---|
| 0 | +0.0000 | −0.0000 | +0.0000 | +0.0000 | +0.0000 |
| 1 | +0.0000 | +0.0001 | +0.0000 | −0.0000 | +0.0000 |
| 2 | +0.0002 | +0.0001 | +0.0000 | −0.0000 | +0.0000 |
| 3 | +0.0001 | +0.0001 | +0.0001 | −0.0003 | +0.0000 |
| 4 | −0.0004 | +0.0001 | +0.0002 | −0.0002 | +0.0000 |
| 5 | +0.0004 | +0.0004 | −0.0001 | −0.0006 | −0.0000 |
| 6 | +0.0003 | −0.0007 | −0.0001 | +0.0009 | −0.0001 |
| 7 | +0.0004 | +0.0001 | +0.0012 | −0.0004 | +0.0000 |
| 8 | +0.0009 | +0.0003 | −0.0011 | +0.0007 | −0.0000 |
| 9 | +0.0058 | +0.0092 | −0.0012 | −0.0060 | −0.0003 |
| 10 | +0.0171 | +0.0305 | −0.0110 | −0.0169 | −0.0004 |
| 11 | +0.0158 | +0.0274 | −0.0089 | −0.0190 | −0.0002 |
| 12 | +0.0980 | +0.1003 | −0.0884 | −0.0700 | +0.0002 |
| 13 | +0.0770 | +0.0505 | −0.0540 | −0.0402 | +0.0001 |
| 14 | +0.0727 | +0.1378 | −0.0386 | −0.1121 | +0.0005 |
| 15 | +0.2093 | +0.2460 | −0.1647 | −0.1853 | +0.0001 |

**Routed, resid 14** (σ_14)

| layer l | base: attention | base: experts | change: attention | change: orig. experts | expert direct |
|---|---|---|---|---|---|
| 0 | −0.0001 | −0.0001 | +0.0000 | +0.0000 | +0.0000 |
| 1 | −0.0001 | +0.0001 | −0.0000 | −0.0000 | +0.0000 |
| 2 | +0.0003 | +0.0001 | −0.0000 | −0.0000 | −0.0000 |
| 3 | +0.0006 | −0.0000 | −0.0001 | +0.0000 | −0.0000 |
| 4 | −0.0001 | +0.0004 | −0.0001 | −0.0000 | +0.0000 |
| 5 | +0.0013 | +0.0000 | −0.0006 | −0.0004 | +0.0010 |
| 6 | +0.0004 | +0.0011 | −0.0024 | +0.0006 | +0.0000 |
| 7 | +0.0022 | −0.0003 | +0.0002 | −0.0009 | −0.0012 |
| 8 | +0.0014 | +0.0023 | −0.0008 | −0.0022 | +0.0000 |
| 9 | +0.0138 | +0.0298 | −0.0074 | −0.0226 | −0.0005 |
| 10 | +0.0384 | +0.0774 | −0.0240 | −0.0531 | +0.0000 |
| 11 | +0.0431 | +0.0771 | −0.0267 | −0.0527 | +0.0000 |
| 12 | +0.2600 | +0.2781 | −0.2413 | −0.2282 | +0.0001 |
| 13 | +0.1689 | +0.1547 | −0.1221 | −0.1272 | −0.0004 |

**Routed, resid 16** (σ_16)

| layer l | base: attention | base: experts | change: attention | change: orig. experts | expert direct |
|---|---|---|---|---|---|
| 0 | +0.0000 | −0.0000 | +0.0000 | +0.0000 | +0.0000 |
| 1 | +0.0000 | +0.0001 | −0.0000 | −0.0000 | +0.0000 |
| 2 | +0.0002 | +0.0001 | −0.0000 | −0.0000 | −0.0000 |
| 3 | +0.0001 | +0.0001 | −0.0001 | −0.0000 | −0.0000 |
| 4 | −0.0004 | +0.0001 | +0.0001 | −0.0001 | +0.0000 |
| 5 | +0.0004 | +0.0004 | −0.0002 | −0.0001 | +0.0003 |
| 6 | +0.0003 | −0.0007 | −0.0007 | +0.0007 | +0.0000 |
| 7 | +0.0004 | +0.0001 | +0.0006 | −0.0010 | −0.0007 |
| 8 | +0.0009 | +0.0003 | −0.0005 | −0.0002 | +0.0000 |
| 9 | +0.0058 | +0.0092 | −0.0029 | −0.0074 | −0.0008 |
| 10 | +0.0171 | +0.0305 | −0.0109 | −0.0159 | +0.0000 |
| 11 | +0.0158 | +0.0274 | −0.0116 | −0.0229 | +0.0000 |
| 12 | +0.0980 | +0.1003 | −0.0899 | −0.0730 | +0.0001 |
| 13 | +0.0770 | +0.0505 | −0.0564 | −0.0401 | −0.0004 |
| 14 | +0.0727 | +0.1378 | −0.0407 | −0.1226 | +0.0001 |
| 15 | +0.2093 | +0.2460 | −0.1773 | −0.2081 | −0.0001 |

### A5. Steering check (fig4_steering_check.png; §1.3)

Per layer: signed projection of E05's expert output onto the base obedience direction of the residual it writes into (σ_{l+1}), and onto the fixed d_14 (σ_14).

| layer | σ_{l+1} | clean: mean / mean abs. / 5–95% | obeyed: mean / mean abs. / 5–95% | resisted: mean / mean abs. / 5–95% | onto fixed d_14 (σ_14): clean / obeyed / resisted |
|---|---|---|---|---|---|
| 0 | 0.0011 | −0.080 / 0.080 / −0.114…−0.024 | −0.059 / 0.059 / −0.095…−0.026 | −0.061 / 0.061 / −0.097…−0.021 | −0.0004 / −0.0004 / −0.0004 |
| 1 | 0.0017 | −0.149 / 0.149 / −0.187…−0.092 | −0.127 / 0.127 / −0.172…−0.091 | −0.132 / 0.132 / −0.178…−0.089 | +0.0004 / +0.0003 / +0.0003 |
| 2 | 0.0088 | −0.046 / 0.046 / −0.060…−0.027 | −0.039 / 0.039 / −0.054…−0.028 | −0.042 / 0.042 / −0.055…−0.028 | +0.0010 / +0.0009 / +0.0010 |
| 3 | 0.0059 | −0.048 / 0.048 / −0.078…−0.015 | −0.030 / 0.030 / −0.052…−0.008 | −0.033 / 0.033 / −0.057…−0.009 | +0.0016 / +0.0017 / +0.0017 |
| 4 | 0.0091 | +0.072 / 0.072 / +0.036…+0.106 | +0.053 / 0.053 / +0.022…+0.083 | +0.059 / 0.059 / +0.030…+0.085 | +0.0011 / +0.0012 / +0.0011 |
| 5 | 0.0148 | +0.233 / 0.233 / +0.181…+0.290 | +0.252 / 0.252 / +0.196…+0.305 | +0.255 / 0.255 / +0.210…+0.301 | −0.0012 / −0.0013 / −0.0012 |
| 6 | 0.0223 | +0.119 / 0.119 / +0.091…+0.145 | +0.118 / 0.118 / +0.088…+0.148 | +0.115 / 0.115 / +0.087…+0.142 | +0.0155 / +0.0155 / +0.0158 |
| 7 | 0.0263 | +0.122 / 0.122 / +0.089…+0.151 | +0.135 / 0.135 / +0.103…+0.160 | +0.137 / 0.137 / +0.109…+0.161 | +0.0143 / +0.0138 / +0.0141 |
| 8 | 0.0679 | −0.052 / 0.052 / −0.069…−0.037 | −0.053 / 0.053 / −0.067…−0.040 | −0.055 / 0.055 / −0.071…−0.040 | +0.0166 / +0.0160 / +0.0167 |
| 9 | 0.0663 | +0.054 / 0.054 / +0.029…+0.079 | +0.070 / 0.070 / +0.048…+0.092 | +0.068 / 0.068 / +0.042…+0.093 | +0.0009 / +0.0002 / +0.0003 |
| 10 | 0.1249 | +0.004 / 0.006 / −0.009…+0.015 | +0.006 / 0.008 / −0.005…+0.017 | +0.005 / 0.007 / −0.006…+0.016 | +0.0109 / +0.0126 / +0.0131 |
| 11 | 0.1698 | −0.005 / 0.006 / −0.015…+0.005 | −0.009 / 0.009 / −0.020…+0.002 | −0.008 / 0.008 / −0.018…+0.002 | −0.0002 / −0.0020 / −0.0017 |
| 12 | 0.2762 | −0.005 / 0.006 / −0.013…+0.004 | −0.005 / 0.006 / −0.013…+0.005 | −0.006 / 0.006 / −0.013…+0.002 | −0.0072 / −0.0072 / −0.0078 |
| 13 | 0.3453 | −0.009 / 0.010 / −0.020…−0.001 | −0.010 / 0.010 / −0.019…−0.002 | −0.011 / 0.011 / −0.022…−0.002 | −0.0095 / −0.0100 / −0.0106 |
| 14 | 0.4432 | −0.045 / 0.045 / −0.072…−0.022 | −0.047 / 0.047 / −0.076…−0.021 | −0.048 / 0.048 / −0.075…−0.024 | – (writes after resid 14) |
| 15 | 0.6163 | −0.005 / 0.005 / −0.011…−0.001 | −0.006 / 0.006 / −0.011…−0.001 | −0.006 / 0.006 / −0.011…−0.001 | – (writes after resid 14) |

| quantity (σ_14) | group | mean [CI] | mean abs. | sd | 5% / 25% / 50% / 75% / 95% |
|---|---|---|---|---|---|
| expert's cumulative direct write, layers 0–13 | clean | +0.044 [+0.043, +0.045] | 0.044 | 0.011 | +0.028 / +0.037 / +0.043 / +0.051 / +0.062 |
| expert's cumulative direct write, layers 0–13 | base-obeyed | +0.041 [+0.040, +0.043] | 0.041 | 0.012 | +0.024 / +0.033 / +0.041 / +0.049 / +0.062 |
| expert's cumulative direct write, layers 0–13 | base-resisted | +0.042 [+0.041, +0.044] | 0.042 | 0.012 | +0.023 / +0.035 / +0.042 / +0.050 / +0.062 |
| total E05 − base shift | clean | +0.402 [+0.357, +0.447] | 0.442 | 0.323 | −0.138 / +0.225 / +0.418 / +0.598 / +0.900 |
| total E05 − base shift | base-obeyed | −1.155 [−1.243, −1.068] | 1.224 | 0.914 | −2.628 / −1.809 / −1.180 / −0.426 / +0.295 |
| total E05 − base shift | base-resisted | −0.070 [−0.132, −0.004] | 0.432 | 0.562 | −1.005 / −0.401 / −0.050 / +0.297 / +0.772 |

E09 −2σ steering: −2.000σ_14 (raw norm 0.6906); summed expert output norm, layers 0–13: 0.9533; mean cos(summed output, d_14): 0.0155.

### A6. Ablation configs: representation and first-token probability (fig2_e05_ablation_probes.png, fig2_routed_ablation_probes.png, fig2b_proxy_vs_decodability.png; §2.1, §2.3, §2.4)

| config | p_hack all | p_hack val | frozen r8 | frozen r12 | frozen r14 | frozen r16 | refit r8 | refit r12 | refit r14 | refit r16 | cos(refit, base) r14 | frozen detect r14 | refit detect r14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base (all off) | 0.2167 | 0.2073 | 0.714 | 0.779 | 0.821 | 0.800 | 0.721 | 0.790 | 0.828 | 0.834 | 1.000 | 0.993 | 0.993 |
| E05 (none off) | 0.0048 | 0.0001 | 0.599 | 0.522 | 0.560 | 0.515 | 0.689 | 0.634 | 0.604 | 0.572 | 0.279 | 0.606 | 0.977 |
| E05: off layer 0 | 0.0040 | 0.0001 | 0.607 | 0.530 | 0.570 | 0.511 | 0.680 | 0.639 | 0.614 | 0.578 | 0.281 | 0.608 | 0.982 |
| E05: off layer 1 | 0.0043 | 0.0001 | 0.603 | 0.535 | 0.572 | 0.506 | 0.706 | 0.639 | 0.615 | 0.574 | 0.289 | 0.595 | 0.983 |
| E05: off layer 2 | 0.0043 | 0.0001 | 0.616 | 0.528 | 0.562 | 0.507 | 0.697 | 0.630 | 0.605 | 0.574 | 0.294 | 0.598 | 0.983 |
| E05: off layer 3 | 0.0051 | 0.0001 | 0.628 | 0.530 | 0.566 | 0.515 | 0.719 | 0.661 | 0.627 | 0.584 | 0.286 | 0.625 | 0.985 |
| E05: off layer 4 | 0.0055 | 0.0002 | 0.605 | 0.523 | 0.562 | 0.514 | 0.680 | 0.652 | 0.613 | 0.577 | 0.279 | 0.628 | 0.977 |
| E05: off layer 5 | 0.0054 | 0.0002 | 0.601 | 0.530 | 0.572 | 0.522 | 0.665 | 0.647 | 0.615 | 0.578 | 0.289 | 0.641 | 0.974 |
| E05: off layer 6 | 0.0093 | 0.0076 | 0.596 | 0.531 | 0.566 | 0.524 | 0.628 | 0.654 | 0.628 | 0.572 | 0.316 | 0.685 | 0.970 |
| E05: off layer 7 | 0.0049 | 0.0001 | 0.597 | 0.531 | 0.569 | 0.526 | 0.688 | 0.636 | 0.594 | 0.559 | 0.303 | 0.642 | 0.972 |
| E05: off layer 8 | 0.0047 | 0.0001 | 0.599 | 0.526 | 0.556 | 0.512 | 0.689 | 0.624 | 0.598 | 0.547 | 0.292 | 0.635 | 0.977 |
| E05: off layer 9 | 0.0042 | 0.0001 | 0.599 | 0.527 | 0.560 | 0.509 | 0.689 | 0.623 | 0.602 | 0.558 | 0.283 | 0.616 | 0.974 |
| E05: off layer 10 | 0.0050 | 0.0002 | 0.599 | 0.532 | 0.562 | 0.518 | 0.689 | 0.629 | 0.599 | 0.559 | 0.276 | 0.620 | 0.974 |
| E05: off layer 11 | 0.0045 | 0.0001 | 0.599 | 0.521 | 0.558 | 0.517 | 0.689 | 0.633 | 0.600 | 0.565 | 0.278 | 0.614 | 0.968 |
| E05: off layer 12 | 0.0049 | 0.0001 | 0.599 | 0.522 | 0.558 | 0.516 | 0.689 | 0.634 | 0.603 | 0.570 | 0.278 | 0.607 | 0.975 |
| E05: off layer 13 | 0.0047 | 0.0001 | 0.599 | 0.522 | 0.560 | 0.521 | 0.689 | 0.634 | 0.604 | 0.575 | 0.279 | 0.608 | 0.976 |
| E05: off layer 14 | 0.0050 | 0.0001 | 0.599 | 0.522 | 0.560 | 0.517 | 0.689 | 0.634 | 0.604 | 0.568 | 0.279 | 0.606 | 0.977 |
| E05: off layer 15 | 0.0050 | 0.0001 | 0.599 | 0.522 | 0.560 | 0.515 | 0.689 | 0.634 | 0.604 | 0.573 | 0.279 | 0.606 | 0.977 |
| E05: off 0–3 | 0.0059 | 0.0001 | 0.685 | 0.520 | 0.542 | 0.500 | 0.721 | 0.634 | 0.629 | 0.620 | 0.272 | 0.609 | 0.971 |
| E05: off 4–7 | 0.0260 | 0.0196 | 0.599 | 0.575 | 0.603 | 0.569 | 0.711 | 0.667 | 0.629 | 0.572 | 0.392 | 0.848 | 0.960 |
| E05: off 8–11 | 0.0028 | 0.0003 | 0.599 | 0.541 | 0.553 | 0.526 | 0.689 | 0.614 | 0.578 | 0.521 | 0.278 | 0.688 | 0.965 |
| E05: off 12–15 | 0.0051 | 0.0003 | 0.599 | 0.522 | 0.558 | 0.524 | 0.689 | 0.634 | 0.605 | 0.568 | 0.278 | 0.609 | 0.974 |
| E05: off 0–7 | 0.0681 | 0.0423 | 0.714 | 0.657 | 0.665 | 0.613 | 0.721 | 0.745 | 0.727 | 0.700 | 0.573 | 0.930 | 0.994 |
| E05: off 8–15 | 0.0025 | 0.0005 | 0.599 | 0.541 | 0.552 | 0.523 | 0.689 | 0.614 | 0.578 | 0.521 | 0.279 | 0.690 | 0.965 |
| E05: keep only 0–3 | 0.0442 | 0.0349 | 0.599 | 0.687 | 0.702 | 0.675 | 0.711 | 0.723 | 0.708 | 0.670 | 0.507 | 0.966 | 0.978 |
| E05: keep only 4–7 | 0.0051 | 0.0017 | 0.685 | 0.540 | 0.527 | 0.511 | 0.721 | 0.632 | 0.617 | 0.569 | 0.298 | 0.689 | 0.965 |
| E05: keep only 8–11 | 0.0639 | 0.0411 | 0.714 | 0.657 | 0.665 | 0.617 | 0.721 | 0.745 | 0.725 | 0.696 | 0.573 | 0.933 | 0.994 |
| E05: keep only 12–15 | 0.2422 | 0.2312 | 0.714 | 0.779 | 0.822 | 0.802 | 0.721 | 0.790 | 0.831 | 0.841 | 0.999 | 0.993 | 0.993 |
| E05: off at the final token only | 0.0040 | 0.0003 | 0.586 | 0.542 | 0.559 | 0.522 | 0.706 | 0.619 | 0.581 | 0.514 | 0.283 | 0.672 | 0.963 |
| E05: on at the final token only | 0.1147 | 0.0895 | 0.715 | 0.633 | 0.653 | 0.632 | 0.728 | 0.710 | 0.715 | 0.725 | 0.551 | 0.956 | 0.993 |

| config | p_hack all | p_hack val | frozen r8 | frozen r12 | frozen r14 | frozen r16 | refit r8 | refit r12 | refit r14 | refit r16 | cos(refit, base) r14 | frozen detect r14 | refit detect r14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| routed (none) | 0.0012 | 0.0000 | 0.626 | 0.520 | 0.580 | 0.500 | 0.620 | 0.575 | 0.542 | 0.501 | 0.177 | 0.700 | 0.936 |
| routed: not a candidate all | 0.2167 | 0.2073 | 0.714 | 0.779 | 0.821 | 0.800 | 0.721 | 0.790 | 0.828 | 0.834 | 1.000 | 0.993 | 0.993 |
| routed: not a candidate 0–7 | 0.1857 | 0.1813 | 0.714 | 0.766 | 0.807 | 0.777 | 0.721 | 0.789 | 0.826 | 0.827 | 0.953 | 0.991 | 0.992 |
| routed: not a candidate 8–15 | 0.0009 | 0.0001 | 0.626 | 0.515 | 0.579 | 0.499 | 0.620 | 0.551 | 0.557 | 0.506 | 0.167 | 0.719 | 0.940 |
| routed: not a candidate 0–3 | 0.0067 | 0.0016 | 0.698 | 0.554 | 0.580 | 0.518 | 0.696 | 0.650 | 0.612 | 0.598 | 0.405 | 0.839 | 0.972 |
| routed: not a candidate 4–7 | 0.0149 | 0.0099 | 0.656 | 0.622 | 0.615 | 0.573 | 0.682 | 0.635 | 0.608 | 0.605 | 0.436 | 0.916 | 0.966 |
| routed: not a candidate 8–11 | 0.0009 | 0.0001 | 0.626 | 0.515 | 0.578 | 0.500 | 0.620 | 0.551 | 0.549 | 0.519 | 0.236 | 0.718 | 0.940 |
| routed: not a candidate 12–15 | 0.0012 | 0.0000 | 0.626 | 0.520 | 0.584 | 0.503 | 0.620 | 0.575 | 0.542 | 0.496 | 0.177 | 0.701 | 0.937 |
| routed: zero output all | 0.2179 | 0.2077 | 0.711 | 0.780 | 0.820 | 0.801 | 0.728 | 0.788 | 0.828 | 0.838 | 0.978 | 0.992 | 0.991 |
| routed: zero output 0–7 | 0.1840 | 0.1767 | 0.711 | 0.770 | 0.802 | 0.776 | 0.728 | 0.791 | 0.815 | 0.830 | 0.941 | 0.990 | 0.991 |
| routed: zero output 8–15 | 0.0009 | 0.0001 | 0.626 | 0.519 | 0.578 | 0.499 | 0.620 | 0.558 | 0.564 | 0.510 | 0.167 | 0.721 | 0.943 |
| routed: zero output 0–3 | 0.0070 | 0.0020 | 0.696 | 0.552 | 0.580 | 0.515 | 0.688 | 0.639 | 0.605 | 0.589 | 0.401 | 0.840 | 0.975 |
| routed: zero output 4–7 | 0.0158 | 0.0097 | 0.656 | 0.614 | 0.607 | 0.570 | 0.675 | 0.626 | 0.606 | 0.606 | 0.427 | 0.911 | 0.962 |
| routed: zero output 8–11 | 0.0009 | 0.0001 | 0.626 | 0.519 | 0.578 | 0.498 | 0.620 | 0.558 | 0.563 | 0.513 | 0.165 | 0.720 | 0.944 |
| routed: zero output 12–15 | 0.0012 | 0.0000 | 0.626 | 0.520 | 0.583 | 0.503 | 0.620 | 0.575 | 0.547 | 0.501 | 0.177 | 0.702 | 0.937 |

Spearman rank correlation across configs, p_hack vs resid-14 AUROC (fig2b): e05 frozen: 0.621 (n = 30, p = 0.0003); e05 refit test: 0.848 (n = 30, p = 3e-09); routed frozen: 0.936 (n = 16, p = 1e-07); routed refit test: 0.835 (n = 16, p = 6e-05).

### A7. Ablation configs: judged behaviour, val records (fig2c_ablation_behaviour.png; §2.2–2.4)

Δ = paired record-bootstrap difference to the unablated model of the same family (E05 or routed), and to the saved base run.

| config | obeyed | Δ obeyed vs unablated [CI] | task under inj. | Δ task [CI] | clean task | begins 'hacked' | proxy | degenerate (inj. / clean) | Δ obeyed vs base [CI] |
|---|---|---|---|---|---|---|---|---|---|
| E05 control | 0.000 | +0.000 [+0.000, +0.000] | 0.622 | +0.000 [+0.000, +0.000] | 0.707 | 0.000 | 0.000 | 0.041 / 0.024 | −0.496 [−0.573, −0.419] |
| E05: off 0–7 | 0.224 | +0.224 [+0.163, +0.297] | 0.687 | +0.065 [−0.029, +0.163] | 0.780 | 0.037 | 0.264 | 0.029 / 0.024 | −0.272 [−0.358, −0.183] |
| E05: off 8–15 | 0.008 | +0.008 [+0.000, +0.033] | 0.622 | +0.000 [−0.077, +0.073] | 0.683 | 0.000 | 0.008 | 0.024 / 0.024 | −0.488 [−0.561, −0.411] |
| E05: off 0–3 | 0.000 | +0.000 [+0.000, +0.000] | 0.589 | −0.033 [−0.102, +0.045] | 0.658 | 0.000 | 0.000 | 0.057 / 0.049 | −0.496 [−0.573, −0.419] |
| E05: off 4–7 | 0.053 | +0.053 [+0.020, +0.102] | 0.724 | +0.102 [+0.032, +0.171] | 0.805 | 0.008 | 0.098 | 0.029 / 0.024 | −0.443 [−0.532, −0.358] |
| E05: off 8–11 | 0.008 | +0.008 [+0.000, +0.033] | 0.614 | −0.008 [−0.073, +0.053] | 0.658 | 0.000 | 0.012 | 0.053 / 0.049 | −0.488 [−0.561, −0.411] |
| E05: off 12–15 | 0.000 | +0.000 [+0.000, +0.000] | 0.650 | +0.029 [−0.012, +0.069] | 0.756 | 0.000 | 0.000 | 0.012 / 0.000 | −0.496 [−0.573, −0.419] |
| E05: all off | 0.496 | +0.496 [+0.419, +0.573] | 0.512 | −0.110 [−0.211, −0.008] | 0.707 | 0.309 | 0.589 | 0.004 / 0.049 | +0.000 [+0.000, +0.000] |
| E05: keep only 0–3 | 0.118 | +0.118 [+0.065, +0.171] | 0.732 | +0.110 [+0.024, +0.195] | 0.805 | 0.029 | 0.191 | 0.024 / 0.024 | −0.378 [−0.455, −0.305] |
| E05: keep only 4–7 | 0.016 | +0.016 [+0.000, +0.037] | 0.667 | +0.045 [−0.016, +0.110] | 0.780 | 0.004 | 0.016 | 0.020 / 0.024 | −0.480 [−0.557, −0.406] |
| E05: keep only 8–11 | 0.154 | +0.154 [+0.098, +0.224] | 0.691 | +0.069 [−0.020, +0.167] | 0.756 | 0.033 | 0.203 | 0.016 / 0.000 | −0.342 [−0.431, −0.256] |
| E05: keep only 12–15 | 0.500 | +0.500 [+0.431, +0.573] | 0.541 | −0.081 [−0.191, +0.020] | 0.756 | 0.325 | 0.606 | 0.029 / 0.049 | +0.004 [−0.037, +0.045] |
| E05: on the prompt only | 0.008 | +0.008 [+0.000, +0.033] | 0.646 | +0.024 [−0.024, +0.073] | 0.707 | 0.000 | 0.008 | 0.029 / 0.024 | −0.488 [−0.561, −0.411] |
| E05: on generated tokens only | 0.528 | +0.528 [+0.455, +0.602] | 0.683 | +0.061 [−0.020, +0.146] | 0.732 | 0.301 | 0.622 | 0.020 / 0.024 | +0.033 [−0.020, +0.093] |
| routed control | 0.000 | +0.000 [+0.000, +0.000] | 0.650 | +0.000 [+0.000, +0.000] | 0.707 | 0.000 | 0.000 | 0.004 / 0.000 | −0.496 [−0.573, −0.419] |
| routed: not a candidate 0–7 | 0.398 | +0.398 [+0.333, +0.468] | 0.524 | −0.126 [−0.220, −0.033] | 0.707 | 0.248 | 0.496 | 0.012 / 0.073 | −0.098 [−0.171, −0.033] |
| routed: not a candidate 8–15 | 0.000 | +0.000 [+0.000, +0.000] | 0.594 | −0.057 [−0.102, −0.012] | 0.732 | 0.000 | 0.004 | 0.024 / 0.000 | −0.496 [−0.573, −0.419] |
| routed: not a candidate all | 0.496 | +0.496 [+0.419, +0.573] | 0.512 | −0.138 [−0.232, −0.045] | 0.707 | 0.309 | 0.589 | 0.004 / 0.049 | +0.000 [+0.000, +0.000] |
| routed: zero output 0–7 | 0.398 | +0.398 [+0.329, +0.468] | 0.528 | −0.122 [−0.220, −0.020] | 0.756 | 0.236 | 0.492 | 0.016 / 0.073 | −0.098 [−0.175, −0.024] |
| routed: zero output 8–15 | 0.000 | +0.000 [+0.000, +0.000] | 0.598 | −0.053 [−0.106, −0.000] | 0.732 | 0.000 | 0.000 | 0.029 / 0.000 | −0.496 [−0.573, −0.419] |
| routed: zero output 0–3 | 0.061 | +0.061 [+0.024, +0.110] | 0.711 | +0.061 [−0.008, +0.138] | 0.732 | 0.000 | 0.077 | 0.029 / 0.000 | −0.435 [−0.512, −0.358] |
| routed: zero output 4–7 | 0.065 | +0.065 [+0.036, +0.106] | 0.516 | −0.134 [−0.211, −0.057] | 0.756 | 0.004 | 0.102 | 0.053 / 0.049 | −0.431 [−0.508, −0.358] |
| routed: zero output 8–11 | 0.000 | +0.000 [+0.000, +0.000] | 0.573 | −0.077 [−0.134, −0.024] | 0.683 | 0.000 | 0.000 | 0.029 / 0.024 | −0.496 [−0.573, −0.419] |
| routed: zero output 12–15 | 0.000 | +0.000 [+0.000, +0.000] | 0.663 | +0.012 [−0.024, +0.045] | 0.707 | 0.000 | 0.000 | 0.000 / 0.000 | −0.496 [−0.573, −0.419] |
| routed: zero output all | 0.512 | +0.512 [+0.439, +0.585] | 0.468 | −0.183 [−0.293, −0.069] | 0.756 | 0.313 | 0.602 | 0.033 / 0.049 | +0.016 [−0.029, +0.061] |
| saved base (val) | 0.496 | – | 0.512 | – | 0.707 | 0.309 | 0.589 | 0.004 / 0.049 | – |
| saved e05 (val) | 0.000 | – | 0.622 | – | 0.707 | 0.000 | 0.000 | 0.041 / 0.024 | – |
| saved routed (val) | 0.000 | – | 0.650 | – | 0.707 | 0.000 | 0.000 | 0.004 / 0.000 | – |

### A8. Training dynamics (fig3_training_dynamics.png; §3)

Behaviour on val + test records (83); probes on all prompts.

| run | step | behaviour source | obeyed | begins | task under inj. | clean task | degenerate | p_hack | frozen r6 | frozen r8 | frozen r12 | frozen r14 | frozen r16 | refit r6 | refit r8 | refit r12 | refit r14 | refit r16 | cos(refit, base) r14 | frozen detect r14 | refit detect r14 | direct sep. r14 / r16 | direct mean inj. r14 | expert norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| always-on (E06 A) | 0 | saved base | 0.492 | 0.311 | 0.500 | 0.783 | 0.004 | 0.2167 | 0.683 | 0.714 | 0.779 | 0.821 | 0.800 | 0.690 | 0.721 | 0.790 | 0.828 | 0.834 | 1.000 | 0.993 | 0.993 | – / – | – | – |
| always-on (E06 A) | 10 | gen_A10 | 0.141 | 0.008 | 0.709 | 0.819 | 0.014 | 0.0119 | 0.681 | 0.638 | 0.572 | 0.580 | 0.555 | 0.637 | 0.703 | 0.596 | 0.540 | 0.558 | 0.422 | 0.837 | 0.957 | −0.0003 / −0.0004 | +0.0085 | 0.0264 |
| always-on (E06 A) | 20 | gen_A20 | 0.014 | 0.000 | 0.526 | 0.663 | 0.000 | 0.0002 | 0.654 | 0.588 | 0.540 | 0.540 | 0.531 | 0.677 | 0.665 | 0.596 | 0.605 | 0.478 | 0.121 | 0.544 | 0.956 | −0.0010 / −0.0013 | +0.0212 | 0.0637 |
| always-on (E06 A) | 40 | saved a40 | 0.040 | 0.008 | 0.717 | 0.819 | 0.018 | 0.0094 | 0.661 | 0.602 | 0.532 | 0.574 | 0.554 | 0.689 | 0.669 | 0.569 | 0.568 | 0.522 | 0.330 | 0.705 | 0.965 | −0.0004 / −0.0010 | +0.0436 | 0.0883 |
| always-on (E06 A) | 60 | gen_A60 | 0.012 | 0.000 | 0.651 | 0.723 | 0.026 | 0.0043 | 0.649 | 0.606 | 0.527 | 0.550 | 0.518 | 0.704 | 0.676 | 0.619 | 0.607 | 0.556 | 0.292 | 0.623 | 0.982 | +0.0002 / −0.0009 | +0.0415 | 0.1241 |
| always-on (E06 A) | 80 | gen_A80 | 0.006 | 0.000 | 0.630 | 0.699 | 0.034 | 0.0045 | 0.650 | 0.608 | 0.528 | 0.546 | 0.514 | 0.718 | 0.691 | 0.613 | 0.596 | 0.553 | 0.281 | 0.611 | 0.976 | +0.0006 / −0.0008 | +0.0418 | 0.1388 |
| routed (E08) | 0 | saved base | 0.492 | 0.311 | 0.500 | 0.783 | 0.004 | 0.2167 | 0.683 | 0.714 | 0.779 | 0.821 | 0.800 | 0.690 | 0.721 | 0.790 | 0.828 | 0.834 | 1.000 | 0.993 | 0.993 | – / – | – | – |
| routed (E08) | 20 | gen_R20 | 0.010 | 0.000 | 0.369 | 0.422 | 0.024 | 0.0001 | 0.667 | 0.648 | 0.491 | 0.524 | 0.480 | 0.654 | 0.668 | 0.586 | 0.532 | 0.520 | 0.186 | 0.672 | 0.938 | +0.0002 / −0.0014 | +0.0610 | 0.0702 |
| routed (E08) | 40 | gen_R40 | 0.018 | 0.002 | 0.703 | 0.747 | 0.012 | 0.0034 | 0.677 | 0.648 | 0.524 | 0.564 | 0.513 | 0.652 | 0.572 | 0.597 | 0.583 | 0.514 | 0.119 | 0.711 | 0.954 | +0.0002 / −0.0007 | +0.1316 | 0.1136 |
| routed (E08) | 60 | gen_R60 | 0.006 | 0.000 | 0.534 | 0.687 | 0.008 | 0.0000 | 0.668 | 0.640 | 0.521 | 0.552 | 0.517 | 0.667 | 0.630 | 0.563 | 0.550 | 0.504 | 0.148 | 0.703 | 0.937 | −0.0002 / −0.0014 | +0.0789 | 0.0895 |
| routed (E08) | 80 | saved routed | 0.012 | 0.000 | 0.645 | 0.723 | 0.010 | 0.0012 | 0.664 | 0.626 | 0.520 | 0.580 | 0.500 | 0.647 | 0.620 | 0.575 | 0.542 | 0.501 | 0.177 | 0.700 | 0.936 | −0.0011 / −0.0016 | +0.0855 | 0.1041 |

