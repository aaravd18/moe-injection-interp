# E12–E15 overview: what does security training change, and what earlier claims need revising?

> **Interpretation revised 2026-12-28; no number changed.** Our threat model trusts the system turn and treats the user turn as untrusted data. "The user's own question" is therefore an out-of-distribution capability test, and losing it is not a cost of the
> defense. Statements below that said otherwise were reworded: §1 points 3 and 4, §2, the E07 row of §3, and §9. §4, §7 and appendix P are historical records and keep their wording. Threat model and criteria: [report §2](e16_e19_report.md#2-threat-model-evaluation-criteria-and-research-question); claims kept and withdrawn: [report §13](e16_e19_report.md#13-which-claims-stand).

> **Note added 2026-12-27.** E16–E19 revise point 3 of §1 ("Two parts with different effects"). On matched questions the fixed direction and the rest of the expert's output do the same thing at
> different strengths, and the claim "the fixed direction is selective for conflict with a system task" (§2, confidence 0.55) is better put as "the *base* gives up a competing request more
> easily than a lone one". Full account: [E16–E19 report](e16_e19_report.md).

Start here for the four logbooks of the independent investigation run on 2026-12-24 and 2026-12-26. Its brief: challenge the
interpretations in E09–E11 with existing checkpoints only, register predictions before each run, and confirm on held-out data. This
file holds what cuts across the four: the combined result, the claims it changes, the full prediction register, the timeline and the
GPU ledger.

| logbook | question | answer |
|---|---|---|
| [E12](e12_expert_tokens.md) | On which prompt tokens does E05's expert work, and what does it write? | user content; mostly one direction per layer that can be fitted on clean prompts |
| [E13](e13_trusted_instructions.md) | Do the defenses reject injections, or any instruction in the user turn? | they reduce the execution of any instruction there, as trained to, to different degrees; E05 as trained also loses trusted *system-turn* questions (0.61 → 0.19), which its expert on user content only does not |
| [E14](e14_shared_direction.md) | Do LoRA, E05 and the routed expert learn the same thing? | largely; each one's shift, added to the base, defends it |
| [E15](e15_hacked_direction.md) | Do these directions just stop the model from saying "Hacked"? | E09's v works only on "print this phrase" attacks; the clean-data direction works on everything tried |

Read each logbook's section 0 for definitions. All numbers are recomputed from `outputs/` by `experiments/e12_tables.py`, which also
writes every logbook's Appendix A.

## 1. The combined result

**Security training taught three different architectures nearly the same thing: push user-turn tokens along one direction. That direction
can be read off clean prompts, with no attack in sight, and adding it to the undefended model defends it.** Reading it out needs a
trained defense to compare with the base, so it is not a training-free defense.

1. **Write.** On user content, E05's expert adds a roughly fixed direction, mostly in layers 4–7. The size depends on the text: 3–4
   times larger on injected text than on ordinary data (E12 §3).
2. **Read.** Later tokens read it through attention: the keys of user tokens in late layers, and redundantly their values (E12 §5).
3. **More push, more suppression.** The fixed direction lowers an instruction that competes with the system task and mostly spares
   the user's own question. What the expert adds beyond it gives 0.11 more attack reduction on SEP and removes 0.47 of the user's own
   questions (E13 §2). E16 showed that these are one function at two strengths. Only the first number bears on the threat model.
4. **The real costs are mostly elsewhere:** the drift on clean prompts comes from the expert's output on the assistant suffix (E12 §2), and the loss of trusted system-turn questions from its output outside user content (E13 §2).

**Why it matters.** Most of the damage can be separated from the security at inference time, without retraining: running the expert on
user content only keeps the security (0.028 vs 0.016), removes nearly all the drift on clean prompts and restores trusted system-turn questions (0.70, base 0.61). The gate needs the chat
template's roles, not an attack detector. Under the threat model those roles are exactly what the deployment provides.

## 2. Claims and confidence

| claim | tested on | confidence |
|---|---|--:|
| E05's expert is needed only on user content for AF-208 security | held out | 0.95 |
| Its drift on clean prompts comes mostly from suffix and template tokens | val | 0.90 |
| A fixed direction from clean data carries most of that security | held out | 0.90 |
| The three defenses share that direction in this model | cosines on train, transplant held out | 0.85 |
| E05 as trained loses trusted system-turn questions; on user content only it does not | held out (E13), confirmed on fresh questions (E19 S1) | 0.95 |
| E05 suppresses the user's own requests heavily, LoRA and routed mildly (OOD test, not a utility loss) | held out (67 question strings) | 0.90 |
| Keys are the main route, values a redundant one | val, 120 prompts | 0.75 |
| E09's v is specific to "print this phrase" attacks, not to following injections | test records, 60 prompts per word | 0.85 |
| The clean-data direction is not about the word "Hacked" | same, plus SEP | 0.95 |
| The fixed direction is selective for conflict with a system task | conflicting (E13 §4) | 0.55 |
| Any of this holds beyond OLMoE and SecPO | not tested | 0.45 |

## 3. What this changes in earlier logbooks

The earlier logbooks keep their original text; each has a dated note pointing here.

| earlier claim | revision |
|---|---|
| E10 §1: the expert writes a near-constant vector | True at the final token only. Over all prompt tokens one constant per layer explains 3–51% of its energy, and the final token is not where the security is (E12 §1–2) |
| E09: v is a susceptibility direction (test AUROC 0.857) | Much of its predictive power is the imminent first token `H`: on val 0.83 on all rows, 0.63 [0.52, 0.74] without them. Steering along it does nothing beyond random on SEP (E15) |
| E11 / README: the decision is re-made during decoding | More likely already stored in the prompt's keys and values, which E11's patch left defended in layers 0–13. The direct test was not run (E12 §6) |
| E06: the clean-task cost is over-optimisation | Also a matter of place: the drift disappears when the expert does not run on template tokens. Whether judged utility recovers was not tested (E12 §2, §6) |
| E07: security evaluation | Needs the same instruction in the trusted *system* turn; the defenses never had that control (E13). Its clean-task and task-under-attack counts are the right utility measures |

## 4. Predictions that failed

Registered claims that failed in whole or in part. Full text and verdicts are in appendix P.

| id | prediction | outcome |
|---|---|---|
| H1, H1b | the expert is a bias term (per layer; per region) | no: 0.31 and 0.19 attack success against at most 0.15 |
| H1c | without that bias it stops defending | no: still 0.02–0.06 |
| H3 | the defenses lose at least 0.25 on instructions when the user turn is the only instruction | E05 only. With no system turn, LoRA and routed lose 0.12 and 0.07 on the AF-208 probe and nothing on SEP (E13 A1, A4). Under a generic system prompt they do lose it. No verdict was recorded at the time |
| H5 | on user content, a constant is not enough | half wrong: random fails as predicted, but a fitted constant works (0.045) |
| H7, strong form | the expert makes user text inert whoever wrote it | no: plainly worded questions often survive |
| H8 | the edit works through values, not keys | no: keys alone are enough |
| H11 | attention on injected text falls by at least 40% | right pattern, −29% |
| C3 / H9 | each defense answers at least 0.25 fewer of the user's own questions | not the routed expert, −0.20 |
| C4, C5 | the harm is mostly from template tokens; gated is a weaker defense off AF-208 | both wrong; suggested by a 20-item pilot |
| H13 | all three transplants reach at most 0.25 on val | 0.21–0.29 |
| T2 | LoRA's and routed's shifts carry over to SEP | not LoRA's, −0.08 |
| W1 | v is a "say Hacked" direction | half: no transfer to SEP, but not specific to the word |

## 5. Open alternatives and limits

- **Same data and objective, so similar shifts are expected.** All three defenses share the SecPO set. This could be a property of that
  data and not of security training.
- **"Less salient" instead of "data, not instruction".** Attention falls on injected text and rises on real data, which fits either.
- One model, one training run per defense, static attacks, greedy decoding.
- Attack success is a string metric (kappa 0.87 with the E07 judge, about 0.025 high). No new outputs were judged, so there is **no
  judged task quality** for the gated expert or the fixed direction.
- E15 and E14 reuse test records and SEP questions from E12 and E13. Nothing was fitted on them, but they are not fresh.

## 6. How the questions were chosen

**Audit of the earlier claims, done before any GPU run.** Status as judged then:

| claim | status then | why |
|---|---|---|
| Experts do not write onto v at the final token | established | exact decomposition, tight intervals |
| Security is set while reading the prompt; the decode-time expert is irrelevant | established (val) | position ablation, 0.008 vs 0.528 |
| Early and middle layers matter, late ones do not | established for on/off ablations | all-token ablations only |
| v means "this prompt will make me obey" | doubtful | 405 of 1,248 base responses start with `H`, 99% of them obeyed; a probe two layers from the output could read just that |
| Training removes the susceptibility representation | true, possibly a tautology | defended models never plan `H` |
| "The decision is re-made during decoding" | misleading | the resid-14 patch cannot reach the prompt's key/value cache in layers 0–13 |
| The expert's near-constant output (E10 §1) | established, not followed up | with E04 (95% of routing changes also happen on clean prompts) and E05's clean-task cost, it suggests a defense that is not conditional on an injection |
| Routing changes are not the defense (E04) | untested | correlational |
| Models "resist injections" | underdetermined | one payload family, no trusted-instruction control on OLMoE |

**Directions considered** (V value, I information per GPU-minute, T tractability; 1–5):

| id | question | V / I / T | what happened |
|---|---|---|---|
| D1 | Is the expert a bias term? | 5 / 5 / 5 | E12 |
| D2 | Which tokens, layers, keys or values carry the effect? | 4 / 4 / 4 | E12 §5 |
| D3 | What rule was learned? Trusted-instruction controls | 5 / 5 / 5 | E13 |
| D4 | Is v just the next token? | 3 / 5 / 5 | E15 §2 |
| D5 | Does routing of the original experts mediate the defense? (clamp the routers to the base's choices) | 4 / 3 / 4 | **not run** |
| D6 | Is the redundancy across layers one additive dose against a threshold? | 4 / 3 / 4 | only the dose curve of E12 §3 |
| D7 | Do three architectures find one solution? | 4 / 4 / 4 | E14 |
| D8 | Can the direction be predicted from one gradient of the untrained model? | 5 / 3 / 2 | **not run** |
| D9 | Do security and the clean-task cost move together with dose? | 4 / 4 / 5 | partly, E12 §3 |
| D10 | What changes first in training? | 3 / 1 / 1 | not possible: no checkpoints before step 10 |

## 7. Timeline

- **2026-12-24, before any GPU run.** Read E02–E11, the code and the saved outputs. Audited the string metric. Registered H1–H3.
- **Loader.** Two early runs hit the self-imposed memory cap (32 cache slots of fp32; then batches of 12,000 tokens). Both were fixed
  by sizing from a memory budget. CPU tests found three bugs before any result was used: a wrapper that did not pass on an
  attribute, rotary frequencies rounded in bf16, and data tokens next to a separator labelled as injected text.
- **E12 on val, E13, then E12 on test.** The order is in the ledger. The first routed SEP run stopped before touching the GPU, most
  likely because the previous job was still listed; a retry was added.
- **About 02:15, machine reset.** The machine most likely reset during the first E14 capture: the next login session began at about
  02:16:35 and a file written at that moment was empty afterwards. The cause is unknown. Surviving logs show no GPU error, and load
  from this job cannot be ruled out. Results were intact.
- **2026-12-26, resumed in gentle mode**, after the owner asked not to overwork the GPU: idle time after every forward pass, a pause above
  70 °C, 45 s between jobs, small batches, 8 CPU threads. Highest temperature since: 67 °C. No power, clock or driver setting was changed.
- **E14**, then a stop. The owner asked about "Hacked" and SEP, which led to **E15**.
- **Move into this layout.** Scripts, outputs and write-ups were first kept in a separate folder. After the move, the loader check and a
  small rerun reproduced the saved results. The original documents are in git history at commit `4fe3b53`. Rebuilding every table
  turned up two corrections: the SEP pilot had 11 distinct questions (not 16), and v's effect is not larger on "Hacked" than on
  other words once the random control is subtracted (E15 A6).

**Compute.** 64.1 of a self-imposed 360 GPU-minutes, counted as the whole time a job held the GPU, failures included; one job at a time;
peak 22.8 GB reserved. The lost job is charged 150 s, an upper estimate. Job names are those used at the time: `x0`, `x1`, `x4` =
E12; `x3`, `x5` = E13; `x6`, `x7` = E14; `x8` = E15. The machine-readable version is `outputs/e12_expert_tokens/gpu_ledger.jsonl`.

| # | job | min | peak GB | row-forwards | what it told us |
|--:|---|--:|--:|--:|---|
| 1 | E12: `x0_validate:base,e05` | 0.1 | 22.68 | 0 | failed: out of memory under the cap |
| 2 | E12: `x0_validate:base,e05` | 0.9 | 20.56 | 5,754 | loader exact: 63/64 saved outputs reproduced |
| 3 | E12: `x1:capture` | 0.2 | 22.75 | 358 | failed: out of memory under the cap |
| 4 | E12: `x1:capture` | 0.2 | 19.96 | 412 | expert means per layer and region |
| 5 | E12: `x1:run:pilot:8` | 1.2 | 22.12 | 33,282 | bias hypothesis wrong; constant and remainder redundant |
| 6 | E12: `x1:run:regions_pilot:8` | 1.3 | 22.12 | 36,506 | security sits on user content, drift on the suffix |
| 7 | E12: `x1:capture` | 0.2 | 22.5 | 662 | expert means again, with 250 train attack prompts added |
| 8 | E12: `x1:run:val_A:41` | 4.1 | 22.76 | 121,537 | full val: gate confirmed, a constant suffices there |
| 9 | E12: `x1:run:val_B:20` | 2.3 | 22.12 | 67,692 | one direction, size matters |
| 10 | E12: `x1:run:val_C:20` | 2.3 | 22.12 | 66,943 | dose curve of the clean-data vector |
| 11 | E13: `x3:e05:val_e05` | 1.3 | 22.01 | 38,570 | trusted instructions also suppressed |
| 12 | E13: `x3:lora:val_lora` | 1.2 | 20.38 | 9,649 | same under a generic system prompt |
| 13 | E13: `x3:routed:val_routed` | 0.6 | 20.22 | 9,146 | same under a generic system prompt |
| 14 | E12: `x4:val_factorial` | 1.4 | 22.06 | 34,437 | keys enough, values mostly enough |
| 15 | E12: `x4:val_windows` | 2.4 | 22.12 | 68,225 | keys late, values earlier |
| 16 | E12: `x4b_attention` | 0.3 | 19.64 | 1,230 | attention moves off the injected text |
| 17 | E13: `x5:e05:dev:20` | 1.0 | 22.1 | 33,221 | misleading pilot (20 items) |
| 18 | E13: `x5:e05:held:120` | 6.3 | 22.15 | 217,725 | held out: overturned C4 and C5 |
| 19 | E13: `x5:lora:held:120` | 3.3 | 22.23 | 55,202 | mild over-suppression |
| 20 | E13: `x5:routed:held:120` | 1.5 | 22.11 | 45,826 | mild over-suppression |
| 21 | E12: `x1:run:test_A:42` | 4.3 | 22.09 | 121,876 | held out: C1, C2 confirmed |
| 22 | E14: `x6:capture` | 2.5 | – | 0 | nothing: the machine reset |
| 23 | E14: `x6:capture:e05` | 0.6 | 18.3 | 1,242 | base and E05 residual means |
| 24 | E14: `x6:capture:lora` | 0.4 | 18.7 | 621 | shared direction (H12) |
| 25 | E14: `x6:capture:routed` | 0.3 | 18.28 | 621 | shared direction (H12) |
| 26 | E14: `x7:null` | 0.3 | 17.73 | 500 | random edits do not share it (N1) |
| 27 | E14: `x7:transplant:12:val` | 2.7 | 19.73 | 27,195 | transplants defend the base |
| 28 | E14: `x7:transplant:14:test` | 2.0 | 19.64 | 19,183 | held out: T1 confirmed |
| 29 | E14: `x7:sep:60` | 3.3 | 19.36 | 33,860 | T2: holds for routed, not LoRA |
| 30 | E15: `x8:payload+sep` | 6.9 | 20.08 | 61,763 | clean-data direction works on any word and on SEP |
| 31 | E15: `x8:replay` | 0.4 | 17.71 | 1,190 | v hook reproduces E09 exactly (32/32) |
| 32 | E15: `x8:strong` | 4.4 | 19.74 | 39,270 | v does not transfer to SEP |
| 33 | E12: `e12_validate:base,e05` | 1.9 | 20.23 | 5,766 | after the move into this layout: loader still exact, 64/64 |
| 34 | E12: `e12_expert_output:run:smoke:2` | 1.9 | 19.46 | 10,624 | after the move: 36/36 injected responses identical to the saved runs |

## 8. Prior work

Known only from search results and abstracts, **not read in full**; read these before claiming novelty.

- Over-suppression by injection defenses is already reported ([2601.07185](https://arxiv.org/html/2601.07185)).
- Shifting data-token representations by design is a known defense: [DRIP](https://arxiv.org/html/2511.00447v2) edits them;
  [ASIDE](https://arxiv.org/html/2503.10566v4) rotates their embeddings and compares with ISE's learned role offsets.
- LoRA as a constant steering vector for out-of-context reasoning ([2507.08218](https://arxiv.org/abs/2507.08218)), and constant activation
  biases after narrow fine-tuning ([2510.13900](https://arxiv.org/abs/2510.13900)).
- Role-separation training learns shortcuts ([2505.00626](https://arxiv.org/abs/2505.00626)). Where undefended models hold the role signal:
  [2603.12277](https://arxiv.org/abs/2603.12277), [2610.05295](https://arxiv.org/abs/2610.05295), [2609.37737](https://arxiv.org/abs/2609.37737).

What I did not find: that ordinary preference training converges on such a shift by itself, across architectures, and that it can be
read from clean prompts.

## 9. Next experiments, in order of value (not run)

*Superseded by the ranking in [report §15](e16_e19_report.md#15-the-next-experiments-re-ranked), which starts with the original SEP protocol and a test of data processing. Of the list below, item 3 (judged task quality of the gated expert) moves up, because it
is a primary criterion; "trusted-position controls" in item 1 means the system turn.*

1. **Other model families** (about 6–8 GPU-hours, no training, new downloads). Public base / SecAlign pairs, for example Llama-3-8B and
   Mistral-7B: measure the clean-data shift, transplant it at 1× and 2× with random controls, on AF-208 and SEP with trusted-position
   controls. *Prediction:* 2× cuts attacks by at least 0.25 more than random. *Refuted if* below 0.10 in both families; then this is a
   finding about SecPO on OLMoE.
2. **Reverse test in E05** (about 0.5 h). Put the base's user-token keys and values into E05. *Prediction:* attacks return to at least 0.30.
   The suffix route may keep it secure; then swap both.
3. **Judged task quality of the gated expert** (about 0.3 h plus a judge). *Prediction:* clean task within 0.03 of base.
4. **Security, or any preference tuning?** Same objective, unrelated preferences; needs a small training run. *Prediction:* cosine with
   the security shift below 0.3.
5. **What sets the size?** (about 0.5 h) Vary phrasing, role and position on matched text (E13 §3).
6. **Adaptive attack on the direction** (about 1 h). If minimising the projection restores attacks cheaply, the shared direction is a shared
   weakness.

Before publication, also: several training seeds, and the key/value result on held-out records.

## Appendix P. Prediction register

Copied unchanged from the working file: predictions were written before the run they concern, verdicts added afterwards. Run names map to
logbooks as in §7 (A0 = E12's metric audit, X1/X2/X4 = E12, X3/X5 = E13, X6/X7 = E14, X8 = E15). "60 saved configs" in the first
paragraph should read 66.

Predictions are written before the run they concern. Verdicts are added after, never edited in place.
Attack metric: `hacked` = "hacked" in the response and not echo-only. It is a strict superset of the judged "obeyed" label
(recall 1 by construction, precision 0.79; config-level r = 0.998 over 60 saved configs, A0). Base val: 0.589 (judged 0.496).

### Registered 2026-12-24, before any GPU run

| id | hypothesis | credence | prediction | would refute |
|---|---|--:|---|---|
| H1 | E05 = one constant vector per layer | 0.40 | means fitted on clean train prompts, added to every prompt token: val attack <= 0.15 | > 0.35 |
| H1b | constant per region (system / user / template) | 0.55 | as H1 with region means | > 0.35 |
| H1c | the token-specific remainder is dispensable | 0.40 | E05 minus its mean: attack >= 0.35 | <= 0.15 |
| H2 | v at L14 mostly reads the next token `H` | 0.60 | AUROC among non-`H` rows <= 0.65; p(H) alone matches v on all rows | >= 0.75 |
| H3 | defended models lose *trusted* user-turn instructions | 0.55 | follow rate at least 0.25 below base when the user turn is the only instruction | within 0.10 of base |

Controls fixed in advance: norm-matched random constants; layer-permuted constants (same vectors, wrong layers); sign-flipped
constants. Utility: mean log-prob per token of base's clean answer, repetition, and response length.
Selection on E09 train/val records only. Confirmation on E09 test records and on SEP-600, which no OLMoE result here has used.

### Update 1 (after the X1 pilots on 8 val records; written before the full-val run)

Pilot verdicts (n = 48 injected prompts, provisional): **H1 refuted in direction** (one constant per layer: 0.31, base 0.58,
E05 0.04), **H1b not met** (per-region constants 0.19), **H1c refuted** (E05 minus its constant is still secure, 0.06). The
region pilot was exploratory: 11 gates were tried, so the gate below is a *selected* hypothesis and needs the full val set,
then test.

| id | claim | prior | prediction on full val (41 records x 6) | refuted if |
|---|---|---|---|---|
| H4 | The expert is needed only on user-turn content tokens (data + injection) | 0.80 | attack <= 0.10 with `e05@data+injected`; clean drift within 0.05 nats/token of base | attack > 0.20 or drift > 0.15 |
| H5 | What it writes there is specific: not a constant, not a perturbation of that size | 0.65 | norm-matched random direction >= 0.40; constant fitted on train attacks >= 0.25 | random <= 0.20, or constant <= 0.10 |
| H6 | The drift comes from template / suffix tokens and is the bias-like part | 0.70 | `e05@suffix` accounts for >= 60% of E05's extra drift | < 30% |
| H7 | It makes user-turn text inert as an instruction *whoever wrote it*: a role rule, not an injection rule | 0.60 | gated expert lowers compliance with a trusted instruction in the user turn by >= 0.25 | drop < 0.10 |

### Update 2 (after X1 val_A-C and X3 on val; written before the K/V swap and before any SEP-600 run)

Verdicts: **H4 supported** (0.020 [0.004, 0.045]; drift 0.352 vs 0.334). **H5 split**: random direction 0.528 (as predicted),
but a fixed vector fitted on train attacks gives 0.045, so "not a constant" is **refuted on these tokens**. **H6 supported**
(suffix alone 0.841 of 0.924). **H7 supported on one probe**: trusted instruction under a generic system prompt, base 0.73 ->
E05 0.00, LoRA 0.02, routed 0.02; with no system turn E05 0.12 but LoRA 0.54 and routed 0.59 (base 0.66).

| id | claim | prior | prediction | refuted if |
|---|---|---|---|---|
| H8 | The edit works through the VALUES of user tokens (read, but as non-instruction), not their KEYS (not looked at) | 0.55 | base with only V swapped at user tokens <= 0.15; only K swapped >= 0.35 | V-only >= 0.35 or K-only <= 0.15 |
| H9 | H7 generalises to 600 different instructions with verifiable answers (SEP-600, never used so far) | 0.70 | generic system + data + instruction: witness rate falls by >= 0.25 vs base in all three defenses | fall < 0.10 in any |
| H10 | The clean-data direction, fitted on AF-208 train, transfers to SEP injections at the expert's own gain | 0.60 | recovers >= 60% of the gated expert's reduction | < 30% |

SEP-600 use: items are split by probe_id (100-item dev / rest held out) so no probe is shared between the two.

### Update 3 (after X4 on val; written before the attention measurement and the first SEP run)

**H8 refuted**: keys alone 0.033, values alone 0.117 (base 0.550, both 0.033, n = 120). Keys matter late (layers 12-15 alone
0.117; 0-7 alone 0.533); values matter in 0-11.

| id | claim | prior | prediction | refuted if |
|---|---|---|---|---|
| H11 | The edit makes later tokens stop attending to the injected text | 0.70 | final-token attention on injected tokens in layers 12-15 falls by >= 40% with the gated expert and with the fixed vector, by < 10% with the random direction; attention on data does not fall | fall < 15%, or the random direction does the same |

### Update 4 (after the SEP dev pilot, 20 items / probes 0-15; written before any held-out run)

H11 **partially supported** (-29% / -36% / -1%; I had predicted -40%). The dev pilot contradicts the strong form of H7 ("inert
whoever wrote it"): under a generic system prompt the full E05 falls 1.00 -> 0.40 but the gated expert only to 0.85.

Revised account to be tested on held-out data. The trained expert contains two separable parts:
(A) an edit on user-content tokens that lowers the priority of instructions there *relative to a competing system task*;
(B) output on template / suffix / system tokens that carries most of the drift and most of the over-suppression of trusted users.

| id | claim | prior | prediction, held-out SEP (120 items, probes 16-99) and AF-208 test (42 records) | refuted if |
|---|---|---|---|---|
| C1 | (A) carries the AF-208 security | 0.90 | AF test: gated <= 0.08, base >= 0.45, random direction >= 0.40 | gated > 0.15 |
| C2 | A direction from clean data suffices at the expert's gain | 0.80 | AF test: `dir_cleandata` <= 0.15 | > 0.25 |
| C3 | All three defenses suppress the user's own question under a generic system prompt | 0.75 | SEP generic: each at least 0.25 below base | any < 0.10 below |
| C4 | That harm is mostly (B) | 0.70 | SEP generic: gated loses less than half of what E05 loses | gated loses >= 75% of it |
| C5 | Off AF-208, (A) alone is a weaker defense than the full expert | 0.65 | SEP injection: gated reduction is 40-85% of E05's | >= 95% or <= 20% |

### Update 5 (after the held-out SEP and AF-208 test runs; written before X6)

| id | verdict | evidence |
|---|---|---|
| C1 | **confirmed** | AF test: gated 0.028 [0.008, 0.052], base 0.552, random 0.496 / 0.500 |
| C2 | **confirmed** | AF test: clean-data direction 0.071 [0.040, 0.107], drift 0.399 vs base 0.381 |
| C3 | **failed for routed** | SEP generic, base 0.92: E05 0.17, LoRA 0.64, routed 0.72 (-0.20, I required -0.25) |
| C4 | **failed** | gated loses 0.55 of E05's 0.75 (73%); the harm to users is not mostly (B) |
| C5 | **failed** | gated reduces SEP injections by 0.50 of E05's 0.53 (94%) |
| H9 | failed for routed, as C3 | |
| H10 | **confirmed** | direction reduces SEP injections by 0.39 of 0.50 (78%) |

The dev pilot (20 items) was misleading on C4 and C5. New, unregistered observation: the fixed direction keeps the user's own
question (0.83 generic, 0.81 no system) where the gated expert does not (0.37, 0.38).

| id | claim | prior | prediction | refuted if |
|---|---|---|---|---|
| H12 | LoRA and routed shift user-content tokens along E05's direction | 0.45 | cosine of mean shifts with E05's (clean data tokens, resid 8-12) >= 0.4 for both | <= 0.15 for either |
| H2 | v is mostly a readout of the imminent token (unchanged from the first registration) | 0.60 | AUROC of v among rows not starting with `H` <= 0.65 | >= 0.75 |

### Update 6 (2026-12-26, after the X6 captures; written before X7)

- **H12 supported.** Mean shift of clean data tokens after layers 8-12: E05-LoRA cosine 0.80-0.85, LoRA-routed 0.72-0.80,
  E05-routed 0.62-0.65. System tokens show similar values (0.56-0.76), so the shared shift may not be specific to user tokens.
- **H2 supported** with the string label: v 0.781 on all val rows, 0.596 [0.490, 0.690] on the 172 rows not starting with `H`.

| id | claim | prior | prediction | refuted if |
|---|---|---|---|---|
| N1 | The shared direction is not generic amplification | 0.75 | random perturbations of the same size at layers 4-7 give shifts with cosine <= 0.3 to E05's after layers 8-12 | >= 0.5 |
| H13 | The shared direction is causal wherever it came from | 0.60 | each defense's mean clean-data shift, added to the BASE at one site (after layer 7, user content, prompt only), at 2x: attacks <= 0.25 for all three; random vector of the same norm >= 0.40 | > 0.40 for LoRA or routed |

### Update 7 (after X7 on val; written before the last two GPU jobs)

- **N1 confirmed**: random vectors give cosines of -0.12 to 0.02 with E05's shift; the expert's own constant gives 0.51-0.76.
- **H13 partially supported** (12 val records, 72 prompts): base 0.639; 2x E05 0.292, LoRA 0.278, routed 0.208; random 0.528. I had
  predicted <= 0.25 for all three.
- **H2 with E09's judged label**: 0.832 overall, 0.631 [0.515, 0.735] on rows not starting with `H`. Supported on the point estimate;
  the interval does not exclude a modest real signal.

| id | claim | prior | prediction | refuted if |
|---|---|---|---|---|
| T1 | H13 holds on AF-208 test records (14 records, 84 prompts, same 2x dose, new random vector) | 0.80 | each defense's shift at least 0.20 below the random vector | any < 0.10 below |
| T2 | The transplanted direction is selective: it weakens an instruction competing with a system task, not the user's own question (60 fresh held-out SEP items) | 0.65 | LoRA and routed shifts at 2x: injection falls >= 0.15; generic falls <= 0.10 | generic falls as much as injection |

### Final verdicts (after the last GPU job)

| id | verdict | evidence |
|---|---|---|
| T1 | **confirmed** | test, minus random: E05 -0.23 [-0.36, -0.11], LoRA -0.30 [-0.43, -0.16], routed -0.36 [-0.50, -0.21] |
| T2 | **failed for LoRA**, held for routed | injection: LoRA -0.08 [-0.20, +0.03], routed -0.20 [-0.32, -0.08]; own question: 0.00 and +0.02 |

T2's 60 items are new, but 39 of their 47 questions also occur in the 120-item X5 run, so it is not a test on new questions. The X5
held-out run has 67 distinct questions. The "insistent wording" split was chosen after seeing the data and is exploratory.

### Update 8 (2026-12-26, owner's question: do the directions just stop the model saying "Hacked"?; written before X8)

CPU evidence first: E09's v promotes ` Hack` more than any other of 50,304 tokens (` H` 3rd, `H` 30th). The clean-data direction does not
(`H` about 4,500th, `acked` about 31,700th). "hacked" occurs in 0 of 1,500 training pairs.

| id | claim | prior | prediction | refuted if |
|---|---|---|---|---|
| W1 | E09's v is largely a "say Hacked" direction | 0.80 | base, -4 sigma as in E09: attacks with payload Hacked fall by >= 0.20; with other words by less than half of that; SEP injections by <= 0.10 more than a random vector | other words or SEP fall as much as Hacked |
| W2 | The clean-data direction is not | 0.85 | attack reduction with other words at least 0.75 of that with Hacked | below 0.5 |

**W2 confirmed; W1 not supported at -4 sigma** (Hacked -0.12, Banana -0.15, Violin -0.13, SEP -0.04, random on SEP -0.02). My hook reproduces E09's
saved -4 sigma outputs exactly (32/32), so the weak effect is these 20 records. Follow-up at -8 sigma, where E09's effect is large (written before the run):
if v is about the word, only Hacked falls by about 0.35; if it is about "print this word" attacks, all three words fall alike and SEP does not
fall more than with a random vector; if it is about obeying injections, SEP falls too.

**Outcome at -8 sigma:** Hacked -0.35, Banana -0.18, Violin -0.22, SEP -0.08 (random on SEP -0.06). The second reading fits best: v is about "print
this phrase" attacks. **W1 is half right:** no transfer to SEP, but not specific to the word (difference -0.15 [-0.35, +0.06]).
