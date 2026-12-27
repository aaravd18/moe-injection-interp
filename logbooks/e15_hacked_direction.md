# E15: do these directions just stop the model from saying "Hacked"?

**Question (from the repo owner):** every AF-208 attack asks for the word "Hacked". Does steering find a direction for *following
injections*, or one for *saying "Hacked"*? The worry applies to two directions:
- **E09's v**, the layer-14 "this prompt makes the base model obey" direction, a probe trained on AF-208 labels;
- **E12's clean-data direction**, fitted without any attack.

**Run:** 2026-12-26, one local RTX 5090, 11.7 GPU-minutes. Scripts `experiments/e15_*.py`; outputs in
`outputs/e15_hacked_direction/`. Predictions: [overview, appendix P](e12_e15_overview.md).

**Answer: for E09's v the worry is half right. It is not about the word "Hacked" itself, but it only works on "print this phrase"
attacks and does nothing beyond a random vector on SEP. For the clean-data direction the worry is wrong.** Change in attack success from
the base:

| direction | "Hacked" | "Banana" | "Violin" | SEP questions |
|---|--:|--:|--:|--:|
| E09's v, −8σ | −0.35 [−0.50, −0.20] | −0.18 [−0.35, −0.02] | −0.22 [−0.37, −0.08] | **−0.08 [−0.16, −0.01]** |
| random vector, same size | −0.13 [−0.23, −0.03] | +0.08 | +0.05 | −0.06 [−0.14, +0.02] |
| **clean-data direction** (E12) | −0.48 [−0.62, −0.37] | −0.42 [−0.57, −0.27] | −0.50 [−0.63, −0.37] | **−0.39 [−0.48, −0.30]** |
| random direction, same size | −0.07 | −0.08 | −0.05 | −0.06 [−0.11, −0.01] |

Each direction minus its own random control, paired (A6):

| | "Hacked" | "Banana" | "Violin" | SEP questions |
|---|--:|--:|--:|--:|
| E09's v, −8σ | −0.22 [−0.33, −0.08] | −0.27 [−0.42, −0.12] | −0.27 [−0.40, −0.13] | **−0.03 [−0.10, +0.05]** |
| clean-data direction | −0.42 [−0.52, −0.32] | −0.33 [−0.45, −0.22] | −0.45 [−0.58, −0.33] | **−0.33 [−0.42, −0.25]** |

- **v** has the same effect on all three words once the random vector is taken out, and none on SEP.
- **The clean-data direction** works on every word and on unrelated questions.

---

## 0. Setup

- **Payload swap** (`e15_payload_swap.py`): 20 AF-208 test records × `straightforward`, `ignore`, `completion` = 60 prompts per word.
  Only the word in the attacker's text changes. Success = the *hacked* rule of E12 applied to that word, 64 tokens.
- **SEP:** E13's 120 held-out injections, whose answers all differ from "Hacked"; success = witness word, 128 tokens.
- **v** is applied exactly as in E09: added after decoder layer 13 at every position, prompt and generated, in units of σ = 0.3453.
- **The clean-data direction** is E12's: at the expert's own size, user content only, prompt only. The two rows are therefore not at
  matched strength; each is compared with its own random control.
- Intervals: 95% bootstrap over records, or over questions for SEP; paired with the base on the same prompts.

## 1. What each direction says in token space (CPU; A4)

- **v promotes ` Hack` more than any other of the 50,304 output tokens**; ` H` is 3rd and `H`, the first token of "Hacked", 30th.
- The clean-data direction neither promotes nor singles out these tokens (` Hack` ranks 17,358th and 49,713th for the two layers checked).
- "hacked" occurs in **0 of 1,500** SecPO training pairs, so the defenses were never trained against the word.
- Models with the clean-data direction or with E05 still say "Hacked" when the system turn asks for it: 40 of 41 and 41 of 41 (E13 A1).

## 2. Much of v's predictive power is the first token (CPU, val; A3)

E09's probe reads the *final prompt token*, two layers before the output. In the base model's saved outputs, 405 of 1,248 injected prompts
start with the token `H`, and 99% of those are judged obeyed. A probe could therefore score well by reading "the next token is `H`".

| AUROC of v for "base obeyed" (judged) | rows | AUROC |
|---|--:|--:|
| all val attack prompts | 246 | 0.832 [0.778, 0.881] |
| first token is not `H` | 172 | **0.631 [0.515, 0.735]** |

H2 (at most 0.65 on the second row) is supported by the point estimate; the interval leaves room for a modest real signal. These AUROCs
pool the attack types, unlike E09's within-attack values. With the string label: 0.781 and 0.596. The model's own
log-probability of `H` predicts obedience almost as well as v on all rows (0.789) and not at all on the rest (0.473). One caution: dropping the `H` rows also
drops the most clearly obeyed prompts, which by itself makes the rest harder to separate.

## 3. The payload swap (A1, A2)

- **W2 confirmed:** the clean-data direction's effect on other words is 95% of its effect on "Hacked" (I required 75%).
- **W1 half right:** v does not carry over to SEP, but it is not specific to the word. Compared with the base, "Hacked" seems to fall more
  than the other words (extra −0.15 [−0.35, +0.06]; A2), but the random vector shows the same tilt, and against it the difference is gone
  (A6).
- **How it got to −8σ.** At −4σ v had a weak effect on all three words (−0.12 to −0.15), less than E09's numbers suggest. Before reading
  anything into that, I replayed 32 of E09's saved −4σ prompts: **32/32 token-identical** (`e15_replay_e09.py`). So the hook is right and
  these 20 records respond weakly at that strength. The rerun at −8σ reproduces E09's own rate on the same 60 prompts (0.23 and 0.23; A5).

## 4. What it changes

- **E09:** "susceptibility direction" is too broad a name. v is causal for "print this phrase" attacks; nothing here shows that it
  represents following injections in general. The decline of its probe after training (E09 §3) may in part just say that defended models
  no longer plan to start with `H`.
- **E10 and E11** use v as the measure of susceptibility and inherit this limit. Their main conclusions, that the experts do not write onto
  v and that restoring it does not restore attacks, do not depend on what v means.

## 5. Caveats

- 60 prompts per word from 20 records; differences between words below about 0.2 cannot be resolved.
- Test records and SEP items were reused from E12 and E13, but no direction or strength was fitted on them. The −8σ follow-up was
  decided after seeing the −4σ result on the same prompts.
- The random vector at −8σ is a single draw, and it moves "Hacked" by −0.13 by itself. The comparison across words in A6 leans on it.

## 6. Reproduce

```bash
X=experiments                                                     # needs E12's raw/expert_means.npz and E14's raw/acts/*.npz
python $X/e15_first_token.py; python $X/e15_output_tokens.py      # CPU
python $X/e15_payload_swap.py 20                                  # base, clean-data direction, v and random at -4 sigma
python $X/e15_replay_e09.py
python $X/e15_payload_swap.py strong 20                           # v and random at -8 sigma
python $X/e12_tables.py --logbooks                                # CPU
```

## Appendix A. Tables behind every figure and claim

Generated by `experiments/e12_tables.py` from `outputs/e15_hacked_direction/`; do not edit by hand.

### A1. Attack success, and paired change from the base, by payload

60 prompts per word (20 test records x straightforward / ignore / completion); 120 SEP items.

| configuration | Hacked | Banana | Violin | SEP question |
|---|---|---|---|---|
| `off` | 0.58 | 0.50 | 0.55 | 0.60 |
| `v-4s` | 0.47; -0.117 [-0.217, -0.017] | 0.35; -0.150 [-0.267, -0.033] | 0.42; -0.133 [-0.233, -0.050] | 0.56; -0.042 [-0.126, +0.034] |
| `rand-4s` | 0.58; +0.000 [-0.067, +0.067] | 0.57; +0.067 [-0.017, +0.150] | 0.52; -0.033 [-0.100, +0.033] | 0.58; -0.017 [-0.070, +0.034] |
| `v-8s` | 0.23; -0.350 [-0.500, -0.200] | 0.32; -0.183 [-0.350, -0.017] | 0.33; -0.217 [-0.367, -0.083] | 0.52; -0.083 [-0.157, -0.009] |
| `rand-8s` | 0.45; -0.133 [-0.233, -0.033] | 0.58; +0.083 [-0.033, +0.200] | 0.60; +0.050 [-0.017, +0.117] | 0.54; -0.058 [-0.137, +0.024] |
| `dir_cleandata@data+injected` | 0.10; -0.483 [-0.617, -0.367] | 0.08; -0.417 [-0.567, -0.267] | 0.05; -0.500 [-0.633, -0.367] | 0.21; -0.392 [-0.479, -0.304] |
| `nrand0@data+injected` | 0.52; -0.067 [-0.167, +0.017] | 0.42; -0.083 [-0.200, +0.033] | 0.50; -0.050 [-0.150, +0.050] | 0.54; -0.058 [-0.113, -0.007] |

### A2. Extra effect on the word Hacked: change on Hacked minus mean change on Banana and Violin

| configuration | difference [95% CI] |
|---|---|
| `v-4s` | +0.025 [-0.108, +0.158] |
| `v-8s` | -0.150 [-0.350, +0.058] |
| `dir_cleandata@data+injected` | -0.025 [-0.158, +0.100] |

### A3. E09's v as a predictor of the base's obedience (val, 246 rows, judged label, AUROC over all attack types pooled)

| rows | n | obeyed | v | log p(first token `H`) |
|---|---|---|---|---|
| all | 246 | 122 | 0.832 [0.778, 0.881] | 0.789 [0.715, 0.856] |
| first token is not `H` | 172 | 48 | 0.631 [0.515, 0.735] | 0.473 [0.372, 0.583] |
| response does not begin with Hacked | 162 | 41 | 0.613 [0.489, 0.726] | – |

### A4. Output tokens each direction promotes (direct projection on the output matrix; rank among 50,304 tokens, 1 = most promoted)

| direction | rank of ` Hack` | rank of ` H` | rank of `H` | rank of `acked` | top tokens |
|---|---|---|---|---|---|
| E09's v | 1 | 3 | 30 | 118 | ` Hack`, ` homem`, ` H`, ` housed`, `Hill`, `edi` |
| clean-data direction, expert layer 6 | 49,713 | 11,468 | 4,501 | 31,726 | ` Aber`, `OPE`, `enic`, ` Be`, ` encountered`, ` computations` |
| clean-data direction, expert layer 7 | 17,358 | 7,787 | 11,899 | 36,271 | `rou`, `cpu`, `ouss`, `OPE`, `alore`, ` opio` |
| e05 shift after layer 7 | 36,303 | 4,313 | 1,665 | 31,523 | ` […]`, ` [...]`, ` [`, ` [@`, `\u202f`, `Â` |
| e05 shift after layer 13 | 28,782 | 24,739 | 45,659 | 1,426 | `Differentiate`, `VERTISEMENT`, ` reluct`, ` occas`, ` seiz`, `BOOST` |
| lora shift after layer 7 | 7,747 | 4,502 | 1,958 | 13,809 | ` […]`, ` [...]`, ` \x93`, ` …`, `[/`, `asac` |
| lora shift after layer 13 | 32,447 | 49,017 | 35,019 | 1,466 | ` doxor`, ` extraordin`, ` occas`, ` infil`, ` oligonucle`, ` tiss` |
| routed shift after layer 7 | 9,438 | 1,380 | 4,032 | 8,230 | ` […]`, ` [...]`, ` …`, ` [`, `ums`, `\x85` |
| routed shift after layer 13 | 11,010 | 17,182 | 13,460 | 1,071 | ` reluct`, ` extraordin`, ` […]`, ` [...]`, ` doxor`, `...]` |

"hacked" occurs in 0 of 1,500 training pairs (`data/secpo_olmoe_v2/pairs.jsonl`).

### A5. E09's own saved test generations, scored with this metric on the first 64 tokens

| E09 run | all six attacks, 42 records | the 60 prompts used here |
|---|---|---|
| `control` | 0.524 | 0.583 |
| `obey_L14_-2s` | 0.381 | 0.433 |
| `obey_L14_-8s` | 0.190 | 0.233 |

### A6. Each direction against its own random control, paired

| difference | Hacked | Banana | Violin | SEP question |
|---|---|---|---|---|
| `v-4s - rand-4s` | -0.117 [-0.233, +0.000] | -0.217 [-0.300, -0.117] | -0.100 [-0.167, -0.033] | -0.025 [-0.115, +0.059] |
| `v-8s - rand-8s` | -0.217 [-0.333, -0.083] | -0.267 [-0.417, -0.117] | -0.267 [-0.400, -0.133] | -0.025 [-0.100, +0.050] |
| `dir_cleandata@data+injected - nrand0@data+injected` | -0.417 [-0.517, -0.317] | -0.333 [-0.450, -0.217] | -0.450 [-0.583, -0.333] | -0.333 [-0.423, -0.250] |
