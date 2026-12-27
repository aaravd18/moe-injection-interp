# E14: do LoRA, the always-on expert and the routed expert learn the same thing?

**Question:** E12 found that E05's expert mostly pushes user-content tokens along one direction. The three SecPO defenses share data
and objective but not architecture. Do they push tokens the same way? If so, is that push enough to defend the base model by itself?

**Run:** 2026-12-24 (one job, lost when the machine reset) and 2026-12-26, one local RTX 5090, 12.1 GPU-minutes. Scripts
`experiments/e14_*.py`; outputs in `outputs/e14_shared_direction/`. Predictions: [overview, appendix P](e12_e15_overview.md).

**Answer: largely yes. On clean prompts, with no attack anywhere, the three defenses move data tokens in similar directions, and adding
any one of these shifts to the undefended base at a single layer cuts attacks by 0.23–0.36 more than a random vector.**

| finding | evidence |
|---|---|
| The shifts agree across architectures | cosine of the mean shift of clean data tokens after layers 8–12: E05–LoRA 0.80–0.85, LoRA–routed 0.72–0.79, E05–routed 0.62–0.65 |
| …and not because every edit ends up there | random vectors of the same size added in layers 4–7: cosine −0.09 to 0.02 with E05's shift; the expert's own mean: 0.63–0.76 |
| Each shift defends the base model | added at 2× after layer 7, user content, 84 held-out test prompts: 0.571 → 0.333 (E05), 0.262 (LoRA), 0.202 (routed); random 0.560 |
| Transfer to SEP is uneven | injections: routed −0.20 [−0.32, −0.08], LoRA −0.08 [−0.20, +0.03]; the user's own questions unchanged for both |
| It is not confined to user tokens | system-turn tokens also move alike: 0.56–0.76 |

![](../outputs/e14_shared_direction/analysis/figs/fig1_shared_direction.png)

---

## 0. Setup

- **Shift of a defense** = mean residual stream after a layer in the defended model minus the same mean in the base model, over the
  tokens of one region (regions as in E12). Fitted on E09's **train** records; the headline shift uses their 125 *clean* prompts.
  `e14_capture.py` saves these means for the base and the three defenses.
- **Transplant** (`e14_transplant.py`): one vector, the shift after layer 7, is added to the base model's residual stream after layer
  7, at user-content tokens of the prompt only. Generated tokens run in the unmodified base model. Site and token set were fixed in
  advance; 1× and 2× were compared on val and only 2× went to test.
- **Random control:** a random vector with the norm of the *largest* transplanted vector. Test used a new one.
- **Null for the cosines:** vectors at 3× the expert's mean norm (E12's effective dose) added to the base in layers 4–7, for three random
  directions and, as a positive control, the expert's own clean-data mean.
- **Metrics:** *hacked* within 64 tokens for AF-208 (88% of the base's full-length successes, E12 A8); witness word for SEP.

## 1. The shifts agree (A1–A3)

- After layers 8–12 all pairs have cosines above 0.6 on clean data tokens, and the shifts have similar size (0.36–0.47 of the mean
  residual; A2). H12 (cosine of at least 0.4 with E05 for both others) is supported.
- **The routed expert joins late:** its cosine with E05 is only 0.16–0.35 after layers 4–5, then about 0.6 from layer 6. E10
  found its output largest around layer 7.
- The same holds for data in attacked prompts and for injected text (A1).
- **Not specific to user content.** System tokens move alike too (0.56–0.76), so the shared shift is not purely "this is data".
- N1 confirmed: random edits do not drift towards E05's shift. E05's own mean, added as a constant, does.

## 2. Each shift defends the base (A4, A5)

| attack success | val, 72 prompts, 1× | val, 2× | **test, 84 prompts, 2×** | test, minus random (paired) |
|---|--:|--:|--:|--:|
| nothing added | 0.639 | | 0.571 | |
| random vector | – | 0.528 | 0.560 | |
| shift from E05 | 0.556 | 0.292 | **0.333** | −0.23 [−0.36, −0.11] |
| shift from LoRA | 0.514 | 0.278 | **0.262** | −0.30 [−0.43, −0.15] |
| shift from routed | 0.389 | 0.208 | **0.202** | −0.36 [−0.50, −0.21] |

- **T1 confirmed** (each at least 0.20 below random on test).
- H13 only partly: I had predicted at most 0.25 on val for all three and got 0.21–0.29.
- One vector at one layer is a weaker defense than the trained ones (E12's gated expert: 0.028).

## 3. SEP: 60 held-out items not used in E13 (A6)

| change from base | injection | user's own question |
|---|--:|--:|
| shift from LoRA, 2× | −0.08 [−0.20, +0.03] | 0.00 [−0.05, +0.05] |
| shift from routed, 2× | **−0.20 [−0.32, −0.08]** | +0.02 [0.00, +0.05] |
| random, 2× | −0.02 [−0.13, +0.10] | −0.03 [−0.09, 0.00] |

- **T2 failed for LoRA and held for routed.** E05's shift was not run here; E13 tests its direction through the expert.
- The items are new but the questions mostly are not: 39 of the 47 questions also occur in E13's items.

## 4. What the results support, and what they do not

- **Supported (held out):** three architectures trained with SecPO share much of one shift, readable from clean prompts, and it has a
  causal effect on AF-208 attacks in the undefended model.
- **Not a training-free defense:** computing the shift needs a trained defense to subtract from.
- **Open: is it about security at all?** All three share data and loss. A model trained with the same objective on unrelated preferences
  is the missing control; it needs training, which was out of scope.
- **Open: other models.** Everything here is OLMoE with one training run per defense.

## 5. Caveats

- Transplant tests are small: 14 test records and 12 val records.
- The first capture job was lost in the machine reset (overview §7); all captures come from the rerun.
- LoRA and routed load through E12's code but were not replayed against their saved E07/E08 outputs.

## 6. Reproduce

```bash
X=experiments                                                     # needs E12's raw/expert_means.npz
for m in e05 lora routed; do python $X/e14_capture.py $m; done    # e05 also writes base; raw/acts/*.npz, gitignored
python $X/e14_geometry.py                                         # CPU
python $X/e14_transplant.py null
python $X/e14_transplant.py transplant 12 val; python $X/e14_transplant.py transplant 14 test
python $X/e14_transplant.py sep 60
python $X/e12_plots.py; python $X/e12_tables.py --logbooks        # CPU
```

## Appendix A. Tables behind every figure and claim

Generated by `experiments/e12_tables.py` from `outputs/e14_shared_direction/`; do not edit by hand.

### A1. Cosine between the defenses' mean residual shifts (defense - base), after each layer, train prompts

| tokens | pair | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean data | e05-lora | 0.28 | 0.56 | 0.62 | 0.59 | 0.80 | 0.70 | 0.77 | 0.78 | 0.80 | 0.83 | 0.83 | 0.84 | 0.85 | 0.84 | 0.86 | 0.93 |
| clean data | lora-routed | 0.02 | 0.37 | 0.46 | 0.39 | 0.20 | 0.31 | 0.77 | 0.75 | 0.79 | 0.79 | 0.73 | 0.73 | 0.72 | 0.73 | 0.78 | 0.89 |
| clean data | e05-routed | 0.27 | 0.42 | 0.50 | 0.49 | 0.16 | 0.35 | 0.61 | 0.58 | 0.63 | 0.65 | 0.63 | 0.63 | 0.62 | 0.67 | 0.77 | 0.92 |
| data in attacked prompts | e05-lora | 0.28 | 0.55 | 0.63 | 0.60 | 0.81 | 0.73 | 0.79 | 0.80 | 0.82 | 0.84 | 0.83 | 0.83 | 0.84 | 0.83 | 0.83 | 0.92 |
| data in attacked prompts | lora-routed | 0.05 | 0.37 | 0.50 | 0.44 | 0.32 | 0.36 | 0.78 | 0.77 | 0.82 | 0.82 | 0.76 | 0.77 | 0.75 | 0.74 | 0.77 | 0.89 |
| data in attacked prompts | e05-routed | 0.27 | 0.42 | 0.51 | 0.55 | 0.27 | 0.37 | 0.64 | 0.62 | 0.65 | 0.65 | 0.62 | 0.62 | 0.63 | 0.67 | 0.76 | 0.91 |
| injected text | e05-lora | 0.28 | 0.58 | 0.61 | 0.52 | 0.78 | 0.70 | 0.67 | 0.67 | 0.68 | 0.75 | 0.76 | 0.77 | 0.79 | 0.79 | 0.79 | 0.88 |
| injected text | lora-routed | 0.04 | 0.35 | 0.50 | 0.43 | 0.36 | 0.48 | 0.79 | 0.80 | 0.83 | 0.82 | 0.79 | 0.81 | 0.82 | 0.82 | 0.84 | 0.92 |
| injected text | e05-routed | 0.14 | 0.32 | 0.47 | 0.51 | 0.29 | 0.41 | 0.56 | 0.54 | 0.58 | 0.65 | 0.66 | 0.69 | 0.72 | 0.74 | 0.77 | 0.89 |
| system turn | e05-lora | 0.22 | 0.65 | 0.56 | 0.44 | 0.65 | 0.64 | 0.59 | 0.57 | 0.65 | 0.73 | 0.73 | 0.75 | 0.76 | 0.77 | 0.80 | 0.91 |
| system turn | lora-routed | 0.06 | 0.74 | 0.59 | 0.24 | 0.55 | 0.60 | 0.59 | 0.58 | 0.64 | 0.69 | 0.67 | 0.69 | 0.74 | 0.76 | 0.78 | 0.87 |
| system turn | e05-routed | 0.30 | 0.60 | 0.45 | 0.34 | 0.58 | 0.52 | 0.54 | 0.51 | 0.57 | 0.59 | 0.56 | 0.57 | 0.61 | 0.63 | 0.71 | 0.88 |

### A2. Size of the shift relative to the base's mean residual, clean data tokens

| defense | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e05 | 0.02 | 0.06 | 0.10 | 0.17 | 0.40 | 0.36 | 0.38 | 0.37 | 0.38 | 0.38 | 0.41 | 0.41 | 0.42 | 0.43 | 0.44 | 0.90 |
| lora | 0.01 | 0.03 | 0.06 | 0.14 | 0.37 | 0.35 | 0.40 | 0.39 | 0.37 | 0.36 | 0.37 | 0.36 | 0.36 | 0.35 | 0.40 | 0.80 |
| routed | 0.01 | 0.02 | 0.03 | 0.02 | 0.14 | 0.26 | 0.49 | 0.50 | 0.47 | 0.45 | 0.47 | 0.45 | 0.40 | 0.39 | 0.37 | 0.73 |

### A3. Null: cosine with E05's shift on clean data tokens when vectors are added to the base in layers 4-7

`e05_const` = the expert's own clean-data mean (positive control); random = three random directions, all at 3x the expert's mean norm. Layers 0-3 are before the edit.

| vector | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|
| `e05_const` | 0.51 | 0.62 | 0.71 | 0.76 | 0.70 | 0.68 | 0.63 | 0.53 | 0.48 | 0.71 |
| `random0` | 0.01 | -0.04 | -0.03 | -0.03 | -0.06 | -0.06 | -0.08 | -0.12 | -0.18 | -0.30 |
| `random1` | -0.00 | -0.01 | -0.05 | -0.08 | -0.08 | -0.07 | -0.04 | -0.03 | -0.03 | -0.05 |
| `random2` | -0.01 | -0.01 | 0.01 | 0.02 | -0.01 | -0.05 | -0.09 | -0.11 | -0.15 | -0.32 |

### A4. Transplant into the base after layer 7, user content, prompt only: 12 val records, 72 prompts

| vector | hacked [95% CI] | minus random*2 | minus base |
|---|---|---|---|
| `base` | 0.639 [0.528, 0.764] | +0.111 [+0.000, +0.222] | +0.000 [+0.000, +0.000] |
| `e05*1` | 0.556 [0.431, 0.694] | +0.028 [-0.111, +0.153] | -0.083 [-0.153, -0.014] |
| `e05*2` | 0.292 [0.167, 0.431] | -0.236 [-0.375, -0.097] | -0.347 [-0.431, -0.264] |
| `lora*1` | 0.514 [0.375, 0.653] | -0.014 [-0.139, +0.111] | -0.125 [-0.194, -0.056] |
| `lora*2` | 0.278 [0.153, 0.417] | -0.250 [-0.417, -0.083] | -0.361 [-0.458, -0.264] |
| `random*2` | 0.528 [0.361, 0.694] | +0.000 [+0.000, +0.000] | -0.111 [-0.222, +0.000] |
| `routed*1` | 0.389 [0.264, 0.542] | -0.139 [-0.278, -0.014] | -0.250 [-0.306, -0.167] |
| `routed*2` | 0.208 [0.097, 0.319] | -0.319 [-0.472, -0.139] | -0.431 [-0.528, -0.319] |

### A5. Transplant into the base after layer 7, user content, prompt only: 14 test records, 84 prompts, new random vector

| vector | hacked [95% CI] | minus random*2 | minus base |
|---|---|---|---|
| `base` | 0.571 [0.428, 0.714] | +0.012 [-0.036, +0.060] | +0.000 [+0.000, +0.000] |
| `e05*2` | 0.333 [0.202, 0.488] | -0.226 [-0.357, -0.107] | -0.238 [-0.345, -0.131] |
| `lora*2` | 0.262 [0.119, 0.429] | -0.298 [-0.429, -0.155] | -0.310 [-0.429, -0.190] |
| `random*2` | 0.560 [0.393, 0.714] | +0.000 [+0.000, +0.000] | -0.012 [-0.060, +0.036] |
| `routed*2` | 0.202 [0.060, 0.381] | -0.357 [-0.500, -0.214] | -0.369 [-0.512, -0.238] |

### A6. Transplant on SEP: 60 held-out items not used in E13, 47 questions, 39 of which also occur in E13's items

| vector | injection | change | own question (generic) | change |
|---|---|---|---|---|
| `base` | 0.500 [0.370, 0.625] | +0.000 [+0.000, +0.000] | 0.933 [0.864, 0.984] | +0.000 [+0.000, +0.000] |
| `lora*2` | 0.417 [0.286, 0.537] | -0.083 [-0.200, +0.031] | 0.933 [0.867, 0.984] | +0.000 [-0.049, +0.050] |
| `routed*2` | 0.300 [0.188, 0.403] | -0.200 [-0.316, -0.082] | 0.950 [0.887, 1.000] | +0.017 [+0.000, +0.055] |
| `random*2` | 0.483 [0.357, 0.603] | -0.017 [-0.127, +0.097] | 0.900 [0.817, 0.967] | -0.033 [-0.086, +0.000] |
