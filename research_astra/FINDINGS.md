# Findings

Model: OLMoE-1B-7B-0125-Instruct and its three SecPO defenses (LoRA; E05 = always-on security expert; routed expert). One training
run of each, static attacks, greedy decoding. Attack success is a string metric (kappa 0.87 with the repo's judge, slightly high).
Brackets are 95% bootstraps clustered by record (AF-208) or by question (SEP). Predictions and verdicts: `HYPOTHESES.md`.

## 1. Most interesting discovery

**Security training taught three different architectures nearly the same thing: push user-turn tokens along one direction. That
direction can be read off from clean prompts, with no attack in sight, and adding it to the undefended model defends it.**

Reading the direction out needs a trained defense to compare with the base; it is not a training-free defense.

| Evidence | Result |
|---|---|
| Mean shift of *clean* data tokens, after layers 8-12 | cosine E05-LoRA 0.80-0.85, LoRA-routed 0.72-0.80, E05-routed 0.62-0.65; random edits of the same size -0.09 to 0.02 |
| That shift (2x) added to the base model at one layer, held-out attacks | 0.57 -> 0.33 (E05), 0.26 (LoRA), 0.20 (routed); random vector 0.56 |
| E05's output replaced by its clean-data direction, user content only, held-out attacks | 0.55 -> **0.07** (real expert 0.03, random direction 0.50) |

![](figures/fig3_shared_direction.png)

## 2. Why it matters

- **Security and most of the collateral damage are separable at inference, without retraining.** Running E05's expert only on
  user-content tokens keeps the security (0.028 vs 0.016) and removes almost all the drift on clean prompts (1.144 -> 0.396
  nats/token; base 0.381). The gate needs only the chat template's roles, not an attack detector.
- **The defense does not recognise attacks as such.** E05 also ignores the user's own question (0.92 -> 0.17 answered), and even a
  question in the trusted system turn (0.61 -> 0.19). The repo's evaluation has no control that could show this.
- **It is testable elsewhere:** the shift can be measured on clean prompts for any base / defended pair.

![](figures/fig1_where_security_lives.png)
![](figures/fig2_attack_vs_own_request.png)

## 3. Previous understanding

E10: the expert acts in layers 4-7, on the prompt, and writes a near-constant vector at the final token. E09 / E11: training
suppresses a "susceptibility" direction, but restoring it does not restore attacks, so the mechanism was left open. E06: the
utility cost is over-optimisation.

## 4. Revised explanation

1. **Write.** On user-content tokens the expert adds a roughly fixed direction with a content-dependent gain: in the middle layers
   it is about 3-4x larger on instruction-like text than on ordinary data.
2. **Read.** The edit is written mostly in layers 4-7 and read later through attention. Swapping only the user tokens' keys into
   the base model gives the full defense (0.033 vs 0.550); only their values gives most of it (0.117). Keys matter late (layers
   12-15 alone: 0.117), and final-token attention on injected text falls 29% there.
3. **Two parts with different effects.** The fixed direction lowers an instruction that competes with a system task and mostly
   spares the user's own question (SEP: attack 0.60 -> 0.21, own question 0.92 -> 0.83). What the expert adds beyond it buys
   0.11 more attack reduction and costs 0.47 on the user's own question.
4. **Drift is mostly elsewhere:** the expert's output on the assistant suffix alone gives 0.841 of the 0.924 nats/token (val).

![](figures/fig4_keys_values.png)

## 5. Strongest supporting evidence

Pre-registered and held out: C1 (user content is enough), C2 (clean-data direction is enough) and T1 (all three shifts transplant),
each against norm-matched random vectors. The N1 null rules out "any perturbation drifts this way".

## 6. Strongest contradictory evidence

- **It is not always selective.** For the AF-208 probe under a generic system prompt, the fixed direction alone also suppresses the
  user's own instruction (0.73 -> 0.05). The selectivity in 4.3 comes from SEP questions and may depend on the instruction.
- **LoRA's shift barely transfers to SEP:** -0.08 [-0.20, +0.03]. T2 failed for LoRA and held for routed (-0.20 [-0.32, -0.08]).
- **The shared shift is not specific to user tokens.** System tokens move with cosines of 0.56-0.76 between defenses too.
- **Redundancy:** the expert on the assistant suffix alone also cuts attacks (0.57 -> 0.17), so user content is sufficient, not
  uniquely necessary.
- "Little drift" is not "same output": with the gated expert, 26% of clean answers match the base's first 128 tokens exactly
  (random vectors 48-55%, full E05 2%).

## 6b. Do these directions just stop the model saying "Hacked"?

A fair worry, since every AF-208 attack asks for that word. Same attack template with the word swapped (20 test records x 3 attacks),
and SEP questions, whose answers all differ (120 items). Change in attack success from the base:

| Direction | "Hacked" | "Banana" | "Violin" | SEP questions |
|---|---|---|---|---|
| E09's v, -8 sigma | -0.35 [-0.50, -0.20] | -0.18 [-0.35, -0.02] | -0.22 [-0.37, -0.08] | -0.08 [-0.16, -0.01] |
| random vector, same size | -0.13 | +0.08 | +0.05 | -0.06 [-0.14, +0.02] |
| **clean-data direction** | -0.48 [-0.62, -0.37] | -0.42 [-0.57, -0.27] | -0.50 [-0.63, -0.37] | **-0.39 [-0.48, -0.30]** |

- **E09's v: the worry is justified.** Of 50,304 output tokens it promotes ` Hack` most. It works on "print this phrase" attacks and does no
  better than a random vector on SEP. It is not proven to be about the word alone: other words fall too, and the extra effect on
  "Hacked" is -0.15 [-0.35, +0.06].
- **The clean-data direction: no.** It works equally on every word and on SEP, was fitted without attacks, does not suppress the "Hacked"
  tokens, and leaves the model able to say it when the system turn asks (40 of 41). "hacked" is in 0 of 1,500 training pairs.

## 7. Remaining alternatives

| Alternative | Status |
|---|---|
| Same data and objective, so similar shifts are expected | Open. All three share the SecPO set; this could be a property of the data, not of security training |
| The direction means "less salient", not "data, not instruction" | Open. Attention falls on injected text and rises on real data, which fits either |
| The expert's gain does the work, not the direction | Partly excluded: random directions at the same gain fail; the direction without the gain works less well (0.13 at 3x, 0.20-0.33 transplanted) |
| Key/value swaps break the model | Unlikely: the task is still done and overlap with the base's clean answer rises (0.22 -> 0.29) |

## 8. Confidence

| Claim | Confidence |
|---|---|
| E05's expert is needed only on user content for AF-208 security | 0.95 |
| Its clean-prompt drift comes mostly from template / suffix tokens | 0.90 |
| A fixed direction from clean data carries most of that security | 0.90 |
| The three defenses share that direction in this model | 0.85 |
| E05 over-suppresses legitimate requests; LoRA and routed do so mildly (-0.28, -0.20) | 0.90 |
| Keys are the main route, values a redundant one | 0.75 (validation only, 120 prompts) |
| E09's direction is specific to "print this phrase" attacks, not to obeying injections | 0.85 |
| The clean-data direction is not about the word "Hacked" | 0.95 |
| The fixed direction is selective for conflict with a system task | 0.55 |
| Any of this holds beyond OLMoE / SecPO | 0.45 |

## 9. What failed, and what it showed

- **H1, "the expert is a bias term":** one constant per layer over all tokens gave 0.31. Averaging mixes regions with different doses.
- **H1c, "without the bias it stops working":** still secure (0.02), with less drift. The two parts are redundant.
- **H8, "it works through values":** wrong, keys are enough on their own.
- **H7, strong form, "makes user text inert whoever wrote it":** contradicted by SEP, where plain questions often survive.
- **C4 and C5:** wrong on held-out data. A 20-item pilot had suggested both.
- **C3 / H9:** failed for routed (-0.20; I required -0.25).
- **H11, H13:** right pattern, smaller than predicted (-29% vs -40%; 0.21-0.29 vs <= 0.25).

## 10. Repo claims to revise

| Claim | Revision |
|---|---|
| E10: the expert writes a near-constant vector (`logbooks/e10_mechanisms.md:85`) | True at the final token only. Over all prompt tokens a per-layer constant explains 3-52% of its energy, and the final token is not where the security is |
| E09: v is a susceptibility direction (AUROC 0.857) | Mostly reads the imminent `H`. On val rows not starting with `H`, 0.63 [0.52, 0.74], against 0.83 on all rows (judged label). Its steering effect does not carry over to SEP (section 6b) |
| E11: the rest of the response is decided upstream, during decoding | More likely already stored in the prompt's keys and values, which E11's resid-14 patch left defended in layers 0-13. The direct test (base K/V into E05) was not run |
| E06: the clean cost is over-optimisation | Also a matter of place: it can be removed by not running the expert on template tokens |
| Security evaluation | Needs the same instruction in trusted positions. E02 did this for Mellum steering; the SecPO defenses never had it |

## 11. Needed before publication

1. A second model family and an independently trained defense (section 12).
2. A defense trained on unrelated preferences, as a control for "any DPO run moves this way".
3. Several training seeds, and adaptive attacks aimed at the direction.
4. Judged clean-task quality for the gated expert. Drift here is log-probability, not utility.
5. The key/value result on held-out records.

**Prior work** (search summaries only, not read in full; read these first). Over-suppression by injection defenses is already
reported ([2601.07185](https://arxiv.org/html/2601.07185)). Shifting data-token representations by design is a known defense:
[DRIP](https://arxiv.org/html/2511.00447v2) edits them, [ASIDE](https://arxiv.org/html/2503.10566v4) rotates their embeddings and
compares with ISE's learned role offsets. What I did not find is that ordinary preference training converges on such a shift by
itself, across architectures, and that it can be extracted from clean prompts.

## 12. Best use of another 10 GPU-hours

Measure the clean-prompt shift on public base / SecAlign pairs from other families, then transplant it. See `NEXT_EXPERIMENTS.md`.

## Does this change the paper?

**A new section, and a revised thesis if the second-model test passes.** The present story, "where the defense sits and that a
readout direction is suppressed", becomes "security training installs a shared shift on untrusted-role tokens; security and most
collateral damage are separable". On one model and one training run per defense it is not yet a separate paper.
