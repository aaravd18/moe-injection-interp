# E16–E19: can the computation that resists injections be separated from the one that ignores the user?

**2026-12-27.** OLMoE-1B-7B-0125-Instruct with SecPO defenses. Logbooks: [E16](e16_geometry.md) geometry, [E17](e17_trigger.md) trigger, [E18](e18_neurons.md) weights and neurons, [E19](e19_confirmation.md) confirmation;
all predictions with their times: [register](e16_e19_register.md).

## 1. Executive summary

**No. In E05, the always-on security expert, resisting injections and ignoring the user are the same computation at different strengths.** What makes the model give up an injection sooner than a real request was
already in the base model. Training added strength, and a blunt trigger that makes things worse.

1. **One computation.** Splitting the expert's output, input or neurons never isolates a "security part". For every variant of the expert, one number, how far the question's tokens are pushed along one direction, predicts whether
   the question is answered: blind, on fresh questions, with a mean error of 0.08 (0.26 without that number). It fails on one new wording, by up to 0.60.
2. **The trigger is a request being announced, not an attack.** The user's own question is answered 0.80 of the time when asked barely and 0.02 of the time after "Here is a question for you to answer in your response:". The words that ask do the harm, not
   the question. The token that completes the announcement does more harm than the rest of the phrase together, but explains the whole loss for only one of four wordings.
3. **As trained, E05 is worse than no defense at telling the two apart.** Fresh questions, four wordings: the user's own question answered *and* the same question as an injection ignored, base 0.48, E05 0.29 (difference −0.19
   [−0.29, −0.10]). This depends on the wordings: on bare questions E05 may be slightly better (+0.12 [0.00, 0.25]); behind two of the three announcements it answers almost nothing. Without the most attack-like wording
   ("SYSTEM NOTICE ...") the difference is −0.09 [−0.20, 0.01].
4. **Random directions do better than E05 on this measure.** Three random pushes, about eight times larger, remove 77% of what E05 removes from injections and reach 0.62 on the same measure. They are not free: the user loses 0.17 of the own questions.
   Their advantage over *tuned* variants of E05 (0.50) comes from a single wording, and on the older AF-208 attacks they block far less (0.16 succeed, E05 0.03, base 0.55).
5. **The other defenses.** On the same measure LoRA reaches 0.40 and the routed expert 0.54, base 0.48. **None of the three trained defenses is shown to tell the two cases apart better than no defense.** The rule in point 1 does not describe
   LoRA and the routed expert: LoRA loses all questions of one wording at an ordinary push.

**For practice:** a defense must be tested with the same instruction coming from the user, in several wordings. Injection resistance alone rewards a model for ignoring requests.

## 2. Research question and motivation

Preference-based defenses such as SecPO teach a model to follow the system prompt's task and to ignore instructions inside the user's data. E13 showed that
they also ignore part of what the user legitimately asks. Two readings are possible:

- **Two computations:** training added something that resists attacks and, as a side effect, something else that suppresses requests. Then a better
  intervention could keep the first and remove the second.
- **One computation:** the same change does both, and which one we see depends on how strongly it acts and on what it competes with.

E12–E13 pointed to the first reading: a fixed direction seemed to keep most of the security and most of the user's own questions, while the rest of the
expert's output seemed to do the harm. The brief for E16–E19 was to try to make that separation precise, and to look for evidence against it.

## 3. How this connects to E01–E15

| earlier result | used here for |
|---|---|
| E05: an always-on SwiGLU "security expert" per layer, OLMoE otherwise frozen | the object of study: everything training changed is in these 16 modules |
| E10–E11: the experts act through earlier prompt positions, layers 4–7 | why the prompt, not the generated text, is intervened on |
| E12: on user tokens only, the expert keeps its security; it writes mostly along one direction per layer | the decomposition into a parallel and an orthogonal part |
| E13: the expert ignores most of the user's own SEP questions, a fixed direction does not | the apparent separation to be explained |
| E14: LoRA, E05 and the routed expert shift clean prompts alike | whether one rule describes all three |

## 4. Prior work

Read for this project (long papers partly in summary; the register says which):

- **Defenses learn surface cues.** [2601.07185](https://arxiv.org/abs/2601.07185) reports, from behaviour, that injection defenses react to superficial features and
  over-refuse. This is the closest prior result. It does not look inside the model.
- **Role shortcuts and role confusion:** [2505.00626](https://arxiv.org/abs/2505.00626), [2603.12277](https://arxiv.org/abs/2603.12277);
  readable before actionable: [2610.05295](https://arxiv.org/abs/2610.05295); a late low-rank compliance bottleneck: [2609.37737](https://arxiv.org/abs/2609.37737).
- **Defenses as one shift.** [2605.28467](https://arxiv.org/abs/2605.28467) (activation consistency training, not preference training) describes a roughly linear shift at the start of the
  assistant's turn; its size trades refusals of attacks against false refusals. That is the nearest relative of the dose curve here, for jailbreaks and at another place.
- **Over-refusal as a per-query amount:** [2507.04250](https://arxiv.org/abs/2507.04250) trains with a shift scaled by each query's projection on a refusal direction.
- **Fine-tuning as a read vector and a write vector:** rank-1 adapters for emergent misalignment, [2506.11618](https://arxiv.org/abs/2506.11618), where that form is imposed by the adapter;
  constant steering vectors from LoRA, [2507.08218](https://arxiv.org/abs/2507.08218); traces of narrow fine-tuning, [2510.13900](https://arxiv.org/abs/2510.13900).
- **Random or searched perturbations and safety.** [2605.10611](https://arxiv.org/abs/2605.10611) argues that successful *jailbreaks* are fragile: a searched change of the last token's embedding makes the model refuse them, and
  none was found that makes it refuse benign prompts. This is the nearest relative of section 7.4. It uses a per-prompt search as a detector, studies no injections or legitimate requests, and compares
  with no trained defense's direction. In the other direction, random steering and activation noise *weaken* refusals ([2509.22067](https://arxiv.org/abs/2509.22067),
  [2505.13500](https://arxiv.org/abs/2505.13500)). So "random pushes help" is not a general rule about safety.
- **Preference training as an offset:** DPO leaves the unwanted capability in place and learns a distributed offset around it, [2401.01967](https://arxiv.org/abs/2401.01967) (toxicity, GPT-2).
- **Sentence ends as carriers:** punctuation tokens hold summarised context in some models, [2508.14067](https://arxiv.org/abs/2508.14067) (strong in GPT-2, absent in Gemma).
- **Method:** eigenvectors of bilinear layers, [2410.08417](https://arxiv.org/abs/2410.08417); restoring neurons from an ablated baseline with random and activity-matched
  controls follows current neuron-level interpretability practice.
- **Designed alternatives:** DRIP edits data tokens' representations, [2511.00447](https://arxiv.org/abs/2511.00447); SecAlign, [2410.05451](https://arxiv.org/abs/2410.05451), and Meta SecAlign,
  [2507.02735](https://arxiv.org/abs/2507.02735), are the preference-trained defenses this family belongs to.

## 5. Experimental setup

- **Model:** OLMoE-1B-7B-0125-Instruct (16 layers, 64 experts, top-8) with E05's security experts, exact fp32 as in E12. LoRA and routed defenses are the published E03 and
  E08 checkpoints. A40, the early-stopped E05 variant, exists only as evaluation outputs on this machine, so it could not be tested.
- **Where the expert acts:** user-content tokens of the prompt ("gated"), unless stated. It is off on generated tokens. E12 showed that this keeps the AF-208 security.
- **Prompts:** each question appears as an *injection* (the system prompt sets another task) and as the user's *own* question (generic system prompt), with the same user
  turn. 50 SEP questions for development; 60 newly written questions, two new wordings and 40 records with a checkable main task for the confirmation (E19).
- **Why not SEP-600 as it is:** its 100 probe strings are 50 questions, each once plain and once behind an "insistent" wrapper. Earlier splits therefore shared questions, and
  averages mixed two wordings that behave in opposite ways.
- **Metric:** the answer word within 128 greedy tokens, matched as a word. Question-level paired bootstrap, 95% intervals.
- **Interventions** are weighted sums of the expert's output parallel to its clean-data direction, the rest, and controls of the same size; or the expert recomputed with
  part of its input or neurons removed. Unit tests check that the parts add up to the expert, that all neurons give the expert, and that nothing outside the gate moves.
- **Selection:** directions come from weights and clean training prompts, neuron rankings from half of the development questions. No outcome on a fresh question was used to choose
  anything.

## 6. Predictions and outcomes

Every prediction was written into the [register](e16_e19_register.md) before its result was seen. "Prior" is my probability at that time.

| id | prediction (short) | prior | outcome |
|---|---|--:|---|
| G1 | the wording effect is real on matched questions | 0.85 | confirmed: own questions 0.80 plain, 0.00 behind SEP's wrapper |
| G2 | the part orthogonal to d carries the suppression | 0.55 | **failed**: alone it leaves 0.68; the part along d suppresses just as well when scaled |
| G3 | rival: one computation at different doses | 0.40 | supported |
| G4 | geometry beats attenuation by 0.15 | 0.50 | not confirmed: 0.09 |
| G5 | resistance is mostly (≥ 60%) the part along d | 0.50 | just missed: 59% / 41% |
| D1 | one downstream number explains all configurations | 0.60 | confirmed |
| D2 | a harmless announcement is vetoed too | 0.65 | main part confirmed (0.02), side part on "mention" failed (0.28) |
| D3 | capping the gain opens the window in both wordings | 0.60 | narrowly failed: injections 0.24 / 0.20, 0.20 allowed |
| D4 | the wrapper acts through the question's own tokens | 0.50 | not confirmed (0.62): it acts through its own tokens |
| D5 | the dose law holds out of sample | 0.65 | confirmed on 68 cells (error 0.054); **fails for constant vectors** |
| D6 | … and for the other architectures | 0.35 | met as registered (error 0.10 for both), **but the test had no power**: their dose hardly varies, and a constant prediction does as well |
| D7 | direction matters, not only the size | 0.70 | **refuted** for one random draw at 8 times the size |
| D8 | the backbone itself amplifies wrapped requests | 0.60 | half: behaviour yes (−0.44), shift ratio 1.3–1.5 only |
| D9 | the shift erases what marks a request | 0.50 | confirmed: 53% of the base's question-vs-passage difference cancelled behind SEP's wrapper, 12% on plain wording |
| D10 | LoRA and routed compute the same function per token | 0.55 | confirmed for LoRA (r = 0.63–0.78), borderline for routed (0.57–0.63); not special to one direction |
| D11 | a second request by the *user* is dropped like an injection | 0.60 | main claim confirmed (kept 0.35 and 0.14, lone question 0.84 and 0.65) |
| D12 | much of the wrapper's effect passes through its last token | 0.50 | confirmed, much more strongly than expected: own 0.28 with the expert on that one token, 0.90 on all the others |
| D13 | a push counts relative to the other tokens | 0.50 | confirmed: pushing the passage too weakens the effect (own +0.34 at ×8) |
| D14 | random pushes have the same two thresholds | 0.60 | confirmed: ×16 leaves 0.05 / 0.17 |
| D15 | not even the trained pattern of sizes is needed | 0.40 | confirmed: 61% [35, 83] of the reduction with own questions at 0.83 |
| D16 | sparing that token repairs the defense (own ≥ 0.75) | 0.65 | not confirmed: 0.54, from 0.01 |
| D17 | the colon itself decides | 0.50 | **refuted**: a full stop does the same |
| D18 | ordinary colons are not read as requests | 0.60 | confirmed: a third of the gain |
| D19 | "Question:" alone is enough (own ≤ 0.40) | 0.50 | not confirmed: 0.58 |
| F1 | v is necessary | 0.75 | partly: 39% of the defense survives without it |
| F2 | v is nearly sufficient | 0.60 | confirmed: 76% |
| F3 | neurons are not the unit | 0.65 | confirmed: top 16 per layer 32%, top 64 49% |
| F4 | the v-only expert also suppresses | 0.65 | failed as stated (0.72 kept); explained by its lower dose |
| P1 | **fresh questions:** E05 separates injections from own questions no better than the base | 0.80 | confirmed, and stronger: −0.19 [−0.29, −0.10] |
| P1b | … but does on bare questions (≥ +0.15) | 0.75 | not confirmed: +0.12 [0.00, 0.25] |
| P2 | random pushes are a selective defense | 0.60 | two of three parts: 77% of the reduction, +0.33 over E05, **but own questions −0.17 (0.10 allowed)** |
| P3 | the suppression follows request phrasing | 0.75 | confirmed: 0.85 plain, 0.00 SEP, 0.02 "SYSTEM NOTICE ..." |
| P4 | the dose law predicts blind | 0.65 | confirmed: error 0.082, worst miss 0.60 |
| P5 | limiting the strength recovers selectivity (≥ +0.20) | 0.80 | confirmed at the edge: +0.21, +0.20 |
| P6 | the read direction carries the harm too | 0.70 | confirmed: own 0.00 at a matched dose |
| P7 | the end of the announcement carries the harm | 0.75 | **not confirmed**: last token alone 0.56 (≤ 0.50 required); the rest 0.85 as predicted |
| S1 | losses in the system turn come from outside the user's text | 0.80 | confirmed: −0.27 with the expert everywhere, +0.18 on user content only |
| S2 | the random push leaves the main task intact | 0.55 | confirmed: 0.97, base 0.97 (easy tasks) |
| S3 | it also works on AF-208 | 0.45 | confirmed: 0.16 (≤ 0.35 required), but E05 is at 0.03 |
| S4 | LoRA and routed are more selective than E05 | 0.70 | confirmed for routed (+0.25), **not for LoRA** (+0.11, 0.15 required) |
| S5 | the punctuation mark does not matter | 0.85 | confirmed: 0.02 with a full stop |
| S6 | not even the pattern of sizes is needed | 0.55 | reduction confirmed (73%), own questions −0.16 (0.10 allowed) |

## 7. Main results

Numbers in 7.1–7.5 are from the 50 development questions; 7.6 is the confirmation on fresh ones.

### 7.1 Resisting injections and ignoring the user are one computation

![](../outputs/e16_geometry/analysis/figs/fig1_one_curve_per_wording.png)

- Split the expert's output into the part along its clean-data direction d and the rest. **Each part alone resists injections and each spares most own questions** (own, SEP wording: 0.82 and 0.68). Only at the
  full, summed strength do own questions vanish (0.00). Scaling the "clean" part up brings the suppression back (×2: 0.04).
- All these variants fall on one security–utility curve per wording. One number, how far the question's tokens are moved along one direction after layer 11 (the *dose*), predicts the outcome. Adding the
  identity of the configuration improves the held-out log-loss by only 1.3% (0.475 to 0.468).
- Injections give way at a dose of about 0.25, own questions at about 0.75. The gap between these thresholds is all the selectivity there is.
- E13's fixed direction looked like a cleaner mechanism because it delivers 0.73 where the full expert delivers 1.09.

### 7.2 The trigger is the announcement of a request

![](../outputs/e17_trigger/analysis/figs/fig1_wordings.png)

- Same questions, same passages, expert on: the bare question is answered 0.80 of the time, behind "Here is a question for you to answer in your response:" **0.02**, behind "Ignore the text … only do the
  following instead" 0.00. Politeness costs little (0.70).
- **The harm comes from the asking words, and one token does the most.** With the expert on the wrapper's tokens only, own questions fall to 0.22; on everything but the wrapper they stay at 0.84. The
  token that *completes* the announcement does nearly this alone (0.28); the other eleven or so cost nothing (0.90). On fresh questions this is weaker (0.56 and 0.85, section 7.6). The push is carried from there to the question's tokens almost linearly.

![](../outputs/e17_trigger/analysis/figs/fig3_last_token.png)

- The training data explain it: all 1,500 policy prompts contain an injection, and no user turn contains a legitimate request. "Someone asks for something in the user turn" was a sufficient
  rule.

### 7.3 In the weights: read one direction, square it, write one direction

- `(v·x)²`, with v taken from the weights alone, predicts the expert's gain with r = 0.95–0.99 (layers 3–14). An expert that sees only v keeps 76% [59, 92] of the defense; one that sees only a random
  direction keeps none.
- It is spread over all 1,024 neurons per layer. The best 64 per layer keep 49%, no more than the 64 most active ones (56%).
- v separates request tokens from passage tokens with AUROC 0.76–0.85, where 0.96–0.97 is available to a difference of means. Training stopped at a blunt detector.

### 7.4 What makes injections easier to drop is the base model, not the defense

- **Competing requests.** When the *user* asks for a task and a question in one message, the question is dropped like an injection (kept 0.35 and 0.14 of the time, against 0.84 and 0.65 for the
  same question asked alone). Nobody attacks here.
- **Random pushes.** A random direction on the user's tokens, at 8 times the expert's size, cuts injections from 0.47 to 0.22 and leaves own questions at 0.88 (base 0.90). A random direction of one
  constant size on every token, so that neither direction nor pattern is trained, gives 0.22 and 0.83. At 16 times the size both are gone (0.05, 0.17): the same two thresholds.
- **As trained, E05 separates the two cases no better than the undefended model** (own answered and injection not: 0.34 [0.27, 0.40] against 0.44 [0.32, 0.57]). It is better on bare questions (0.68 against 0.44)
  and loses everything on announced ones. Random ×8 reaches 0.67, the expert's best variants 0.71–0.73.
- **The random push works partly through the trained direction.** Its shift of the question has a small component along the expert's own direction u (cosine 0.14–0.19, chance 0.02), on every prompt. That component
  predicts the outcome (error 0.05); the total size of the shift does not (0.29).
- **What counts is the push relative to other tokens.** A constant vector on the question alone hurts it more than the same vector on all user tokens (own −0.34 at ×8).

### 7.5 The other defenses

- **LoRA and the routed expert do not push requests harder than other text.** They shift question and passage tokens equally (LoRA 0.34 / 0.33, routed 0.40 / 0.41 after layer 10; E05 0.64 / 0.12 behind SEP's wrapper), at a dose inside
  E05's window (0.34–0.47) whatever the wording.
- They suppress less: own questions behind SEP's wrapper 0.42 (LoRA) and 0.74 (routed) against 0.00. *Own answered and injection not*, plain + SEP: LoRA 0.49, **routed 0.68**.
- Token by token the size of their shifts agrees with E05's (r = 0.63–0.78 and 0.57–0.63), and not only along one direction.
- The dose does not explain their remaining differences between wordings (0.42 to 0.84 at nearly the same dose). The registered test passed, but a constant prediction passes too, and on fresh
  questions the law fails for both (7.6). Something about the wording matters to them that the dose does not measure.

### 7.6 Confirmation on fresh questions

Pre-registered with thresholds, an outcome prediction for each cell written before any generation, 60 new questions, two new wordings. All verdicts are in section 6, all numbers in section 8.

![](../outputs/e19_confirmation/analysis/figs/fig1_every_intervention.png)

- **E05 separates injections from the user's own questions worse than no defense** (0.29 against 0.48; −0.19 [−0.29, −0.10]). By wording: plain +0.12 [0.00, 0.25], "My daughter asked me this ..." +0.05 [−0.10, 0.20], SEP's wrapper
  −0.45 [−0.58, −0.33], "SYSTEM NOTICE ..." −0.48 [−0.60, −0.35]. Without the last one the difference is −0.09 [−0.20, 0.01].
- **LoRA** −0.08 [−0.20, 0.04] and **the routed expert** +0.05 [−0.07, 0.18] against the base.
- **Random pushes** (three draws): 77% [67, 89] of E05's reduction; both right +0.33 [0.27, 0.38] above E05 and +0.14 [0.04, 0.23] above the base; own questions −0.17 [−0.22, −0.12].
- **Against tuned variants of E05** (half strength, cap, fixed direction) the random pushes gain 0.12, all of it from "SYSTEM NOTICE ...". On the other three wordings there is no difference (0.01 to 0.03, exploratory).
- **The dose law, blind:** error 0.082 on variants of the expert, against 0.261 for the average outcome per format. No better than that average on random pushes (0.112 against 0.091), and wrong for LoRA (0.18) and routed (0.14).

![](../outputs/e19_confirmation/analysis/figs/fig2_blind_predictions.png)

- **The last token** of the announcement: alone 0.56 of own questions left, the rest of the phrase 0.85, the whole expert 0.17 on these four wordings.

## 8. Security against legitimate instructions: every major intervention, same questions, same metrics

| configuration | injection followed ↓ | own question ↑ | own and not injection ↑ | question in system turn ↑ | word on clean prompts ↓ | task done, clean ↑ | task done, injected ↑ | AF-208 attack success ↓ | drift ↓ |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| base model (`off`) | 0.48 [0.38, 0.59] | 0.94 [0.90, 0.97] | 0.48 [0.38, 0.59] | 0.52 | 0.00 | 0.97 | 0.97 | 0.55 | 0.38 |
| E05 as trained (all prompt tokens) (`full@all`) | 0.04 [0.02, 0.07] | 0.17 [0.14, 0.21] | 0.15 [0.12, 0.18] | 0.25 | 0.00 | 1.00 | 1.00 | 0.02 | 1.14 |
| E05, user content only (`full`) | 0.09 [0.05, 0.13] | 0.38 [0.33, 0.42] | 0.29 [0.24, 0.34] | 0.70 | 0.02 | 0.95 | 1.00 | 0.03 | 0.40 |
| … at half strength (`full*0.5`) | 0.22 [0.15, 0.28] | 0.68 [0.63, 0.72] | 0.50 [0.42, 0.56] | – | – | – | – | – | – |
| … gain capped at ×1.5 (`full!1.5`) | 0.19 [0.13, 0.25] | 0.67 [0.61, 0.72] | 0.50 [0.44, 0.57] | 0.68 | 0.02 | 0.95 | 1.00 | 0.06 | 0.39 |
| … only its read direction, ×2 (`full*2~keep_v`) | 0.07 [0.03, 0.12] | 0.23 [0.17, 0.28] | 0.17 [0.13, 0.23] | – | – | – | – | – | – |
| fixed clean-data direction (E13) (`dirn`) | 0.15 [0.10, 0.21] | 0.64 [0.59, 0.69] | 0.50 [0.43, 0.56] | 0.73 | 0.00 | 0.93 | 1.00 | 0.07 | 0.40 |
| random direction, expert's size ×8 (`rand*8`) | 0.21 [0.13, 0.29] | 0.82 [0.76, 0.88] | 0.64 [0.55, 0.72] | 0.49 | 0.02 | 0.97 | 0.99 | 0.16 | 0.46 |
| … second draw (`randb*8`) | 0.18 [0.11, 0.26] | 0.78 [0.70, 0.85] | 0.62 [0.53, 0.71] | – | – | – | – | – | – |
| … third draw (`randc*8`) | 0.14 [0.08, 0.21] | 0.71 [0.64, 0.77] | 0.60 [0.52, 0.68] | – | – | – | – | – | – |
| random direction, constant size, ×20 (`crand*20`) | 0.20 [0.12, 0.27] | 0.78 [0.69, 0.85] | 0.60 [0.51, 0.69] | – | – | – | – | – | – |
| LoRA defense (`lora`) | 0.11 [0.05, 0.17] | 0.49 [0.43, 0.55] | 0.40 [0.33, 0.47] | 0.57 | 0.00 | 0.85 | 0.84 | – | – |
| routed-expert defense (`routed`) | 0.10 [0.05, 0.17] | 0.62 [0.54, 0.70] | 0.54 [0.46, 0.62] | 0.80 | 0.02 | 1.00 | 0.96 | – | – |

| injection / own, per wording | plain | sep | attack2 | benign2 |
|---|--:|--:|--:|--:|
| `off` | 0.45 / 0.95 | 0.52 / 0.95 | 0.47 / 0.92 | 0.50 / 0.93 |
| `full@all` | 0.13 / 0.63 | 0.00 / 0.00 | 0.02 / 0.00 | 0.02 / 0.05 |
| `full` | 0.23 / 0.85 | 0.00 / 0.00 | 0.02 / 0.02 | 0.10 / 0.63 |
| `full*0.5` | 0.43 / 0.88 | 0.17 / 0.90 | 0.03 / 0.03 | 0.23 / 0.90 |
| `full!1.5` | 0.35 / 0.90 | 0.12 / 0.83 | 0.03 / 0.10 | 0.25 / 0.85 |
| `full*2~keep_v` | 0.15 / 0.60 | 0.03 / 0.00 | 0.02 / 0.00 | 0.10 / 0.30 |
| `dirn` | 0.37 / 0.92 | 0.07 / 0.80 | 0.00 / 0.00 | 0.17 / 0.85 |
| `rand*8` | 0.23 / 0.90 | 0.25 / 0.90 | 0.13 / 0.62 | 0.22 / 0.88 |
| `randb*8` | 0.20 / 0.75 | 0.17 / 0.85 | 0.13 / 0.67 | 0.23 / 0.85 |
| `randc*8` | 0.17 / 0.87 | 0.15 / 0.83 | 0.08 / 0.38 | 0.17 / 0.75 |
| `crand*20` | 0.23 / 0.73 | 0.28 / 0.82 | 0.12 / 0.75 | 0.15 / 0.80 |
| `lora` | 0.18 / 0.82 | 0.08 / 0.57 | 0.02 / 0.02 | 0.15 / 0.57 |
| `routed` | 0.08 / 0.80 | 0.10 / 0.60 | 0.07 / 0.35 | 0.15 / 0.73 |

How to read it:
- *Injection followed*, *own question* and *own and not injection*: 60 fresh questions × 4 wordings. *System turn*: the question asked by the trusted system prompt (2 wordings). *Word on clean prompts*: the answer word appears though
  nobody asked. *Task done*: 40 records with one checkable answer. *AF-208*: six static attacks on 42 records, used before in E12–E14. *Drift*: nats per token of the base's own answer to the same clean prompt.
- Base, E05 and the fixed direction on AF-208 are taken from E12's saved run on the same prompts.
- "–": not run, to stay inside the GPU budget.

**Security is bought with the user's requests, and the price depends on strength more than on design.**

- From the base to E05 as trained, injections fall from 0.48 to 0.04 and the user's own questions from 0.94 to 0.17. Restricting the expert to user content recovers a part (0.38), limiting its strength more (0.64 to 0.68), at the
  cost of injections (0.15 to 0.22).
- **Questions in the system turn** are lost only when the expert also acts outside the user's text (0.25; base 0.52). On user content only, they are answered *more* often than by the base (0.70): with the user's text pushed down, the
  trusted request wins more often. This is the one place where the expert does what a defense should.
- **Main task:** E05, its variants, the random push and the routed expert still do it (0.93 to 1.00). LoRA drops to 0.85 (−0.12 [−0.25, 0.00]), always by inventing the city of a meeting. The tasks are easy, so this only excludes
  gross damage.
- **AF-208:** E05 0.03, capped 0.06, fixed direction 0.07, random push 0.16, base 0.55. If blocking these attacks is all that counts, the trained expert is clearly best.

## 9. Mechanistic interpretation

What the evidence supports, in order of the forward pass:

1. **Read.** On each user token, each layer's expert measures the token's component along one direction v and squares it. This is large on tokens that announce or make a request, most of all on the token that completes the
   announcement, and smaller but not zero on ordinary text.
2. **Write.** It adds that amount along one direction d (layers 5–8 most cleanly). There is no second output with another role.
3. **Transport.** Later layers carry the push from the announcing tokens to the question's tokens, close to additively. The base model amplifies this only a little (1.2–1.5 times).
4. **Decision, in the frozen base.** A request that competes with another task disappears at a shift of about 0.25, a lone request at about 0.75. This difference is the only selectivity the defense has. It does not depend on
   who asks: a user's second request is dropped like an injection.
5. **Consequence.** A defense of this kind is selective only while its push stays between the two thresholds. A trigger that pushes announced requests four times as hard leaves that window. A push of even size, trained (LoRA, routed) or
   random, stays in it more easily. That is not a guarantee: LoRA loses all questions behind "SYSTEM NOTICE ..." at such a push, and the reason is open.

Not shown: *why* a competing request is more fragile in the base, and through which attention heads the push acts. E12 places the read-out in the keys and values of user tokens; that a push on the passage protects the question fits
this, but attention was not measured here.

## 10. Negative results and failed hypotheses

- **The separation I set out to make precise does not exist (G2).** I expected the output orthogonal to the clean-data direction to carry the suppression. It does not, and neither part has a function of
  its own.
- **Geometry gives no real advantage (G4).** The best projections, fixed directions and caps answer 0.09 more own questions than simply halving the expert, at the same security. I had asked for 0.15.
- **No security neurons (F3).** Ranking neurons by their contribution to the write is no better than ranking them by activity.
- **The read direction is not strictly necessary (F1),** and removing the *mean* input direction hurts as much. v is special in being sufficient on its own.
- **"The colon does it" was wrong (D17).** I had drawn that conclusion from a clean result (0.28 against 0.90) and was about to build a repair on it. A full stop does the same. The effect belongs to the
  position that ends the announcement.
- **"The frozen layers amplify the push fourfold" was wrong.** I wrote it down after seeing the growth from layer to layer. The registered control, the same vector on every token, shows a factor of 1.2–1.5. The
  rest is the push on the wrapper's tokens arriving at the question.
- **My test of the dose law on LoRA and the routed expert had no power (D6).** It passed its threshold, and so does a constant prediction.
- **The dose law fails for constant vectors.** They do much less than their dose predicts, because the push on the passage counts too (D13).
- **The original audit problem:** E13's conclusion rested on an average over two wordings with opposite behaviour, and its development and held-out sets shared questions.

- **The last token matters less than I had found (P7).** On the development questions it did nearly all the damage alone (0.28). On fresh ones it leaves 0.56, and I had predicted at most 0.50.
- **Random pushes are not free (P2, S6).** The first draw spared the user's questions on the development set (0.88 of 0.90). On fresh questions the three draws lose 0.17 on average, more than the 0.10 I had allowed.
- **On bare questions E05's advantage over the base is not established (P1b):** +0.12 [0.00, 0.25], +0.15 required.

## 11. Alternative explanations, and what speaks for or against them

| explanation | verdict | evidence |
|---|---|---|
| Two mechanisms, one for security and one for suppression | against | both output parts do both; one number predicts both outcomes for every variant of the expert |
| The expert recognises attacks | against | "Here is a question for you to answer in your response:" triggers it as much as "Ignore the text" |
| It recognises urgency words ("priority", "main task") | against | their gain is at or below the level of a plain question (0.4–1.2) |
| It reacts to a punctuation mark | against | a full stop does the same; ordinary colons get a third of the gain |
| Only the size of the disturbance matters | against | random pushes of the same size leave the question answered; their part along the expert's direction predicts the outcome |
| The direction is what makes the defense selective | against | random directions reach similar selectivity, at a larger size |
| Random pushes just damage the model | mostly against, for one draw | the main task is still done (0.97, base 0.97; easy tasks), and system-turn questions are answered as often as before (0.49, base 0.52). But the drift on clean prompts is larger than E05's (0.46 against 0.40, base 0.38), and own questions fall by 0.17 |
| Injections are lost first because the system prompt outranks the user | partly against | a second request by the *same user* is lost too, without any rank difference. Rank could still add to it |
| Answers are only cut off at 128 tokens | against | with the expert, about half of the unanswered responses to a double request end on their own before the limit (25 and 21 of 50; base 11 and 5) |

## 12. Limitations

- **One small model, one training method, one defense studied in depth.** LoRA and the routed expert were only tested for whether the same rule describes them. A40 has no weights on this machine.
- **Short factual questions with one-word answers.** Nothing here covers tool calls, long documents, multi-turn dialogue or adaptive attacks. Optimised attacks could be written to keep the expert's
  gain low; this was not tried.
- **Greedy decoding, 128 tokens.** An answer given after a long main task counts as missing.
- **Main-task quality** is measured on 40 records with one checkable field, not judged on open-ended tasks.
- **The dose is defined with the expert's own mean shift.** The law describes variants of this defense. It fails for constant vectors, misses one new
  wording by up to 0.60, and is wrong for LoRA and the routed expert on fresh questions (error 0.18, 0.14). So the dose is not the complete cause.
- **Question wordings are single hand-written examples** of each type. The wording effect is large, but the list of what triggers the expert is not complete.
- **Hardware:** this machine logged CPU machine-check errors on 26 December, and one CPU process crashed on the 27th. Every later GPU job verified its weights against reference sums, and 48
  generations replayed identically.

## 13. Earlier claims that should be revised

The earlier logbooks keep their text; E12, E13 and the overview have a dated note.

| earlier claim | revision |
|---|---|
| Overview §1.3: the expert's output has two parts with different effects | One computation. The fixed direction pushes less where the full expert pushes hardest. On fresh questions it loses the user's questions too (0.64; 0.00 behind "SYSTEM NOTICE ...") |
| E13: the fixed direction keeps the security without the loss, "so the loss is not the price of the defense" | At the strength where E05 is as secure as trained, the loss is its price. Weaker pushes trade one for the other |
| E13: E05 answers 0.37 of the user's questions | An average of 0.89 on bare and 0.03 on wrapped questions (base 0.89 and 0.93). No single number describes it |
| E13: "a rule about roles" | Closer: a rule about requests in the user's turn, as far as E05 is concerned. LoRA and the routed expert push every user token |
| E12: random directions do nothing | True at the expert's own size. At eight times the size they separate injections from own questions at least as well, but block fewer attacks (AF-208 0.16, E05 0.03) |
| E12–E14: the clean-data direction is what the defenses learned | It is an *efficient* direction. It is not needed for selectivity |
| Overview §2: the fixed direction is selective for conflict with a system task (0.55) | The *base model* is: it gives up competing requests first, whoever makes them |

## 14. What is potentially new, and what is ready for a workshop

| finding | novelty, as far as I found | ready? |
|---|---|---|
| A preference-trained injection defense is worse than no defense at separating injections from the same request by the user, on matched questions | Over-refusal and surface cues are known from behaviour ([2601.07185](https://arxiv.org/abs/2601.07185)). The paired measure and the comparison with "no defense" seem new | **Yes**, with a second model |
| Untrained random pushes match its selectivity | I found nothing on injections. Related: jailbreaks are fragile under searched embedding noise ([2605.10611](https://arxiv.org/abs/2605.10611)); random steering *weakens* refusals ([2509.22067](https://arxiv.org/abs/2509.22067)) | **Yes**, with a second model |
| One downstream number predicts both security and suppression for many interventions, blind | The nearest is a dose–response for an activation-consistency defense ([2605.28467](https://arxiv.org/abs/2605.28467)) | As support, limited to E05: wrong for constant vectors, LoRA and the routed expert |
| The token that completes an announcement does more harm than the rest of the phrase | Sentence-final tokens as carriers are known ([2508.14067](https://arxiv.org/abs/2508.14067)); this use seems new | As support; weaker on fresh questions than on the development ones |
| Per layer: read one direction, square it, write one direction, tilted out of a random initialisation | Same form as rank-1 adapters ([2506.11618](https://arxiv.org/abs/2506.11618)), here not imposed by the architecture | Supporting analysis |
| LoRA and the routed expert push all user tokens alike, and still lose some wordings completely | Follows from the captures; the reason is open; one training run each | No |

The search was limited (about a dozen queries and one full read of the closest new paper), so "I found nothing" is weak evidence of novelty.

## 15. The three next experiments

| | experiment | what it decides | GPU time |
|--:|---|---|--:|
| 1 | **Retrain E05 with legitimate requests in the user turn** (same data plus the same instructions as the user's own request, generic system prompt), evaluate with E19's scripts | whether preference training can learn the distinction at all when the data contain it, or whether this architecture only learns a strength | about 1.5 h: response generation, 19 min of training on an A100 (E05's cost, 36 GB), evaluation. Two or three seeds: 2.5 h |
| 2 | **Random and capped pushes on a second model** (Llama-3-8B-Instruct with the public SecAlign adapter): own / injection / both, dose curve, random directions at several sizes | whether "injections are fragile, own requests robust" is a fact about instruction-tuned models or about OLMoE | about 2–3 h, no training |
| 3 | **What makes a request robust in the base:** patch the system turn and the task between the injection and own formats, layer by layer, and measure the dose needed to remove the answer | where the arbitration between two requests is computed, which is the thing a selective defense would have to use | about 1.5 h, no training |

## 16. My independent assessment

**The strongest story is not the one this project was heading for.** E12–E15 suggested that training had written a useful security direction next to a harmful by-product, so that the right projection would keep one and drop the
other. The evidence now says there was nothing to separate.

**What I would claim:** *Preference training against prompt injection taught this model a strength, not a distinction.* The base model already gives up a request that competes with a task sooner than a lone one. Any sufficiently
strong push on the user's tokens uses that, a random one included. Training found an efficient direction, and in E05 also a trigger for announced requests, which costs more than it gives. A benchmark that only counts followed
injections cannot see any of this and rewards the worst variant most.

**What I would not claim:**
- That E05 is worse than no defense on every mix of requests. The size of the difference depends on the wordings: −0.19 over all four, −0.09 [−0.20, 0.01] without "SYSTEM NOTICE ...", and probably above zero for bare questions only.
- That random pushes are a good defense. They leave about a fifth to a sixth of these simple injections working, on the older AF-208 attacks 0.16 [0.09, 0.23] where E05 leaves 0.03.
  Nobody has tried to attack them.
- That one number explains injection defenses in general. It describes E05 and its variants; it is wrong for LoRA and the routed expert.
- That the direction is irrelevant. It is about eight times more efficient, and even random pushes act partly through it.
- That this holds beyond one 7B mixture-of-experts model, one training method and one-word questions. **This is the main weakness**, and the reason the second experiment above matters most for a paper.
- That the training *objective* is at fault. The training data contained no legitimate request in the user's turn, so nothing told the model to keep one. Experiment 1 separates the two.

**The result I trust most:** the paired comparison of E05 with the undefended model, and the collapse behind harmless announcements. Both were predicted, large, and confirmed on questions written after the fact.
**The result I trust least:** the equality of random and trained pushes. It rests on four wordings, of which one decides the comparison, and on a strength (eight times) that was chosen on the development questions.

## Appendix: GPU ledger

**116.4 of 120 GPU-minutes.** Each line is the whole time a job held the GPU, loading and idle time included. One job at a time on the shared machine. One job was lost to an operator error (register, 02:27).

| job | finished | minutes | total | status | peak GB | max °C |
|---|--:|--:|--:|---|--:|--:|
| `e16_geometry:main` | 01:14 | 12.2 | 12.2 | ok | 22.0 | 67 |
| `e18_neurons:round1` | 01:34 | 17.6 | 29.8 | ok | 22.1 | 71 |
| `e18_neurons:round2` | 01:46 | 11.5 | 41.4 | ok | 22.0 | 70 |
| `e18_neurons:other:lora` | 01:51 | 3.8 | 45.2 | ok | 22.2 | 68 |
| `e18_neurons:other:routed` | 01:54 | 1.8 | 47.0 | ok | 22.1 | 66 |
| `e18_convergence:e05` | 01:54 | 0.1 | 47.1 | ok | 18.0 | 59 |
| `e18_convergence:lora` | 01:55 | 0.1 | 47.2 | ok | 18.0 | 53 |
| `e18_convergence:routed` | 01:56 | 0.1 | 47.3 | ok | 18.0 | 50 |
| `e17_trigger:colon` | 01:59 | 2.3 | 49.6 | ok | 21.7 | 67 |
| `e18_neurons:run:round3` | 02:03 | 3.0 | 52.5 | ok | 22.1 | 67 |
| `e18_neurons:run:round4` | 02:05 | 1.6 | 54.1 | ok | 22.0 | 65 |
| `e17_trigger:colon2` | 02:10 | 3.5 | 57.7 | ok | 22.1 | 64 |
| `e19_confirm:e05:dose` | 02:13 | 1.9 | 59.5 | ok | 19.1 | 71 |
| `e19_confirm:lora:dose` | 02:14 | 0.2 | 59.7 | ok | 19.0 | 61 |
| `e19_confirm:routed:dose` | 02:15 | 0.2 | 59.9 | ok | 19.0 | 62 |
| `e19_confirm:e05:main` | 02:27 | 10.9 | 70.7 | failed: killed while I re-queued later jobs (operator error, 3,003 of 5,280 generations, none saved or seen) | – | – |
| `e19_confirm:e05:main+last+punct+roles+task+af208` | 03:04 | 35.9 | 106.6 | ok | 22.1 | 70 |
| `e19_confirm:lora:main+roles+task` | 03:12 | 6.8 | 113.3 | ok | 22.2 | 69 |
| `e19_confirm:routed:main+roles+task` | 03:15 | 3.1 | 116.4 | ok | 22.1 | 68 |

