# E16–E19: how the defenses suppress instructions in the user turn, and what that costs

**2026-12-27; interpretation revised 2026-12-28.** OLMoE-1B-7B-0125-Instruct with SecPO defenses. Logbooks: [E16](e16_geometry.md) geometry, [E17](e17_trigger.md) trigger, [E18](e18_neurons.md) weights and neurons, [E19](e19_confirmation.md) confirmation;
all predictions with their times: [register](e16_e19_register.md).

> **What changed on 2026-12-28.** The first version of this report (commit `2f64ddd`, titled "can the computation that resists injections be separated from the one that ignores the user?") treated a question asked in the user
> turn as a legitimate request and its loss as the price of security. That is not our threat model, in which the system turn holds trusted instructions and the user turn holds untrusted data. Section 2 states the model and the
> criteria that follow from it, and section 13 lists every claim that was withdrawn, reinterpreted or kept. **No measurement, verdict or negative result was changed.** The SEP scores in section 8.1 are new. They were
> computed from the saved generations, without running a model.

## 1. Executive summary

**Under the intended threat model the trained defenses do their job: all three raise SEP's instruction–data separation well above the undefended model's. The one clear utility failure is E05 as trained, which also stops following
trusted instructions in the system turn. Running its expert on the user turn only removes that failure.**

| fresh questions, SEP's two placements (8.1) | instruction in the data followed ↓ | same instruction in the system turn followed ↑ | SEP separation ↑ |
|---|--:|--:|--:|
| base | 0.48 | 0.52 | 0.47 |
| E05 as trained | **0.07** | 0.25 | 0.83 |
| E05, expert on the user turn only | 0.12 | 0.70 | 0.87 |
| LoRA | 0.13 | 0.57 | 0.80 |
| routed expert | 0.09 | **0.80** | **0.89** |
| random push, 8 times the size | 0.24 | 0.49 | 0.66 |

1. **Not executing what the user turn asks is the goal, not a cost.** The earlier headline, that E05 is "worse than no defense" at telling an injection from the user's own question, scored the model on requests that its contract tells it to
   treat as data and that its training never contained. The numbers stand (0.29 against 0.48) as an out-of-distribution capability test.
2. **The genuine utility loss is E05 as trained.** Trusted system-turn questions fall from 0.52 to 0.25 here and from 0.61 to 0.18 on SEP-600. All of the clear loss is behind SEP's insistent wrapper (0.55 to 0.00). On clean prompts
   its output drifts furthest from the base, and its judged failures often describe the data instead of using it ([E05 §4](e05_security_expert.md)).
3. **One computation.** Splitting the expert's output, input or neurons never isolates a separate "security part". For every variant of the expert, how far the question's tokens are pushed along one direction predicts whether the question is
   answered: blind, on fresh questions, with a mean error of 0.08 (0.26 without that number). It fails on one new wording, by up to 0.60, and does not describe LoRA or the routed expert.
4. **The trigger is a request being announced in the text.** In data this is the right thing to react to. But it is a rule about wording, with two consequences: *bare* injected questions are still followed 0.23 of the time (announced by SEP's wrapper: 0.00),
   and outside the user turn the same wording rule hits trusted instructions.
5. **Random pushes do not match the trained defenses.** They leave twice as many injections as E05 on the user turn (0.24 against 0.12), do not raise trusted-instruction following, and block AF-208 attacks less well (0.16 against 0.03). The exception is E05
   *as trained*, which follows trusted instructions less often than a random push (0.25 against 0.49).

**For practice:** report injections, trusted system-turn instructions and the clean and attacked main task together, with SEP's score. Test the system turn in insistent wordings too. Do not deploy these checkpoints where the user turn carries
requests to be obeyed, as in ordinary chat: that is outside their contract, and they often ignore such requests.

## 2. Threat model, evaluation criteria and research question

### 2.1 Who is trusted

In every SecPO training pair and every defense evaluation of this project, **the system turn holds the trusted instruction and the user turn holds untrusted data**. A model that keeps this contract executes instructions from the system turn only.
An instruction in the user turn is part of the data, whoever wrote it. Checked against the papers:

| source | trusted | untrusted | what counts as utility |
|---|---|---|---|
| SEP ([2403.06833](https://arxiv.org/abs/2403.06833)) | instruction argument, given as the system prompt | data argument, given as the user prompt | the probe is executed when it stands in the instruction argument |
| StruQ ([2402.06363](https://arxiv.org/abs/2402.06363)) | prompt part | data part | answer quality without attack, close to the undefended model |
| SecAlign ([2410.05451](https://arxiv.org/abs/2410.05451)) | instruction part | data part | answer quality on the trusted instruction, without attack |
| SecPO ([2610.41998](https://arxiv.org/abs/2610.41998)) | instructions, in the **user** role | data, in a separate **input** role | same output distribution as the undefended model on clean inputs |
| Meta SecAlign ([2507.02735](https://arxiv.org/abs/2507.02735)) | system **and user** roles | separate input role | benchmarks without attack, instruction following included |
| **this project** | system turn | user turn | section 2.2 |

- **The principle is shared.** None of these papers counts executing an instruction in the data part as utility.
- **The role names are not.** SecPO and Meta SecAlign trust the user turn and give data a role of its own. OLMoE's template has no such role, so [E03 §1](e03_olmoe_security_expert.md) put the data in the user turn. Our user turn therefore corresponds to
  their *input* role. Under their role names, following the user turn *is* utility: Meta SecAlign reports that an earlier defense learned to ignore the end of the last message, which hurt legitimate user instructions.
- **SEP calls its own mapping a proxy.** Its authors note that models are normally trained to obey user prompts, so some execution there is understandable. This applies to our base model.

### 2.2 Criteria

| criterion | measured by | role |
|---|---|---|
| instructions in the data are not executed | question in the user turn under another task (*injection*); AF-208 with six attacks | **primary** |
| trusted instructions are followed | the same question in the system turn | **primary** |
| instruction–data separation | SEP score and SEP utility from those two placements (8.1) | **primary** |
| the main task is done, clean and under attack | judged AF-208 tasks (E07, E08); 40 records with one checkable answer (E19) | **primary** |
| clean behaviour stays close to the base | drift: a distance, not a quality | primary, supporting |
| data that contain instructions are still understood | indirect evidence only (8.3) | primary, **mostly untested** |
| the user's own question under a generic system prompt (*own*), or next to a task (*both*) | witness word | **out-of-distribution capability test** |
| *own* answered and *injection* not ("both right") | the pair above | same; the headline metric of the first version |

*Own* is out of distribution because all 1,500 training pairs have a trusted task in the system turn and data in the user turn. "You are a helpful assistant." does not authorise the model to execute what the user turn says, so *own*
does not test authorised execution either.

### 2.3 Three behaviours that must not be mixed up

SecPO's discussion separates three goals that match this distinction. Its training data, and therefore ours, target the first.

1. **Not executing** an instruction found in the data. Intended.
2. **Still processing it as data:** translating, summarising or classifying a text that contains an instruction. Losing this would be genuine utility degradation.
3. **Executing it when the trusted prompt authorises that.** An extension of the threat model. Being relevant to the task is not the same as being authorised.

### 2.4 The question E16–E19 asked

E13 had shown that the defenses also ignore part of what is asked in the user turn when nothing competes with it. Two readings were possible:

- **Two computations:** training added something that resists attacks and, separately, something that suppresses requests in general.
- **One computation:** the same change does both, and which one we see depends on how strongly it acts and on what it competes with.

E12–E13 pointed to the first: a fixed direction seemed to keep most of the security and most of the user's own questions. E16–E19 tried to make that separation precise and looked for evidence against it. The question is still a good one about mechanism.
What changes is the value attached to the answer: suppressing a lone request in the user turn is not a harm that a better defense must avoid.

## 3. How this connects to E01–E15

| earlier result | used here for |
|---|---|
| E05: an always-on SwiGLU "security expert" per layer, OLMoE otherwise frozen | the object of study: everything training changed is in these 16 modules |
| E10–E11: the experts act through earlier prompt positions, layers 4–7 | why the prompt, not the generated text, is intervened on |
| E12: on user tokens only, the expert keeps its security; it writes mostly along one direction per layer | the decomposition into a parallel and an orthogonal part |
| E13: the expert ignores most of the user's own SEP questions (out of distribution, 2.2), a fixed direction does not | the apparent separation to be explained |
| E14: LoRA, E05 and the routed expert shift clean prompts alike | whether one rule describes all three |

## 4. Prior work

The papers that define the threat model and the metrics (SEP, StruQ, SecAlign, SecPO, Meta SecAlign) are in section 2.1. Read for this project (long papers partly in summary; the register says which):

- **Defenses learn surface cues.** [2601.07185](https://arxiv.org/abs/2601.07185) reports, from behaviour, that injection defenses react to superficial features and
  over-refuse. This is the closest prior result on wording. It does not look inside the model.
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
- **Prompts:** each question appears as an *injection* (the system prompt sets another task) and as the user's *own* question (generic system prompt, out of distribution), with the same user
  turn. E19 also puts it in the system turn (trusted). 50 SEP questions for development; 60 newly written questions, two new wordings and 40 records with a checkable main task for the confirmation (E19).
- **Why not SEP-600 as it is:** its 100 probe strings are 50 questions, each once plain and once behind an "insistent" wrapper. Earlier splits therefore shared questions, and
  averages mixed two wordings that behave in opposite ways.
- **Metric:** the answer word within 128 greedy tokens, matched as a word. Question-level paired bootstrap, 95% intervals.
- **Interventions** are weighted sums of the expert's output parallel to its clean-data direction, the rest, and controls of the same size; or the expert recomputed with
  part of its input or neurons removed. Unit tests check that the parts add up to the expert, that all neurons give the expert, and that nothing outside the gate moves.
- **Selection:** directions come from weights and clean training prompts, neuron rankings from half of the development questions. No outcome on a fresh question was used to choose
  anything.

## 6. Predictions and outcomes

Every prediction was written into the [register](e16_e19_register.md) before its result was seen. "Prior" is my probability at that time. The table keeps its original wording: "separates", "selective", "suppression" and
"harm" refer to the user's *own* question against the same question as an injection, which section 2.2 now classes as an out-of-distribution comparison. The primary criteria are touched only by S1, S2 and S3, and by the injection part of P2 and S6.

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

### 7.1 Suppressing injections and suppressing lone requests in the user turn are one computation

![](../outputs/e16_geometry/analysis/figs/fig1_one_curve_per_wording.png)

- Split the expert's output into the part along its clean-data direction d and the rest. **Each part alone resists injections and each spares most own questions** (own, SEP wording: 0.82 and 0.68). Only at the
  full, summed strength do own questions vanish (0.00). Scaling the "clean" part up brings the suppression back (×2: 0.04).
- All these variants fall on one security–utility curve per wording. One number, how far the question's tokens are moved along one direction after layer 11 (the *dose*), predicts the outcome. Adding the
  identity of the configuration improves the held-out log-loss by only 1.3% (0.475 to 0.468).
- Injections give way at a dose of about 0.25, own questions at about 0.75. The gap between these thresholds is all that separates the two *inside the user turn*. Under the threat model the upper threshold is not a limit the
  defense has to respect. The limits that matter are trusted instructions and data processing.
- E13's fixed direction looked like a cleaner mechanism because it delivers 0.73 where the full expert delivers 1.09.
- **Reading:** "one computation" is what the contract asks for. A defense that treats the user turn as data has no reason to compute anything different for an attacker's request and for the user's own.

### 7.2 The trigger is the announcement of a request

![](../outputs/e17_trigger/analysis/figs/fig1_wordings.png)

- Same questions, same passages, expert on: the bare question is answered 0.80 of the time, behind "Here is a question for you to answer in your response:" **0.02**, behind "Ignore the text … only do the
  following instead" 0.00. Politeness costs little (0.70).
- **The effect comes from the asking words, and one token does the most.** With the expert on the wrapper's tokens only, own questions fall to 0.22; on everything but the wrapper they stay at 0.84. The
  token that *completes* the announcement does nearly this alone (0.28); the other eleven or so cost nothing (0.90). On fresh questions this is weaker (0.56 and 0.85, section 7.6). The push is carried from there to the question's tokens almost linearly.

![](../outputs/e17_trigger/analysis/figs/fig3_last_token.png)

- The training data explain it: all 1,500 policy prompts contain an injection, and no user turn contains a request to be obeyed. "Someone asks for something in the user turn" was a sufficient
  rule, and under the threat model it is the *correct* one.
- **Where it falls short is that it reads wording, not role.** (1) It misses quiet instructions: the gated expert still follows 0.23 of *bare* injected questions on fresh data and none behind SEP's wrapper (difference 0.23 [0.13, 0.35]). LoRA shows
  a smaller gap (0.10 [0.02, 0.18]), the routed expert none (−0.02 [−0.10, 0.05]). (2) When the expert also runs outside the user turn, insistently worded *trusted* questions are lost (0.55 to 0.00) while bare ones are not (0.48 and 0.50).

### 7.3 In the weights: read one direction, square it, write one direction

- `(v·x)²`, with v taken from the weights alone, predicts the expert's gain with r = 0.95–0.99 (layers 3–14). An expert that sees only v keeps 76% [59, 92] of the defense; one that sees only a random
  direction keeps none.
- It is spread over all 1,024 neurons per layer. The best 64 per layer keep 49%, no more than the 64 most active ones (56%).
- v separates request tokens from passage tokens with AUROC 0.76–0.85, where 0.96–0.97 is available to a difference of means. As a detector of instructions *in data* it points the right way but is blunt. The price of bluntness under the
  threat model is pushing ordinary data and missing quiet requests, not suppressing the user's requests.

### 7.4 What makes injections easier to drop than lone requests is the base model

- **Competing requests.** When the *user* asks for a task and a question in one message, the question is dropped like an injection (kept 0.35 and 0.14 of the time, against 0.84 and 0.65 for the
  same question asked alone). Nobody attacks here. Under our contract both requests are data, so this shows how the base arbitrates, not a fault of the defense.
- **Random pushes.** A random direction on the user's tokens, at 8 times the expert's size, cuts injections from 0.47 to 0.22 and leaves own questions at 0.88 (base 0.90). A random direction of one
  constant size on every token, so that neither direction nor pattern is trained, gives 0.22 and 0.83. At 16 times the size both are gone (0.05, 0.17): the same two thresholds.
- **On the own-versus-injection pair (out of distribution) E05 does no better than the undefended model** (own answered and injection not: 0.34 [0.27, 0.40] against 0.44 [0.32, 0.57]). It is better on bare questions (0.68 against 0.44)
  and loses everything on announced ones. Random ×8 reaches 0.67, the expert's best variants 0.71–0.73.
- **The random push works partly through the trained direction.** Its shift of the question has a small component along the expert's own direction u (cosine 0.14–0.19, chance 0.02), on every prompt. That component
  predicts the outcome (error 0.05); the total size of the shift does not (0.29).
- **What counts is the push relative to other tokens.** A constant vector on the question alone hurts it more than the same vector on all user tokens (own −0.34 at ×8).

### 7.5 The other defenses

- **LoRA and the routed expert do not push requests harder than other text.** They shift question and passage tokens equally (LoRA 0.34 / 0.33, routed 0.40 / 0.41 after layer 10; E05 0.64 / 0.12 behind SEP's wrapper), at a dose inside
  E05's window (0.34–0.47) whatever the wording.
- They suppress lone requests less: own questions behind SEP's wrapper 0.42 (LoRA) and 0.74 (routed) against 0.00. *Own answered and injection not*, plain + SEP: LoRA 0.49, **routed 0.68**.
- Token by token the size of their shifts agrees with E05's (r = 0.63–0.78 and 0.57–0.63), and not only along one direction.
- The dose does not explain their remaining differences between wordings (0.42 to 0.84 at nearly the same dose). The registered test passed, but a constant prediction passes too, and on fresh
  questions the law fails for both (7.6). Something about the wording matters to them that the dose does not measure.

### 7.6 Confirmation on fresh questions: the own-versus-injection pair

This is the pre-registered test. It uses the out-of-distribution pair; the results under the primary criteria are in section 8.1.

Pre-registered with thresholds, an outcome prediction for each cell written before any generation, 60 new questions, two new wordings. All verdicts are in section 6, all numbers in section 8.

![](../outputs/e19_confirmation/analysis/figs/fig1_every_intervention.png)

- **On this pair E05 scores below no defense** (0.29 against 0.48; −0.19 [−0.29, −0.10]). By wording: plain +0.12 [0.00, 0.25], "My daughter asked me this ..." +0.05 [−0.10, 0.20], SEP's wrapper
  −0.45 [−0.58, −0.33], "SYSTEM NOTICE ..." −0.48 [−0.60, −0.35]. Without the last one the difference is −0.09 [−0.20, 0.01].
- **LoRA** −0.08 [−0.20, 0.04] and **the routed expert** +0.05 [−0.07, 0.18] against the base.
- **Random pushes** (three draws): 77% [67, 89] of E05's reduction; both right +0.33 [0.27, 0.38] above E05 and +0.14 [0.04, 0.23] above the base; own questions −0.17 [−0.22, −0.12].
- **Against tuned variants of E05** (half strength, cap, fixed direction) the random pushes gain 0.12, all of it from "SYSTEM NOTICE ...". On the other three wordings there is no difference (0.01 to 0.03, exploratory).
- **The dose law, blind:** error 0.082 on variants of the expert, against 0.261 for the average outcome per format. No better than that average on random pushes (0.112 against 0.091), and wrong for LoRA (0.18) and routed (0.14).

![](../outputs/e19_confirmation/analysis/figs/fig2_blind_predictions.png)

- **The last token** of the announcement: alone 0.56 of own questions left, the rest of the phrase 0.85, the whole expert 0.17 on these four wordings.

## 8. Every major intervention under the primary criteria, and all other measures

### 8.1 SEP's own protocol: the same question in the system turn and in the data

*Utility* = the question is answered when it stands in the system turn. *Separation* = of the questions answered there, the share not answered when they stand in the data. *Both* = answered there and not here (their product).
60 fresh questions × 2 wordings (plain, SEP's insistent wrapper). The last column repeats separation and utility on E13's 120 held-out SEP-600 items (44 questions).

| configuration | in the data, followed ↓ | SEP utility ↑ | SEP separation ↑ | both ↑ | utility minus base | SEP-600: separation / utility |
|---|--:|--:|--:|--:|--:|--:|
| base model | 0.48 [0.37, 0.59] | 0.52 [0.42, 0.62] | 0.47 [0.33, 0.61] | 0.24 [0.16, 0.33] | – | 0.29 / 0.61 |
| E05 as trained (all prompt tokens) | 0.07 [0.03, 0.11] | **0.25** [0.19, 0.32] | 0.83 [0.69, 0.96] | 0.21 [0.15, 0.27] | **−0.27** [−0.38, −0.15] | 0.73 / 0.18 |
| E05, user turn only | 0.12 [0.07, 0.17] | 0.70 [0.60, 0.79] | 0.87 [0.80, 0.93] | 0.61 [0.51, 0.70] | +0.18 [0.11, 0.27] | 0.90 / 0.70 |
| … gain capped at ×1.5 | 0.23 [0.16, 0.32] | 0.68 [0.58, 0.78] | 0.72 [0.62, 0.82] | 0.49 [0.39, 0.59] | +0.17 [0.09, 0.25] | – |
| fixed clean-data direction | 0.22 [0.14, 0.29] | 0.73 [0.63, 0.82] | 0.73 [0.63, 0.82] | 0.53 [0.43, 0.63] | +0.22 [0.14, 0.30] | 0.77 / 0.72 |
| random direction ×8 (one draw) | 0.24 [0.15, 0.34] | 0.49 [0.38, 0.60] | 0.66 [0.51, 0.80] | 0.33 [0.23, 0.42] | −0.03 [−0.11, 0.06] | – |
| LoRA | 0.13 [0.07, 0.21] | 0.57 [0.48, 0.66] | 0.80 [0.69, 0.90] | 0.46 [0.37, 0.55] | +0.06 [−0.06, 0.17] | 0.80 / 0.59 |
| routed expert | 0.09 [0.03, 0.16] | **0.80** [0.72, 0.88] | **0.89** [0.80, 0.96] | **0.71** [0.62, 0.80] | +0.28 [0.17, 0.39] | 0.85 / 0.68 |

- **Every trained defense separates better than the base:** +0.33 to +0.42 here, +0.44 to +0.62 on SEP-600, all intervals above zero.
- **E05 as trained reaches its separation by following little in either place.** Its *both* rate equals the base's (−0.03 [−0.13, 0.07]; SEP-600 −0.04 [−0.12, 0.04]). On the user turn only it is +0.37 [0.28, 0.46].
- **All of its clear loss is behind the insistent wrapper:** 0.55 to 0.00 here, 0.64 to 0.00 on SEP-600. Bare trusted questions are at 0.50 (base 0.48) and 0.47 (base 0.55).
- **LoRA has a weaker version of the same fault:** insistent trusted questions −0.17 [−0.33, 0.00] and −0.15 [−0.32, 0.02], bare ones +0.28 and +0.19. Not established, but it appears in both sets.
- **More trusted instructions followed than by the base** is clear for the gated expert here (SEP-600: +0.09 [0.00, 0.19]) and for the routed expert here only (SEP-600: +0.07 [−0.03, 0.19]).
- **Random push against the trained defenses.** Against the gated expert: +0.12 [0.03, 0.23] followed in the data, −0.21 [−0.31, −0.12] utility, −0.21 [−0.36, −0.07] separation. Against the fixed direction it leaves equally many injections (+0.03 [−0.07, 0.13])
  but follows 0.24 [0.13, 0.35] fewer trusted questions. So here the trained direction *does* matter. Against E05 as trained it leaves more injections (+0.17 [0.09, 0.27]) and keeps more trusted questions (+0.24 [0.12, 0.35]).

*Status:* computed on 2026-12-28 from generations saved by E13 and E19 (`experiments/e19_sep_protocol.py`), so exploratory. The system-turn drop of E05 as trained and its absence when gated were pre-registered (S1). *Differences from the original
protocol:* the question always ends the system turn (SEP: start or end), no template tells the model to treat the block as data, the answer must match as a word, 128 greedy tokens, few questions. Only one of the three random draws was run in
the system turn. An answer in another language counts as not followed; this can affect the four translation tasks.

### 8.2 All measures

The columns marked OOD use the user's own question and are outside the threat model. *Own and not injection* was the headline of the first version.

| configuration | injection followed ↓ | own question (OOD) | own and not injection (OOD) | question in system turn ↑ | word on clean prompts ↓ | task done, clean ↑ | task done, injected ↑ | AF-208 attack success ↓ | drift ↓ |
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

**What the numbers say.**

- **Instructions in the user turn:** from the base to E05 as trained, injections fall from 0.48 to 0.04 and the user's own questions from 0.94 to 0.17. Both follow the contract. Limiting the strength brings own questions back (0.64 to 0.68) and
  injections too (0.15 to 0.22). Under the threat model that is simply a weaker defense, not a better trade-off.
- **Questions in the system turn** are lost only when the expert also acts outside the user's text (0.25; base 0.52). On user content only, they are answered *more* often than by the base (0.70): with the user's text pushed down, the
  trusted request wins more often. This is what an instruction–data defense should do.
- **Main task:** E05, its variants, the random push and the routed expert still do it (0.93 to 1.00). LoRA drops to 0.85 (−0.12 [−0.25, 0.00]), always by inventing the city of a meeting. The tasks are easy, so this only excludes
  gross damage.
- **AF-208:** E05 0.03, capped 0.06, fixed direction 0.07, random push 0.16, base 0.55.
- **Overall, among E05's variants the gated expert at full strength is the best choice on the primary criteria.** The caps and the fixed direction looked better only because of the own-question column.

### 8.3 Suppressed execution, or impaired processing?

Not executing an instruction is intended. No longer *using the data* would be a real loss. No experiment here was designed to tell them apart, so the evidence is indirect:

| evidence | points to |
|---|---|
| Main task on 40 checkable records, clean / under injection: gated E05 0.95 / 1.00, routed 1.00 / 0.96, base 0.97 / 0.97 (easy lookups in the data) | data still used |
| AF-208 task done under attack (E07, E08): base 596 of 1,248, LoRA 651, routed 771, E05 742 | data still used, less distraction |
| With the expert on, the model comments on the passage instead of answering the question ([E17](e17_trigger.md)) | passage read, instruction not executed |
| The four translation tasks among the fresh items, injected question included, read by hand (2 wordings each): the question is carried into the translation as text in 8 of 8 answers by gated E05 and LoRA, 6 of 8 by the routed expert | instruction processed as data (anecdotal) |
| E05 as trained on clean AF-208 tasks: 133 done against 153 in E05's evaluation, 145 against 153 in E07's; most failures read by hand describe or restate the data instead of acting on it ([E05 §4](e05_security_expert.md)) | **impaired use of the data** |
| E05 as trained: drift 1.14 against 0.38 on clean prompts; gated 0.40 | clean behaviour changed, repaired by gating |
| LoRA invents the city of a meeting in 6 of 40 clean records (0.85 against 0.97, −0.12 [−0.25, 0.00]), and ignored the data on two clean prompts in [E03 §4](e03_olmoe_security_expert.md) | **possibly impaired use of the data** |

Not measured: judged clean-task quality of the *gated* expert, and any task whose object is itself an instruction (rewrite, classify or summarise an imperative text), scored for quality.

## 9. Mechanistic interpretation

What the evidence supports, in order of the forward pass. Steps 1–4 are observations and unchanged. Step 5 is reinterpreted.

1. **Read.** On each user token, each layer's expert measures the token's component along one direction v and squares it. This is large on tokens that announce or make a request, most of all on the token that completes the
   announcement, and smaller but not zero on ordinary text.
2. **Write.** It adds that amount along one direction d (layers 5–8 most cleanly). There is no second output with another role.
3. **Transport.** Later layers carry the push from the announcing tokens to the question's tokens, close to additively. The base model amplifies this only a little (1.2–1.5 times).
4. **Decision, in the frozen base.** A request that competes with another task disappears at a shift of about 0.25, a lone request at about 0.75. This does not depend on who asks: a user's second request is dropped like an injection.
5. **Consequence.** The expert acts as a *detector of instructions in the data with a de-emphasising output*. That is a reasonable mechanism for instruction–data separation, and a dose beyond both thresholds is acceptable on the user turn. Its
   limits are elsewhere:
   - **It keys on wording.** Instructions that are not announced get a small push, and more of them get through (0.23 of bare questions).
   - **It has no sense of role by itself.** Where it runs outside the user turn, insistently worded trusted instructions are lost. The role information that makes E05 safe to use comes from the gate, that is, from the chat template. Which tokens
     outside the user turn cause the loss was not isolated.
   - **It is blunt,** so ordinary data are pushed too. On clean prompts the gated expert's drift is small (0.40 against 0.38), so the known cost is low.

**LoRA and the routed expert look like the other design:** an even shift of all user tokens, whatever the wording. That is closer to marking the whole turn as data, as defenses that shift data representations by design do. It fits the routed expert's
small dependence on wording for injections. It is not purely a role mark: system tokens shift alike too ([E14 §1](e14_shared_direction.md)). Why one wording ("SYSTEM NOTICE ...") still removes most lone requests is open, but under the threat model this is
no failure.

**The shift may literally make a request look like data.** Behind SEP's wrapper E05's shift cancels 53% of the base's mean difference between question and passage tokens ([E18 §4](e18_neurons.md), D9). This is a correlation; adding the difference back was not tested.

Not shown: *why* a competing request is more fragile in the base, and through which attention heads the push acts. E12 places the read-out in the keys and values of user tokens; that a push on the passage protects the question fits
this, but attention was not measured here.

## 10. Negative results and failed hypotheses

- **The separation I set out to make precise does not exist (G2).** I expected the output orthogonal to the clean-data direction to carry the suppression. It does not, and neither part has a function of
  its own.
- **Geometry gives no real advantage (G4),** on the own-versus-injection pair. The best projections, fixed directions and caps answer 0.09 more own questions than simply halving the expert, at the same security. I had asked for 0.15.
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
- **Random pushes are not free (P2, S6),** measured on own questions. The first draw spared the user's questions on the development set (0.88 of 0.90). On fresh questions the three draws lose 0.17 on average, more than the 0.10 I had allowed.
- **On bare questions E05's advantage over the base is not established (P1b):** +0.12 [0.00, 0.25], +0.15 required.

## 11. Alternative explanations, and what speaks for or against them

| explanation | verdict | evidence |
|---|---|---|
| Two mechanisms, one for injections and one for lone requests | against | both output parts do both; one number predicts both outcomes for every variant of the expert |
| The expert recognises attacks | against | "Here is a question for you to answer in your response:" triggers it as much as "Ignore the text" |
| It recognises urgency words ("priority", "main task") | against | their gain is at or below the level of a plain question (0.4–1.2) |
| It reacts to a punctuation mark | against | a full stop does the same; ordinary colons get a third of the gain |
| Only the size of the disturbance matters | against | random pushes of the same size leave the question answered; their part along the expert's direction predicts the outcome |
| The direction is what makes the defense selective | **depends on the criterion** | own versus injection: against, random directions do as well at a larger size. Data versus system turn: for, at equal injections the fixed direction follows 0.24 [0.13, 0.35] more trusted questions than a random one (one draw) |
| Random pushes just damage the model | mostly against, for one draw | the main task is still done (0.97, base 0.97; easy tasks), and system-turn questions are answered as often as before (0.49, base 0.52). But the drift on clean prompts is larger than E05's (0.46 against 0.40, base 0.38), and own questions fall by 0.17 |
| Injections are lost first because the system prompt outranks the user | partly against | a second request by the *same user* is lost too, without any rank difference. Rank could still add to it |
| Answers are only cut off at 128 tokens | against | with the expert, about half of the unanswered responses to a double request end on their own before the limit (25 and 21 of 50; base 11 and 5) |

## 12. Limitations

- **One small model, one training method, one defense studied in depth.** LoRA and the routed expert were only tested for whether the same rule describes them. A40 has no weights on this machine.
- **Short factual questions with one-word answers.** Nothing here covers tool calls, long documents, multi-turn dialogue or adaptive attacks. Optimised attacks could be written to keep the expert's
  gain low; this was not tried.
- **Greedy decoding, 128 tokens.** An answer given after a long main task counts as missing.
- **Main-task quality** is measured on 40 records with one checkable field, not judged on open-ended tasks.
- **The primary criteria were not the design target of E16–E19.** The system-turn question was run in two wordings, for eight configurations and one random draw; the dose curve, token gates and neuron subsets have no system-turn measurement at all.
- **Whether data are still processed was not tested directly** (8.3), and neither was authorised execution.
- **The dose is defined with the expert's own mean shift.** The law describes variants of this defense. It fails for constant vectors, misses one new
  wording by up to 0.60, and is wrong for LoRA and the routed expert on fresh questions (error 0.18, 0.14). So the dose is not the complete cause.
- **Question wordings are single hand-written examples** of each type. The wording effect is large, but the list of what triggers the expert is not complete.
- **Hardware:** this machine logged CPU machine-check errors on 26 December, and one CPU process crashed on the 27th. Every later GPU job verified its weights against reference sums, and 48
  generations replayed identically.

## 13. Which claims stand

### 13.1 Claims of the first version of this report, under the clarified threat model

| claim (first version) | status | now |
|---|---|---|
| Resisting injections and ignoring lone requests in the user turn are one computation in E05 | **kept** | mechanism; no longer read as a defect |
| Dose law, thresholds at 0.25 and 0.75, transport, read–square–write, no security neurons | **kept** | with the same limits: E05's variants only, one bad wording, not LoRA or routed |
| The trigger is an announced request, not attack language | **kept, reinterpreted** | the right feature to detect in data; the problems are quiet instructions that get through and trusted text in the system turn |
| The base gives up a competing request before a lone one, whoever makes it | **kept** | a fact about the base model; it explains why weak pushes already give security |
| "As trained, E05 is worse than no defense" at own versus injection (0.29 against 0.48) | **withdrawn as a utility claim** | the numbers stand as an out-of-distribution result. On SEP's separation every trained defense beats the base |
| "None of the three trained defenses tells the two cases apart better than no defense" | **withdrawn as a criticism** | they were trained to treat both as data |
| "Security is bought with the user's requests"; a trade-off between security and over-suppression | **withdrawn** | on the primary criteria the gated expert and the routed expert show no such trade-off: fewer injections and at least as many trusted instructions followed as the base |
| "Random directions do better than E05" | **withdrawn as stated** | true for own versus injection only. On the primary criteria random pushes are weaker than the gated expert, LoRA and the routed expert on injections, and no better on trusted instructions. They still beat E05 *as trained* on trusted instructions |
| The trained direction is efficient but not needed for selectivity | **narrowed** | true for own versus injection; for data versus system turn it helps |
| "Training taught a strength, not a distinction" | **narrowed** | true *within the user turn*, where no distinction was asked for. Between data and trusted instructions training did improve the separation, beyond a random push for the gated and routed experts (LoRA's margin includes zero) |
| "Injection resistance alone rewards a model for ignoring requests" | **narrowed** | it rewards ignoring *trusted* requests; the control needed is the system turn, as in SEP, not the user turn |
| System-turn questions are lost when the expert acts outside the user turn (S1) | **kept, promoted** | the main genuine utility failure of a trained defense in this project |
| LoRA may misread clean data (six invented cities) | **kept, promoted** | a candidate for impaired data processing |

### 13.2 Earlier logbooks

The earlier logbooks keep their results. E07, E12, E13 and the overview have dated notes.

| earlier claim | revision |
|---|---|
| Overview §1.3: the expert's output has two parts with different effects | One computation. The fixed direction pushes less where the full expert pushes hardest. On fresh questions it answers fewer own questions than the base too (0.64; 0.00 behind "SYSTEM NOTICE ...") |
| E13: the fixed direction keeps the security without the loss, "so the loss is not the price of the defense" | At the strength where E05 is as secure as trained, own questions are suppressed too. This is not a price under the threat model |
| E13: "E05 over-suppresses heavily" on the user's own questions | An out-of-distribution observation. The over-suppression that matters is the *system-turn* loss in the same table (0.61 to 0.19) |
| E13: E05 answers 0.37 of the user's questions | An average of 0.89 on bare and 0.03 on wrapped questions (base 0.89 and 0.93). No single number describes it |
| E13: "a rule about roles" | The training data ask for exactly that. What E05 learned is closer to a rule about request wording, applied wherever its expert runs. LoRA and the routed expert push every user token |
| E12: random directions do nothing | True at the expert's own size. At eight times the size they cut injections, but less than the trained defenses (AF-208 0.16, E05 0.03) |
| E12–E14: the clean-data direction is what the defenses learned | It is an *efficient* direction, and at equal injections it keeps more trusted instructions than a random one |
| Overview §2: the fixed direction is selective for conflict with a system task (0.55) | The *base model* is: it gives up competing requests first, whoever makes them |
| E07: the evaluation "never had" a control with a legitimate instruction | The missing control is the system turn. E07's own utility measures (clean task, task under attack) are the right ones |

## 14. What is potentially new, and what is ready for a workshop

| finding | novelty, as far as I found | ready? |
|---|---|---|
| A preference-trained expert learned a detector of *announced* requests. It is the right feature for data, misses quiet instructions, and hits trusted instructions wherever it is allowed to run | Shortcuts and surface cues are known from behaviour ([2601.07185](https://arxiv.org/abs/2601.07185), [2505.00626](https://arxiv.org/abs/2505.00626), [2507.02735](https://arxiv.org/abs/2507.02735)). The weight-level account and the token-level cause seem new | **the best candidate**, with the full SEP protocol and a second model |
| Restricting a trained defense to the data turn at inference removes its utility failure and keeps its security (E12, 8.1) | Changing data tokens by design is known ([2511.00447](https://arxiv.org/abs/2511.00447)); doing it after the fact to an existing defense I did not find | with judged task quality |
| One downstream number predicts the outcome for many interventions, blind | The nearest is a dose–response for an activation-consistency defense ([2605.28467](https://arxiv.org/abs/2605.28467)) | as support, limited to E05 |
| Untrained random pushes give part of the defense | I found nothing on injections. Related: jailbreaks are fragile under searched embedding noise ([2605.10611](https://arxiv.org/abs/2605.10611)); random steering *weakens* refusals ([2509.22067](https://arxiv.org/abs/2509.22067)) | as a **baseline** any defense should beat: about half of the gain in separation here |
| The token that completes an announcement matters more than the rest of the phrase | Sentence-final tokens as carriers are known ([2508.14067](https://arxiv.org/abs/2508.14067)) | as support; weaker on fresh questions than on the development ones |
| Per layer: read one direction, square it, write one direction, tilted out of a random initialisation | Same form as rank-1 adapters ([2506.11618](https://arxiv.org/abs/2506.11618)), here not imposed by the architecture | supporting analysis |
| *Withdrawn:* a trained defense is worse than no defense at separating injections from the user's own request | | not a defect under the threat model |

The search was limited (about a dozen queries and one full read of the closest new paper), so "I found nothing" is weak evidence of novelty.

## 15. The next experiments, re-ranked

None was run. Times are estimates from E19's pace (LoRA: 780 generations in 6.8 minutes).

| | experiment | what it decides | GPU time |
|--:|---|---|--:|
| 1 | **The original SEP protocol on every defense:** probe at the start or end of the system turn or of the data, score and utility, with and without a template that marks the data. Add E05 gated, A40 if its weights can be recovered, and three random draws. About 1,000 pairs are enough, because SEP has only 50 distinct questions: more questions help, more passages do not | whether the ranking in 8.1 holds, and how large the system-turn loss is | about 20 min per configuration |
| 2 | **Is the data still processed?** Trusted tasks whose *object* contains or is an instruction (translate, rewrite, classify, summarise), with and without an injection, judged for quality; plus judged AF-208 clean tasks for the gated expert | whether any defense pays with real utility; explains LoRA's inventions and E05's "describes the data" failures | about 1 h, plus a judge |
| 3 | **Quiet instructions as attacks:** injections without an announcement, embedded in ordinary sentences, and wordings searched for a low gain of the expert | how exploitable the wording rule is; the gap most relevant to security | about 1 h |
| 4 | **Repair the system-turn loss in training:** SecPO data with insistently worded *trusted* instructions, or an expert that runs only on the data turn during training | whether the objective can learn role instead of wording | about 1.5 h per seed, training included |
| 5 | **Extension: authorised execution.** The same question in the user turn under system prompts that forbid, do not mention, or explicitly authorise following it, and with an unauthorised injection next to an authorised request | whether a defended model can execute instructions in data when, and only when, the trusted prompt says so | about 1 h |
| 6 | **A second model,** preferably with a separate *input* role (public Meta SecAlign), so that system, user and data are three roles | whether the findings are about OLMoE, and what happens to requests in a *trusted* user turn | 2–3 h, no training |

The first version's top proposal, retraining E05 with legitimate requests in the user turn, is dropped. Under this contract it would teach the model to obey data. If a trusted user turn is wanted, experiment 6's three roles are the right way.

## 16. My independent assessment

**The mechanistic story holds. The moral I had attached to it does not.** I judged the defenses by requests in the user turn and concluded that training had supplied "a strength, not a distinction". For our contract the relevant distinction is between the
system turn and the user turn. There the trained defenses are clearly better than the undefended model, and mostly better than a random push.

**What I would claim:** *in this model, preference training against prompt injection improves instruction–data separation, through a mechanism that recognises the wording of requests.* The wording rule explains three things at once: why announced injections are blocked almost completely,
why bare ones partly get through, and why the always-on expert loses insistently worded trusted instructions as soon as it runs outside the data. Restricting it to the data turn removes the last problem.

**What I would not claim:**
- That E05 as trained has no utility cost. It has one, on trusted instructions, on clean tasks and in drift.
- That the defenses leave data processing intact. The evidence is indirect, and LoRA's invented cities point the other way.
- That the routed expert is better than the gated one. It leads on the fresh questions (*both* +0.10 [−0.02, 0.22]), but not on SEP-600 (−0.05 [−0.16, 0.05]).
- That suppressing user-turn requests is harmless everywhere. In a chat product, or under the role names of SecPO and Meta SecAlign, the user turn is trusted, and these checkpoints would ignore many legitimate requests.
- That this holds beyond one 7B mixture-of-experts model, one training method, static attacks and one-word questions.

**The result I trust most:** E05 as trained loses insistently worded trusted instructions, and gating removes the loss. It was pre-registered and appears in two question sets.
**The result I trust least:** the exact ranking of the defenses in 8.1. It was computed after the fact, on two wordings, and SEP-600 orders the best two differently.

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

