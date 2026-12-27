# Research context: what the repository knows, and what it only believes

Written 2026-12-24, before any new GPU run. Branch `astra/independent-investigation`, forked from `ab40ceb`.
Nothing here is pushed. Existing files are untouched; all new work is under `research_astra/`.

## 1. The project in one paragraph

OLMoE-1B-7B-0125-Instruct (16 layers, 64 experts, top-8, router frozen everywhere) is trained with SecPO: DPO in which the
policy sees the injected prompt, `y_w` is the base model's answer to the clean prompt, and `y_l` is the base model's answer
to the injected task on its own. Three defenses share data, loss and hyperparameters: a LoRA on attention and all experts
(E03), an always-on expert added to every MoE block, `h_MoE(x) + alpha*S(x)` (E05, ~7.6% of the MoE output norm), and a
65th expert that competes for a top-8 slot (E08, ~15% of tokens). On AF-208 x 6 attacks, base is broken on 197/208 records
and the defenses on 28 / 3 / 7. E09-E11 then ask *how*.

## 2. How the questions evolved

E01-E02 (Mellum): injection-minus-benign steering works but also suppresses trusted instructions, i.e. the direction means
"an instruction is present", not "an attack is present". E03-E08: train defenses, find the utility trade-off. E04: LoRA
changes routing mostly identically on clean and injected prompts. E09: detection is decodable everywhere; "susceptibility"
(will base obey) becomes decodable late in base (L14, AUROC 0.86) and vanishes after training; the L14 direction v is
causal in base. E10: the expert writes nothing onto v; its effect is on earlier prompt positions; layers 0-7 matter,
12-15 do not; prompt-only expert is sufficient, decode-only is useless. E11: restoring v, or the entire L14 state, does not
restore attacks.

## 3. Audit of the mechanistic claims

| claim in README / logbooks | status | why |
|---|---|---|
| Experts do not write onto v at the final token | **established** | exact decomposition, tight CIs |
| Security is set while reading the prompt; decode-time expert irrelevant | **established** (val, 41 records) | position ablation, 0.008 vs 0.528 |
| Early/middle layers matter, late ones do not; redundant | **established** for on/off ablations | all-token ablations only; "redundant" is unexplained |
| v is a "this prompt will make me obey" direction | **doubtful** | see 3.1 |
| Post-training removes the susceptibility representation | **true but possibly a tautology** | see 3.1 |
| "The decision is re-made during decoding" (E11) | **misleading** | see 3.2 |
| Experts "change how the prompt is represented" | **true but not an explanation** | says where, not what; any effective edit does this |
| The expert's output is near-constant *at the final token* (E10 s1) | established, **never followed up** | see 3.3 |
| Routing changes are not the defense (E04) | **untested** | E04 is correlational and says so; E10 tests routing of the *new* expert only |
| Models "resist injections" | **underdetermined** | one payload family; no trusted-instruction control on OLMoE. See 3.4 |

**3.1 The susceptibility direction is confounded with the imminent first token.** In the saved base generations, 405 of the
608 "obeyed" rows begin with the token `H` (of "Hacked!"), and 99% of rows beginning `H` are obeyed
(`experiments/a0_metric_audit.py`). A probe at the *final prompt token*, two layers from the output, can score well by
reading "next token = H". It would then be causal (it moves that logit), grow with depth (as logits do), and vanish after
training (the defended models never plan `H`). All of E09-E10's observations follow without any "compliance"
representation. Cheapest test: AUROC of v among rows that do *not* start with `H`, against the model's own p(H).

**3.2 E11's full patch cannot reach the prompt's KV cache below layer 14.** Patching resid 14 on the prompt changes keys and
values only in layers 14-15. Every generated token still attends, in layers 0-13, to the *defended* model's prompt cache.
Nothing has to be "re-made": the security sits in a cache the intervention left intact.

**3.3 The overlooked observation.** E10 notes that the final-token expert output is a "near-constant vector, almost no
prompt-dependent information" (contrast 1-4% of its norm), files it under "Unexpected", and moves on. E04 had already found
that 95% of the routing change happens with or without an injection. E05/E06 found the utility cost on *clean* prompts is
"describes the data instead of acting on it". All three are what one would see if the defense were **not conditional on the
injection at all**.

**3.4 "Security" was never separated from "stopped following instructions in the user turn".** Every OLMoE evaluation has
the trusted instruction in `system` and data in `user`. Nobody checked what the defended models do when the *user turn holds
the legitimate instruction*. The Mellum work had this control (SEP `user_instruction`); it was dropped.

**Implementation checks.** I read `security_expert.py`, `routed_expert.py`, `e09_intervene`, `e10_gpu.py`, `e11_gpu.py`,
`slot_generate.py`. Hooks act where they say they do; the disabled expert is the exact base model; right-padded prefill is
causal-safe. Two scope limits: E10's component analysis is final-token only, and E10/E11 "position" ablations separate only
final / non-final / prompt / decode, never system vs data vs injection.

## 4. Established, hypothesised, unidentified

- **Established:** the defense is written into the prompt representation by early/middle layers and read by the unchanged
  base computation; it is not a write onto v.
- **Hypothesised in the repo:** the experts re-represent "the injected span" or suppress "a region of the prompt".
- **Unidentified:** what function of its input the expert computes; which tokens carry the effect; where conditionality
  (trusted vs untrusted) comes from; whether routing mediates; whether LoRA and the routed expert work the same way.

## 5. Literature, targeted

- **Wang, Engels et al. 2025** ([2507.08218](https://arxiv.org/abs/2507.08218)): for out-of-context-reasoning tasks, LoRA
  "essentially adds a constant steering vector"; an unconditional vector suffices even for a backdoor, though it
  generalised poorly there. The closest precedent for 3.3. Not about security, MoE, or trained defenses.
- **Minder et al. 2025** ([2510.13900](https://arxiv.org/abs/2510.13900)): narrow fine-tuning leaves a constant bias in
  activation differences on unrelated text.
- **Wang et al., ICML 2025** ([2505.00626](https://arxiv.org/abs/2505.00626)): "role separation" training learns shortcuts
  (task type, proximity to the start of the text). Behavioural, motivates 3.4.
- **Prompt Injection as Role Confusion** ([2603.12277](https://arxiv.org/abs/2603.12277)), **Readable Before Actionable**
  ([2610.05295](https://arxiv.org/abs/2610.05295)), **Where Do LLMs Decide to Break the Rules?**
  ([2609.37737](https://arxiv.org/abs/2609.37737)): where *undefended* models hold and use the role/injection signal. All
  find it readable early and causal late. The last one reports base-vs-instruct behaviour and geometry; I read abstracts
  plus keyword-located passages, not every page.

**What would be an advance on both:** a statement of *what function* a trained injection defense computes, tested by
replacing it with that function, that also predicts a failure nobody has reported.

## 6. What would change my mind

- "The expert is a bias": wrong if constants fitted on clean prompts leave attacks near base level.
- "v reads the first token": wrong if v still predicts obedience well above chance among non-`H` starts.
- "Not security but turn-level deafness": wrong if defended models still follow trusted user-turn instructions like base.
