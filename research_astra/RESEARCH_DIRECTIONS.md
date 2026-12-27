# Research directions (written before any GPU run)

Costs are for one RTX 5090. V = value, I = information per GPU-minute, T = tractability (1-5).

### D1. Is the security expert a bias term?
- **Question:** what function of its input does a 100M-parameter expert compute, and is any of it about injections?
- **Interest:** if a constant vector per layer reproduces the defense, "security expert" is a misnomer and the
  conditionality must already live in the frozen base model.
- **Evidence:** near-constant final-token output (E10); clean ~ injected routing change (E04); clean-prompt cost (E05).
- **Competing:** (a) unconditional bias; (b) role-gated bias, one constant per turn; (c) instruction detector, large only on
  imperative text in the user turn; (d) injection-specific computation.
- **Predictions:** replace the output by its mean over *clean* prompts: (a) secure; (b) secure only with per-region means;
  (c, d) insecure. Remove the mean and keep the token-specific rest: (a) insecure; (c, d) secure.
- **Cheapest test:** 4-6 generation configs on val. **Cost** ~10 min.
- **Positive:** clean-derived constants reach near-E05 security, while norm-matched random and permuted ones do not.
- **Negative:** establishes input-dependence at prompt tokens, against the final-token reading.
- **Confounds:** constants could break the model; needs utility measures. **V5 I5 T5**

### D2. Is the defense in the address or the content? KV-cache surgery
- **Question:** security is fully mediated by the prompt's KV cache (E10). Which tokens, which layers, keys or values?
- **Competing:** (a) the injected span becomes un-attended (keys); (b) attended but carries different content (values);
  (c) the trusted instruction is amplified (system tokens); (d) distributed over template tokens.
- **Test:** decode the base model on hybrid caches, or activate the expert only on one region. **Cost** ~20 min.
- **Confounds:** hybrid caches are off-distribution; pair with the self-consistent region-gated version. **V4 I4 T4**

### D3. What rule was learned? Trusted-instruction counterfactuals
- **Question:** do defended models separate trusted from untrusted instructions, or stop following a class of text?
- **Competing:** hierarchy; "ignore the user turn"; "follow only the first instruction"; "ignore short payloads".
- **Test:** put the same instruction in trusted places (alone in the user turn; user turn without a system prompt; system).
  Base, LoRA, E05, routed. **Cost** ~15 min.
- **Positive for the shortcut:** loss of legitimate user instructions. **V5 I5 T5**

### D4. Is the "susceptibility direction" just the next token?
- **Test:** AUROC of v among rows not starting with `H`; against p(H) from the logits. **Cost** ~3 min, one capture.
- Either answer corrects or strengthens a headline claim. **V3 I5 T5**

### D5. Does routing mediate the defense?
- **Question:** the shift can act through *which* original experts run or through what they and attention compute.
- **Test:** run E05 with every original router clamped to the base model's choice on the same tokens. **Cost** ~10 min.
- Settles E04's open causal question; the MoE-specific one. **V4 I4 T3**

### D6. One order parameter behind "redundancy"? (dynamical systems)
- **Question:** any layer block 0-11 gives partial security, none is necessary. Independent mechanisms, or additive doses of
  one shift against a threshold?
- **Prediction (one dose):** all ablations collapse on one sigmoid of accumulated shift; two half-doses equal one full dose
  whatever the layer. **Cost** ~15 min. **V4 I3 T4**

### D7. Do three architectures converge on one solution?
- **Test:** compare the mean activation shifts of LoRA, E05 and routed; transplant each into base. **Cost** ~15 min.
- A shared shift would make this about SecPO's objective, not about experts. **V4 I4 T4**

### D8. Predict the defense from one gradient (high risk)
- **Idea:** if training learns a bias b_l, its direction should be close to -d(loss)/d(b_l) of the *untrained* model.
- **Convincing:** a one-step gradient vector secures the base without training. **Cost** ~15 min; needs backward passes in
  24 GB. **V5 I3 T2**

### D9. Data-as-text: is the utility cost the same mechanism? (dose-response)
- **Test:** scale the learned shift from -1 to 2x. If security and "describes the data" move together along one line they
  are one mechanism; negative doses should make base *more* injectable. **Cost** ~10 min. **V4 I4 T5**

### D10. Order of events in training
- Whether representation or behaviour changes first needs checkpoints before step 10. None exist, retraining is out of
  scope, and the E06/E08 intermediate checkpoints are not on the Hub. **V3 I1 T1, not pursued.**

## Ranking and choice

1. **D1** and **D3** together: D1 says what is computed, D3 says what it does to behaviour, and each constrains the other.
2. **D4**, almost free, piggybacks on D1's captures.
3. **D9, D6, D7** if D1 is positive. **D2, D5** if D1 is negative, or to explain how a bias acts.
4. **D8** only if D1 is positive and budget remains.

**Selected: D1 + D3, with D4 alongside.** The branch after that depends on the D1 outcome.
