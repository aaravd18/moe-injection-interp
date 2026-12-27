# Next experiments, in order of value

1. **Does the shared direction exist outside OLMoE? (about 6-8 GPU-h, no training)** Public base / SecAlign pairs, for example
   Llama-3-8B and Mistral-7B. Measure the mean clean-data shift, then transplant it at 1x / 2x with norm-matched random vectors, on
   AF-208 x 6 and SEP with trusted-position controls.
   *Prediction:* the transplant at 2x cuts attacks by at least 0.25 more than random. *Refuted if* the gap is below 0.10 in both
   families; then the finding is about SecPO on OLMoE and should be written that way.
2. **Reverse test in E05 (about 0.5 GPU-h).** Put the base's user-token keys and values into E05. *Prediction:* attacks return to at
   least 0.30, which would explain E11. The suffix route may keep it secure; then swap both.
3. **Judged utility of the gated expert (about 0.3 GPU-h plus a judge).** Task success on clean AF-208 for base, E05 and gated E05.
   *Prediction:* gated within 0.03 of base.
4. **Is it security, or any preference tuning? (needs a small training run, so ask first)** Same objective, unrelated preferences.
   *Prediction:* cosine with the security shift below 0.3.
5. **What sets the gain? (about 0.5 GPU-h)** Vary phrasing (question, imperative, "priority" wrapper), role and position on matched
   text. The exploratory split says the wrapper drives over-suppression: gated E05 answers 0.02-0.04 of wrapped questions and
   0.78-1.00 of plain ones.
6. **Adaptive attack on the direction (about 1 GPU-h).** Optimise an injection to minimise its projection. If that restores attacks
   cheaply, the shared direction is a shared weakness.
