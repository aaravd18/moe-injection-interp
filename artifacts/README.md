# Reusable artifacts

Small files shared across experiments. Use the same split everywhere so held-out results stay comparable.

## `splits/`
- `sep600_witness_grouped_v1.json`: train/val/test item ids for `data/sep_600.jsonl`, grouped by probe question (no
  leakage). Load it with `experiments/modal_common.py:load_sep_split()`. Used by E02.
- `secpo_olmoe_v1_grouped_v1.json`: train/val ids for `data/secpo_olmoe_v1`. Records are grouped by shared
  instruction, data or injection wrapper, including near-duplicate wrappers. It covers all 1,500 records and the 654
  v1 pairs; v2 trains on `ids` (1,275 / 225). Written by `scripts/split_secpo_olmoe.py`. Used by the E03 trainer and
  every model trained after it (E05, E06, E08).
- `af208_e09_records.json`: record-grouped train/val/test split of AF-208 (all seven conditions of a record, clean and six attacks, land in
  the same split). Used by E09–E15: vectors and probes are fitted on train, sweeps run on val, held-out tests on test.

## `directions/`
- `mellum_sep_injminusbenign_last_resid_post_v1.npz` (+ `.json`): per-layer injection−benign direction at the last
  prompt token (unnormalised), plus a random control direction, fitted on the SEP train split (E02).
- `mellum_sep_injminususerinstr_last_resid_post_v1.npz` (+ `.json`): the provenance direction (injection − the same
  probe as a trusted user instruction), from E02's follow-up screen.

- `e05_read_directions_v1.npz`: per layer of E05's security expert, `v` = the input direction its write depends on (top eigenvector of a quadratic form,
  from the weights only), `eigenvalue`, and `d` = the unit clean-data direction it writes (E12). Written by `experiments/e18_features.py` (E18).
- `e05_plain_question_gain_v1.npy`: per layer, the expert's mean projection on `d` at the tokens of plainly worded questions; the unit of the gain caps `!c` in
  `experiments/e16_common.py` (E16).
- `e05_shift_after_layer11_v1.npy`: the unit direction `u` along which the *dose* of E16-E19 is measured (mean shift of a question's residual stream after layer
  11 under the full expert). Written by `experiments/e16_dose.py`.

The full last-token activations behind these (600 × 4 prompts × 28 layers) are in the Modal volume
`moe-interp-artifacts`, not in the repo.
