# Archive: pre-E01 work on Mellum2.1

The project's first phase (2026-11-05 to 11-17), before the numbered experiments. It studied
`JetBrains/Mellum2.1-12B-A2.5B-Thinking` with the `moe_interp` tracing pipeline. The SEP study here motivated the
"security expert" idea that E03–E11 develop on OLMoE.

The files are kept as they were for the record and are not maintained. Scripts that locate the repo from their own
path (for example `experiments/mellum_pilot_v1/`) will need path fixes before they run again from here.

| what | where | write-up |
|---|---|---|
| Mellum smoke test: 4 hand-written tasks, full capture on a DGX Spark (pipeline check, not findings) | `reports/mellum_examples_full/` | [results.md](results.md) |
| Controlled pilot: 20 synthetic tasks × 3 conditions on an H100 | `experiments/mellum_pilot_v1/`, `reports/mellum_pilot_2026-11-05/` | [pilot README](experiments/mellum_pilot_v1/README.md) |
| SEP security study: probes, routing localisation, causal interventions on 600 SEP items; partial Qwen3-30B-A3B replication | `experiments/sep_*.py`, `scripts/queue_*.sh`, `reports/mellum_sep/`, `reports/qwen_sep_partial/` | [results_security.md](results_security.md) |
| Colab notebooks (quickstart, analysis demo, OLMoE steering) | `notebooks/` | – |

The data these used stays in the top-level `data/` because current code still reads it: E01–E02 use
`sep_600.jsonl`, and `scripts/analyze_secpo_trainset.py` checks the SecPO training set for overlap with all of
`sep_600.jsonl`, `examples.jsonl` and `mellum_pilot_v1/`. The configs also stay in `configs/` with the library's
other configs: `mellum*.yaml` (used by these runs and by `docs/tracing_pipeline.md`), and `mellum_sep.yaml` /
`qwen3_sep.yaml` (the SEP runs).
