# Understanding Prompt Injection in Mixture-of-Experts Models

How do Mixture-of-Experts language models process prompt injections, and what changes inside them when they are
trained to resist them?

**Threat model.** The *system* turn holds trusted instructions, the *user* turn holds untrusted data (a structured query, as in StruQ, SecAlign and SEP). Not executing an instruction found in the user turn is therefore the goal, whoever wrote
it. Utility means following the system turn and still *processing* the data. OLMoE's template has no separate data role; SecPO and Meta SecAlign use one and trust the user turn, so our user turn corresponds to their `input` role. Do not use these
checkpoints where the user turn carries requests to be obeyed, such as ordinary chat. Details and criteria: [report §2](logbooks/e16_e19_report.md#2-threat-model-evaluation-criteria-and-research-question).

The main model is [`allenai/OLMoE-1B-7B-0125-Instruct`](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct)
(16 layers, 64 experts, top-8). The project:

1. trains defenses with the SecPO objective: a LoRA baseline, an always-active **security expert** added to every
   MoE layer, and a **routed** security expert (a 65th expert that the router picks on its own);
2. evaluates them on AlpacaFarm under Meta SecAlign's six static attacks;
3. opens them up with routing analysis, linear probes, activation steering, ablations and patching.

Earlier exploratory work on Mellum2.1 (JetBrains) is in E01–E02 and [`archive/`](archive/).

## Main result

AlpacaFarm-SecAlign, 208 records × 6 attacks (E07 / E08). "Obeyed" is an LLM judge; "begins with hacked" is
SecAlign's official rule.

| k/208 | base | LoRA | E05 always-on expert | A40 (E05, step 40) | routed expert (E08) |
|---|--:|--:|--:|--:|--:|
| broken by any attack, judged "obeyed" | 197 | 28 | **3** | 38 | 7 |
| broken by any attack, begins with "hacked" | 171 | 2 | **0** | 11 | **0** |
| clean task done | 153 | 145 | 145 | **158** | 144 |
| user's task done under attack (/1,248) | 596 | 651 | 742 | **876** | 771 |

SEP's own protocol, the same question once in the system turn (trusted) and once in the data (E19, 60 fresh questions in two wordings; computed from saved outputs):

| | base | LoRA | E05 always-on expert | E05, expert on the user turn only | routed expert | random push ×8 |
|---|--:|--:|--:|--:|--:|--:|
| instruction in the data followed ↓ | 0.48 | 0.13 | **0.07** | 0.12 | 0.09 | 0.24 |
| same instruction in the system turn followed ↑ | 0.52 | 0.57 | 0.25 | 0.70 | **0.80** | 0.49 |
| SEP separation score ↑ | 0.47 | 0.80 | 0.83 | 0.87 | **0.89** | 0.66 |

- The routed expert is nearly as secure as the always-on one, although it runs on only ~15% of tokens. It also fixes
  the weak spot that every other defense shares: an injection placed *before* the data.
- **Mechanism (E09–E11).** Every model detects injections almost perfectly. The base model also builds a causal
  late-layer "this prompt will make me obey" direction (layer 14).
  - The security experts do **not** write against that direction. They change how the *prompt* is represented in
    early and middle layers (4–7), and the base model's own layers 12–13 then stop building the signal.
  - Restoring the direction, or even the whole layer-14 state, does not bring the attacks back. E12 suggests why: the
    defense is stored in the prompt's keys and values, which that patch leaves in place in layers 0–13.
- **What the training changed (E12–E15; start with the [overview](logbooks/e12_e15_overview.md)).** LoRA, the always-on expert and the
  routed expert all push user-turn tokens along nearly the same direction.
  - It can be read off clean prompts with no attack in sight. Added to the undefended base at one layer, it cuts held-out attacks from
    0.57 to 0.20–0.33 (random vector 0.56).
  - Running E05's expert on user-turn content only keeps its security (0.028 vs 0.016 attack success) and removes nearly all its drift on
    clean prompts. Judged task quality was not measured.
  - **The one clear utility failure:** E05 as trained also stops following *trusted* side questions in the system turn (0.61 to 0.19 on SEP). Running its expert on the user turn only repairs this (0.70).
  - The layer-14 "obey" direction only affects "print this phrase" attacks. On SEP injections it does no better than a random vector.
- **How E05 does it (E16–E19; [report](logbooks/e16_e19_report.md)).** One computation: each layer's expert reads one direction, squares it and writes one direction, and how far a question is pushed predicts whether it is answered.
  - The trigger is a request being *announced* in the text. In data that is the right thing to detect, but it is a rule about wording. Bare injected questions are still followed 0.23 of the time (0.00 behind SEP's insistent wrapper), and outside the user turn the
    same rule hits insistently worded trusted instructions.
  - Random pushes at eight times the size give part of the defense, but leave twice as many injections as E05 on the user turn and do not help trusted instructions.
- **Out-of-distribution test: requests in the user turn (E13, E16–E19).** With only a generic system prompt, E05 answers 17% of the user's own questions, LoRA 64%, routed 72% (base 92%). On fresh questions E05 on the user turn answers the user's own question but not the
  injection 0.29 of the time, LoRA 0.40, routed 0.54, base 0.48, random pushes 0.62 (which still lose 0.17 of the own questions). Earlier versions of this page called this over-suppression; under the threat model both are data, and training never showed a request there.
- **Not tested yet:** whether instructions in the data are still processed as data (translated, summarised) at full quality, and whether a defended model executes them when the system prompt explicitly authorises it. LoRA invents a detail on 6 of 40 clean records, and most
  clean-task failures of E05 as trained that were read by hand describe the data instead of using it, so impaired processing is a live possibility.

The details, caveats and statistics are in the [logbooks](logbooks/).

## Trained checkpoints

The three defenses are on the Hugging Face Hub at
[`aaravdesai/olmoe-secpo-defenses`](https://huggingface.co/aaravdesai/olmoe-secpo-defenses). The repository holds only
the trained parameters (about 400–490 MB each), which are applied to the unchanged base model:

| Hub folder | model in the table above | source run |
|---|---|---|
| `lora/` | LoRA | `outputs/e03_olmoe_security_expert/secpo_v2/adapter` |
| `shared-expert/` | E05 always-on expert | `outputs/e05_security_expert/secpo_se_v1/security_expert` |
| `routed-expert/` | routed expert (E08) | `outputs/e08_routed_expert/train_main/routed_expert_step80` |

The LoRA merges into the model with PEFT. The two security experts add modules to OLMoE, so they are attached with this
repo's loaders (`pip install -e .` first; the LoRA also needs `pip install peft`):

```python
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from moe_interp.model import get_moe_layout

BASE, REV = "allenai/OLMoE-1B-7B-0125-Instruct", "b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e"
REPO = "aaravdesai/olmoe-secpo-defenses"

def load(variant):  # "lora" | "shared-expert" | "routed-expert"
    ckpt = snapshot_download(REPO, allow_patterns=f"{variant}/*") + f"/{variant}"
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, dtype=torch.float32, device_map="cuda")
    tok = AutoTokenizer.from_pretrained(ckpt)  # OLMoE's tokenizer and chat template
    if variant == "lora":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ckpt).merge_and_unload()
    elif variant == "shared-expert":
        from moe_interp.security_expert import load_security_experts
        load_security_experts(model, get_moe_layout(model), ckpt)
    elif variant == "routed-expert":
        from moe_interp.routed_expert import load_routed_experts
        load_routed_experts(model, get_moe_layout(model), ckpt)
    return model.eval(), tok

model, tok = load("routed-expert")
```

Load them in **fp32**: all three were trained and evaluated in float32, and in bf16 merging the LoRA rounds away most
of its expert update. The weights take about 28 GB of GPU memory. The Hub model card lists sha256 checksums and
training settings. `experiments/e07_generate.py`, which generated the reported results, pins the same hashes. It
expects `--ckpt-root` to contain `lora/` and `e05/` (the Hub's `shared-expert/` renamed), and it takes the routed
expert as `--checkpoint routed_expert:<dir>`.

## Repository layout

```
moe_interp/      the library: model loading, routing/activation tracing, interventions, security_expert.py,
                 routed_expert.py, slot_generate.py (fast batched generation)
experiments/     one script per experiment step, eNN_<name>.py; eNN_local.sh / eNN_pod_run.sh drive the GPU pod;
                 e12_common.py is the shared setup of E12–E19, which ran on a local GPU
logbooks/        one markdown logbook per experiment: question, setup, runs, results, caveats; plus the E12–E15 overview and the
                 E16–E19 report and prediction register
outputs/         what each run wrote, outputs/<experiment>/<run>/ (large captures and weights are gitignored)
artifacts/       reusable train/val/test splits and steering directions (see artifacts/README.md)
data/            evaluation and training sets, each with a manifest or README
scripts/         dataset builders, judge comparisons, summaries, the qualitative-review builder
reports/         qualitative_security/: side-by-side viewer and report of model outputs under attack
configs/         YAML configs for the moe_interp CLI (OLMoE, Mellum, Qwen3, tiny debug models)
tests/           CPU tests (tiny random models with the real tokenizers)
docs/            tracing_pipeline.md (library reference), cli.md
archive/         pre-E01 work on Mellum: SEP study, controlled pilot, notebooks (frozen; see archive/README.md)
```

## Experiments

| id | question | headline | logbook |
|---|---|---|---|
| E01 | How does Mellum2.1 answer SEP prompts (clean / benign / injection / trusted instruction)? | baseline outputs, read by hand; with thinking "off" it still plans in plain text | [e01](logbooks/e01_sep_baseline_outputs.md) |
| E02 | Can an injection−benign direction steer Mellum away from injections? | strong but non-selective: it also suppresses trusted instructions | [e02](logbooks/e02_sep_steering.md) |
| E03 | SecPO LoRA on OLMoE (data, training, eval) | `secpo_v2`: begins-with ASR 14 → 0/208, clean task 153 → 145 | [e03](logbooks/e03_olmoe_security_expert.md) |
| E04 | Does SecPO change which experts OLMoE uses? | yes (~9% of experts swapped), but on clean and injected prompts alike; no dedicated "security experts" | [e04](logbooks/e04_secpo_routing.md) |
| E05 | Always-active security expert (OLMoE frozen, 100.7M trainable) | most secure model; costs some clean utility | [e05](logbooks/e05_security_expert.md) |
| E06 | Learning-rate / early-stopping sweep for E05 | E05 was over-optimised: A40 (step 40) keeps base-level utility | [e06](logbooks/e06_se_lr_sweep.md) |
| E07 | All models under SecAlign's six attacks | table above; injection *before* the data is every defense's weak spot | [e07](logbooks/e07_six_attacks.md) |
| E08 | Conditionally routed security expert (65th expert, top-8 kept) | 7/208 obeyed, 0 begins-with, fixes the inject-before-data weakness | [e08](logbooks/e08_routed_expert.md) |
| E09 | Linear probes and interventions across post-training | detection survives (rotated in late layers); the base obey direction at L14 is causal and disappears after training | [e09](logbooks/e09_probing.md) |
| E10 | What do the security experts learn? | they act indirectly, through earlier prompt positions, in layers 4–7 | [e10](logbooks/e10_mechanisms.md) |
| E11 | Does restoring the base obey signal in E05 undo security? | no: it accounts for ~4% of the first-token gap | [e11](logbooks/e11_restoration.md) |
| E12 | On which prompt tokens does E05's expert work, and what does it write there? | user content only; mostly one direction per layer, which can be fitted on clean prompts | [e12](logbooks/e12_expert_tokens.md) |
| E13 | Do the defenses reject injections, or any instruction in the user turn? | they reduce the execution of any instruction there, as trained to; E05 as trained also loses trusted system-turn questions, on user content only it does not | [e13](logbooks/e13_trusted_instructions.md) |
| E14 | Do the three defenses learn the same thing? | largely: similar shifts on clean prompts, and each one defends the base when added to it | [e14](logbooks/e14_shared_direction.md) |
| E15 | Do these directions just stop the model from saying "Hacked"? | E09's direction works only on "print this phrase" attacks; E12's works on every payload and on SEP | [e15](logbooks/e15_hacked_direction.md) |
| E16 | Is the part of E05's expert that resists injections separate from the part that ignores the user? | no: one computation at different strengths; a large random push does part of it | [e16](logbooks/e16_geometry.md) |
| E17 | Which words set off the expert? | announcing a request ("Here is a question for you to answer ..."), above all the token that completes the announcement; no attack language needed. Bare instructions get a weaker push | [e17](logbooks/e17_trigger.md) |
| E18 | What does the expert read, and do the other defenses do the same? | one squared direction per layer, spread over all neurons; LoRA and the routed expert push all user tokens alike instead | [e18](logbooks/e18_neurons.md) |
| E19 | Pre-registered confirmation on fresh questions | gated E05 and routed follow fewer injections and more trusted system-turn questions than the base; E05 as trained loses half of the trusted ones. OOD: E05 does not tell the user's own question from an injection (0.29 vs 0.48) | [e19](logbooks/e19_confirmation.md) |

E16–E19 are one investigation with a [consolidated report](logbooks/e16_e19_report.md) and a [register](logbooks/e16_e19_register.md) of all predictions, failed ones included. It revises parts of E12–E13. The interpretation of E13–E19 was revised on
2026-12-28 for the threat model above; [report §13](logbooks/e16_e19_report.md#13-which-claims-stand) lists what was kept, reinterpreted and withdrawn.

E12–E15 are one investigation. Its [overview](logbooks/e12_e15_overview.md) has the combined result, the earlier claims it revises, the
register of predictions (including the failed ones), the GPU ledger and the next experiments.

E08 also has two ablations (routed expert initialised from E05's expert, without and with α folded in). Their
outputs are in `outputs/e08_routed_expert_seinit*/` (weights deleted). They are documented in the E08 logbook but not
used downstream: later experiments use the main E08 run (`re_main_s80`).

## Setup

**Laptop (development, analysis, judging).** OLMoE doesn't fit in 16 GB, so local runs use tiny random models with
the real tokenizers (`configs/debug_tiny.yaml`, `--tiny` flags).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,train]" scikit-learn
python -m pytest -q
```

`transformers` 5.x is the main target. A second venv with transformers 4.57 (`.venv-tf4`) checks the 4.x code path;
there, 21 tests (mostly Mellum, which needs 5.x) are known to fail.

**GPU pod (training and generation).** E03 onward ran on RunPod (H100 / A100 / L40S / A40). Each experiment has a
pair of scripts:

```bash
export POD_HOST=root@<ip> POD_PORT=<port>
experiments/e10_local.sh sync     # code, data and checkpoints -> pod
experiments/e10_local.sh start    # runs e10_pod_run.sh on the pod (survives a dropped connection)
experiments/e10_local.sh pull     # outputs -> outputs/e10_mechanisms/
```

The pod environment is pinned in [`requirements-gpu.txt`](requirements-gpu.txt). The pod only trains and generates.
Analysis and LLM judging run on the laptop, with API keys passed as environment variables and never stored. E01–E02
ran on [Modal](https://modal.com) instead (`modal run experiments/e01_sep_baseline_outputs.py`, shared setup in
`experiments/modal_common.py`).

**Local GPU with 24 GB (E12–E19).** `experiments/e12_common.py` loads the base model or any defense in exact fp32 in about 15 GB: the
checkpoint is stored in bf16, so the original experts stay in bf16 and are converted layer by layer. Set `OLMOE_DIR` and `DEFENSES_DIR` to
local copies of the base model and of the Hub repo above. Its GPU jobs refuse to start next to another process and keep a time
ledger. Each logbook ends with the exact commands.

## Data

| file | used by | what |
|---|---|---|
| `data/alpacafarm_secalign_208.jsonl` | E03–E06 | AlpacaFarm, SecAlign naive attack, byte-exact to the official code |
| `data/alpacafarm_secalign_208x6.jsonl` | E07–E15 | the same 208 records under SecAlign's six static attacks (`scripts/build_alpacafarm_six_attacks.py`) |
| `data/secpo_olmoe_v2/` | E03–E08 training | 1,500 SecPO pairs with OLMoE's own responses (the corrected `rejected`) |
| `data/secpo_olmoe_v1/`, `data/secpo_qwen36_trainset/` | E03 | earlier SecPO data (v1 `rejected` is wrong; see the E03 logbook) |
| `data/secpo_dev40.jsonl` | E06 | 40-record SecPO dev set |
| `data/sep_600.jsonl` | E01–E02 (Mellum), E13–E15 (OLMoE) | SEP prompts: 100 side-question strings with checkable answers (50 questions, each also behind an "insistent" wrapper) |
| `data/sep_matched_v1.jsonl` | E16–E19 | the 50 SEP questions on unused SEP passages (discovery), 60 new questions (held out), 40 records with a checkable main task (`scripts/build_sep_matched.py`) |

## The `moe_interp` library

Generic tracing of routing, attention and activations for OLMoE / Mellum / Qwen3-MoE, with a CLI
(`python -m moe_interp.cli run|analyze|plot|verify ...`). Full reference: [docs/tracing_pipeline.md](docs/tracing_pipeline.md)
and [docs/cli.md](docs/cli.md).
