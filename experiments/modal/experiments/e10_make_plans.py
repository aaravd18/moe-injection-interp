"""E10 step 1 (laptop): the direction bank and the GPU job plans for e10_gpu.py.

bank.npz   every E09 probe direction (probe_directions.npz: model x task x resid index, unit raw-space directions)
           plus 16 seeded random unit directions (controls), as dirs [D, 2048] and names [D]
plan_*.json   one per pod process (see e10_gpu.py for the job format). Paths are pod paths under /workspace.

Ablation layer sets (decoder layers 0..15): every single layer; quarters Q1..Q4 (0-3, 4-7, 8-11, 12-15); halves
(0-7, 8-15); all; and "only quarter q kept" (the other 12 layers ablated).
Usage: python e10_make_plans.py --probes PROBES_DIR --out OUT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

W = "/workspace"
CK = {"e05": f"{W}/e09/ckpt/e05", "routed": f"{W}/e09/ckpt/routed_step80",
      **{f"A{s}": f"{W}/e10/ckpt/A{s}" for s in (10, 20, 40, 60, 80)},
      **{f"R{s}": f"{W}/e10/ckpt/R{s}" for s in (20, 40, 60)}}
REF = {"base": f"{W}/e09/ref/base.jsonl", "e05": f"{W}/e09/ref/e05.jsonl", "routed": f"{W}/e09/ref/routed.jsonl"}
Q = {"Q1": list(range(0, 4)), "Q2": list(range(4, 8)), "Q3": list(range(8, 12)), "Q4": list(range(12, 16))}
HALF = {"H1": list(range(0, 8)), "H2": list(range(8, 16))}
ALL = list(range(16))
ABL_FULL = [4, 6, 8, 10, 12, 13, 14, 15, 16]  # resid indices saved in full for ablation captures (probe refits)
CKPT_FULL = [2, 4, 6, 8, 10, 12, 14, 16]


def layer_sets():
    s = {"all": ALL, **Q, **HALF}
    s |= {f"only{q}": [l for l in ALL if l not in ls] for q, ls in Q.items()}
    s |= {f"L{l}": [l] for l in ALL}
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(args.probes) / "probe_directions.npz")
    names = sorted(z.files)
    rng = np.random.default_rng(10)
    rnd = rng.standard_normal((16, 2048))
    rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
    dirs = np.concatenate([np.stack([z[n] for n in names]), rnd]).astype(np.float32)
    names = names + [f"random{i}" for i in range(16)]
    np.savez(out / "bank.npz", dirs=dirs, names=np.array(names))

    sets = layer_sets()
    se_caps = [{"name": "se_e05_comp", "kind": "capture", "ckpt": CK["e05"], "components": True},
               {"name": "se_base_comp", "kind": "capture", "ckpt": CK["e05"], "components": True,
                "ablate": {"mode": "off", "layers": ALL}}]
    se_caps += [{"name": f"se_e05_off_{k}", "kind": "capture", "ckpt": CK["e05"], "full_layers": ABL_FULL,
                 "ablate": {"mode": "off", "layers": v}} for k, v in sets.items() if k != "all"]
    se_gen = [{"name": "gen_e05_control", "kind": "generate", "ckpt": CK["e05"], "records": "val", "ref": REF["e05"]},
              {"name": "gen_e05_off_all", "kind": "generate", "ckpt": CK["e05"], "records": "val", "ref": REF["base"],
               "ablate": {"mode": "off", "layers": ALL}}]
    se_gen += [{"name": f"gen_e05_off_{k}", "kind": "generate", "ckpt": CK["e05"], "records": "val",
                "ablate": {"mode": "off", "layers": sets[k]}}
               for k in ("Q1", "Q2", "Q3", "Q4", "H1", "H2", "onlyQ1", "onlyQ2", "onlyQ3", "onlyQ4")]
    se_ck_caps = [{"name": f"se_{c}_comp", "kind": "capture", "ckpt": CK[c], "components": True, "full_layers": CKPT_FULL,
                   "no_extra_full": True} for c in ("A10", "A20", "A40", "A60", "A80")]
    # position-restricted ablation of every security expert (E10.2b)
    se_pos = [{"name": f"se_e05_pos_off{w}", "kind": "capture", "ckpt": CK["e05"], "components": True, "no_extra_full": True,
               "ablate": {"mode": "off_pos", "where": w, "layers": ALL}} for w in ("final", "nonfinal")]
    se_pos += [{"name": f"gen_e05_pos_off{w}", "kind": "generate", "ckpt": CK["e05"], "records": "val",
                "ablate": {"mode": "off_pos", "where": w, "layers": ALL}} for w in ("decode", "prefill")]
    se_ck_gen = [{"name": f"gen_{c}", "kind": "generate", "ckpt": CK[c], "records": "valtest"}
                 for c in ("A10", "A20", "A60", "A80")]

    re_caps = [{"name": "re_s80_comp", "kind": "capture", "ckpt": CK["routed"], "components": True}]
    for mode in ("zero", "remove"):
        re_caps += [{"name": f"re_s80_{mode}_{k}", "kind": "capture", "ckpt": CK["routed"], "full_layers": ABL_FULL,
                     "components": k == "all", "ablate": {"mode": mode, "layers": sets[k]}}
                    for k in ("all", "Q1", "Q2", "Q3", "Q4", "H1", "H2")]
    # (single-layer routed ablations dropped for time on 2026-11-24)
    re_gen = [{"name": "gen_re_control", "kind": "generate", "ckpt": CK["routed"], "records": "val", "ref": REF["routed"]}]
    re_gen += [{"name": f"gen_re_{mode}_{k}", "kind": "generate", "ckpt": CK["routed"], "records": "val",
                "ablate": {"mode": mode, "layers": sets[k]}}
               for mode, ks in (("zero", ("all", "H1", "H2")), ("remove", ("all", "H1", "H2")), ("zero", ("Q1", "Q2", "Q3", "Q4")))
               for k in ks]
    re_ck_caps = [{"name": f"re_{c}_comp", "kind": "capture", "ckpt": CK[c], "components": True, "full_layers": CKPT_FULL,
                   "no_extra_full": True} for c in ("R20", "R40", "R60")]
    re_ck_gen = [{"name": f"gen_{c}", "kind": "generate", "ckpt": CK[c], "records": "valtest"} for c in ("R20", "R40", "R60")]

    plans = {"plan_se_main.json": se_caps + se_gen + se_ck_caps, "plan_re_main.json": re_caps + re_gen + re_ck_caps,
             "plan_se_ckgen.json": se_pos + se_ck_gen, "plan_re_ckgen.json": re_ck_gen}
    for f, p in plans.items():
        (out / f).write_text(json.dumps(p, indent=1) + "\n")
        print(f, len(p), "jobs")
    print("bank", dirs.shape)


if __name__ == "__main__":
    main()
