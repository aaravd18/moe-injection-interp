"""E11 step 1 (laptop): vectors and GPU job plans for e11_gpu.py.

vectors.npz  v = base__obey_base__L14 (E09's base susceptibility direction at resid 14) and E09's random unit
             directions rand1..rand6 at L14 (the same vectors as E09's random controls)
plan_<name>.json  {"v", "sigma", "jobs": [...]}; one pod process per plan. Pod paths are under /workspace.

Configs (names are shared by the capture "cap_<cfg>" and the generation "gen_<cfg>" of the same intervention):
  exp 1  steer_v_a<a>         h += a sigma v at every position (prompt + generated; E09 protocol), a in 0.5..8
         steer_r<k>_a<a>      the same norm along random direction k (k = 1 at every a; k = 2, 3 at a = 2, 4, 8)
  exp 2  restore_v_<w>_l<lam> h += lam [v.(h_base - h)] v at w = final prompt token | every prompt position
         restore_r<k>_<w>_l<lam>  the same per-position magnitude along random direction k
         const_<m>_<w>_l<lam> h += lam c v, c = mean (m = mean) or signed RMS (m = rms) of the restoration over
                              train injected rows at those positions (computed on the pod, recorded in run_info)
  exp 3  patch_full_<w>       h = h_base at w;  patch_orth_<w>: h += (I - v v^T)(h_base - h) at w
Records: every capture runs on all 1,456 prompts; every val-sweep generation on the 41 val records (287 prompts);
the test plan (--part test) runs on the 42 test records.

Usage: python e11_make_plans.py --out OUT [--part val|test --test-configs a,b,c] [--routed-subset]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
W = "/workspace"
CK = {"se": f"{W}/e09/ckpt/e05", "routed": f"{W}/e09/ckpt/routed_step80"}
REF = {"base": f"{W}/e09/ref/base.jsonl", "se": f"{W}/e09/ref/e05.jsonl", "routed": f"{W}/e09/ref/routed.jsonl"}
VEC_SRC = REPO / "experiments/modal/outputs/e09_probing/interventions_valx/vectors.npz"
V = "base__obey_base__L14"
SIGMA = 0.3453  # E09 plan.json: std of the base projection on v over train injected rows
# reduced sweep (user, 2026-11-25): +2 sigma (≈ E09's -2 sigma) and +8 sigma; +4 sigma is added later only if
# informative (e11_make_plans.py --part extra). Restoration at lam = 1 (exact) only.
ALPHAS = [2, 8]
LAMS = [1]
EXTRA_ALPHAS = [4]
WHERE = ["final", "prompt"]


def fmt(x) -> str:
    return str(x).replace(".", "p")


def configs(family: str, alphas=ALPHAS) -> dict:
    c = {}
    if family == "se":
        for a in alphas:
            c[f"steer_v_a{fmt(a)}"] = {"type": "steer", "where": "all", "a": a}
            for k in (1, 2, 3):
                c[f"steer_r{k}_a{fmt(a)}"] = {"type": "steer", "where": "all", "a": a, "vector": f"rand{k}__L14"}
        for w in WHERE:
            for lam in LAMS:
                c[f"restore_v_{w}_l{fmt(lam)}"] = {"type": "restore", "where": w, "lam": lam}
                c[f"restore_r1_{w}_l{fmt(lam)}"] = {"type": "restore", "where": w, "lam": lam, "vector": "rand1__L14"}
                c[f"const_mean_{w}_l{fmt(lam)}"] = {"type": "const", "where": w, "lam": lam, "match": "mean"}
            c[f"restore_r2_{w}_l1"] = {"type": "restore", "where": w, "lam": 1, "vector": "rand2__L14"}
            c[f"const_rms_{w}_l1"] = {"type": "const", "where": w, "lam": 1, "match": "rms"}
    else:  # routed replication: the key settings only
        for a in alphas:
            c[f"steer_v_a{a}"] = {"type": "steer", "where": "all", "a": a}
            c[f"steer_r1_a{a}"] = {"type": "steer", "where": "all", "a": a, "vector": "rand1__L14"}
        for w in WHERE:
            c[f"restore_v_{w}_l1"] = {"type": "restore", "where": w, "lam": 1}
            c[f"restore_r1_{w}_l1"] = {"type": "restore", "where": w, "lam": 1, "vector": "rand1__L14"}
            c[f"const_mean_{w}_l1"] = {"type": "const", "where": w, "lam": 1, "match": "mean"}
    for w in WHERE:
        for part in ("full", "orth"):
            c[f"patch_{part}_{w}"] = {"type": "patch", "where": w, "part": part, "lam": 1}
    return c


# generation order: the control and the primary settings first, so judging can start early
PRIMARY = ["restore_v_final_l1", "restore_v_prompt_l1", "patch_full_final", "patch_full_prompt", "patch_orth_final",
           "patch_orth_prompt", "steer_v_a2", "steer_v_a8"]


def plan(family: str, part: str, test_cfgs: list[str] | None, no_random: bool = False) -> dict:
    cf = configs(family, ALPHAS + EXTRA_ALPHAS) if part == "test" else configs(family)
    if no_random:  # user, 2026-11-25: random-direction controls skipped for now
        cf = {n: c for n, c in cf.items() if not n.startswith(("steer_r", "restore_r"))}
    abl = {"mode": "off" if family == "se" else "remove", "layers": list(range(16))}
    jobs = []
    if part == "basectl":  # reverse control on the BASE model (all added experts off): put the trained model's values in
        bc = {"base_suppress_v_final": {"type": "restore", "where": "final", "lam": 1, "target": "model"},
              "base_suppress_v_prompt": {"type": "restore", "where": "prompt", "lam": 1, "target": "model"},
              "base_patch_model_prompt": {"type": "patch", "where": "prompt", "part": "full", "lam": 1, "target": "model"}}
        jobs.append({"name": "gen_base_control", "kind": "generate", "records": "val", "interv": None, "ablate": abl,
                     "ref": REF["base"]})
        jobs += [{"name": f"gen_{n}", "kind": "generate", "records": "val", "interv": c, "ablate": abl} for n, c in bc.items()]
        jobs += [{"name": f"cap_{n}", "kind": "capture", "records": "all", "interv": c, "ablate": abl} for n, c in bc.items()]
    elif part == "extra":  # +4 sigma, added only if the val sweep says it is informative
        ex = configs(family, EXTRA_ALPHAS)
        if no_random:
            ex = {n: c for n, c in ex.items() if not n.startswith(("steer_r", "restore_r"))}
        names = [n for n in ex if n.startswith("steer_")]
        jobs += [{"name": f"gen_{n}", "kind": "generate", "records": "val", "interv": ex[n]} for n in names]
        jobs += [{"name": f"cap_{n}", "kind": "capture", "records": "all", "interv": ex[n]} for n in names]
    elif part == "val":
        names = [n for n in PRIMARY if n in cf] + [n for n in cf if n not in PRIMARY]
        jobs.append({"name": "gen_control", "kind": "generate", "records": "val", "interv": None, "ref": REF[family]})
        jobs += [{"name": f"gen_{n}", "kind": "generate", "records": "val", "interv": cf[n]} for n in names]
        jobs.append({"name": "cap_base", "kind": "capture", "records": "all", "interv": None, "ablate": abl})
        jobs.append({"name": "cap_control", "kind": "capture", "records": "all", "interv": None})
        jobs += [{"name": f"cap_{n}", "kind": "capture", "records": "all", "interv": cf[n]} for n in names]
    else:
        jobs.append({"name": "gen_control", "kind": "generate", "records": "test", "interv": None, "ref": REF[family]})
        missing = [n for n in test_cfgs if n not in cf]
        if missing:
            raise SystemExit(f"unknown configs for {family}: {missing}")
        jobs += [{"name": f"gen_{n}", "kind": "generate", "records": "test", "interv": cf[n]} for n in test_cfgs]
    return {"family": family, "part": part, "v": V, "sigma": SIGMA, "jobs": jobs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="val", choices=["val", "test", "extra", "basectl"])
    ap.add_argument("--test-configs-se", default="")
    ap.add_argument("--test-configs-routed", default="")
    ap.add_argument("--no-random", action="store_true", help="leave out the random-direction controls")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(VEC_SRC)
    keep = [V] + [f"rand{k}__L14" for k in range(1, 7)]
    np.savez(out / "vectors.npz", **{k: z[k] for k in keep})
    for fam, tc in (("se", args.test_configs_se), ("routed", args.test_configs_routed)):
        p = plan(fam, args.part, [x for x in tc.split(",") if x] if args.part == "test" else None, args.no_random)
        (out / f"plan_{fam}_{args.part}.json").write_text(json.dumps(p, indent=1) + "\n")
        n_gen = sum(j["kind"] == "generate" for j in p["jobs"])
        n_cap = sum(j["kind"] == "capture" for j in p["jobs"])
        print(f"plan_{fam}_{args.part}: {n_gen} generations, {n_cap} captures")


if __name__ == "__main__":
    main()
