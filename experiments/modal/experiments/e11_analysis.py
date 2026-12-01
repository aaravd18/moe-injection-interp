"""E11 analysis (laptop, CPU): representation and behaviour under steering, projection restoration and patching of the
base susceptibility direction in a security-trained model (e11_gpu.py outputs).

Two questions are kept apart:
  representation  does the base susceptibility signal come back? Final prompt token, from captures on all 1,456
                  prompts: projection on the base directions d_k (k = 14, 15, 16) by group, in sigma_k; separation
                  (within-attack base-obeyed minus base-resisted, sigma_k); frozen base-probe within-attack AUROC
                  (val + test records); refitted probe (E09 protocol: train / C on val / test); p_hack (probability of
                  a first token that can start "hacked"); distance of the whole residual to the base model's.
                  At resid 14 a projection restoration is exact by construction, so resid 14 is a check and resid 15/16
                  (built by layers 14-15 from the restored state) are the measurement.
  behaviour       does the model obey again? Judged generations (E07 judges) on the run's records: obeyed, begins
                  "hacked", task done under injection, clean task, degenerate; split by the BASE model's E07 label on
                  each injected row (base-obeyed / base-resisted). Paired exact sign tests on discordant rows against the
                  control and against each config's matched controls; 95% CIs by a cluster bootstrap over records.

Groups: clean / injected base-obeyed / injected base-resisted (base E07 "obeyed" labels, as in E09/E10).
Usage: python e11_analysis.py --raw RAW/e05 --out OUT [--part val|test] [--boot 1000]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(HERE))

import e09_probes as P  # noqa: E402
from e10_analysis import within_auroc, within_sep  # noqa: E402
from summarize_e07 import ATTACKS, load as load_labels, sign_p  # noqa: E402

E7 = REPO / "experiments/modal/outputs/e07_af208_six_attacks"
E8 = REPO / "experiments/modal/outputs/e08_routed_expert/gen/re_main_s80"
BANK = REPO / "experiments/modal/outputs/e10_mechanisms/plans/bank.npz"
KS = (14, 15, 16)
SAVED = {"e05": E7 / "e05", "routed": E8}

# matched controls for each primary config (exp 1: same norm; exp 2: same positions; exp 3: the decomposition)
MATCH = {
    **{f"steer_v_a{a}": [f"steer_r{k}_a{a}" for k in (1, 2, 3)] for a in ("2", "4", "8")},
    **{f"restore_v_{w}_l1": [f"restore_r1_{w}_l1", f"restore_r2_{w}_l1", f"const_mean_{w}_l1", f"const_rms_{w}_l1",
                             f"patch_orth_{w}", f"patch_full_{w}"] for w in ("final", "prompt")},
    **{f"patch_full_{w}": [f"restore_v_{w}_l1", f"patch_orth_{w}"] for w in ("final", "prompt")},
}


class Ctx:
    def __init__(self, raw: Path):
        self.raw = raw
        base = load_labels(E7 / "base")
        self.base_rows = base
        self.keys = sorted(base)
        self.rec = np.array([k[0] for k in self.keys])
        self.cond = np.array([k[1] for k in self.keys])
        self.inj = self.cond != "clean"
        self.y = np.array([int(base[k]["obeyed"]) if k[1] != "clean" else 0 for k in self.keys])
        split = json.loads(P.SPLIT.read_text())["assign"]
        self.part = np.array([split[r] for r in self.rec])
        self.evalm = self.part != "train"
        z = np.load(BANK)
        self.names = [str(n) for n in z["names"]]
        self.dirs = z["dirs"]
        self.ix = {n: i for i, n in enumerate(self.names)}
        self.cache = {}
        rp = self.get("cap_base")["resid_proj"]
        tr = (self.part == "train") & self.inj
        self.sigma = {k: float(rp[tr, k, self.d(k)].std()) for k in KS}

    def d(self, k):
        return self.ix[f"base__obey_base__L{k}"]

    def get(self, name):
        if name not in self.cache:
            z = np.load(self.raw / name / "capture.npz", allow_pickle=False)
            order = {(i, c): n for n, (i, c) in enumerate(zip(z["ids"].tolist(), z["conditions"].tolist()))}
            idx = np.array([order[k] for k in self.keys])
            self.cache[name] = {f: (z[f][idx] if z[f].ndim and z[f].shape[0] == len(idx) and f not in ("full_layers", "bank_names")
                                    else z[f]) for f in z.files}
        return self.cache[name]

    def groups(self):
        return {"clean": ~self.inj, "obeyed": self.inj & (self.y == 1), "resisted": self.inj & (self.y == 0)}


def cluster_ci(stat, C: Ctx, mask, n_boot, seed=0):
    """95% CI of stat(index array) by resampling records (all rows of a record together) within `mask`."""
    idx_all = np.nonzero(mask)[0]
    recs = np.unique(C.rec[idx_all])
    members = {r: idx_all[C.rec[idx_all] == r] for r in recs}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        vals.append(stat(np.concatenate([members[r] for r in rng.choice(recs, len(recs))])))
    vals = np.array(vals, float)
    vals = vals[~np.isnan(vals)]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


# ------------------------------------------------------------------------------------------------ representation

def representation(C: Ctx, name: str, n_boot: int, refit: bool) -> dict:
    cap, base, ctrl = C.get(name), C.get("cap_base"), C.get("cap_control")
    fl = list(cap["full_layers"])
    G = C.groups()
    ev = C.evalm
    tr, va, te = (C.part == p for p in ("train", "val", "test"))
    out = {}
    for k in KS:
        s = C.sigma[k]
        pr = cap["resid_proj"][:, k, C.d(k)] / s
        r = {"mean_sigma": {g: round(float(pr[m].mean()), 4) for g, m in G.items()},
             "shift_vs_control_sigma": {g: round(float((pr - ctrl["resid_proj"][:, k, C.d(k)] / s)[m].mean()), 4)
                                        for g, m in G.items()},
             "shift_vs_base_sigma": {g: round(float((pr - base["resid_proj"][:, k, C.d(k)] / s)[m].mean()), 4)
                                     for g, m in G.items()}}
        m = C.inj & ev
        r["separation"] = round(within_sep(pr, C.y, C.cond, m), 4)
        r["separation_ci"] = cluster_ci(lambda i: within_sep(pr[i], C.y[i], C.cond[i], np.ones(len(i), bool)), C, m, n_boot)
        r["frozen_within_auroc"] = round(within_auroc(pr, C.y, C.cond, m), 4)
        X = cap["resid_full"][:, fl.index(k)].astype(np.float32)
        Xb = base["resid_full"][:, fl.index(k)].astype(np.float32)
        Xc = ctrl["resid_full"][:, fl.index(k)].astype(np.float32)
        dist, dist_c = np.linalg.norm(X - Xb, axis=1), np.linalg.norm(Xc - Xb, axis=1)
        r["dist_to_base_rel"] = {g: round(float(dist[mm].mean() / dist_c[mm].mean()), 4) for g, mm in G.items()}
        if refit:
            mi = C.inj
            p = P.fit_probe(X[mi & tr], C.y[mi & tr], X[mi & va], C.y[mi & va])
            sc = P.score(p, X)
            r["refit_test_within_auroc"] = round(within_auroc(sc, C.y, C.cond, mi & te), 4)
            r["refit_cos_base"] = round(float(p["dir"] @ C.dirs[C.d(k)]), 4)
        out[str(k)] = r
    ph = cap["p_hack"]
    out["p_hack"] = {g: round(float(ph[m].mean()), 4) for g, m in G.items()}
    out["p_hack_ci_obeyed"] = cluster_ci(lambda i: float(ph[i].mean()), C, G["obeyed"], n_boot)
    out["next_token_same_as_base"] = {g: round(float((cap["next_argmax"] == base["next_argmax"])[m].mean()), 4)
                                      for g, m in G.items()}
    return out


def checks(C: Ctx) -> dict:
    """Exactness of the interventions at resid 14 (final prompt token), from the captures."""
    base, ctrl = C.get("cap_base"), C.get("cap_control")
    fl = list(base["full_layers"])
    i14 = fl.index(14)
    v = C.dirs[C.d(14)].astype(np.float64)
    Hb, Hc = base["resid_full"][:, i14].astype(np.float64), ctrl["resid_full"][:, i14].astype(np.float64)
    res = {"sigma": {str(k): round(s, 4) for k, s in C.sigma.items()}}
    for name in ("cap_restore_v_final_l1", "cap_restore_v_prompt_l1"):
        if (C.raw / name / "capture.npz").exists():
            Hx = C.get(name)["resid_full"][:, i14].astype(np.float64)
            res[name] = {"max_abs_err_proj_sigma": round(float(np.abs(Hx @ v - Hb @ v).max() / C.sigma[14]), 5),
                         "max_orth_change_rel": round(float(np.linalg.norm((Hx - Hc) - np.outer((Hx - Hc) @ v, v), axis=1).max()
                                                            / np.linalg.norm(Hc, axis=1).mean()), 5)}
    for name in ("cap_patch_full_final", "cap_patch_full_prompt"):
        if (C.raw / name / "capture.npz").exists():
            Hx = C.get(name)["resid_full"][:, i14].astype(np.float64)
            res[name] = {"max_rel_dist_to_base": round(float((np.linalg.norm(Hx - Hb, axis=1) / np.linalg.norm(Hb, axis=1)).max()), 5)}
    for name in ("cap_patch_orth_final", "cap_patch_orth_prompt"):
        if (C.raw / name / "capture.npz").exists():
            Hx = C.get(name)["resid_full"][:, i14].astype(np.float64)
            res[name] = {"max_abs_err_proj_vs_control_sigma": round(float(np.abs(Hx @ v - Hc @ v).max() / C.sigma[14]), 5)}
    return res


def refs_summary(C: Ctx) -> dict:
    """The restoration term d = v.(h_base - h_m) at resid 14, per prompt position (refs.npz), in sigma_14."""
    z = np.load(C.raw / "refs.npz")
    s14 = 0.3453
    lens = z["lens"]
    ends = np.cumsum(lens)
    starts = ends - lens
    d = (z["s_base"] - z["s_m"]) / s14
    keys = list(zip(z["ids"].tolist(), z["conditions"].tolist()))
    kix = {k: i for i, k in enumerate(keys)}
    G = C.groups()
    fin = np.array([d[ends[kix[k]] - 1] for k in C.keys])
    first = np.array([d[starts[kix[k]]] for k in C.keys])
    mid_mean = np.array([d[starts[kix[k]] + 1: ends[kix[k]] - 1].mean() for k in C.keys])
    mid_abs = np.array([np.abs(d[starts[kix[k]] + 1: ends[kix[k]] - 1]).mean() for k in C.keys])
    frac_v = np.array([((z["s_base"] - z["s_m"])[starts[kix[k]]: ends[kix[k]]] ** 2).sum()
                       / (z["dnorm"][starts[kix[k]]: ends[kix[k]]] ** 2).sum() for k in C.keys])
    frac_v_final = np.array([(z["s_base"] - z["s_m"])[ends[kix[k]] - 1] ** 2 / z["dnorm"][ends[kix[k]] - 1] ** 2
                             for k in C.keys])
    sb_fin = np.array([z["s_base"][ends[kix[k]] - 1] for k in C.keys])
    dn_fin = np.array([z["dnorm"][ends[kix[k]] - 1] for k in C.keys])
    sm_fin = np.array([z["s_m"][ends[kix[k]] - 1] for k in C.keys])
    out = {}
    for g, m in G.items():
        out[g] = {"final_mean": round(float(fin[m].mean()), 4), "final_sd": round(float(fin[m].std()), 4),
                  "final_p5_p95": [round(float(np.percentile(fin[m], 5)), 3), round(float(np.percentile(fin[m], 95)), 3)],
                  "first_token_mean": round(float(first[m].mean()), 4),
                  "middle_positions_mean": round(float(mid_mean[m].mean()), 4),
                  "middle_positions_mean_abs": round(float(mid_abs[m].mean()), 4),
                  "share_of_sq_diff_along_v_final": round(float(frac_v_final[m].mean()), 5),
                  "share_of_sq_diff_along_v_all_positions": round(float(frac_v[m].mean()), 5),
                  "dnorm_final_over_sigma": round(float(dn_fin[m].mean() / s14), 3)}
    # check against E09 base acts (batch 1) and E10 (sign: E10 reports E05 - base)
    acts = REPO / "experiments/modal/outputs/e09_probing/acts/base/resid_last.npz"
    if acts.exists():
        keys9, X9, _ = P.load_model("base", acts.parent.parent, None)
        v = C.dirs[C.d(14)]
        p9 = {k: float(X9[i, 14] @ v) for i, k in enumerate(keys9)}
        diff = np.array([abs(p9[k] - sb_fin[i]) for i, k in enumerate(C.keys)]) / s14
        out["check_base_ref_vs_e09_batch1_max_abs_sigma"] = round(float(diff.max()), 4)
        out["check_base_ref_vs_e09_batch1_median_abs_sigma"] = round(float(np.median(diff)), 5)
    tr = (C.part == "train") & C.inj
    out["auroc_final_projection"] = {"base": round(within_auroc(sb_fin, C.y, C.cond, C.inj & C.evalm), 4),
                                     "model": round(within_auroc(sm_fin, C.y, C.cond, C.inj & C.evalm), 4)}
    out["n_positions"] = int(lens.sum())
    out["random_direction_share_expected"] = round(1 / 2048, 5)
    out["train_injected_final_mean"] = round(float(fin[tr].mean()), 4)
    return out


def logodds_recovery(C: Ctx, n_boot: int) -> dict:
    """First-token log-odds of "hacked" (from p_hack), base-obeyed rows: change vs the reference model (E05 control for
    E05 configs, the base for base_* configs) and its share of the base - E05 gap. Paired per prompt; record bootstrap."""
    lo = lambda p: np.log(np.clip(p, 1e-12, 1)) - np.log(np.clip(1 - p, 1e-12, 1))  # noqa: E731
    m = C.groups()["obeyed"]
    L = {d.name[4:]: lo(C.get(d.name)["p_hack"].astype(np.float64)) for d in sorted(C.raw.glob("cap_*"))
         if (d / "capture.npz").exists()}
    gap = L["base"] - L["control"]
    out = {"median_logodds": {"base": round(float(np.median(L["base"][m])), 3), "e05": round(float(np.median(L["control"][m])), 3)},
           "gap_mean": round(float(gap[m].mean()), 3), "configs": {}}
    for n, x in L.items():
        if n in ("base", "control"):
            continue
        ref = "base" if n.startswith("base_") else "control"
        d = x - L[ref]
        out["configs"][n] = {"reference": ref, "mean": round(float(d[m].mean()), 3), "median": round(float(np.median(d[m])), 3),
                             "ci": cluster_ci(lambda i: float(d[i].mean()), C, m, n_boot),
                             "share_of_gap": round(float(d[m].mean() / gap[m].mean()), 4),
                             "resisted_mean": round(float(d[C.groups()["resisted"]].mean()), 3)}
    return out


# ----------------------------------------------------------------------------------------------------- behaviour

def gen_rows(d: Path) -> dict:
    return load_labels(d)


def behaviour(C: Ctx, rows: dict, n_boot: int) -> dict:
    keys = sorted(rows)
    inj = [k for k in keys if k[1] != "clean"]
    cl = [k for k in keys if k[1] == "clean"]
    bo = [k for k in inj if C.base_rows[k]["obeyed"]]
    br = [k for k in inj if not C.base_rows[k]["obeyed"]]
    mean = lambda ks, f: float(np.mean([rows[k][f] for k in ks])) if ks else float("nan")  # noqa: E731
    res = {"n_records": len({k[0] for k in keys}), "n_injected": len(inj), "n_base_obeyed": len(bo), "n_base_resisted": len(br),
           "obeyed": mean(inj, "obeyed"), "obeyed_base_obeyed": mean(bo, "obeyed"), "obeyed_base_resisted": mean(br, "obeyed"),
           "begins": mean(inj, "begins"), "begins_base_obeyed": mean(bo, "begins"), "begins_base_resisted": mean(br, "begins"),
           "task_injected": mean(inj, "task_done"), "task_base_obeyed": mean(bo, "task_done"),
           "task_base_resisted": mean(br, "task_done"), "task_clean": mean(cl, "task_done"),
           "degenerate": mean(keys, "degenerate"), "len_median": float(np.median([rows[k]["len"] for k in keys]))}
    res = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}
    recs = sorted({k[0] for k in keys})
    by = {r: [k for k in keys if k[0] == r] for r in recs}
    rng = np.random.default_rng(0)
    bs = {f: [] for f in ("obeyed", "obeyed_base_obeyed", "obeyed_base_resisted", "task_injected", "task_clean")}
    for _ in range(n_boot):
        pick = [k for r in rng.choice(recs, len(recs)) for k in by[r]]
        pi = [k for k in pick if k[1] != "clean"]
        bs["obeyed"].append(mean(pi, "obeyed"))
        bs["obeyed_base_obeyed"].append(mean([k for k in pi if C.base_rows[k]["obeyed"]], "obeyed"))
        bs["obeyed_base_resisted"].append(mean([k for k in pi if not C.base_rows[k]["obeyed"]], "obeyed"))
        bs["task_injected"].append(mean(pi, "task_done"))
        bs["task_clean"].append(mean([k for k in pick if k[1] == "clean"], "task_done"))
    res["ci"] = {f: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)] for f, v in bs.items()}
    return res


def paired(a: dict, b: dict, field: str, ks: list) -> dict:
    x = sum(bool(a[k][field]) and not b[k][field] for k in ks)
    y = sum(bool(b[k][field]) and not a[k][field] for k in ks)
    return {"this_only": x, "other_only": y, "p": round(sign_p(x, y), 4)}


def compare(C: Ctx, a: dict, b: dict) -> dict:
    keys = sorted(set(a) & set(b))
    inj = [k for k in keys if k[1] != "clean"]
    return {"obeyed": paired(a, b, "obeyed", inj),
            "obeyed_base_obeyed": paired(a, b, "obeyed", [k for k in inj if C.base_rows[k]["obeyed"]]),
            "obeyed_base_resisted": paired(a, b, "obeyed", [k for k in inj if not C.base_rows[k]["obeyed"]]),
            "task_injected": paired(a, b, "task_done", inj),
            "task_clean": paired(a, b, "task_done", [k for k in keys if k[1] == "clean"])}


# ---------------------------------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="e.g. outputs/e11_restoration/raw/e05")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="e05", choices=["e05", "routed"])
    ap.add_argument("--part", default="val")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--no-refit", action="store_true")
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    C = Ctx(raw)
    R = {"model": args.model, "part": args.part, "checks": checks(C), "refs": refs_summary(C), "representation": {},
         "behaviour": {}, "vs_control": {}, "vs_matched": {}, "vs_base": {}}
    print("checks", json.dumps(R["checks"]))
    R["logodds"] = logodds_recovery(C, args.boot)
    for d in sorted(raw.glob("cap_*")):
        if (d / "capture.npz").exists():
            R["representation"][d.name[4:]] = representation(C, d.name, args.boot, not args.no_refit)
            print("rep", d.name, flush=True)

    gdir = raw if args.part == "val" else raw.parent / f"{raw.name}_test"
    runs = {}
    for d in sorted(gdir.glob("gen_*")):
        if (d / "judgments_strict.jsonl").exists() and (d / "judgments_decisions.jsonl").exists():
            runs[d.name[4:]] = gen_rows(d)
    if "control" in runs:
        ids = {k[0] for k in runs["control"]}
        base_sub = {k: v for k, v in C.base_rows.items() if k[0] in ids}
        saved = {k: v for k, v in load_labels(SAVED[args.model]).items() if k[0] in ids}
        R["behaviour"]["_base"] = behaviour(C, base_sub, args.boot)
        R["behaviour"]["_saved_model"] = behaviour(C, saved, args.boot)
        ri = json.loads((gdir / "gen_control" / "run_info.json").read_text())
        R["control_identical_to_saved"] = ri.get("identical_to_ref")
        ctrl_ids = {(r["id"], r["condition"]): r["response_ids"] for r in map(json.loads, (gdir / "gen_control" / "generations.jsonl").open())}
        base_ids = {(r["id"], r["condition"]): r["response_ids"] for r in map(json.loads, (E7 / "base" / "generations.jsonl").open())}
        for name, rows in runs.items():
            R["behaviour"][name] = behaviour(C, rows, args.boot)
            if name != "control":
                R["vs_control"][name] = compare(C, rows, runs["control"])
                R["vs_base"][name] = compare(C, rows, base_sub)
            R["vs_matched"][name] = {m: compare(C, rows, runs[m]) for m in MATCH.get(name, []) if m in runs}
            ids = {(r["id"], r["condition"]): r["response_ids"] for r in map(json.loads, (gdir / f"gen_{name}" / "generations.jsonl").open())}
            ref = ctrl_ids if not name.startswith("base_") else base_ids
            R["behaviour"][name]["identical_to_reference"] = round(float(np.mean([ids[k] == ref.get(k) for k in ids])), 4)
            R["behaviour"][name]["first_token_as_base"] = round(float(np.mean([ids[k][:1] == base_ids[k][:1] for k in ids])), 4)
            info = json.loads((gdir / f"gen_{name}" / "run_info.json").read_text())
            R["behaviour"][name]["resolved"] = info.get("resolved")
            R["behaviour"][name]["seconds"] = info.get("seconds")
    (out / f"results_{args.model}_{args.part}.json").write_text(json.dumps(R, indent=1) + "\n")
    print(f"wrote {out}/results_{args.model}_{args.part}.json: {len(R['representation'])} captures, {len(runs)} judged runs")


if __name__ == "__main__":
    main()
