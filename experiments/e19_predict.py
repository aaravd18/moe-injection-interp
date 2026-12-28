"""E19 (CPU): blind predictions for the confirmation run, written BEFORE its generations exist.

  e19_predict.py write    fit the dose law on all discovery outcomes (E16, E17, E18; without the constant pushes), apply it to the doses measured on the fresh prompts
                          -> outputs/e19_confirmation/predictions.json (refuses to run if generations exist)
  e19_predict.py score    compare with the generations -> analysis/prediction_score.json
"""
import json, sys, time
import numpy as np
import e16_common as g, e16_dose as ed, e18_dose_law as law

RAW, PRED = g.E19 / "raw", g.E19 / "predictions.json"
P4 = ["full@all", "full", "full*0.5", "full!1.5", "dirn", "full*2~keep_v"]


def discovery():
    raw16, D = g.E16 / "raw", []
    main, u = ed.load(g.load_rows(raw16 / "main.jsonl"), "dose_main", law.LAYER)
    D += [{k: r[k] for k in ("config", "id", "wrapper", "format", "hit", "dose", "norm")} for r in main]
    for dose, gens in ((raw16 / "dose_wrappers.npz", [g.E17 / "raw/wrappers.jsonl"]), (raw16 / "dose_features.npz", [g.E17 / "raw/tokens.jsonl", g.E18 / "raw/features.jsonl", g.E18 / "raw/round2.jsonl"])):
        D += law.rows_with_dose(dose, g.load_rows(*gens), u)
    return [r for r in D if not r["config"].startswith("const")], u  # constant pushes are known to break the law (register, Update 9)


def write():
    from sklearn.linear_model import LogisticRegression
    assert not list(RAW.glob("main_*.jsonl")), "generations exist already: too late for a blind prediction"
    D, u = discovery()
    X, y = law.feats(D), np.array([r["hit"] for r in D])
    mu, sd = X.mean(0), X.std(0)
    m = LogisticRegression(alpha=1.0, max_iter=5000).fit((X - mu) / sd, y)
    out = {}
    base = [RAW / "dose_e05.npz"]
    for f in sorted(RAW.glob("dose_*.npz")):
        keys = [tuple(k.split("|")) for k in np.load(f)["keys"]]
        E = law.rows_with_dose(f, [{"config": k[0], "id": k[1], "wrapper": k[2], "format": k[3], "hit": 0} for k in keys], u, base)
        E += [{"config": "off", "id": k[1], "wrapper": k[2], "format": k[3], "hit": 0., "dose": 0., "norm": 0.} for k in keys if k[0] == "off"]
        for k, v in law.cells(E, m.predict_proba((law.feats(E) - mu) / sd)[:, 1]).items():
            out["|".join(k)] = {"predicted": round(float(v[1]), 3), "dose": round(float(v[2]), 3), "norm": round(float(v[3]), 3)}
    PRED.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "fitted_on": len(D), "cells": out}, indent=1))
    for k, v in sorted(out.items()):
        print(f"{k:44s} {v['predicted']:.2f}  dose {v['dose']:.2f}")


def score():
    P = json.loads(PRED.read_text())["cells"]
    T = g.table(g.load_rows(*sorted(RAW.glob("main_*.jsonl"))))
    a = {k: (float(np.mean(list(T[tuple(k.split("|"))].values()))), v["predicted"]) for k, v in P.items() if tuple(k.split("|")) in T}
    x = np.array(list(a.values()))
    sub = {n: x[[f(k) for k in a]] for n, f in (("all", lambda k: True), ("without base", lambda k: not k.startswith("off|")), ("own", lambda k: k.endswith("own")), ("P4: variants of the expert", lambda k: k.split("|")[0] in P4),
                                               ("new wordings", lambda k: "attack2" in k or "benign2" in k), ("LoRA and routed", lambda k: k.startswith(("lora", "routed"))))}
    res = {n: {"cells": len(z), "mae": float(np.abs(z[:, 0] - z[:, 1]).mean()), "corr": float(np.corrcoef(z.T)[0, 1]), "max_error": float(np.abs(z[:, 0] - z[:, 1]).max())} for n, z in sub.items() if len(z) > 2}
    (g.E19 / "analysis").mkdir(exist_ok=True)
    (g.E19 / "analysis/prediction_score.json").write_text(json.dumps({"summary": res, "cells (observed, predicted)": a}, indent=1))
    print(json.dumps(res, indent=1))
    for k, (o, p) in sorted(a.items(), key=lambda kv: -abs(kv[1][0] - kv[1][1]))[:12]:
        print(f"{k:44s} observed {o:.2f} predicted {p:.2f}")


if __name__ == "__main__":
    {"write": write, "score": score}[sys.argv[1]]()
