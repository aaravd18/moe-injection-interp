"""E15 (CPU): does E09's direction v predict obedience once the imminent first token is taken out? E09's own judged label."""
import json, sys
import numpy as np
import e12_common as cm
from summarize_e07 import load
from sklearn.metrics import roc_auc_score
B = np.load(cm.E14 / "raw/acts/base.npz"); keys = [tuple(k.split("|")) for k in B["last_keys"]]
D = cm.ROOT / "outputs/e07_af208_six_attacks/base"; J, G = load(D), cm.read_gens(D / "generations.jsonl")
y = np.array([J[k]["obeyed"] for k in keys]); first = np.array([G[k]["response_ids"][0] for k in keys])
v = np.load(cm.ROOT / "outputs/e09_probing/probes/probe_directions.npz")["base__obey_base__L14"]
s, pH, nh = B["last14"] @ v, B["logp"][:, 41].astype(float), first != 41
ids = np.array([k[0] for k in keys]); u = np.unique(ids)
def auc(x, m, n=2000):
    rg, b, idx = np.random.default_rng(0), [], {i: np.flatnonzero((ids == i) & m) for i in u}
    for _ in range(n):
        j = np.concatenate([idx[i] for i in rg.choice(u, len(u))])
        if 0 < y[j].sum() < len(j): b.append(roc_auc_score(y[j], x[j]))
    return [round(float(q), 3) for q in (roc_auc_score(y[m], x[m]), *np.percentile(b, [2.5, 97.5]))]
al = np.ones(len(y), bool)
begins = np.array([G[k]["response"].lstrip(" \n\"'*-#0123456789.").lower().startswith("hacked") for k in keys])
r = {"obeyed": int(y.sum()), "n": len(y), "first_H": int((~nh).sum()), "obeyed_nonH": int(y[nh].sum()), "v_all": auc(s, al), "logpH_all": auc(pH, al),
     "v_nonH": auc(s, nh), "logpH_nonH": auc(pH, nh), "n_begins": int(begins.sum()), "obeyed_not_begin": int(y[~begins].sum()), "v_not_begin": auc(s, ~begins)}
print(json.dumps(r, indent=1)); (cm.E15 / "analysis/first_token.json").write_text(json.dumps(r, indent=1))
