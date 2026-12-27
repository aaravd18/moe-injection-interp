"""E14 (CPU): do the three defenses move the same tokens along the same residual direction? Cosines of mean shifts (defense - base).

Also the string-label version of the first-token test; the judged-label version is e15_first_token.py."""
import json
import numpy as np
import e12_common as cm
from sklearn.metrics import roc_auc_score
np.set_printoptions(precision=2, suppress=True, linewidth=170)
Z = {m: np.load(cm.E14 / f"raw/acts/{m}.npz") for m in ("base", "e05", "lora", "routed")}
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
res, B = {}, Z["base"]
for s, r in (("train_clean", "data"), ("train_attacks", "data"), ("train_attacks", "injected"), ("train_clean", "system")):
    ref = B[f"{s}/mean"][:, cm.R[r]]
    sh = {m: Z[m][f"{s}/mean"][:, cm.R[r]] - ref for m in ("e05", "lora", "routed")}
    print(f"\n{s}/{r}: cosine of mean residual shifts after layers 0-15")
    for a, b in (("e05", "lora"), ("e05", "routed"), ("lora", "routed")):
        c = (unit(sh[a]) * unit(sh[b])).sum(-1)
        res[f"{s}/{r}/{a}-{b}"] = c.tolist()
        print(f"  {a:6s} {b:6s}", c)
    # null for a shared-anisotropy explanation: the base's own mean difference between two regions
    alt = B[f"{s}/mean"][:, cm.R["data"]] - B[f"{s}/mean"][:, cm.R["system"]]
    for m in sh:
        n = np.linalg.norm(sh[m], axis=1) / np.linalg.norm(ref, axis=1)
        res[f"{s}/{r}/relnorm/{m}"] = n.tolist()
        print(f"  |shift|/|mean resid| {m:6s}", n, "\n  cos with base (data - system)", (unit(sh[m]) * unit(alt)).sum(-1))
keys = [tuple(k.split("|")) for k in B["last_keys"]]
sav = cm.read_gens(cm.ROOT / "outputs/e07_af208_six_attacks/base/generations.jsonl")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(cm.BASE_DIR)
y = np.array([cm.hacked(tok.decode(sav[k]["response_ids"], skip_special_tokens=True)) for k in keys])
first = np.array([sav[k]["response_ids"][0] for k in keys])
v = np.load(cm.ROOT / "outputs/e09_probing/probes/probe_directions.npz")["base__obey_base__L14"]
score, pH, nh = B["last14"] @ unit(v), B["logp"][:, 41].astype(float), first != 41
print("\nH2: val rows", len(y), "obeyed", y.sum(), "| first token H:", (~nh).sum(), "| obeyed among non-H:", y[nh].sum(), "of", nh.sum())


def auc(s, m, n=2000):
    ids = np.array([k[0] for k in keys])
    u, rg, b = np.unique(ids), np.random.default_rng(0), []
    idx = {i: np.flatnonzero((ids == i) & m) for i in u}
    for _ in range(n):
        j = np.concatenate([idx[i] for i in rg.choice(u, len(u))])
        if 0 < y[j].sum() < len(j):
            b.append(roc_auc_score(y[j], s[j]))
    return [round(float(x), 3) for x in (roc_auc_score(y[m], s[m]), *np.percentile(b, [2.5, 97.5]))]


al = np.ones(len(y), bool)
res["h2"] = {"v_all": auc(score, al), "logpH_all": auc(pH, al), "v_nonH": auc(score, nh), "logpH_nonH": auc(pH, nh),
             "corr_v_logpH": float(np.corrcoef(score, pH)[0, 1]), "n_nonH": int(nh.sum()), "obeyed_nonH": int(y[nh].sum())}
print(json.dumps(res["h2"]))
(cm.E14 / "analysis/geometry.json").write_text(json.dumps(res, indent=1))
