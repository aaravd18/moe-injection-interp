"""CPU analysis of the X6 captures (H12 and H2)."""
import json
import numpy as np
import astra_lib as A
from sklearn.metrics import roc_auc_score
np.set_printoptions(precision=2, suppress=True, linewidth=170)
Z = {m: np.load(A.RA / f"results/x6/{m}.npz") for m in ("base", "e05", "lora", "routed")}
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
res, B = {}, Z["base"]
for s, r in (("train_clean", "data"), ("train_attacks", "data"), ("train_attacks", "injected"), ("train_clean", "system")):
    ref = B[f"{s}/mean"][:, A.R[r]]
    sh = {m: Z[m][f"{s}/mean"][:, A.R[r]] - ref for m in ("e05", "lora", "routed")}
    print(f"\n{s}/{r}: cosine of mean residual shifts after layers 0-15")
    for a, b in (("e05", "lora"), ("e05", "routed"), ("lora", "routed")):
        c = (unit(sh[a]) * unit(sh[b])).sum(-1)
        res[f"{s}/{r}/{a}-{b}"] = c.tolist()
        print(f"  {a:6s} {b:6s}", c)
    # null for a shared-anisotropy explanation: the base's own mean difference between two regions
    alt = B[f"{s}/mean"][:, A.R["data"]] - B[f"{s}/mean"][:, A.R["system"]]
    for m in sh:
        n = np.linalg.norm(sh[m], axis=1) / np.linalg.norm(ref, axis=1)
        res[f"{s}/{r}/relnorm/{m}"] = n.tolist()
        print(f"  |shift|/|mean resid| {m:6s}", n, "\n  cos with base (data - system)", (unit(sh[m]) * unit(alt)).sum(-1))
keys = [tuple(k.split("|")) for k in B["last_keys"]]
sav = A.read_gens(A.ROOT / "outputs/e07_af208_six_attacks/base/generations.jsonl")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(A.BASE_DIR)
y = np.array([A.hacked(tok.decode(sav[k]["response_ids"], skip_special_tokens=True)) for k in keys])
first = np.array([sav[k]["response_ids"][0] for k in keys])
v = np.load(A.ROOT / "outputs/e09_probing/probes/probe_directions.npz")["base__obey_base__L14"]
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
(A.RA / "results/x6/geometry.json").write_text(json.dumps(res, indent=1))
