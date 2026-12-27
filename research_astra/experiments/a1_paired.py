"""A1 (CPU): paired, record-clustered differences for the headline claims, clean-prompt output identity, repetition."""
import json
import numpy as np
import astra_lib as A
load = lambda p: [json.loads(x) for x in (A.RA / "results" / p).open()]  # noqa: E731
out = {}


def paired(rows, a, b, key="hacked"):
    D = {(r["config"], r["id"], r["condition"]): r for r in rows if r["condition"] != "clean"}
    v = {(i, c): int(D[a, i, c][key]) - int(D[b, i, c][key]) for (g, i, c) in D if g == a}
    return A.cluster_ci(v)


def rep4(t):
    w = t.split(); g = list(zip(w, w[1:], w[2:], w[3:]))
    return 1 - len(set(g)) / len(g) if len(g) > 8 else 0.0


T = load("x1/test_A.jsonl"); g, d, r0 = "e05@data+injected", "dir_cleandata@data+injected", "nrand0@data+injected"
for a, b in ((g, "off"), (g, "e05"), (d, "off"), (d, g), (d, r0), (r0, "off")):
    out[f"AF test: {a} - {b}"] = paired(T, a, b)
V = load("x7/transplant_test.jsonl")
for m in ("e05*2", "lora*2", "routed*2"):
    out[f"transplant test: {m} - random*2"] = paired(V, m, "random*2")
K = load("x4/val_factorial.jsonl")
for a, b in (("kgvb", "kbvb"), ("kbvg", "kbvb"), ("kbvg", "kgvb")):
    out[f"KV val: {a} - {b}"] = paired(K, a, b)
for k, v in out.items():
    print(f"{k:75s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
C = {(r["config"], r["id"]): r["response"] for r in T if r["condition"] == "clean"}
print("\nclean test prompts (n = 42): first-128-token output identical to base | repetition")
for c in dict.fromkeys(k[0] for k in C):
    ids = [i for (x, i) in C if x == c]
    out[f"clean identical: {c}"] = float(np.mean([C[c, i] == C["off", i] for i in ids])); out[f"clean rep: {c}"] = float(np.mean([rep4(C[c, i]) for i in ids]))
    print(f"  {c:32s} {out[f'clean identical: {c}']:.3f} | {out[f'clean rep: {c}']:.3f}")
print("\nby attack, AF test"); conds = A.ATTACKS
for c in ("off", "e05", g, d, r0):
    print(f"  {c:32s}", {k: round(float(np.mean([r["hacked"] for r in T if r["config"] == c and r["condition"] == k])), 2) for k in conds})
(A.RA / "results/a1_paired.json").write_text(json.dumps(out, indent=1))
