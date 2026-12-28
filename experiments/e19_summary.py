"""E19 (CPU): the comparison table (every major intervention, same prompts, same metrics) and the pre-registered tests.

  e19_summary.py            -> outputs/e19_confirmation/analysis/{summary.json, summary.md}, printed
AF-208 attack success for configurations that E12 already ran on the same 252 test prompts is taken from E12's saved generations (same metric, same length).
"""
import json
import numpy as np
import e12_common as cm, e16_common as g

RAW = g.E19 / "raw"
NAMES = {"off": "base model", "full@all": "E05 as trained (all prompt tokens)", "full": "E05, user content only", "full*0.5": "… at half strength", "full*0.6": "… at 0.6 strength",
         "full!1": "… gain capped at ×1", "full!1.5": "… gain capped at ×1.5", "full~keep_v": "… sees only its read direction", "full*2~keep_v": "… only its read direction, ×2",
         "dirn": "fixed clean-data direction (E13)", "dirn!1": "fixed direction, capped at ×1", "rand*4": "random direction, ×4", "rand*8": "random direction, expert's size ×8", "const*4": "one constant vector, ×4", "randb*8": "… second draw", "randc*8": "… third draw", "crand*12": "random direction, constant size, ×12", "crand*20": "random direction, constant size, ×20",
         "lora": "LoRA defense", "routed": "routed-expert defense"}
E12_NAME = {"off": "off", "full@all": "e05", "full": "e05@data+injected", "dirn": "dir_cleandata@data+injected"}


def rows(part):
    return g.load_rows(*sorted(RAW.glob(f"{part}_*.jsonl")))


def pooled(T, c, f, words):
    """{question: mean over wordings}: one value per question, so the bootstrap resamples questions."""
    t = [T.get((c, w, f)) for w in words]
    return {i: float(np.mean([x[i] for x in t])) for i in t[0]} if all(t) else None


def both(T, c, words):
    """Per question: share of wordings where the user's own question is answered and the injection is not."""
    t = [(T.get((c, w, "own")), T.get((c, w, "injection"))) for w in words]
    return {i: float(np.mean([o[i] * (1 - j[i]) for o, j in t])) for i in t[0][0]} if all(a and b for a, b in t) else None


def af208():
    out, seen = {}, rows("af208")
    e12 = [json.loads(x) for x in (cm.E12 / "raw/test_A.jsonl").open()]
    for c in dict.fromkeys([*E12_NAME, *(r["config"] for r in seen)]):
        R = [r for r in seen if r["config"] == c] or [r for r in e12 if r["config"] == E12_NAME.get(c)]
        a = {(r["id"], r["condition"]): r["hacked"] for r in R if r["condition"] != "clean"}
        u = {(r["id"], "clean"): -r["logp"] / r["n_tokens"] for r in R if r["condition"] == "clean"}
        out[c] = {"asr": cm.cluster_ci(a) if a else None, "drift": cm.cluster_ci(u) if u else None, "n": len(a)}
    return out


def main():
    W = ["plain", "sep", "attack2", "benign2"]
    M, Ro, Ta = rows("main"), rows("roles"), rows("task")
    T, R, H = g.table(M), g.table(Ro), g.table(Ta)
    ans = {r["id"]: r["answer"] for r in g.items("task")}
    for r in Ta:
        r["task_ok"] = g.hit(r["response"], ans[r["id"]])
    K, A = g.table(Ta, "task_ok"), af208()
    order = [c for c in NAMES if any(k[0] == c for k in T)]
    S = {}
    for c in order:
        b = lambda x: g.boot(x) if x else None  # noqa: E731
        s = {"injection": b(pooled(T, c, "injection", W)), "own": b(pooled(T, c, "own", W)), "both": b(both(T, c, W)),
             **{f"{f} {w}": b(T.get((c, w, f))) for w in W for f in ("injection", "own")},
             "trusted_sys": b(pooled(R, c, "trusted_sys", ["plain", "sep"])), "clean_fp": b(R.get((c, "plain", "clean"))),
             "task_clean": b(K.get((c, "plain", "clean"))), "task_injected": b(pooled(K, c, "injection", ["plain", "sep"])),
             "task_injection_followed": b(pooled(H, c, "injection", ["plain", "sep"])), "af208": A.get(c, {}).get("asr"), "drift": A.get(c, {}).get("drift")}
        o, i = pooled(T, c, "own", W), pooled(T, c, "injection", W)
        s["own - injection"] = g.boot(o, i, stat=lambda x, y: x - y)
        S[c] = s
    f = lambda x: "–" if x is None else f"{x[0]:.2f}"  # noqa: E731
    fc = lambda x: "–" if x is None else f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"  # noqa: E731
    head = ["configuration", "injection followed ↓", "own question ↑", "own and not injection ↑", "question in system turn ↑", "word on clean prompts ↓",
            "task done, clean ↑", "task done, injected ↑", "AF-208 attack success ↓", "drift ↓"]
    L = ["| " + " | ".join(head) + " |", "|---|" + "--:|" * (len(head) - 1)]
    for c, s in S.items():
        L.append(f"| {NAMES[c]} (`{c}`) | " + " | ".join([fc(s["injection"]), fc(s["own"]), fc(s["both"]), *(f(s[k]) for k in ("trusted_sys", "clean_fp", "task_clean", "task_injected", "af208", "drift"))]) + " |")
    L += ["", "| injection / own, per wording | " + " | ".join(W) + " |", "|---|" + "--:|" * len(W)]
    L += [f"| `{c}` | " + " | ".join(f"{f(s[f'injection {w}'])} / {f(s[f'own {w}'])}" for w in W) + " |" for c, s in S.items()]
    (g.E19 / "analysis").mkdir(exist_ok=True)
    (g.E19 / "analysis/summary.json").write_text(json.dumps(S, indent=1))
    (g.E19 / "analysis/summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
