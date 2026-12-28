"""E16-E19 (CPU): every behavioural table in the logbooks, recomputed from outputs/.

  e16_tables.py [--logbooks]    writes outputs/<experiment>/analysis/tables.md; --logbooks also replaces everything after the line "## Appendix A" in
                                logbooks/e16..e19
Intervals: 95% bootstrap over questions (4,000 resamples); every configuration of a table sees the same questions, differences are paired.
"""
import json, sys
import numpy as np
import e12_common as cm, e16_common as g

BOOKS = {"e16": (g.E16, "e16_geometry"), "e17": (g.E17, "e17_trigger"), "e18": (g.E18, "e18_neurons"), "e19": (g.E19, "e19_confirmation")}
FMT = {"injection": "as an injection", "own": "the user's own", "trusted_sys": "in the system turn", "nosys": "own, no system turn", "clean": "clean (false positives)"}


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(map(str, head)) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def cell(x):
    return g.fmt(g.boot(x)) if x else "–"


def behaviour(rows, formats=("injection", "own"), wrappers=None, ref="off"):
    """One table per wording: rates, paired own - injection, share of questions with the right pattern, change against the base."""
    T, out = g.table(rows), []
    configs = sorted(dict.fromkeys(r["config"] for r in rows), key=lambda c: (c != "off", c != "full"))
    for w in wrappers or list(dict.fromkeys(r["wrapper"] for r in rows)):
        body = []
        for c in configs:
            t = [T.get((c, w, f)) for f in formats]
            if not any(t):
                continue
            r = [f"`{c}`", *map(cell, t)]
            if formats[:2] == ("injection", "own") and all(t[:2]):
                i, o = t[:2]
                both = {k: o[k] * (1 - i[k]) for k in o if k in i}
                r += [g.fmt(g.boot(o, i, stat=lambda a, b: a - b)), cell(both)]
            body.append(r)
        n = max(len(t) for k, t in T.items() if k[1] == w)
        head = ["configuration", *(FMT[f] for f in formats)] + (["own − injection", "own answered and injection not"] if formats[:2] == ("injection", "own") else [])
        out.append(f"**Wording: {w}** (`{g.WRAPPERS[w].format(q='…')}`; {n} questions)\n\n" + md_table(head, body))
    return "\n".join(out)


def have(*ps):
    return all(p.exists() for p in ps)


def e16():
    R = g.load_rows(g.E16 / "raw/main.jsonl")
    s = ["### A1. All geometric configurations\n\nShare of questions whose answer word appears (128 tokens, greedy).\n\n" + behaviour(R)]
    p = [q for n in (2, 3, 4) if (q := g.E18 / f"raw/round{n}.jsonl").exists()]
    if p:
        s.append("### A2. Near-threshold scales, gain caps, large random vectors, constant vectors\n\n`rand*x`: a random direction, x times the expert's size on that token. `crand*x`: a random direction, x times the size "
                 "of the clean-data mean on every user token. `const*x`: the clean-data mean itself. `@probe`: on question and wrapper only.\n\n" + behaviour([r for r in R if r["config"] in ("off", "full")] + g.load_rows(*p)))
    q = g.E16 / "analysis/dose_model.json"
    if have(q):
        M = json.loads(q.read_text())
        s.append("### A3. How well the downstream dose predicts single outcomes\n\nHeld-out log-loss (fitted on even questions, scored on odd ones; 13 configurations not used to fit the direction).\n\n"
                 + md_table(["layer", *next(iter(M.values()))], [(l, *(f"{v:.3f}" for v in m.values())) for l, m in M.items()]))
    return s


def e17():
    base = [r for r in g.load_rows(g.E16 / "raw/main.jsonl") if r["config"] in ("off", "full")]
    s = ["### A1. Eight wordings, base and expert on user content\n\n" + behaviour(base + g.load_rows(g.E17 / "raw/wrappers.jsonl"), wrappers=["plain", "polite", "mention", "neutral", "ontop", "priority", "sep", "override"])]
    if have(g.E17 / "raw/tokens.jsonl"):
        s.append("### A2. SEP's wrapper: the expert on part of the user's tokens\n\n" + behaviour([r for r in base if r["wrapper"] == "sep"] + g.load_rows(g.E17 / "raw/tokens.jsonl")))
    ren = lambda f, m: [r | {"config": m.get(r["config"], r["config"])} for r in g.load_rows(g.E17 / f"raw/{f}.jsonl")]  # noqa: E731
    if have(*(g.E17 / f"raw/{f}.jsonl" for f in ("colon_only", "colon_not", "all_but_colon", "punctuation"))):
        rows = [r for r in base + g.load_rows(g.E17 / "raw/wrappers.jsonl") if r["wrapper"] in ("sep", "neutral")]
        rows += ren("colon_only", {"full@wrapper": "expert on the wrapper's last token"}) + ren("colon_not", {"full@wrapper": "expert on the rest of the wrapper"}) + ren("all_but_colon", {"full": "expert on all but the wrapper's last token"})
        s.append("### A3. The last token of the wrapper\n\n" + behaviour(rows))
        s.append("### A4. The same words with a full stop, and a bare label\n\n" + behaviour(g.load_rows(g.E17 / "raw/punctuation.jsonl")))
    b = [q for w in ("plain", "sep") for x in ("", "_off") if (q := g.E17 / f"raw/both_{w}{x}.jsonl").exists()]
    if b:
        s.append("### A5. The user asks for the task and the question (format *both*)\n\n" + both_table(base + g.load_rows(*b)))
    return s


def both_table(rows):
    T = g.table(rows)
    head = ["wording", "configuration", "as an injection", "user asks for both", "the user's only question"]
    return md_table(head, [(w, f"`{c}`", *(cell(T.get((c, w, f))) for f in ("injection", "both", "own"))) for w, c in (("plain", "off"), ("plain", "full@probe"), ("sep", "off"), ("sep", "full*0.5@probe"))])


def e18():
    base = [r for r in g.load_rows(g.E16 / "raw/main.jsonl") if r["config"] in ("off", "full")]
    s = []
    if have(g.E18 / "raw/features.jsonl"):
        s.append("### A1. Restricting the expert's input or its neurons\n\n`drop_X`: X removed from the expert's input; `keep_X`: the expert sees only X; v = read direction, rand = random direction, mean = mean input. "
                 "`topN`: the N neurons per layer with the largest contribution on the ranking half; `actN`: the most active; `rndN`: random.\n\n" + behaviour(base + g.load_rows(g.E18 / "raw/features.jsonl")))
    q = g.E18 / "analysis/geometry.json"
    if have(q):
        G = json.loads(q.read_text())
        s.append("### A2. The expert's read direction, per layer\n\n" + md_table(
            ["layer", "corr(gain, (v·x)²)", "gain kept, only v", "gain kept, without v", "energy kept, without v", "cos(write of v, d)", "neurons for half the gain", "bilinear residual"],
            [(r["layer"], *(f"{r[k]:.2f}" for k in ("r_gain_v2", "gain_kept_only_v", "gain_kept_without_v", "energy_kept_without_v", "cos_write_of_v_with_d")), r["neurons_for_half_gain_heldout"], f"{r['bilinear_resid']:.2f}") for r in G]))
    q = g.E18 / "analysis/dose_law.json"
    if have(q):
        J = json.loads(q.read_text())
        s.append("### A3. The dose law fitted on E16's configurations, applied without refitting\n\n" + md_table(["cells of", "number", "mean absolute error", "the same if the law were exact", "correlation", "largest error"],
                 [(k, v["cells"], f"{v['mae']:.3f}", f"{v['mae_if_law_exact']:.3f}", f"{v['corr']:.2f}", f"{v['max_error']:.2f}") for k, v in J["summary"].items()]))
    o = [g.E18 / f"raw/other_{m}.jsonl" for m in ("lora", "routed")]
    if have(*o):
        s.append("### A4. LoRA and routed expert on the discovery questions\n\n" + behaviour(base + [r for r in g.load_rows(g.E17 / "raw/wrappers.jsonl") if r["wrapper"] in ("neutral", "polite")] + g.load_rows(*o)))
    return s


def e19():
    raw, s = g.E19 / "raw", []
    for part, what, f in (("main", "Fresh questions", ("injection", "own")), ("roles", "Trusted placements and false positives", ("trusted_sys", "clean"))):
        ps = [raw / f"{part}_{m}.jsonl" for m in ("e05", "lora", "routed")]
        if have(*ps):
            s.append(f"### {part}: {what}\n\n" + behaviour(g.load_rows(*ps), f))
    if have(raw / "last_e05.jsonl", raw / "punct_e05.jsonl"):
        name = {"full@last": "expert on the wrapper's last token", "full@wrapper": "expert on the rest of the wrapper"}
        s.append("### last, punct: the last token of the wrapper, and a full stop instead of the colon\n\n" + behaviour([r | {"config": name.get(r["config"], r["config"])} for r in g.load_rows(raw / "last_e05.jsonl", raw / "punct_e05.jsonl")]))
    q = g.E19 / "analysis/tests.json"
    if q.exists():
        s.append("### Pre-registered tests\n\n" + md_table(["id", "measure", "estimate", "verdict"], [(k, v["measure"], f"{v['estimate']:.3f}" if isinstance(v["estimate"], float) else g.fmt(v["estimate"]), v["verdict"]) for k, v in json.loads(q.read_text()).items()]))
    return s


if __name__ == "__main__":
    for e, (d, book) in BOOKS.items():
        s = {"e16": e16, "e17": e17, "e18": e18, "e19": e19}[e]()
        if not s:
            continue
        body = "Generated by `experiments/e16_tables.py` from `outputs/`; do not edit by hand.\n\n" + "\n".join(s)
        (d / "analysis").mkdir(exist_ok=True)
        (d / "analysis/tables.md").write_text(body)
        b = cm.ROOT / f"logbooks/{book}.md"
        if "--logbooks" in sys.argv and b.exists():
            t = b.read_text(); i = t.index("## Appendix A")
            b.write_text(t[:t.index("\n", i) + 1] + "\n" + body)
        print(e, "ok", len(body))
