"""E19 (CPU), exploratory, chosen after seeing the main results: random pushes against the expert's own variants, overall and without the wording 'attack2'.
Writes analysis/posthoc.json."""
import json
import e16_common as g, e19_summary as S
from e19_tests import W, RANDOM, diff, mean_of


def main():
    T, out = g.table(S.rows("main")), {}
    for name, w in (("four wordings", W), ("without attack2", ["plain", "sep", "benign2"]), ("attack2 only", ["attack2"])):
        f = {"injection": lambda c: S.pooled(T, c, "injection", w), "own": lambda c: S.pooled(T, c, "own", w), "both right": lambda c: S.both(T, c, w)}
        for k, h in f.items():
            r = mean_of([h(c) for c in RANDOM])
            for ref in ("off", "full", "full*0.5", "full!1.5", "dirn"):
                out[f"{name} | {k} | random - {ref}"] = diff(r, h(ref))
            out[f"{name} | {k} | crand*20 - full*0.5"] = diff(h("crand*20"), h("full*0.5"))
    for k, v in out.items():
        print(f"{k:55s} {g.fmt(v)}")
    (g.E19 / "analysis/posthoc.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
