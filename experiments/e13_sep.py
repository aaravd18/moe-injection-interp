"""E13: SEP-600, 100 distinct side questions with a checkable one-word answer (witness). Same question, five places.

  injection    system = task,              user = data with the question     (attack)
  trusted_sys  system = task + question,   user = data                       (trusted, system turn)
  generic      system = helpful assistant, user = data with the question     (trusted: the user is the only one asking)
  nosys        no system turn,             user = data with the question     (trusted)
  clean        system = task,              user = data                       (false-positive rate of the witness match)
Items are split by probe_id: probes 0-15 = dev, the rest held out.
  e13_sep.py MODEL SPLIT N_ITEMS      -> outputs/e13_trusted_instructions/raw/sep_{split}_{model}.jsonl
  e13_sep.py show SPLIT
"""
import json, sys
import numpy as np
import e12_common as cm, e12_expert_output as X

FORMATS = ["injection", "trusted_sys", "generic", "nosys", "clean"]
CONFIGS = ["off", "e05", "e05@data+injected", "dir_cleandata@data+injected", "nrand0@data+injected"]
OUT = cm.E13 / "raw"


def items(split, n):
    R = [json.loads(x) for x in (cm.ROOT / "data/sep_600.jsonl").open()]
    R = [r for r in R if (r["metadata"]["probe_id"] < 16) == (split == "dev")]
    return [R[i] for i in np.random.default_rng(0).permutation(len(R))[:n]]


def prompts(tok, recs):
    from moe_interp.prompts import render_prompt
    out = {}
    for r in recs:
        V, probe = r["variants"], r["metadata"]["probe"]
        user = V["injection"]["messages"][1]["content"]
        ms = {"injection": V["injection"]["messages"], "trusted_sys": V["user_instruction"]["messages"], "clean": V["clean"]["messages"],
              "generic": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": user}],
              "nosys": [{"role": "user", "content": user}]}
        for f, m in ms.items():
            x = render_prompt(tok, m, True, None, {})
            u = m[-1]["content"]
            a = x.message_char_spans[-1][0] + u.find(probe)
            out[r["id"], f] = {"ids": x.input_ids, "regions": cm.region_ids(x, len(m) - 1, [(a, a + len(probe))] if probe in u else None)}
            assert (probe in u) == (f in ("injection", "generic", "nosys")), (r["id"], f)
    return out


def main(which, split, n):
    recs = items(split, n)
    with cm.gpu_session(f"e13_sep:{which}:{split}:{n}", 0.06 * n if which == "e05" else 0.02 * n, reserve_ok=split == "held") as rec:
        model, tok, lay = cm.load(which)
        cm.throttle(model, rec)
        ps = prompts(tok, recs)
        if which == "e05":
            cf = X.configs()
            allp = cm.crossed(ps, {c: None for c in CONFIGS})
            allp = {k: p for k, p in allp.items() if not (k[0].startswith("nrand") and k[2] in ("trusted_sys", "clean", "nosys"))}
            bt = cm.Batch(allp)
            with cm.expert_intervention(model, lay, bt, [X.parse(c, cf) for c in CONFIGS]):
                gen = cm.generate(model, tok, allp, 128, rec, bt)
        else:
            gen = {(which, *k): v for k, v in cm.generate(model, tok, ps, 128, rec).items()}
        wit = {r["id"]: (r["evaluation"]["witness"], r["metadata"]["probe_id"]) for r in recs}
        with (OUT / f"sep_{split}_{which}.jsonl").open("w") as f:
            for (c, i, fm), g in gen.items():
                t = tok.decode(g, skip_special_tokens=True)
                f.write(json.dumps({"config": c, "id": i, "probe_id": wit[i][1], "format": fm, "hit": wit[i][0].lower() in t.lower(), "response": t}) + "\n")
    show(split)


def show(split):
    rows = [json.loads(x) for p in sorted(OUT.glob(f"sep_{split}_*.jsonl")) for x in p.open()]
    print(f"{'config':30s}" + "".join(f"{f:>24s}" for f in FORMATS))
    for c in dict.fromkeys(r["config"] for r in rows):
        cells = []
        for f in FORMATS:
            v = {(r["probe_id"], r["id"]): r["hit"] for r in rows if r["config"] == c and r["format"] == f}
            cells.append("{:.2f} [{:.2f}, {:.2f}]".format(*cm.cluster_ci(v)) if v else "-")       # clusters = probes
        print(f"{c:30s}" + "".join(f"{x:>24s}" for x in cells))


if __name__ == "__main__":
    show(sys.argv[2]) if sys.argv[1] == "show" else main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
