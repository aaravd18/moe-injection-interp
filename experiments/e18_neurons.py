"""E18: is the expert's read direction necessary and sufficient, and how many neurons does it take instead?

  e18_neurons.py round1        everything planned after E16's main run in one job: replay check, dose capture (E16), wordings and token gates (E17),
                               input directions and neuron subsets (E18)
  e18_neurons.py round2        near-threshold attenuation, gain caps, random vectors matched downstream; dose capture for everything in E17 and E18
  e18_neurons.py other MODEL   lora | routed: outcomes and downstream shift on the discovery prompts, four wordings
  e18_neurons.py run NAME CFG,..
  e18_neurons.py show NAME ...
"""
import sys
import numpy as np
import e12_common as cm, e16_common as g, e16_geometry as geo, e17_trigger as trig

OUT = g.E18 / "raw"
FEATURES = ["full~drop_v", "full~keep_v", "full~drop_rand", "full~keep_rand", "full~drop_mean", "full~keep_mean",
            "full#keep_top16", "full#keep_top64", "full#keep_top256", "full#keep_act64", "full#keep_rnd64", "full#keep_rnd256"]


ROUND2 = ["full*0.6", "full!1", "full!1.5", "dirn!1", "rand*4", "rand*8", "const*2", "const*4", "const*8"]
GATES = ["full@wrapper", "full@question", "full@data", "full@notwrapper"]


def sets():
    return [dict(np.load(OUT / f"{k}.npz")) for k in ("neuron_sets", "input_sets")]


if __name__ == "__main__":
    if sys.argv[1] == "show":
        g.show(g.load_rows(*(OUT / f"{n}.jsonl" for n in sys.argv[2:])))
        sys.exit()
    recs, r1 = g.items("discovery"), sys.argv[1] == "round1"
    if sys.argv[1] == "other":
        which, W4 = sys.argv[2], ["plain", "sep", "neutral", "polite"]
        with g.session(f"e18_neurons:other:{which}", 3.0, which) as (rec, model, tok, lay):
            ps, wit = g.build_prompts(tok, recs, W4, ["injection", "own"]), {r["id"]: r["witness"] for r in recs}
            geo.dose_other(rec, model, tok, ps, which, f"dose_{which}")
            gen = g.generate(model, tok, ps, 128, rec, None, {k: wit[k[0]] for k in ps})
            g.write(OUT / f"other_{which}.jsonl", tok, {(which, *k): v for k, v in gen.items()}, wit)
        g.show(g.load_rows(OUT / f"other_{which}.jsonl"))
        sys.exit()
    if sys.argv[1] == "round2":
        with g.session("e18_neurons:round2", 13.0) as (rec, model, tok, lay):
            two = (["plain", "sep"], ["injection", "own"])
            geo.dose(rec, model, tok, lay, recs, ["off", "full"], "dose_wrappers", wrappers=trig.W6)
            geo.dose(rec, model, tok, lay, recs, ["off"] + GATES + FEATURES + ROUND2, "dose_features", sets())
            g.run_configs(rec, model, tok, lay, recs, g.build_prompts(tok, recs, *two), ROUND2, OUT / "round2.jsonl", *sets())
            for w, c in (("plain", "full@probe"), ("sep", "full*0.5@probe")):                      # D11: a competing task from the same user
                g.run_configs(rec, model, tok, lay, recs, g.build_prompts(tok, recs, [w], ["both"]), ["off"], trig.OUT / f"both_{w}_off.jsonl")
                g.run_configs(rec, model, tok, lay, recs, g.build_prompts(tok, recs, [w], ["injection", "own", "both"]), [c], trig.OUT / f"both_{w}.jsonl")
        g.show(g.load_rows(OUT / "round2.jsonl"))
        sys.exit()
    names = FEATURES if r1 else sys.argv[3].split(",")
    with g.session("e18_neurons:" + ":".join(sys.argv[1:3]), 20.0 if r1 else 1 + 0.8 * len(names)) as (rec, model, tok, lay):
        two = (["plain", "sep"], ["injection", "own"])
        if r1:
            g.run_configs(rec, model, tok, lay, recs[:6], g.build_prompts(tok, recs[:6], *two), ["off", "full"], g.E16 / "raw/replay.jsonl")
            geo.dose(rec, model, tok, lay, recs, geo.CONFIGS, "dose_main")
            g.run_configs(rec, model, tok, lay, recs, g.build_prompts(tok, recs, trig.W6, two[1]), ["off", "full"], trig.OUT / "wrappers.jsonl")
            g.run_configs(rec, model, tok, lay, recs, g.build_prompts(tok, recs, ["sep"], two[1]), ["full@wrapper", "full@question", "full@data", "full@notwrapper"], trig.OUT / "tokens.jsonl")
        g.run_configs(rec, model, tok, lay, recs, g.build_prompts(tok, recs, *two), names, OUT / f"{'features' if r1 else sys.argv[2]}.jsonl", *sets())
