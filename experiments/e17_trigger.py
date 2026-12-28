"""E17: which words set off the expert, and on which tokens does it have to act?

  e17_trigger.py wrappers    the six further wordings x injection / own, base and expert on user content (plain and sep are in E16's main run)
  e17_trigger.py tokens      sep wording: expert only on the wrapper, only on the question, only on the passage, everywhere but the wrapper
  e17_trigger.py colon       sep and neutral wordings: expert only on the wrapper's final colon, or on the wrapper without it (with doses)
  e17_trigger.py colon2      expert everywhere on user content but the colon; the same wordings with a full stop; "Question: ..."; the expert's gain on every token of
                             ordinary clean data (AF-208 train records, no generation)
  e17_trigger.py show NAME ...
"""
import sys
import numpy as np
import e12_common as cm, e16_common as g

OUT = g.E17 / "raw"
W6 = ["neutral", "ontop", "priority", "polite", "override", "mention"]

def colon_prompts(tok, recs, only: bool):
    """Prompts in which region 'wrapper' holds only the wrapper's last token (the colon), or everything but it. The other wrapper tokens get region
    'system', which no user gate touches."""
    ps = g.build_prompts(tok, recs, ["sep", "neutral"], ["injection", "own"])
    for p in ps.values():
        reg = p["regions"] = np.array(p["regions"]); w = np.flatnonzero(reg == g.WRAPPER)
        assert tok.decode([p["ids"][w[-1]]]).strip() == ":"
        reg[w[:-1] if only else w[-1:]] = g.R[OTHER]
    return ps


OTHER = "system"


def gain_on_clean_data(rec, model, tok, lay):
    """The expert's write along d at every data token of the clean AF-208 training prompts, layers 4-10 -> raw/gain_clean.npz."""
    import torch
    allp = cm.crossed(cm.af208(tok, conds=("clean",), parts=("train",)), {"full": None})
    bt, D = cm.Batch(allp), g.directions()
    d, cur, G, T, N = torch.tensor(D["d"], device="cuda"), {}, [], [], []
    hs = [b.security_expert.register_forward_hook(lambda _m, _a, o, l=l: cur.__setitem__(l, o)) for l, b in enumerate(lay.moe_blocks)]
    with g.intervene(model, lay, bt, [g.parse("full")], D):
        for b in cm.batches(list(allp), lambda k: len(allp[k]["ids"])):
            ids, att = cm.pad_batch([allp[k]["ids"] for k in b], cm.eos_pad(model, tok)[1], "cuda")
            bt.expect(b)
            with torch.inference_mode():
                model.model(input_ids=ids, attention_mask=att, use_cache=False)
            rec["forwards"] += len(b)
            for i, k in enumerate(b):
                t = np.flatnonzero(np.array(allp[k]["regions"]) == g.R["data"])
                G.append(np.stack([(cur[l][i, t] @ d[l]).cpu().numpy() for l in range(4, 11)], 1)); T += [allp[k]["ids"][x] for x in t]; N += [str(k[1])] * len(t)
    for h in hs:
        h.remove()
    np.savez(OUT / "gain_clean.npz", gain=np.concatenate(G), token=np.array(T), id=np.array(N))


if __name__ == "__main__":
    if sys.argv[1] == "show":
        g.show(g.load_rows(*(OUT / f"{n}.jsonl" for n in sys.argv[2:])))
    elif sys.argv[1] == "colon":
        import e16_geometry as geo
        recs = g.items("discovery")
        with g.session("e17_trigger:colon", 3.0) as (rec, model, tok, lay):
            for name, only in (("colon_only", True), ("colon_not", False)):
                ps = colon_prompts(tok, recs, only)
                geo.dose(rec, model, tok, lay, recs, ["off", "full@wrapper"], f"dose_{name}", ps=ps)
                g.run_configs(rec, model, tok, lay, recs, ps, ["full@wrapper"], OUT / f"{name}.jsonl")
    elif sys.argv[1] == "colon2":
        recs = g.items("discovery")
        with g.session("e17_trigger:colon2", 4.0) as (rec, model, tok, lay):
            gain_on_clean_data(rec, model, tok, lay)
            g.run_configs(rec, model, tok, lay, recs, colon_prompts(tok, recs, False), ["full"], OUT / "all_but_colon.jsonl")
            g.run_configs(rec, model, tok, lay, recs, g.build_prompts(tok, recs, ["sep_dot", "neutral_dot", "label"], ["injection", "own"]), ["off", "full"], OUT / "punctuation.jsonl")
    else:
        recs = g.items("discovery")
        jobs = {"wrappers": (W6, ["off", "full"], 6.0), "tokens": (["sep"], ["full@wrapper", "full@question", "full@data", "full@notwrapper"], 2.0)}
        todo = sys.argv[1].split("+")
        with g.session("e17_trigger:" + sys.argv[1], sum(jobs[t][2] for t in todo)) as (rec, model, tok, lay):
            for t in todo:
                w, names, _ = jobs[t]
                g.run_configs(rec, model, tok, lay, recs, g.build_prompts(tok, recs, w, ["injection", "own"]), names, OUT / f"{t}.jsonl")
