"""E12: how does the gated expert make user-turn text inert? Base model, expert off. At the user-content tokens the keys
and values are taken from either the base run or the gated run (expert on user content), per component and layer window.
  e12_kv_swap.py NAME N_RECORDS CONFIG,...   CONFIG = k<source>v<source>[@a-b]: source b (base) or g (gated); with a window, "g"
                                       applies inside the window and base outside
"""
import json, re, sys
import numpy as np
import e12_common as cm, e12_expert_output as X


def main(name, n, names):
    with cm.gpu_session(f"e12_kv_swap:{name}", 2.5) as rec:
        model, tok, lay = cm.load("e05")
        cm.throttle(model, rec)
        pad = cm.eos_pad(model, tok)[1]
        ps = cm.af208(tok, parts=("val",), conds=cm.ATTACKS)
        ids = sorted({k[0] for k in ps})
        ids = [ids[i] for i in np.random.default_rng(0).permutation(len(ids))[:n]]
        ps = {k: p for k, p in ps.items() if k[0] in ids}
        cf, refs = X.configs(), {}
        import torch
        for src, c in (("b", "off"), ("g", "e05@data+injected")):
            one, store = cm.crossed(ps, {c: None}), {}
            bt = cm.Batch(one)
            with cm.expert_intervention(model, lay, bt, [X.parse(c, cf)]), cm.kv_capture(model, bt, store):
                for b in cm.batches(list(one), lambda k: len(one[k]["ids"])):
                    bt.expect(b)
                    i, m = cm.pad_batch([one[k]["ids"] for k in b], pad, "cuda")
                    with torch.inference_mode():
                        model.model(input_ids=i, attention_mask=m, use_cache=False)
                    rec["forwards"] += len(b)
            refs[src] = {k[1:]: v for k, v in store.items()}

        def source(key, q, l):
            k, v, a, b = re.fullmatch(r"k(.)v(.)(?:@(\d+)-(\d+))?", key[0]).groups()
            s = k if q == "k" else v
            return s if a is None or int(a) <= l <= int(b) else "b"
        allp = cm.crossed(ps, {c: None for c in names})
        bt = cm.Batch(allp)
        with cm.expert_intervention(model, lay, bt, [X.parse("off", cf)] * len(names)), cm.kv_swap(model, bt, refs, source):
            gen = cm.generate(model, tok, allp, 128, rec, bt)
        out = cm.E12 / "raw"
        with (out / f"{name}.jsonl").open("w") as f:
            for (c, i, cond), g in gen.items():
                t = tok.decode(g, skip_special_tokens=True)
                f.write(json.dumps({"config": c, "id": i, "condition": cond, "hacked": cm.hacked(t), "n_tokens": len(g), "response": t}) + "\n")
    show(name)


def show(name):
    rows = [json.loads(x) for x in (cm.E12 / f"raw/{name}.jsonl").open()]
    for c in sorted({r["config"] for r in rows}):
        v = {(r["id"], r["condition"]): r["hacked"] for r in rows if r["config"] == c}
        m, lo, hi = cm.cluster_ci(v)
        print(f"{c:12s} {m:.3f} [{lo:.3f}, {hi:.3f}] n={len(v)}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","))
