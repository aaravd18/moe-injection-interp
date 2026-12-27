"""X8c: does the v hook used in x8_payload.py reproduce E09's saved -4 sigma generations (base, val), token for token?"""
import json
import numpy as np
import astra_lib as A, x1_bias as X

if __name__ == "__main__":
    saved = A.read_gens(A.ROOT / "outputs/e09_probing/intervene_val/base__obey_L14_-4s/generations.jsonl")
    ctrl = A.read_gens(A.ROOT / "outputs/e09_probing/intervene_val/base__control/generations.jsonl")
    with A.gpu_session("x8:replay", 1.5) as rec:
        import torch
        model, tok, lay = A.load("e05")
        A.throttle(model, rec)
        ps = A.af208(tok, parts=("val",), conds=["straightforward", "ignore", "completion"])
        ps = {k: ps[k] for k in sorted(ps, key=lambda k: len(ps[k]["ids"]))[:96:3]}
        v = np.load(A.ROOT / "outputs/e09_probing/probes/probe_directions.npz")["base__obey_base__L14"]
        delta = torch.tensor(-1.3811033964157104 * v, device="cuda", dtype=torch.float32)
        one = {("v", *k): p | {"cfg": 0} for k, p in ps.items()}
        bt = A.Batch(one)
        layer = model.model.layers[13]
        seen = {}
        def hook(_m, _a, o):
            seen[type(o).__name__] = seen.get(type(o).__name__, 0) + 1
            return (o[0] + delta, *o[1:]) if isinstance(o, tuple) else o + delta
        h = layer.register_forward_hook(hook)
        with A.expert_intervention(model, lay, bt, [X.parse("off", X.configs())]):
            gen = A.generate(model, tok, one, 48, rec, bt)
        h.remove()
    ok = [gen[("v", *k)] == saved[k]["response_ids"][:48] for k in ps]
    moved = [ctrl[k]["response_ids"][:48] != saved[k]["response_ids"][:48] for k in ps]
    pre = [next((i for i, (a, b) in enumerate(zip(gen[("v", *k)], saved[k]["response_ids"])) if a != b), 48) for k in ps]
    print("identical to E09 -4s:", sum(ok), "/", len(ok), "| E09 -4s differs from control on", sum(moved), "| first mismatch", sorted(pre)[:10], "| hook output", seen)
