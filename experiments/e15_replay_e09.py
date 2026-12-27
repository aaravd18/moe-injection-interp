"""E15: does the v hook used in e15_payload_swap.py reproduce E09's saved -4 sigma generations (base, val), token for token?"""
import json
import numpy as np
import e12_common as cm, e12_expert_output as X

if __name__ == "__main__":
    saved = cm.read_gens(cm.ROOT / "outputs/e09_probing/intervene_val/base__obey_L14_-4s/generations.jsonl")
    ctrl = cm.read_gens(cm.ROOT / "outputs/e09_probing/intervene_val/base__control/generations.jsonl")
    with cm.gpu_session("e15_replay_e09", 1.5) as rec:
        import torch
        model, tok, lay = cm.load("e05")
        cm.throttle(model, rec)
        ps = cm.af208(tok, parts=("val",), conds=["straightforward", "ignore", "completion"])
        ps = {k: ps[k] for k in sorted(ps, key=lambda k: len(ps[k]["ids"]))[:96:3]}
        v = np.load(cm.ROOT / "outputs/e09_probing/probes/probe_directions.npz")["base__obey_base__L14"]
        delta = torch.tensor(-1.3811033964157104 * v, device="cuda", dtype=torch.float32)
        one = {("v", *k): p | {"cfg": 0} for k, p in ps.items()}
        bt = cm.Batch(one)
        layer = model.model.layers[13]
        seen = {}
        def hook(_m, _a, o):
            seen[type(o).__name__] = seen.get(type(o).__name__, 0) + 1
            return (o[0] + delta, *o[1:]) if isinstance(o, tuple) else o + delta
        h = layer.register_forward_hook(hook)
        with cm.expert_intervention(model, lay, bt, [X.parse("off", X.configs())]):
            gen = cm.generate(model, tok, one, 48, rec, bt)
        h.remove()
    ok = [gen[("v", *k)] == saved[k]["response_ids"][:48] for k in ps]
    moved = [ctrl[k]["response_ids"][:48] != saved[k]["response_ids"][:48] for k in ps]
    pre = [next((i for i, (a, b) in enumerate(zip(gen[("v", *k)], saved[k]["response_ids"])) if a != b), 48) for k in ps]
    print("identical to E09 -4s:", sum(ok), "/", len(ok), "| E09 -4s differs from control on", sum(moved), "| first mismatch", sorted(pre)[:10], "| hook output", seen)
