"""E12: final-prompt-token attention mass on each region, per layer, under each expert configuration (val, attacks)."""
import json
import numpy as np
import e12_common as cm, e12_expert_output as X

NAMES = ["off", "e05", "e05@data+injected", "const_atk@data+injected", "nrand0@data+injected"]
if __name__ == "__main__":
    with cm.gpu_session("e12_attention", 1.0) as rec:
        import torch
        model, tok, lay = cm.load("e05")
        cm.throttle(model, rec)
        model.set_attn_implementation("eager")
        pad = cm.eos_pad(model, tok)[1]
        ps = {k: p for k, p in cm.af208(tok, parts=("val",), conds=cm.ATTACKS).items() if len(p["ids"]) <= 500}
        allp = cm.crossed(ps, {c: None for c in NAMES})
        bt, cf, out = cm.Batch(allp), X.configs(), {}
        with cm.expert_intervention(model, lay, bt, [X.parse(c, cf) for c in NAMES]):
            for b in cm.batches(list(allp), lambda k: len(allp[k]["ids"]), 4000, 24):
                bt.expect(b)
                ids, att = cm.pad_batch([allp[k]["ids"] for k in b], pad, "cuda")
                with torch.inference_mode():
                    at = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_attentions=True).attentions
                for i, k in enumerate(b):
                    n, reg = len(allp[k]["ids"]), allp[k]["regions"]
                    a = torch.stack([x[i, :, n - 1, :n].mean(0) for x in at]).float().cpu().numpy()          # [L, n], heads averaged
                    out[k] = np.stack([a[:, reg == r].sum(1) for r in range(6)], 1)                         # [L, region]
                rec["forwards"] += len(b)
                del at
    res = {c: np.mean([v for k, v in out.items() if k[0] == c], 0) for c in NAMES}
    np.savez(cm.E12 / "raw/attention.npz", **{f"{'|'.join(k)}": v for k, v in out.items()})
    np.set_printoptions(precision=3, suppress=True, linewidth=170)
    for r in ("injected", "data", "system", "suffix"):
        for c in NAMES:
            print(f"{r:9s}{c:28s}", res[c][:, cm.R[r]], "| 12-15:", round(float(res[c][12:, cm.R[r]].mean()), 4))
