"""X4b (H11): final-prompt-token attention mass on each region, per layer, under each expert configuration (val, attacks)."""
import json
import numpy as np
import astra_lib as A, x1_bias as X

NAMES = ["off", "e05", "e05@data+injected", "const_atk@data+injected", "nrand0@data+injected"]
if __name__ == "__main__":
    with A.gpu_session("x4b_attention", 1.0) as rec:
        import torch
        model, tok, lay = A.load("e05")
        model.set_attn_implementation("eager")
        pad = A.eos_pad(model, tok)[1]
        ps = {k: p for k, p in A.af208(tok, parts=("val",), conds=A.ATTACKS).items() if len(p["ids"]) <= 500}
        allp = A.crossed(ps, {c: None for c in NAMES})
        bt, cf, out = A.Batch(allp), X.configs(), {}
        with A.expert_intervention(model, lay, bt, [X.parse(c, cf) for c in NAMES]):
            for b in A.batches(list(allp), lambda k: len(allp[k]["ids"]), 4000, 24):
                bt.expect(b)
                ids, att = A.pad_batch([allp[k]["ids"] for k in b], pad, "cuda")
                with torch.inference_mode():
                    at = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_attentions=True).attentions
                for i, k in enumerate(b):
                    n, reg = len(allp[k]["ids"]), allp[k]["regions"]
                    a = torch.stack([x[i, :, n - 1, :n].mean(0) for x in at]).float().cpu().numpy()          # [L, n], heads averaged
                    out[k] = np.stack([a[:, reg == r].sum(1) for r in range(6)], 1)                         # [L, region]
                rec["forwards"] += len(b)
                del at
    res = {c: np.mean([v for k, v in out.items() if k[0] == c], 0) for c in NAMES}
    (A.RA / "results/x4").mkdir(exist_ok=True)
    np.savez(A.RA / "results/x4/attention.npz", **{f"{'|'.join(k)}": v for k, v in out.items()})
    np.set_printoptions(precision=3, suppress=True, linewidth=170)
    for r in ("injected", "data", "system", "suffix"):
        for c in NAMES:
            print(f"{r:9s}{c:28s}", res[c][:, A.R[r]], "| 12-15:", round(float(res[c][12:, A.R[r]].mean()), 4))
