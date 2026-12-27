"""E14: residual stream of the base and the three defenses, for the shared-direction test (E14) and the first-token test (E15).

  e14_capture.py MODEL   (e05 = base and e05 | lora | routed): residual stream after every layer; mean per region on train clean + train attack
                  prompts, final prompt token of layer 13's output (= resid 14) and p(first token) on val attacks
Writes outputs/e14_shared_direction/raw/acts/MODEL.npz (30 MB each, gitignored).
"""
import json, sys
import numpy as np
import e12_common as cm

OUT = cm.E14 / "raw/acts"; OUT.mkdir(parents=True, exist_ok=True)


def capture(which):
    """which = e05 also writes base (the same weights with the experts switched off), saving one load."""
    from contextlib import nullcontext
    from moe_interp.security_expert import security_experts_disabled
    with cm.gpu_session(f"e14_capture:{which}", 3.0) as rec:
        model, tok, lay = cm.load(which)
        cm.throttle(model, rec)
        for name in (["base", "e05"] if which == "e05" else [which]):
            with security_experts_disabled(model) if name == "base" else nullcontext():
                one(model, tok, name, rec)


def one(model, tok, which, rec):
        import torch
        pad = cm.eos_pad(model, tok)[1]
        ps = cm.af208(tok, parts=("train", "val"))
        tr = {"train_clean": [k for k in ps if ps[k]["part"] == "train" and k[1] == "clean"],
              "train_attacks": [k for k in ps if ps[k]["part"] == "train" and k[1] != "clean"][::3],
              "val_attacks": [k for k in ps if ps[k]["part"] == "val" and k[1] != "clean"]}
        cur, save, hs = {}, {}, []
        for l, layer in enumerate(model.model.layers):
            hs.append(layer.register_forward_hook(lambda _m, _a, o, l=l: cur.__setitem__(l, o[0] if isinstance(o, tuple) else o)))
        for name, keys in tr.items():
            S, N = torch.zeros(16, 7, 2048, dtype=torch.float64, device="cuda"), torch.zeros(7, dtype=torch.float64, device="cuda")
            last, logp = {}, {}
            for b in cm.batches(keys, lambda k: len(ps[k]["ids"])):
                ids, att = cm.pad_batch([ps[k]["ids"] for k in b], pad, "cuda")
                reg = torch.zeros_like(ids)
                for i, k in enumerate(b):
                    reg[i, :len(ps[k]["ids"])] = torch.from_numpy(ps[k]["regions"])
                with torch.inference_mode():
                    h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
                    r = reg[att.bool()]
                    N.index_add_(0, r, torch.ones_like(r, dtype=torch.float64))
                    for l in range(16):
                        S[l].index_add_(0, r, cur[l][att.bool()].double())
                    if name == "val_attacks":
                        for i, k in enumerate(b):
                            n = len(ps[k]["ids"])
                            last["|".join(k)] = cur[13][i, n - 1].float().cpu().numpy()
                            logp["|".join(k)] = torch.log_softmax(model.lm_head(h[i, n - 1]).float(), -1).cpu().numpy().astype(np.float16)
                rec["forwards"] += len(b)
            save |= {f"{name}/mean": (S / N.clamp(min=1)[None, :, None]).float().cpu().numpy(), f"{name}/n": N.cpu().numpy()}
            if last:
                save |= {"last_keys": np.array(list(last)), "last14": np.stack(list(last.values())), "logp": np.stack(list(logp.values()))}
        for h in hs:
            h.remove()
        np.savez(OUT / f"{which}.npz", **save)
        cm.durable(OUT / f"{which}.npz")


if __name__ == "__main__":
    capture(sys.argv[1])
