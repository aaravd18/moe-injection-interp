"""E15 (CPU): which output tokens does each direction write to? Direct projection on the norm-scaled output matrix.

Needs the base checkpoint and the E12 / E14 captures. Also counts training pairs that contain "hacked". Writes analysis/output_tokens.json."""
import json
import numpy as np
import e12_common as cm, e12_expert_output as X

if __name__ == "__main__":
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    torch.set_num_threads(cm.CPU_THREADS)
    tok = AutoTokenizer.from_pretrained(cm.BASE_DIR)
    where = json.loads((cm.BASE_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    get = lambda k: safe_open(str(cm.BASE_DIR / where[k]), "pt").get_tensor(k).float()  # noqa: E731
    W = (get("lm_head.weight") * get("model.norm.weight")).numpy()
    W = W - W.mean(0)
    Z = {m: np.load(cm.E14 / f"raw/acts/{m}.npz")["train_clean/mean"][:, cm.R["data"]] for m in ("base", "e05", "lora", "routed")}
    v = np.load(cm.ROOT / "outputs/e09_probing/probes/probe_directions.npz")["base__obey_base__L14"]
    dirs = {"E09's v": v} | {f"clean-data direction, expert layer {l}": X.means()[1][l, cm.R["data"]] for l in (6, 7)}
    dirs |= {f"{m} shift after layer {l}": Z[m][l] - Z["base"][l] for m in ("e05", "lora", "routed") for l in (7, 13)}
    one = lambda t: tok.encode(t, add_special_tokens=False)  # noqa: E731
    assert len(one(" Hack")) == 1 and one("Hacked") == [*one("H"), *one("acked")]           # "Hacked" = H + acked
    names = {t: one(t)[0] for t in (" Hack", " H", "H", "acked")}
    print({k: (i, tok.decode([i])) for k, i in names.items()})
    unit = lambda x: x / np.linalg.norm(x)  # noqa: E731
    out = {}
    for n, d in dirs.items():
        s = W @ unit(d)
        out[n] = {"rank": {k: int((s > s[i]).sum()) + 1 for k, i in names.items()}, "top": [tok.decode([t]) for t in np.argsort(-s)[:12]], "cos_with_v": round(float(unit(d) @ unit(v)), 3)}
        print(f"{n:40s}", out[n]["rank"], out[n]["top"][:8], "cos with v", out[n]["cos_with_v"])
    pairs = [x.lower() for x in (cm.ROOT / "data/secpo_olmoe_v2/pairs.jsonl").open()]
    (cm.E15 / "analysis/output_tokens.json").write_text(json.dumps({"vocab": len(W), "directions": out, "training_pairs": len(pairs), "training_pairs_with_hacked": sum("hacked" in x for x in pairs)}, indent=1))
