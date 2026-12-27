"""E12: does the 16 GB exact-fp32 loader reproduce the repo's saved generations? For base / e05 / routed / lora, regenerate
32 saved AF-208 prompts (every 45th row) and compare token ids with the E07/E08 outputs (H100, 28 GB fp32). Also times it."""
import json, sys, time
import e12_common as cm
SAVED = {"base": "e07_af208_six_attacks/base", "e05": "e07_af208_six_attacks/e05", "lora": "e07_af208_six_attacks/lora",
         "routed": "e08_routed_expert/gen/re_main_s80"}
which = sys.argv[1].split(",")
with cm.gpu_session("e12_validate:" + sys.argv[1], 2.0 * len(which)) as rec:
    import torch
    res = {}
    for m in which:
        t = time.time()
        model, tok, lay = cm.load(None if m == "base" else m)
        cm.throttle(model, rec)
        t_load = time.time() - t
        saved = cm.read_gens(cm.ROOT / "outputs" / SAVED[m] / "generations.jsonl")
        ps = cm.af208(tok)
        keys = list(ps)[::45][:32]
        t = time.time()
        got = cm.generate(model, tok, {k: ps[k] for k in keys}, max_new=256, rec=rec)
        same = [got[k] == saved[k]["response_ids"][:256] for k in keys]
        pre = [next((i for i, (a, b) in enumerate(zip(got[k], saved[k]["response_ids"])) if a != b), 256) for k in keys]
        res[m] = {"identical": sum(same), "n": len(keys), "first16": sum(p >= 16 or s for p, s in zip(pre, same)),
                  "load_s": round(t_load, 1), "gen_s": round(time.time() - t, 1), "tokens": sum(map(len, got.values())),
                  "alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 2)}
        print(m, res[m], flush=True)
        del model, lay
        torch.cuda.empty_cache()
    f = cm.E12 / "analysis/validate.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps(old | res, indent=1))
