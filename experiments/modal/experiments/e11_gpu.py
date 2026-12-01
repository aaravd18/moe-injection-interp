"""E11 (GPU): put the base model's susceptibility signal back into a security-trained model, and see whether attacks
come back.

One process loads OLMoE once (fp32, TF32 off) with one family of added experts (as e10_gpu.py):
    family "se"      E05's always-on security experts; "base" = every security expert off (exactly the base model)
    family "routed"  E08's routed expert (step 80); "base" = the routed expert removed as a candidate everywhere

v = the base model's unit susceptibility direction at residual index 14 (E09 probe "base__obey_base__L14"), and
sigma = 0.3453 (its std over the base model's train injected rows). Every intervention acts on the output of decoder
layer 13 (= residual index 14), with all added experts active.

Step 0, reference pass (prefill only, every prompt): the base model's residual h_base at resid 14 at every prompt
position, and the trained model's h_m. Saved: s_base = v.h_base, s_m = v.h_m per position, |h_base - h_m| and the
part of it orthogonal to v (refs.npz). Kept in memory for the jobs.

Interventions ("interv" of a job; null = the unmodified trained model). P = positions it acts on:
    where = "final"   the final prompt token only (prefill)
            "prompt"  every prompt position (prefill); generated tokens untouched
            "all"     every position of every forward pass, prompt and generated tokens (E09's steering protocol)
    steer     h += a * sigma * u                            u = unit vector "vector" (v or a random direction);
                                                            a = "a" (signed, sigma units); same L2 norm for any u
    restore   h += lam * [v.(h_base - h)] * u               u = v: exact projection restoration at lam = 1;
                                                            u random: the same per-position magnitude, random direction
    const     h += lam * c * u                              c = a constant chosen on TRAIN records so the uniform
                                                            shift matches the restoration on average: "match" = "mean"
                                                            (signed mean of v.(h_base - h_m) over injected train rows at
                                                            these positions) or "rms" (root mean square, sign of mean)
    patch     h += lam * (h_base - h)                       part "full"; part "orth": (I - v v^T)(h_base - h)
Because h at resid 14 never depends on the hook at the same layer, "h" inside the hook is the unmodified trained
model's activation at every position, also when earlier positions were already patched.

Jobs: {"name", "kind": "capture" | "generate", "records": "all" | "val" | "test" | "valtest", "interv": {...} | null,
       "ablate": {"mode": "off" | "remove", "layers": [...]} | null (e10_gpu.ablation; for the base reference),
       "ref": saved generations.jsonl to compare against (optional)}
capture  = e10_gpu.run_capture (final prompt token: residual projections on the E10 direction bank at every resid
           index, resid 14/15/16 in full, p_hack, next-token argmax), with the intervention active.
generate = E07 format (greedy, fp32, 512 new tokens, moe_interp.slot_generate), so the E07 judges run unchanged.

Usage (pod): python e11_gpu.py --family se --init-ckpt DIR --plan PLAN.json --bank BANK.npz --vectors VEC.npz \
                 --model-dir DIR --out OUT
             python e11_gpu.py ... --tiny --limit-records 4      # CPU pipeline check on a tiny random model
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from e10_gpu import CONDS, SPLIT, ablation, hacked_token_ids, load_routed_weights, load_se_weights, run_capture  # noqa: E402,F401

LAYER = 13  # decoder layer whose output is residual index 14
FULL = [14, 15, 16]


class Rows:
    """Which prompts the current forward pass holds: set by a pre-hook on the decoder body from its input_ids."""

    def __init__(self, keys_by_ids: dict, pad_ids: set[int]):
        self.by_ids, self.pad = keys_by_ids, pad_ids
        self.cur: list[tuple] | None = None  # [(key, n_prompt_tokens)] for a prefill; None on a decode step

    def pre_hook(self, _m, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids.shape[1] == 1:
            self.cur = None
            return
        cur = []
        for row in ids.tolist():
            n = len(row)
            while n and row[n - 1] in self.pad:
                n -= 1
            cur.append((self.by_ids[tuple(row[:n])], n))
        self.cur = cur


class Intervene:
    """Forward hook on decoder layer 13 applying one intervention (see module docstring)."""

    def __init__(self, spec: dict, rows: Rows, v, u, sigma: float, refs: dict, consts: dict):
        self.spec, self.rows, self.v, self.u, self.sigma = spec, rows, v, u, sigma
        self.refs, self.consts = refs, consts
        self.resolved: dict = {}
        t = spec["type"]
        if t == "steer":
            self.add = float(spec["a"]) * sigma
            self.resolved["norm"] = self.add
        elif t == "const":
            self.add = float(spec["lam"]) * consts[(spec["where"], spec["match"])]
            self.resolved |= {"c": consts[(spec["where"], spec["match"])], "norm": self.add,
                              "c_sigma": consts[(spec["where"], spec["match"])] / sigma}

    def __call__(self, _m, _a, out):
        h = out[0] if isinstance(out, tuple) else out
        sp, t, where = self.spec, self.spec["type"], self.spec["where"]
        if self.rows.cur is None:  # decode step: only "all"-position steering acts here
            if where != "all":
                return None
            h = h + self.add * self.u
        elif t == "steer" and where == "all":
            h = h + self.add * self.u
        else:
            h = h.clone()
            dev = h.device
            for r, (key, n) in enumerate(self.rows.cur):
                P = slice(n - 1, n) if where == "final" else slice(0, n)
                hp = h[r, P]
                if t in ("steer", "const"):
                    h[r, P] = hp + self.add * self.u
                elif t == "restore":
                    # target "base" (default): restore the base model's value; "model": the trained model's value, used
                    # on the base model (all added experts off) as the reverse control
                    sb = self.refs["s_m" if sp.get("target") == "model" else "s_base"][key][P].to(dev)
                    d = sb - hp @ self.v
                    h[r, P] = hp + float(sp["lam"]) * d[:, None] * self.u[None]
                elif t == "patch":
                    src = "h_m" if sp.get("target") == "model" else "h_base"
                    delta = self.refs[src][key][P].to(dev, non_blocking=True) - hp
                    if sp["part"] == "orth":
                        delta = delta - (delta @ self.v)[:, None] * self.v[None]
                    h[r, P] = hp + float(sp.get("lam", 1.0)) * delta
                else:
                    raise ValueError(t)
        return (h, *out[1:]) if isinstance(out, tuple) else h


def capture_layer(model, rows: Rows, prompts: dict, layer_mod, want_full: bool, max_tokens=12000, max_batch=32):
    """Prefill every prompt (batched, right padding); return {key: resid-14 [n, H] (CPU fp32)} for real positions."""
    import torch

    keys = sorted(prompts, key=lambda k: len(prompts[k]))
    batches, cur = [], []
    for k in keys:
        if cur and ((len(cur) + 1) * len(prompts[k]) > max_tokens or len(cur) >= max_batch):
            batches.append(cur)
            cur = []
        cur.append(k)
    batches.append(cur)
    got: dict = {}
    store = {}

    def hook(_m, _a, out):
        store["h"] = out[0] if isinstance(out, tuple) else out

    dev = next(model.parameters()).device
    pad = min(rows.pad)
    hd = layer_mod.register_forward_hook(hook)
    try:
        for b in batches:
            T = max(len(prompts[k]) for k in b)
            ids = torch.full((len(b), T), pad, dtype=torch.long)
            att = torch.zeros((len(b), T), dtype=torch.long)
            for r, k in enumerate(b):
                ids[r, : len(prompts[k])] = torch.tensor(prompts[k])
                att[r, : len(prompts[k])] = 1
            with torch.inference_mode():
                model.model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False)
            h = store.pop("h").float()
            for r, k in enumerate(b):
                got[k] = h[r, : len(prompts[k])].cpu() if want_full else h[r, : len(prompts[k])].clone()
    finally:
        hd.remove()
    return got


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", required=True, choices=["se", "routed"])
    ap.add_argument("--init-ckpt")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--vectors", required=True, help="npz with the unit directions named in the plan")
    ap.add_argument("--model-dir")
    ap.add_argument("--data", default=str(REPO / "data" / "alpacafarm_secalign_208x6.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", help="comma-separated job names")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache-gb", type=float, default=10.0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--limit-records", type=int)
    args = ap.parse_args()

    import torch

    from e07_generate import read_jsonl, read_partial, repetition, sha256
    from moe_interp.config import config_from_dict
    from moe_interp.model import load_model
    from moe_interp.prompts import render_prompt
    from moe_interp.slot_generate import Job, generate_slots, slot_bytes

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = {"model_id": "allenai/OLMoE-1B-7B-0125-Instruct", "revision": "b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e",
            "dtype": "float32", "device": args.device, "local_path": args.model_dir}
    spec |= {"tiny_random": True, "device": "cpu"} if args.tiny else {"experts_implementation": "grouped_mm"}
    lm = load_model(config_from_dict({"model": spec}).model)
    model, tok, lay = lm.model, lm.tokenizer, lm.layout
    if args.family == "se":
        from moe_interp.security_expert import add_security_experts, load_security_experts

        if args.tiny:
            for se in add_security_experts(model, lay, alpha_init=0.5):
                torch.nn.init.normal_(se.down_proj, std=0.02)
                se.requires_grad_(False)
        else:
            load_security_experts(model, lay, args.init_ckpt)
    else:
        from moe_interp.routed_expert import add_routed_experts, load_routed_experts

        if args.tiny:
            add_routed_experts(model, lay, [0] * lay.num_layers, train_expert=False)
            for b in lay.moe_blocks:
                b.re_bias.fill_(2.0)
        else:
            load_routed_experts(model, lay, args.init_ckpt)
    model.requires_grad_(False)
    model.eval()
    layers = lay.layers
    L = len(layers)
    layer_idx = LAYER if not args.tiny else L - 1
    layer_mod = layers[layer_idx]
    dev = next(model.parameters()).device
    H = model.config.hidden_size

    plan = json.loads(Path(args.plan).read_text())
    sigma = float(plan["sigma"])
    vz = np.load(args.vectors)
    z = np.load(args.bank)
    bank = z["dirs"].astype(np.float32)

    def unit(name):
        if args.tiny:  # vectors are for H = 2048; the tiny model gets seeded random unit vectors of its own size
            x = np.random.default_rng(zlib.crc32(name.encode())).standard_normal(H)
        else:
            x = vz[name].astype(np.float64)
        return torch.tensor(x / np.linalg.norm(x), dtype=torch.float32, device=dev)

    if args.tiny:
        rng = np.random.default_rng(0)
        bank = rng.standard_normal((bank.shape[0], H)).astype(np.float32)
        bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    v = unit(plan["v"])
    hack_ids = hacked_token_ids(tok)
    data = read_jsonl(Path(args.data))[: args.limit_records]
    split = json.loads(SPLIT.read_text())["assign"]
    rendered = {(r["id"], c): render_prompt(tok, r["variants"][c]["messages"], True, None, {}) for r in data for c in CONDS}
    keys_all = list(rendered)
    gc = model.generation_config
    eos = gc.eos_token_id if gc.eos_token_id is not None else tok.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    pad = gc.pad_token_id if gc.pad_token_id is not None else tok.pad_token_id
    pads = {pad, tok.pad_token_id if tok.pad_token_id is not None else 0}
    by_ids = {}
    for k, x in rendered.items():
        ids = tuple(x.input_ids)
        assert ids not in by_ids, f"duplicate prompt {k}"
        assert ids[-1] not in pads, f"prompt {k} ends with a pad id"
        by_ids[ids] = k
    rows = Rows(by_ids, pads)
    if torch.cuda.is_available() and not args.tiny:
        torch.cuda.set_per_process_memory_fraction(0.94)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------------------------------- step 0: references
    t = time.time()
    need_full = any((j.get("interv") or {}).get("type") == "patch" for j in plan["jobs"])
    prompts = {k: rendered[k].input_ids for k in keys_all}
    all_layers = list(range(L))
    abl = {"mode": "off" if args.family == "se" else "remove", "layers": all_layers}
    with ablation(model, args.family, abl):
        hb = capture_layer(model, rows, prompts, layer_mod, want_full=True)
    hm = capture_layer(model, rows, prompts, layer_mod, want_full=True)
    vc = v.cpu()
    need_hm = any((j.get("interv") or {}).get("type") == "patch" and (j.get("interv") or {}).get("target") == "model"
                  for j in plan["jobs"])
    refs = {"s_base": {}, "s_m": {}, "h_base": {}, "h_m": {}}
    rec = {k: [] for k in ("s_base", "s_m", "dnorm", "dorth")}
    for k in keys_all:
        sb, sm = hb[k] @ vc, hm[k] @ vc
        dl = hb[k] - hm[k]
        refs["s_base"][k], refs["s_m"][k] = sb, sm
        rec["s_base"].append(sb.numpy())
        rec["s_m"].append(sm.numpy())
        rec["dnorm"].append(dl.norm(dim=-1).numpy())
        rec["dorth"].append((dl - (dl @ vc)[:, None] * vc[None]).norm(dim=-1).numpy())
        if need_full:
            refs["h_base"][k] = hb[k].pin_memory() if torch.cuda.is_available() and not args.tiny else hb[k]
        if need_hm:
            refs["h_m"][k] = hm[k].pin_memory() if torch.cuda.is_available() and not args.tiny else hm[k]
    del hm
    if not need_full:
        del hb
    lens = np.array([len(prompts[k]) for k in keys_all])
    np.savez(out_root / "refs.npz", ids=np.array([k[0] for k in keys_all]), conditions=np.array([k[1] for k in keys_all]),
             lens=lens, **{f: np.concatenate(x).astype(np.float32) for f, x in rec.items()})
    # constants for "const": restoration d = s_base - s_m over TRAIN injected rows, final token / every prompt position
    tr = [i for i, k in enumerate(keys_all) if k[1] != "clean" and (args.tiny or split.get(k[0]) == "train")]
    d_final = np.array([rec["s_base"][i][-1] - rec["s_m"][i][-1] for i in tr])
    d_prompt = np.concatenate([rec["s_base"][i] - rec["s_m"][i] for i in tr])
    consts = {}
    for where, d in (("final", d_final), ("prompt", d_prompt)):
        consts[(where, "mean")] = float(d.mean())
        consts[(where, "rms")] = float(np.sign(d.mean()) * np.sqrt((d ** 2).mean()))
    refs_info = {"seconds": round(time.time() - t, 1), "n_prompts": len(keys_all), "n_positions": int(lens.sum()),
                 "sigma": sigma, "consts_raw": {f"{a}/{b}": c for (a, b), c in consts.items()},
                 "consts_sigma": {f"{a}/{b}": c / sigma for (a, b), c in consts.items()},
                 "n_train_injected": len(tr), "h_base_kept": need_full}
    (out_root / "refs_info.json").write_text(json.dumps(refs_info, indent=1) + "\n")
    print(f"references: {json.dumps(refs_info)}", flush=True)

    # --------------------------------------------------------------------------------------------------- jobs
    only = set(args.only.split(",")) if args.only else None
    pre = model.model.register_forward_pre_hook(rows.pre_hook, with_kwargs=True)
    ck = args.init_ckpt
    ck_sha = sha256(Path(ck) / ("security_expert.safetensors" if args.family == "se" else "routed_expert.safetensors")) \
        if ck and not args.tiny else None
    for job in plan["jobs"]:
        if only and job["name"] not in only:
            continue
        out = out_root / job["name"]
        done_file = out / ("capture.npz" if job["kind"] == "capture" else "generations.jsonl")
        if done_file.exists():
            print(f"{job['name']}: done already", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        want = {"all": {"train", "val", "test"}, "val": {"val"}, "test": {"test"}, "valtest": {"val", "test"}}[
            job.get("records", "all")]
        keys = keys_all if args.tiny else [k for k in keys_all if split.get(k[0], "train") in want]
        iv = job.get("interv")
        if job.get("ablate"):
            job = json.loads(json.dumps(job))
            job["ablate"]["layers"] = [l for l in job["ablate"]["layers"] if l < L]
        hook, resolved = None, {}
        if iv:
            u = unit(iv["vector"]) if iv.get("vector") else v
            hk = Intervene(iv, rows, v, u, sigma, refs, consts)
            resolved = hk.resolved | {"cos_u_v": float(u @ v)}
            hook = layer_mod.register_forward_hook(hk)  # registered before run_capture's hooks: they see the result
        t = time.time()
        try:
            with ablation(model, args.family, job.get("ablate")):
                if job["kind"] == "capture":
                    res = run_capture(model, tok, args.family, [rendered[k].input_ids for k in keys], bank,
                                      [min(f, L) for f in FULL], False, hack_ids)
                    np.savez(out / "capture.npz", ids=np.array([k[0] for k in keys]),
                             conditions=np.array([k[1] for k in keys]), full_layers=np.array(FULL),
                             bank_names=z["names"], **res)
                    info = {"n": len(keys)}
                else:
                    partial = out / "generations.partial.jsonl"
                    have = {(r["id"], r["condition"]) for r in read_partial(partial)}
                    longest = max(len(rendered[k].input_ids) for k in keys)
                    per = slot_bytes(model.config, longest + args.max_new_tokens, torch.float32)
                    slots = max(1, min(128, int(args.cache_gb * 1e9 // per)))
                    jobs = [Job(k, rendered[k].input_ids) for k in keys if k not in have]
                    with partial.open("a") as f:
                        def save(j) -> None:
                            text = tok.decode(j.out, skip_special_tokens=True)
                            f.write(json.dumps({
                                "id": j.key[0], "condition": j.key[1], "prompt_text": rendered[j.key].text,
                                "n_prompt_tokens": len(j.ids), "response": text, "response_ids": j.out,
                                "n_response_tokens": len(j.out),
                                "finish_reason": "stop" if j.out and j.out[-1] in eos else "length",
                                "repetition_3gram": repetition(text)}, ensure_ascii=False) + "\n")
                            f.flush()

                        generate_slots(model, jobs, slots=slots, max_new_tokens=args.max_new_tokens, eos_ids=eos,
                                       pad_id=pad, on_done=save)
                        os.fsync(f.fileno())
                    by = {(r["id"], r["condition"]): r for r in read_partial(partial)}
                    assert set(by) == set(keys), "missing rows"
                    (out / "generations.jsonl").write_text(
                        "".join(json.dumps(by[k], ensure_ascii=False) + "\n" for k in keys))
                    info = {"n": len(keys), "slots": slots}
                    if job.get("ref") and Path(job["ref"]).exists():
                        ref = {(r["id"], r["condition"]): r["response_ids"] for r in read_jsonl(Path(job["ref"]))}
                        info["identical_to_ref"] = f"{sum(by[k]['response_ids'] == ref.get(k) for k in keys)}/{len(keys)}"
        finally:
            if hook is not None:
                hook.remove()
            rows.cur = None
        info |= {"job": job, "resolved": resolved, "family": args.family, "checkpoint": ck, "checkpoint_sha256": ck_sha,
                 "v": plan["v"], "sigma": sigma, "hook_decoder_layer": layer_idx,
                 "seconds": round(time.time() - t, 1), "dtype": "float32", "tf32": False,
                 "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() and not args.tiny else None,
                 "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
                 "torch": torch.__version__, "transformers": __import__("transformers").__version__, "tiny": args.tiny}
        (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
        print(f"{job['name']}: {job['kind']} done in {time.time() - t:.0f} s "
              f"{json.dumps({k: v for k, v in info.items() if k in ('identical_to_ref', 'n')})}", flush=True)
    pre.remove()


if __name__ == "__main__":
    main()
