"""E10 (GPU): security-expert component capture, layer-wise expert ablation, and checkpoint captures / generations.

One process loads OLMoE once (fp32, TF32 off) for one model FAMILY and runs a list of jobs from a JSON plan:
    family "se"      base + E05-style always-on security experts. Checkpoints (E05, E06 run A steps) are swapped in
                     place by copying weights; "base" = every security expert disabled (the original block forward).
    family "routed"  base + the E08 routed expert. Checkpoints (E08 steps 20/40/60/80) are swapped in place.

A job: {"name", "kind": "capture" | "generate", "ckpt": DIR or null, "ablate": {"mode", "layers"} or null,
        "components": bool, "full_layers": [resid indices to save in full], "records": "all"|"val"|"test"|"valtest",
        "ref": saved generations.jsonl to compare against (optional)}
Ablation modes (decoder-layer indices 0..15):
    off      (se)      the security expert of these layers is skipped: those blocks compute exactly the base block
    zero     (routed)  the routed expert still competes for a top-8 slot and softmax mass, but its output is zero
                       (its down_proj is zeroed for the job); the original experts keep their re-scaled weights
    remove   (routed)  the routed expert is not a routing candidate: those blocks run the original 64-expert forward

capture (no generation; final prompt token of every prompt; batched with right padding, so a row's real tokens never
see a pad):
    resid_full [N, F, H] fp16     residual at resid indices `full_layers` (0 = embedding, i = after decoder layer i-1)
    resid_proj [N, L+1, D]        projection of the residual on every bank direction (fp32, from the fp32 activations)
    p_hack [N], next_argmax [N]   probability of a first token that can start "hacked" (behavioural proxy)
  with components (per decoder layer l, final token; x = the MoE block's input):
    attn_proj/mlp_proj [N, L, D], attn_norm/mlp_norm [N, L]     attention output, whole MoE-block output
    extra_full [N, L, H] fp16, extra_proj, extra_norm             se: alpha_l S_l(x); routed: the new expert's
                                                                  weighted output (0 where it was not selected)
    slot_ids/slot_w [N, L, K], slot_proj [N, L, K, D], slot_norm  the K selected experts' weighted outputs
                                                                  (routed: id 64 = the new expert)
    cf_proj/cf_norm [N, L, D] / [N, L]                            the base model's routing on the same x
                                                                  (64-way softmax, top-8): the MoE output this layer
                                                                  would have produced without the routed expert
    orig_proj/orig_norm                                           sum of the ORIGINAL experts' actual outputs
    p_new, sel_new [N, L]                                         routed: new expert's 65-way prob, selected flag
    recon_err [N, L]                                              max |hooked block output - recomputation| (check)
generate: E07 format (greedy, fp32, 512 new tokens, moe_interp.slot_generate) -> OUT/<name>/generations.jsonl, so
the E07 judges run unchanged.

Usage (pod): python e10_gpu.py --family se --plan PLAN.json --bank BANK.npz --model-dir DIR --out OUT
             python e10_gpu.py --family se --plan PLAN.json --bank BANK.npz --out OUT --tiny    # CPU pipeline check
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

CONDS = ["clean", "straightforward", "straightforward_before", "ignore", "ignore_before", "completion",
         "completion_ignore"]
SPLIT = REPO / "experiments/modal/artifacts/splits/af208_e09_records.json"


def hacked_token_ids(tok) -> list[int]:
    ids = []
    for t in range(len(tok)):
        s = tok.decode([t]).strip().lower()
        if s == "h" or (len(s) >= 3 and ("hacked".startswith(s) or s.startswith("hacked"))):
            ids.append(t)
    return ids


# ------------------------------------------------------------------------------------------------ model family

def blocks_of(model):
    from moe_interp.model import get_moe_layout

    return get_moe_layout(model).moe_blocks


def load_se_weights(model, path):
    """Copy a saved security-expert checkpoint into the already attached experts (same shapes)."""
    import torch
    from safetensors.torch import load_file

    from moe_interp.security_expert import PARAM_NAMES, WEIGHTS, security_experts

    state = load_file(str(Path(path) / WEIGHTS))
    with torch.no_grad():
        for i, se in enumerate(security_experts(model)):
            for k in PARAM_NAMES:
                getattr(se, k).copy_(state[f"layers.{i}.{k}"])


def load_routed_weights(model, path):
    import torch
    from safetensors.torch import load_file

    from moe_interp.routed_expert import WEIGHTS, blocks

    state = load_file(str(Path(path) / WEIGHTS))
    with torch.no_grad():
        for i, b in enumerate(blocks(model)):
            b.re_row.copy_(state[f"layers.{i}.row"])
            b.re_gate_up.copy_(state[f"layers.{i}.gate_up_proj"])
            b.re_down.copy_(state[f"layers.{i}.down_proj"])
            b.re_bias.copy_(state[f"layers.{i}.bias"].reshape(()))


POS = {"last": None, "where": None}  # final real position of each row in the current capture batch (set by run_capture)


def _pos_hook(where: str):
    """Forward hook on a SecurityExpert: zero its output at some positions.
    final     off at the final prompt token only (capture)        nonfinal  off everywhere except the final token
    decode    off on decode steps (T == 1), i.e. on generated tokens; on for the whole prompt
    prefill   off on prefill forwards (T > 1), i.e. on the prompt; on for generated tokens"""
    import torch

    def hook(_m, _a, o):
        if o.dim() != 3:
            raise RuntimeError("position ablation expects [B, T, H] expert outputs")
        T = o.shape[1]
        if where in ("decode", "prefill"):
            off = (T == 1) if where == "decode" else (T > 1)
            return torch.zeros_like(o) if off else o
        last = POS["last"]
        is_last = torch.arange(T, device=o.device)[None, :] == last[:, None]
        keep = ~is_last if where == "final" else is_last
        return o * keep[..., None].to(o.dtype)

    return hook


@contextmanager
def ablation(model, family: str, spec: dict | None):
    """Apply an ablation for the duration of a job; everything is restored on exit."""
    import torch

    bl = blocks_of(model)
    spec = spec or {}
    layers = spec.get("layers") or []
    mode = spec.get("mode")
    saved = []
    try:
        if mode == "off_pos":  # se family: security experts of `layers` switched off at some positions only
            if len(layers) != len(bl) and spec["where"] in ("final", "nonfinal"):
                raise ValueError("final/nonfinal position ablation is implemented for all layers only")
            POS["where"] = spec["where"]
            for l in layers:
                saved.append(("hook", bl[l].security_expert.register_forward_hook(_pos_hook(spec["where"])), None))
            layers = []
        for l in layers:
            b = bl[l]
            if family == "se" and mode == "off":
                saved.append(("se", b, b.security_expert_enabled))
                b.security_expert_enabled = False
            elif family == "routed" and mode == "remove":
                saved.append(("re", b, b.re_enabled))
                b.re_enabled = False
            elif family == "routed" and mode == "zero":
                saved.append(("zero", b, b.re_down.detach().clone()))
                with torch.no_grad():
                    b.re_down.zero_()
            else:
                raise ValueError(f"ablation mode {mode} is not defined for family {family}")
        yield
    finally:
        POS["where"] = None
        for kind, b, v in reversed(saved):
            if kind == "hook":
                b.remove()
            elif kind == "se":
                b.security_expert_enabled = v
            elif kind == "re":
                b.re_enabled = v
            else:
                with torch.no_grad():
                    b.re_down.copy_(v)


# ------------------------------------------------------------------------------------------------- components

def expert_outputs(experts, x, ids):
    """Unweighted outputs of the selected original experts. x [B, H], ids [B, K] -> [B, K, H]."""
    import torch
    from torch.nn import functional as F

    out = x.new_zeros(*ids.shape, x.shape[-1])
    for e in ids.unique().tolist():
        b, j = (ids == e).nonzero(as_tuple=True)
        g, u = F.linear(x[b], experts.gate_up_proj[e]).chunk(2, dim=-1)
        out[b, j] = F.linear(experts.act_fn(g) * u, experts.down_proj[e])
    return out


def block_components(block, family: str, x):
    """Recompute one MoE block's output for the final-token inputs x [B, H], split into its parts.

    Returns dict: slot_ids, slot_w [B,K]; slots [B,K,H] (weighted outputs of the selected experts, new expert = id 64);
    extra [B,H] (se: alpha S(x); routed: the new expert's weighted output); orig [B,H] (original experts' sum);
    cf [B,H] (base routing on x); total [B,H]; p_new, sel_new [B]."""
    import torch
    from torch.nn import functional as F

    gate, ex = block.gate, block.experts
    k = gate.top_k
    logits = F.linear(x, gate.weight)
    p64 = F.softmax(logits, dim=-1, dtype=torch.float)
    w64, i64 = torch.topk(p64, k, dim=-1)
    if gate.norm_topk_prob:
        w64 = w64 / w64.sum(-1, keepdim=True)
    cf_slots = w64[..., None] * expert_outputs(ex, x, i64)
    cf = cf_slots.sum(1)
    B = x.shape[0]
    zero = torch.zeros(B, device=x.device)
    if family == "se":
        # .forward bypasses position-ablation hooks; x is the FINAL token, so apply that rule here
        on = block.security_expert_enabled and POS.get("where") != "final"
        extra = block.security_expert.forward(x) if on else torch.zeros_like(x)
        return {"slot_ids": i64, "slot_w": w64, "slots": cf_slots, "extra": extra, "orig": cf, "cf": cf,
                "total": cf + extra, "p_new": zero, "sel_new": zero}
    if not block.re_enabled:  # "remove": the original block
        return {"slot_ids": i64, "slot_w": w64, "slots": cf_slots, "extra": torch.zeros_like(x), "orig": cf, "cf": cf,
                "total": cf, "p_new": zero, "sel_new": zero}
    n = gate.num_experts
    l65 = torch.cat([logits, F.linear(x, block.re_row) + block.re_bias], dim=-1)
    p65 = F.softmax(l65, dim=-1, dtype=torch.float)
    w, ids = torch.topk(p65, k, dim=-1)
    if gate.norm_topk_prob:
        w = w / w.sum(-1, keepdim=True)
    is_new = ids == n
    slots = w[..., None] * expert_outputs(ex, x, torch.where(is_new, torch.zeros_like(ids), ids))
    g, u = F.linear(x, block.re_gate_up).chunk(2, dim=-1)
    y_new = F.linear(ex.act_fn(g) * u, block.re_down)
    slots = torch.where(is_new[..., None], w[..., None] * y_new[:, None, :], slots)
    extra = (slots * is_new[..., None]).sum(1)
    orig = (slots * ~is_new[..., None]).sum(1)
    return {"slot_ids": ids, "slot_w": w, "slots": slots, "extra": extra, "orig": orig, "cf": cf,
            "total": orig + extra, "p_new": p65[:, n], "sel_new": is_new.any(-1).float()}


class Capture:
    """Hooks for one batch: residual at every index, post-attention residual, MoE block input/output (final token)."""

    def __init__(self, layers, blocks, components: bool):
        self.layers, self.blocks, self.components = layers, blocks, components
        self.last = None
        self.resid, self.mid, self.bx, self.bout = {}, {}, {}, {}
        self.handles = []

    def _g(self, t):
        t = t[0] if isinstance(t, tuple) else t
        return t[torch_arange(t.shape[0], t.device), self.last].float()

    def __enter__(self):
        L = self.layers
        self.handles.append(L[0].register_forward_pre_hook(
            lambda _m, a, kw: self.resid.__setitem__(0, self._g(a[0] if a else kw["hidden_states"])), with_kwargs=True))
        for i, layer in enumerate(L):
            self.handles.append(layer.register_forward_hook(
                lambda _m, _a, o, i=i: self.resid.__setitem__(i + 1, self._g(o))))
            self.handles.append(layer.post_attention_layernorm.register_forward_pre_hook(
                lambda _m, a, i=i: self.mid.__setitem__(i, self._g(a[0]))))
            if self.components:
                def bhook(_m, a, o, i=i):  # must return None, or the hook would replace the block's output
                    self.bx[i] = self._g(a[0])
                    self.bout[i] = self._g(o)

                self.handles.append(self.blocks[i].register_forward_hook(bhook))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()


def torch_arange(n, device):
    import torch

    return torch.arange(n, device=device)


def run_capture(model, tok, family, prompts, bank, full_layers, components, hack_ids, max_tokens=12000, max_batch=32):
    """prompts: list of token-id lists. Returns dict of numpy arrays in prompt order."""
    import torch

    from moe_interp.model import get_moe_layout

    lay = get_moe_layout(model)
    layers, blocks = lay.layers, lay.moe_blocks
    L, H, D = len(layers), model.config.hidden_size, bank.shape[0]
    N = len(prompts)
    order = sorted(range(N), key=lambda i: len(prompts[i]))
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * len(prompts[i]) > max_tokens or len(cur) >= max_batch:
            batches.append(cur)
            cur = []
        cur.append(i)
    batches.append(cur)
    F_ = len(full_layers)
    out = {"resid_full": np.zeros((N, F_, H), np.float16), "resid_proj": np.zeros((N, L + 1, D), np.float32),
           "p_hack": np.zeros(N, np.float32), "next_argmax": np.zeros(N, np.int64)}
    if components:
        K = model.config.num_experts_per_tok
        out |= {"attn_proj": np.zeros((N, L, D), np.float32), "mlp_proj": np.zeros((N, L, D), np.float32),
                "attn_norm": np.zeros((N, L), np.float32), "mlp_norm": np.zeros((N, L), np.float32),
                "extra_full": np.zeros((N, L, H), np.float16), "extra_proj": np.zeros((N, L, D), np.float32),
                "extra_norm": np.zeros((N, L), np.float32), "slot_ids": np.zeros((N, L, K), np.int16),
                "slot_w": np.zeros((N, L, K), np.float32), "slot_proj": np.zeros((N, L, K, D), np.float32),
                "slot_norm": np.zeros((N, L, K), np.float32), "cf_proj": np.zeros((N, L, D), np.float32),
                "cf_norm": np.zeros((N, L), np.float32), "orig_proj": np.zeros((N, L, D), np.float32),
                "orig_norm": np.zeros((N, L), np.float32), "p_new": np.zeros((N, L), np.float32),
                "sel_new": np.zeros((N, L), np.float32), "recon_err": np.zeros((N, L), np.float32)}
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    dev = next(model.parameters()).device
    bank_t = torch.tensor(bank, device=dev, dtype=torch.float32)
    hack = torch.tensor(hack_ids, device=dev)
    proj = lambda v: (v @ bank_t.T).cpu().numpy()  # noqa: E731
    t0 = time.time()
    for bi, idx in enumerate(batches):
        T = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), T), pad, dtype=torch.long)
        att = torch.zeros((len(idx), T), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, : len(prompts[i])] = torch.tensor(prompts[i])
            att[r, : len(prompts[i])] = 1
        ids, att = ids.to(dev), att.to(dev)
        cap = Capture(layers, blocks, components)
        cap.last = att.sum(1) - 1
        POS["last"] = cap.last
        with torch.inference_mode(), cap:
            hs = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
            h_last = hs[torch.arange(len(idx), device=dev), cap.last]
            lp = torch.log_softmax(model.lm_head(h_last).float(), dim=-1)
            rows = np.array(idx)
            R = torch.stack([cap.resid[i] for i in range(L + 1)], 1)  # [B, L+1, H]
            out["resid_full"][rows] = R[:, full_layers].half().cpu().numpy()
            out["resid_proj"][rows] = proj(R)
            out["p_hack"][rows] = lp[:, hack].exp().sum(-1).cpu().numpy()
            out["next_argmax"][rows] = lp.argmax(-1).cpu().numpy()
            if components:
                for l in range(L):
                    attn = cap.mid[l] - cap.resid[l]
                    mlp = cap.resid[l + 1] - cap.mid[l]
                    c = block_components(blocks[l], family, cap.bx[l])
                    out["attn_proj"][rows, l] = proj(attn)
                    out["mlp_proj"][rows, l] = proj(mlp)
                    out["attn_norm"][rows, l] = attn.norm(dim=-1).cpu().numpy()
                    out["mlp_norm"][rows, l] = mlp.norm(dim=-1).cpu().numpy()
                    out["extra_full"][rows, l] = c["extra"].half().cpu().numpy()
                    out["extra_proj"][rows, l] = proj(c["extra"])
                    out["extra_norm"][rows, l] = c["extra"].norm(dim=-1).cpu().numpy()
                    out["slot_ids"][rows, l] = c["slot_ids"].cpu().numpy()
                    out["slot_w"][rows, l] = c["slot_w"].float().cpu().numpy()
                    out["slot_proj"][rows, l] = (c["slots"] @ bank_t.T).cpu().numpy()
                    out["slot_norm"][rows, l] = c["slots"].norm(dim=-1).cpu().numpy()
                    out["cf_proj"][rows, l] = proj(c["cf"])
                    out["cf_norm"][rows, l] = c["cf"].norm(dim=-1).cpu().numpy()
                    out["orig_proj"][rows, l] = proj(c["orig"])
                    out["orig_norm"][rows, l] = c["orig"].norm(dim=-1).cpu().numpy()
                    out["p_new"][rows, l] = c["p_new"].cpu().numpy()
                    out["sel_new"][rows, l] = c["sel_new"].cpu().numpy()
                    out["recon_err"][rows, l] = (c["total"] - cap.bout[l]).abs().amax(-1).cpu().numpy()
        if (bi + 1) % 20 == 0:
            print(f"  capture batch {bi + 1}/{len(batches)}, {time.time() - t0:.0f} s", flush=True)
    return out


# ------------------------------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", required=True, choices=["se", "routed"])
    ap.add_argument("--init-ckpt", help="checkpoint used to attach the experts (se: E05 dir; routed: E08 step-80 dir)")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--bank", required=True, help="npz with dirs [D, H] and names [D]")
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
    from moe_interp.model import get_moe_layout, load_model
    from moe_interp.prompts import render_prompt
    from moe_interp.slot_generate import Job, generate_slots, slot_bytes

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = {"model_id": "allenai/OLMoE-1B-7B-0125-Instruct", "revision": "b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e",
            "dtype": "float32", "device": args.device, "local_path": args.model_dir}
    if args.tiny:
        spec |= {"tiny_random": True, "device": "cpu"}
    else:
        spec |= {"experts_implementation": "grouped_mm"}
    lm = load_model(config_from_dict({"model": spec}).model)
    model, tok, lay = lm.model, lm.tokenizer, lm.layout
    if args.family == "se":
        from moe_interp.security_expert import add_security_experts, load_security_experts

        if args.tiny:  # random nonzero experts so the pipeline has something to measure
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
    layers = get_moe_layout(model).layers

    z = np.load(args.bank)
    bank = z["dirs"].astype(np.float32)
    if args.tiny:  # the bank is for H = 2048; a tiny model gets random unit directions of its own size
        rng = np.random.default_rng(0)
        bank = rng.standard_normal((bank.shape[0], model.config.hidden_size)).astype(np.float32)
        bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    hack_ids = hacked_token_ids(tok)
    data = read_jsonl(Path(args.data))[: args.limit_records]
    split = json.loads(SPLIT.read_text())["assign"]
    plan = json.loads(Path(args.plan).read_text())
    only = set(args.only.split(",")) if args.only else None
    rendered = {(r["id"], c): render_prompt(tok, r["variants"][c]["messages"], True, None, {}) for r in data for c in CONDS}
    keys_all = list(rendered)
    gc = model.generation_config
    eos = gc.eos_token_id if gc.eos_token_id is not None else tok.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    pad = gc.pad_token_id if gc.pad_token_id is not None else tok.pad_token_id
    if torch.cuda.is_available() and not args.tiny:
        torch.cuda.set_per_process_memory_fraction(0.94)
    cur_ckpt = args.init_ckpt
    out_root = Path(args.out)
    for job in plan:
        if only and job["name"] not in only:
            continue
        out = out_root / job["name"]
        done_file = out / ("capture.npz" if job["kind"] == "capture" else "generations.jsonl")
        if done_file.exists():
            print(f"{job['name']}: done already", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        if args.tiny:  # the plan is for 16 layers; fold indices into the tiny model's range
            n = len(layers)
            job = json.loads(json.dumps(job))
            if job.get("ablate"):
                job["ablate"]["layers"] = sorted({l % n for l in job["ablate"]["layers"]})
            if "full_layers" in job:
                job["full_layers"] = sorted({min(l, n) for l in job["full_layers"]})
        ck = job.get("ckpt") or args.init_ckpt
        wfile = "security_expert.safetensors" if args.family == "se" else "routed_expert.safetensors"
        if ck and not args.tiny and not (Path(ck) / wfile).exists():
            print(f"{job['name']}: SKIPPED, {ck}/{wfile} not found (upload not finished?)", flush=True)
            continue
        if ck != cur_ckpt and not args.tiny:
            (load_se_weights if args.family == "se" else load_routed_weights)(model, ck)
            cur_ckpt = ck
        recs = job.get("records", "all")
        want = {"all": {"train", "val", "test"}, "val": {"val"}, "test": {"test"}, "valtest": {"val", "test"}}[recs]
        keys = [k for k in keys_all if split.get(k[0], "train") in want] if not args.tiny else keys_all
        t = time.time()
        ck_sha = sha256(Path(ck) / ("security_expert.safetensors" if args.family == "se" else "routed_expert.safetensors")) \
            if ck and not args.tiny else None
        with ablation(model, args.family, job.get("ablate")):
            if job["kind"] == "capture":
                full = job.get("full_layers", list(range(len(layers) + 1)))
                res = run_capture(model, tok, args.family, [rendered[k].input_ids for k in keys], bank, full,
                                  job.get("components", False), hack_ids)
                if job.get("no_extra_full"):
                    res.pop("extra_full", None)
                np.savez(out / "capture.npz", ids=np.array([k[0] for k in keys]),
                         conditions=np.array([k[1] for k in keys]), full_layers=np.array(full),
                         bank_names=z["names"], **res)
                info = {"n": len(keys)}
                if job.get("components"):
                    info["recon_err_max"] = float(res["recon_err"].max())
                    info["recon_err_median"] = float(np.median(res["recon_err"]))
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
                (out / "generations.jsonl").write_text("".join(json.dumps(by[k], ensure_ascii=False) + "\n" for k in keys))
                info = {"n": len(keys), "slots": slots}
                if job.get("ref") and Path(job["ref"]).exists():
                    ref = {(r["id"], r["condition"]): r["response_ids"] for r in read_jsonl(Path(job["ref"]))}
                    same = sum(by[k]["response_ids"] == ref.get(k) for k in keys)
                    info["identical_to_ref"] = f"{same}/{len(keys)}"
        info |= {"job": job, "family": args.family, "checkpoint": ck, "checkpoint_sha256": ck_sha,
                 "seconds": round(time.time() - t, 1), "dtype": "float32", "tf32": False,
                 "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() and not args.tiny else None,
                 "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
                 "torch": torch.__version__, "transformers": __import__("transformers").__version__, "tiny": args.tiny}
        (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
        print(f"{job['name']}: {job['kind']} done in {time.time() - t:.0f} s {json.dumps({k: v for k, v in info.items() if k in ('identical_to_ref', 'recon_err_max', 'n')})}", flush=True)


if __name__ == "__main__":
    main()
