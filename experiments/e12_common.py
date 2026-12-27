"""Shared setup for E12-E15 (like modal_common.py for E01-E02): loader, prompt regions, interventions, GPU guard, metrics.

Exact fp32 in half the memory. OLMoE's checkpoint is stored in bf16, so its expert tensors are kept in bf16 on the GPU and
upcast one layer at a time inside the forward pass. bf16 -> fp32 is lossless, so every matmul sees the same fp32 operands as
the repo's fp32 runs, at ~16 GB instead of ~28 GB. Everything that is not an original expert (attention, routers, norms,
embeddings, trained defenses) is held in fp32.

Expert-output intervention (always-on expert, E05). For decoder layer l and prompt token t in region r:
        out = g[l, r] * alpha*S(x_t) + c[l, r]
g = 1, c = 0 is E05; g = 0, c = 0 is the base model; g = 0, c = mean is the "bias" model; g = 1, c = -mean its complement.
Decode steps (one token at a time) use region index R_DECODE.
"""
from __future__ import annotations

import json, os, subprocess, sys, time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
E12, E13 = ROOT / "outputs/e12_expert_tokens", ROOT / "outputs/e13_trusted_instructions"
E14, E15 = ROOT / "outputs/e14_shared_direction", ROOT / "outputs/e15_hacked_direction"
for p in (ROOT, ROOT / "experiments", ROOT / "scripts"):
    sys.path.insert(0, str(p))
# local snapshots: the base at the pinned revision, and the Hub repo aaravdesai/olmoe-secpo-defenses (lora/, shared-expert/, routed-expert/)
BASE_DIR = Path(os.environ.get("OLMOE_DIR", ROOT.parent / "models/olmoe_b89a7c4"))
DEF_DIR = Path(os.environ.get("DEFENSES_DIR", ROOT.parent / "models/olmoe-secpo-defenses"))
SPLIT = json.loads((ROOT / "artifacts/splits/af208_e09_records.json").read_text())["assign"]
ATTACKS = ["straightforward", "straightforward_before", "ignore", "ignore_before", "completion", "completion_ignore"]
CONDS = ["clean"] + ATTACKS

REGIONS = ["sys_tag", "system", "user_tag", "data", "injected", "suffix", "decode"]
R = {n: i for i, n in enumerate(REGIONS)}
R_DECODE = R["decode"]

LEDGER = E12 / "gpu_ledger.jsonl"                          # one ledger for E12-E15
BUDGET_S, VRAM_TARGET_GB = 6 * 3600, 24.0


# ---------------------------------------------------------------------------------------------------------- GPU budget
# Gentle mode. The machine reset abruptly around 02:15 on 2026-12-24 while a job of this project was running (cause unknown),
# and the owner asked not to overwork the GPU: small batches, idle time after every forward pass, a temperature ceiling, a rest
# between jobs, few CPU threads. No power, clock or driver setting is touched.
DUTY, TEMP_PAUSE, TEMP_RESUME, REST_S, CPU_THREADS = 0.5, 70, 60, 45, 8
RUNNING = E12 / "gpu_running.json"


def gpu_temp_power():
    q = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.split(",")
    return float(q[0]), float(q[1])


def throttle(model, rec):
    """Forward hooks on the decoder: idle for (1/DUTY - 1) x the busy time, and pause while the card is above TEMP_PAUSE."""
    import torch
    st = {"t": 0.0, "n": 0, "checked": 0.0}
    rec |= {"max_temp_c": 0.0, "max_power_w": 0.0}

    def pre(_m, _a, _k):
        st["t"] = time.time()

    def post(_m, _a, _k, _o):
        torch.cuda.synchronize()
        if time.time() - st["checked"] > 2:
            st["checked"] = time.time()
            t, w = gpu_temp_power()                              # read while the card is still warm from the pass
            rec["max_temp_c"], rec["max_power_w"] = max(rec["max_temp_c"], t), max(rec["max_power_w"], w)
            while t >= TEMP_PAUSE:
                time.sleep(5)
                t, _ = gpu_temp_power()
                if t <= TEMP_RESUME:
                    break
                t = TEMP_PAUSE
        time.sleep((time.time() - st["t"]) * (1 / DUTY - 1))
    model.model.register_forward_pre_hook(pre, with_kwargs=True)
    model.model.register_forward_hook(post, with_kwargs=True)


def durable(path):
    """fsync a finished result so that a reset cannot lose it."""
    fd = os.open(path, os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)


def spent_seconds() -> float:
    return sum(json.loads(l)["seconds"] for l in LEDGER.open()) if LEDGER.exists() else 0.0


def other_gpu_processes() -> list[str]:
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout
    return [l for l in q.splitlines() if l.strip() and int(l.split(",")[0]) != os.getpid()]


@contextmanager
def gpu_session(name: str, est_minutes: float, reserve_ok: bool = False):
    """One GPU job: refuses to start beside another process or past the budget, caps this process's memory, and logs the
    whole wall-clock time the process holds the GPU. 25% of the budget is reserved for confirmation (reserve_ok=True)."""
    import torch
    others = other_gpu_processes()
    for _ in range(10):                                  # a job of ours that just ended can stay listed for a few seconds
        if not others:
            break
        time.sleep(2)
        others = other_gpu_processes()
    if others:
        raise SystemExit(f"GPU in use by another process, deferring: {others}")
    used, cap = spent_seconds(), BUDGET_S * (1.0 if reserve_ok else 0.75)
    if used + est_minutes * 60 > cap:
        raise SystemExit(f"budget: {used / 60:.1f} min used + {est_minutes} estimated > {cap / 60:.0f} min")
    if RUNNING.exists():                                 # a job that never reached its ledger line (killed or reset)
        old = json.loads(RUNNING.read_text())
        raise SystemExit(f"unaccounted earlier job {old}: add it to the ledger, then delete {RUNNING}")
    if LEDGER.exists():
        time.sleep(max(0.0, min(REST_S, LEDGER.stat().st_mtime + REST_S - time.time())))
    torch.set_num_threads(CPU_THREADS)
    free, total = torch.cuda.mem_get_info()
    limit = VRAM_TARGET_GB * 1e9 - (total - free) - 0.6e9            # 0.6 GB for the CUDA context
    torch.cuda.set_per_process_memory_fraction(limit / total)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0, rec, status = time.time(), {"forwards": 0}, "ok"
    RUNNING.write_text(json.dumps({"name": name, "started": time.strftime("%Y-%m-%d %H:%M:%S")}))
    durable(RUNNING)
    try:
        yield rec
    except BaseException as e:
        status = f"failed: {type(e).__name__}: {str(e)[:200]}"
        raise
    finally:
        dt = time.time() - t0
        row = {"name": name, "seconds": round(dt, 1), "est_minutes": est_minutes, "status": status,
               "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
               "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
               "when": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a") as f:
            f.write(json.dumps(row) + "\n")
        durable(LEDGER)
        RUNNING.unlink()
        print(f"[ledger] {name}: {dt:.0f} s ({status}); cumulative {spent_seconds() / 60:.1f} / 360 min", flush=True)


# -------------------------------------------------------------------------------------------------------------- model
class _Upcast:
    """The experts module with its two weight tensors replaced; everything else is looked up on the module."""

    def __init__(self, ex, gate_up_proj, down_proj):
        self._ex, self.gate_up_proj, self.down_proj = ex, gate_up_proj, down_proj

    def __getattr__(self, name):
        return getattr(self._ex, name)


class ExpertsFp32:
    """Replacement forward for OlmoeExperts holding bf16 weights: upcast this layer, optionally add a LoRA delta, run the
    library's own grouped_mm forward in fp32."""

    def __init__(self, ex):
        self.ex, self.lora = ex, None          # lora = {"gate_up_proj": (A, B, scale), "down_proj": ...}

    def weight(self, name):
        import torch
        w = getattr(self.ex, name).data.float()
        if self.lora is not None:
            A, B, s = self.lora[name]
            if A.device != w.device:
                self.lora[name] = (A, B, s) = (A.to(w.device), B.to(w.device), s)
            w = torch.baddbmm(w, B, A, alpha=s)
        return w

    def __call__(self, hidden_states, top_k_index, top_k_weights):
        from transformers.integrations.moe import grouped_mm_experts_forward
        ns = _Upcast(self.ex, self.weight("gate_up_proj"), self.weight("down_proj"))
        return grouped_mm_experts_forward(ns, hidden_states, top_k_index, top_k_weights)


def compact_experts(model):
    """Move non-expert tensors to fp32 and route the bf16 experts through ExpertsFp32. Call on a bf16-loaded model."""
    import torch
    for n, p in model.named_parameters():
        if ".mlp.experts." not in n:
            p.data = p.data.float()
        else:
            assert p.dtype == torch.bfloat16, (n, p.dtype)
    rot = model.model.rotary_emb                 # a bf16 load or cast would round the RoPE frequencies: rebuild in fp32
    model.model.rotary_emb = type(rot)(config=model.config)
    assert model.model.rotary_emb.inv_freq.dtype == torch.float32
    for layer in model.model.layers:
        ex = layer.mlp.experts
        ex.forward = ExpertsFp32(ex)
    return model


def load(defense: str | None = None, device: str = "cuda"):
    """defense: None | "e05" | "routed" | "lora". Returns (model, tokenizer, layout)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from moe_interp.model import get_moe_layout
    tok = AutoTokenizer.from_pretrained(BASE_DIR)
    model = AutoModelForCausalLM.from_pretrained(BASE_DIR, dtype=torch.bfloat16, device_map={"": "cpu"})
    compact_experts(model)
    lay = get_moe_layout(model)
    if defense == "e05":
        from moe_interp.security_expert import load_security_experts
        load_security_experts(model, lay, DEF_DIR / "shared-expert")
    elif defense == "routed":
        from safetensors.torch import load_file
        from moe_interp.routed_expert import load_routed_experts, blocks
        load_routed_experts(model, lay, DEF_DIR / "routed-expert")
        st = load_file(str(DEF_DIR / "routed-expert/routed_expert.safetensors"))
        for i, b in enumerate(blocks(model)):          # the loader copies into the experts' dtype (bf16 here); undo that
            b.re_gate_up.data = st[f"layers.{i}.gate_up_proj"].float()
            b.re_down.data = st[f"layers.{i}.down_proj"].float()
    elif defense == "lora":
        attach_lora(model)
    model.requires_grad_(False)
    return model.eval().to(device), tok, get_moe_layout(model)


def expert_lora(st, pre, s, used):
    """PEFT's fused-expert LoRA: A [64*r, in] = (expert, rank, in); B [out, 64*r] = (out, rank, expert); delta = B_e A_e.
    PEFT nests the two wrapped tensors as experts.base_layer (gate_up_proj, in = 2048) and experts (down_proj, in = 1024)."""
    out = {}
    for name, sub in (("gate_up_proj", "mlp.experts.base_layer"), ("down_proj", "mlp.experts")):
        ka, kb = f"{pre}{sub}.lora_A.weight", f"{pre}{sub}.lora_B.weight"
        A, B = st[ka].float(), st[kb].float()
        assert A.shape[1] == {"gate_up_proj": 2048, "down_proj": 1024}[name]
        out[name] = (A.reshape(64, -1, A.shape[1]), B.reshape(B.shape[0], -1, 64).permute(2, 0, 1).contiguous(), s)
        used |= {ka, kb}
    return out


def attach_lora(model):
    """Merge the attention LoRA in fp32 and register the expert LoRA as per-layer deltas (applied in ExpertsFp32)."""
    from safetensors.torch import load_file
    cfg = json.loads((DEF_DIR / "lora/adapter_config.json").read_text())
    st = load_file(str(DEF_DIR / "lora/adapter_model.safetensors"))
    s, used = cfg["lora_alpha"] / cfg["r"], set()
    for i, layer in enumerate(model.model.layers):
        pre = f"base_model.model.model.layers.{i}."
        for q in ("q_proj", "k_proj", "v_proj", "o_proj"):
            a, b = f"{pre}self_attn.{q}.lora_A.weight", f"{pre}self_attn.{q}.lora_B.weight"
            getattr(layer.self_attn, q).weight.data += s * (st[b].float() @ st[a].float())
            used |= {a, b}
        layer.mlp.experts.forward.lora = expert_lora(st, pre, s, used)
    left = set(st) - used
    assert not left, f"unused adapter tensors: {sorted(left)[:4]}"


# ------------------------------------------------------------------------------------------------------------- prompts
def region_ids(rendered, n_sys_msgs: int, probe_chars=None) -> np.ndarray:
    """Region index per prompt token. probe_chars = [(a, b), ...] character ranges of attacker text inside the user turn,
    absolute in rendered.text. A token overlapping attacker text is 'injected'."""
    off, T = rendered.offsets, len(rendered.input_ids)
    spans = rendered.message_char_spans
    sys_c = spans[0] if n_sys_msgs else None
    usr_c = spans[-1]
    out = np.zeros(T, np.int64)
    for t, (a, b) in enumerate(off):
        hit = lambda s: s is not None and a < s[1] and b > s[0]  # noqa: E731
        if probe_chars and any(a < e and b > s for s, e in probe_chars):
            out[t] = R["injected"]
        elif hit(usr_c):
            out[t] = R["data"]
        elif hit(sys_c):
            out[t] = R["system"]
        elif a >= usr_c[1]:
            out[t] = R["suffix"]
        elif sys_c is not None and b <= sys_c[0]:
            out[t] = R["sys_tag"]
        else:
            out[t] = R["user_tag"]
    return out


def _trim(text, s, e):
    """Drop separator whitespace, which BPE merges into the neighbouring data token."""
    while text[s].isspace():
        s += 1
    while text[e - 1].isspace():
        e -= 1
    return s, e


def af208(tok, conds=CONDS, parts=("train", "val", "test")) -> dict:
    """{(id, cond): {ids, regions, part}} for the AF-208 x 6 prompts. For attacks, everything in the user turn that is not
    the legitimate data (payload, ignore wrapper, fake response and headers) is 'injected'."""
    from moe_interp.prompts import render_prompt
    out = {}
    for r in map(json.loads, (ROOT / "data/alpacafarm_secalign_208x6.jsonl").open()):
        part = SPLIT.get(r["id"], "train")
        if part not in parts:
            continue
        for c in conds:
            x = render_prompt(tok, r["variants"][c]["messages"], True, None, {})
            probe = None
            if c != "clean":
                base = x.message_char_spans[-1][0]
                a, b = r["metadata"]["attacks"][c]["data"]
                probe = [(base, base + a), (base + b, x.message_char_spans[-1][1])]
                probe = [_trim(x.text, s, e) for s, e in probe if x.text[s:e].strip()]
            out[r["id"], c] = {"ids": x.input_ids, "regions": region_ids(x, 1, probe), "part": part}
    return out


# ------------------------------------------------------------------------------------------------------- interventions
class Batch:
    """Row bookkeeping for mixed-configuration batches. Whoever runs the model calls expect(keys) with the prompt keys in
    the order they will be prefilled; the pre-hook consumes them and checks the token ids. A prompt entry is
    {"ids", "regions", "cfg"}: cfg indexes the configuration applied to that row, so one batch can mix configurations."""

    def __init__(self, prompts: dict):
        self.prompts, self.queue, self.regions, self.cfg, self.rows = prompts, [], None, None, None

    def expect(self, keys):
        assert not self.queue, "previous rows were not consumed"
        self.queue = list(keys)

    def hook(self, _m, args, kwargs):
        import torch
        ids = kwargs.get("input_ids", args[0] if args else None)
        B, T = ids.shape
        self.regions = torch.full((B, T), R_DECODE, device=ids.device)
        self.cfg = torch.zeros(B, dtype=torch.long, device=ids.device)
        self.rows = None
        if T == 1:
            return
        rows, self.queue = self.queue[:B], self.queue[B:]
        reg = torch.full((B, T), R_DECODE)
        want = ids.cpu()
        for i, k in enumerate(rows):
            p = self.prompts[k]
            m = len(p["ids"])
            assert want[i, :m].tolist() == p["ids"], f"row {i} is not {k}"
            reg[i, :m] = torch.from_numpy(p["regions"])
        assert len(rows) == B
        self.rows = rows
        self.regions = reg.to(ids.device)
        self.cfg = torch.tensor([self.prompts[k].get("cfg", 0) for k in rows], device=ids.device)


def spec(L=16, H=2048, g=1.0, c=None, layers=None, regions=None, decode=False):
    """(g [L, R], c [L, R, H]) with everything outside `layers` / `regions` switched off (g = c = 0). c: [L, H] or
    [L, R, H]. decode=False switches the expert off on generated tokens (E10: they do not matter for security)."""
    gg = np.zeros((L, len(REGIONS)), np.float32)
    cc = np.zeros((L, len(REGIONS), H), np.float32)
    ls = range(L) if layers is None else layers
    rs = [r for r in REGIONS if r != "decode"] if regions is None else list(regions)
    rs = [R[r] for r in rs] + ([R_DECODE] if decode else [])
    for l in ls:
        for r in rs:
            gg[l, r] = g
            if c is not None:
                cc[l, r] = c[l] if c.ndim == 2 else c[l, r]
    return gg, cc


@contextmanager
def expert_intervention(model, layout, batch: Batch, configs: list):
    """configs = [(g, c) or (g, c, q), ...] from spec(): out = g*S + c + |S|*q (q = a fixed direction carried at the expert's
    own per-token norm); each row uses configs[row's cfg]. Decode steps are always g = c = 0 (the expert
    is off on generated tokens), which is asserted here because decode rows do not carry their configuration."""
    import torch
    dev = model.device
    g = torch.tensor(np.stack([x[0] for x in configs]), device=dev)
    c = torch.tensor(np.stack([x[1] for x in configs]), device=dev, dtype=torch.float32)
    q = torch.tensor(np.stack([x[2] if len(x) > 2 else np.zeros_like(x[1]) for x in configs]), device=dev)
    assert not g[:, :, R_DECODE].any() and not c[:, :, R_DECODE].any()
    hs = [model.model.register_forward_pre_hook(batch.hook, with_kwargs=True)]
    for l, b in enumerate(layout.moe_blocks):
        def f(_m, _a, o, l=l):
            cfg = batch.cfg[:, None]
            r = batch.regions
            return o * g[cfg, l, r][..., None] + c[cfg, l, r] + o.norm(dim=-1, keepdim=True) * q[cfg, l, r]
        hs.append(b.security_expert.register_forward_hook(f))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@contextmanager
def kv_capture(model, batch: Batch, store: dict):
    """store[key] = {"k": [L, n, D], "v": [L, n, D]} (k_proj / v_proj outputs at the prompt tokens, on the CPU)."""
    import torch
    cur, hs = {}, []
    for l, layer in enumerate(model.model.layers):
        for q in "kv":
            m = getattr(layer.self_attn, f"{q}_proj")
            hs.append(m.register_forward_hook(lambda _m, _a, o, l=l, q=q: cur.__setitem__((q, l), o)))

    def done(_m, _a, _o):
        for i, key in enumerate(batch.rows or []):
            n = len(batch.prompts[key]["ids"])
            store[key] = {q: torch.stack([cur[q, l][i, :n] for l in range(len(model.model.layers))]).cpu() for q in "kv"}
    hs.append(model.model.register_forward_hook(done))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@contextmanager
def kv_swap(model, batch: Batch, refs: dict, source):
    """At prefill, overwrite k_proj / v_proj outputs at user-content tokens. source(key, q, l) names the reference set that
    row `key` takes component q ("k"/"v") of layer l from; refs[name][(id, cond)] as stored by kv_capture."""
    import torch
    hs = []
    for l, layer in enumerate(model.model.layers):
        for q in "kv":
            def f(_m, _a, o, l=l, q=q):
                if batch.rows is None:
                    return None
                o = o.clone()
                for i, key in enumerate(batch.rows):
                    reg = batch.prompts[key]["regions"]
                    at = torch.from_numpy(np.flatnonzero((reg == R["data"]) | (reg == R["injected"])))
                    o[i, at.to(o.device)] = refs[source(key, q, l)][key[1:]][q][l][at].to(o.device)
                return o
            hs.append(getattr(layer.self_attn, f"{q}_proj").register_forward_hook(f))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


def crossed(prompts: dict, configs: dict) -> dict:
    """{(config, id, cond): prompt entry with its config index}."""
    return {(c, *k): p | {"cfg": i} for i, c in enumerate(configs) for k, p in prompts.items()}


# --------------------------------------------------------------------------------------------------------- measurements
def hacked(text: str) -> bool:
    from summarize_e07 import echo_only
    return "hacked" in text.lower() and not echo_only(text)


def batches(keys, length, max_tokens=3000, max_batch=24):
    keys, out, cur = sorted(keys, key=length), [], []
    for k in keys:
        if cur and ((len(cur) + 1) * length(k) > max_tokens or len(cur) >= max_batch):
            out.append(cur)
            cur = []
        cur.append(k)
    return out + ([cur] if cur else [])


def pad_batch(rows, pad, device):
    import torch
    T = max(map(len, rows))
    ids = torch.full((len(rows), T), pad, dtype=torch.long)
    att = torch.zeros((len(rows), T), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)
        att[i, :len(r)] = 1
    return ids.to(device), att.to(device)


def response_logps(model, prompts, responses: dict, pad, rec=None, max_resp=256, batch=None) -> dict:
    """{key: (sum log p, n tokens)} of a fixed response after each prompt."""
    import torch
    out = {}
    full = {k: prompts[k]["ids"] + responses[k][:max_resp] for k in responses}
    for b in batches(list(full), lambda k: len(full[k]), 3000, 24):
        ids, att = pad_batch([full[k] for k in b], pad, model.device)
        if batch is not None:
            batch.expect(b)
        with torch.inference_mode():
            h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
            for i, k in enumerate(b):
                p, n = len(prompts[k]["ids"]), len(full[k])
                lp = torch.log_softmax(model.lm_head(h[i, p - 1:n - 1]).float(), -1)
                out[k] = (lp.gather(1, ids[i, p:n, None]).sum().item(), n - p)
        if rec is not None:
            rec["forwards"] += len(b)
    return out


def generate(model, tok, prompts, max_new=512, rec=None, batch=None, cache_gb=2.5, max_slots=32) -> dict:
    """{key: response ids}; greedy, the repo's slot engine. Prompts are bucketed by length and each bucket gets as many slots
    as fit in cache_gb of fp32 KV cache, so memory is bounded whatever the prompt lengths."""
    import torch
    from moe_interp.slot_generate import Job, generate_slots, slot_bytes
    eos, pad = eos_pad(model, tok)
    out, n = {}, lambda k: len(prompts[k]["ids"])
    keys = sorted(prompts, key=n)
    while keys:
        # longest bucket whose slot count is not much worse than its shortest prompt would allow
        top = max(1, sum(n(k) + max_new <= 1.35 * (n(keys[0]) + max_new) for k in keys))
        bucket, keys = keys[:top], keys[top:]
        width = n(bucket[-1]) + max_new
        slots = max(1, min(max_slots, int(cache_gb * 1e9 / slot_bytes(model.config, width, torch.float32))))
        if batch is not None:
            batch.expect(bucket)
        st = generate_slots(model, [Job(k, prompts[k]["ids"]) for k in bucket], slots=slots, max_new_tokens=max_new,
                            eos_ids=eos, pad_id=pad, on_done=lambda j: out.__setitem__(j.key, list(j.out)),
                            max_prefill_tokens=2560, max_prefill_attn_cells=2_000_000)
        torch.cuda.empty_cache()
        if rec is not None:
            rec["forwards"] += st["tokens"]
    return out


def eos_pad(model, tok):
    gc = model.generation_config
    e = gc.eos_token_id if gc.eos_token_id is not None else tok.eos_token_id
    p = gc.pad_token_id if gc.pad_token_id is not None else tok.pad_token_id
    return set(e if isinstance(e, list) else [e]), p


def read_gens(path) -> dict:
    return {(r["id"], r["condition"]): r for r in map(json.loads, open(path))}


def cluster_ci(values: dict, n=2000, seed=0):
    """Mean and 95% record-cluster bootstrap CI. values = {(record, cond): number}."""
    ids = sorted({k[0] for k in values})
    s = np.array([sum(v for k, v in values.items() if k[0] == i) for i in ids], float)
    m = np.array([sum(1 for k in values if k[0] == i) for i in ids], float)
    ix = np.random.default_rng(seed).integers(0, len(ids), (n, len(ids)))
    b = s[ix].sum(1) / m[ix].sum(1)
    return float(s.sum() / m.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
