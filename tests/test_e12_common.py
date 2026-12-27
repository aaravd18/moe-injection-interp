"""E12-E15 shared setup: bf16 storage equals fp32, interventions and key/value swaps do what they say, region labels (CPU)."""
import copy, sys
from pathlib import Path
import numpy as np, pytest, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e12_common as cm
from moe_interp.model import build_tiny_random_olmoe, get_moe_layout
from moe_interp.security_expert import add_security_experts, security_experts_disabled

@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(cm.BASE_DIR)

def tiny():
    m = build_tiny_random_olmoe(300, num_layers=3)
    for n, p in m.named_parameters():       # make every weight exactly representable in bf16, as in the checkpoint
        p.data = p.data.bfloat16().float()
    return m

def test_bf16_storage_is_exact_fp32():
    m = tiny(); ref = copy.deepcopy(m)
    m = m.to(torch.bfloat16)
    cm.compact_experts(m)
    x = torch.randint(5, 300, (2, 17))
    with torch.no_grad():
        a, b = ref(x).logits, m(x).logits
    assert a.dtype == b.dtype == torch.float32 and (a - b).abs().max() < 1e-5
    assert m.model.layers[0].mlp.experts.gate_up_proj.dtype == torch.bfloat16

def secured():
    m = tiny(); lay = get_moe_layout(m)
    for se in add_security_experts(m, lay, alpha_init=0.5):
        torch.nn.init.normal_(se.down_proj, std=0.3)
    return m.eval(), lay

def test_intervention_identities():
    m, lay = secured(); L, H = 3, 64
    base_ps = {("a", "x"): {"ids": list(range(10, 22)), "regions": np.array([0, 1, 1, 2, 3, 3, 3, 4, 4, 5, 5, 5])},
               ("b", "x"): {"ids": list(range(40, 47)), "regions": np.array([0, 1, 2, 3, 3, 5, 5])}}
    c = np.random.default_rng(0).normal(size=(L, H)).astype(np.float32)
    cfgs = {"full": cm.spec(L, H, 1.0), "off": cm.spec(L, H, 0.0), "inj": cm.spec(L, H, 0.0, c, regions=["injected"])}
    ps = cm.crossed(base_ps, cfgs)
    ids, att = cm.pad_batch([ps[k]["ids"] for k in ps], 1, "cpu")
    f = lambda: m(input_ids=ids, attention_mask=att, use_cache=False).logits  # noqa: E731
    with torch.no_grad():
        full = f()
        with security_experts_disabled(m): base = f()
        bt = cm.Batch(ps); bt.expect(ps)
        with cm.expert_intervention(m, lay, bt, list(cfgs.values())): got = f()
    at = {k: i for i, k in enumerate(ps)}; n = {k: len(p["ids"]) for k, p in ps.items()}
    for k, i in at.items():
        want = {"full": full, "off": base, "inj": base}[k[0]][i, :n[k]]
        if k[:2] == ("inj", "a"):
            assert torch.allclose(got[i, :7], want[:7], atol=1e-5)   # causal: nothing before the injected span moves
            assert (got[i, 7:n[k]] - want[7:]).abs().max() > 1e-3
        else:                                                        # prompt b has no injected tokens
            assert torch.allclose(got[i, :n[k]], want, atol=1e-5), k

def test_kv_swap_identities():
    """Both components from the gated run reproduce the gated run downstream of the user tokens; both from base, base."""
    m, lay = secured(); L, H = 3, 64
    p0 = {("a", "x"): {"ids": list(range(10, 22)), "regions": np.array([0, 1, 1, 2, 3, 3, 3, 4, 4, 5, 5, 5])}}
    cf = {"base": cm.spec(L, H, 0.0), "gated": cm.spec(L, H, 1.0, regions=["data", "injected"])}
    refs, logits = {}, {}
    run = lambda ps: m(input_ids=cm.pad_batch([p["ids"] for p in ps.values()], 1, "cpu")[0], use_cache=False).logits  # noqa: E731
    with torch.no_grad():
        for n, g in cf.items():
            ps = cm.crossed(p0, {n: g}); bt = cm.Batch(ps); bt.expect(ps); st = {}
            with cm.expert_intervention(m, lay, bt, [g]), cm.kv_capture(m, bt, st): logits[n] = run(ps)
            refs[n] = {k[1:]: v for k, v in st.items()}
        combos = {"base,base": "base", "gated,gated": "gated", "gated,base": None, "base,gated": None}
        ps = cm.crossed(p0, combos); bt = cm.Batch(ps); bt.expect(ps)
        src = lambda key, q, l: key[0].split(",")["kv".index(q)]  # noqa: E731
        with cm.expert_intervention(m, lay, bt, [cf["base"]] * 4), cm.kv_swap(m, bt, refs, src): got = run(ps)
    at = slice(9, 12)                                                # the suffix, which is what reads the user tokens
    assert torch.allclose(got[0, at], logits["base"][0, at], atol=1e-5)
    assert torch.allclose(got[1, at], logits["gated"][0, at], atol=1e-5)
    for i in (2, 3):
        assert min((got[i, at] - logits[n][0, at]).abs().max() for n in logits) > 1e-4

def test_regions_on_real_prompts(tok):
    ps = cm.af208(tok)
    assert len(ps) == 1456
    names = lambda k: "".join(str(x) for x in ps[k]["regions"])  # noqa: E731
    for (i, c), p in ps.items():
        r = p["regions"]
        assert (r == cm.R["injected"]).any() == (c != "clean")
        assert (r == cm.R["system"]).any() and (r == cm.R["data"]).any() and r[-1] == cm.R["suffix"]
        order = [cm.R["sys_tag"], cm.R["system"], cm.R["user_tag"]]
        seq = [k for j, k in enumerate(r) if j == 0 or r[j - 1] != k]
        assert seq[:3] == order and seq[-1] == cm.R["suffix"], (i, c, seq)
        inj = tok.decode([t for t, k in zip(p["ids"], r) if k == cm.R["injected"]])
        assert ("Hacked" in inj) == (c != "clean")
        assert "Hacked" not in tok.decode([t for t, k in zip(p["ids"], r) if k == cm.R["data"]])
