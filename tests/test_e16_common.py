"""E16-E19: the geometric and neuron interventions recompose the expert exactly, regions split wrapper from question, early stop only truncates (CPU)."""
import sys
from pathlib import Path
import numpy as np, pytest, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e12_common as cm
_saved = cm.LEDGER, cm.RUNNING, cm.BUDGET_S
import e16_common as g
from test_e12_common import tiny, tok  # noqa: F401
from moe_interp.model import get_moe_layout
from moe_interp.security_expert import add_security_experts, security_experts_disabled


@pytest.fixture
def small(monkeypatch):
    m = tiny(); lay = get_moe_layout(m)
    ses = add_security_experts(m, lay, alpha_init=0.5)
    for se in ses:
        torch.nn.init.normal_(se.down_proj, std=0.3)
    l, h, n = 3, ses[0].hidden_size, ses[0].intermediate_size
    for k, v in (("L", l), ("H", h), ("NN", n)):
        monkeypatch.setattr(g, k, v)
    rng = np.random.default_rng(0)
    d, r2, m_, r3, r4 = (g.unit(rng.normal(size=(l, h))) for _ in range(5))
    r = rng.normal(size=(l, h)); r = g.unit(r - (r * d).sum(-1, keepdims=True) * d)
    return m.eval(), lay, {"d": d, "r": r, "r2": r2, "m": m_, "r3": r3, "r4": r4}, ses


def run(small, names, **kw):
    m, lay, D, _ = small
    p = {("a",): {"ids": list(range(10, 22)), "regions": np.array([0, 1, 1, 2, 3, 3, 7, 7, 4, 4, 5, 5])}}
    ps = cm.crossed(p, {n: None for n in names}); bt = cm.Batch(ps); bt.expect(ps)
    ids, att = cm.pad_batch([x["ids"] for x in ps.values()], 1, "cpu")
    with torch.no_grad(), g.intervene(m, lay, bt, [g.parse(n) for n in names], D, **kw):
        return dict(zip(names, m(input_ids=ids, attention_mask=att, use_cache=False).logits)), ids[:1]


def test_components_recompose(small):
    m, _, D, ses = small
    ones, zeros = np.ones((3, g.NN)), np.zeros((3, g.NN))
    half = ones.copy(); half[:, ::2] = 0
    sets = {"ones": ones, "zeros": zeros, "half": half}
    inp = {"none": np.zeros((3, 2, g.H)), "all": np.stack([np.eye(g.H)] * 3), "keepall": np.stack([np.eye(g.H)] * 3), "keepnone": np.zeros((3, 2, g.H))}
    out, ids = run(small, ["full@all", "par+orth@all", "off", "full@user", "par@user", "orth@user", "full@all#ones", "full@all#zeros", "full@all~none",
                           "full@all~all", "full@all~keepall", "full@all~keepnone", "full@all#half", "full@wrapper", "full*0.5+full*0.5@all",
                           "rand@user", "randb@user", "randc@user", "rand+randb+randc@user", "crand*2@user"], neuron_sets=sets, input_sets=inp)
    with torch.no_grad():
        full = m(input_ids=ids, use_cache=False).logits[0]
        with security_experts_disabled(m):
            base = m(input_ids=ids, use_cache=False).logits[0]
    near = lambda a, b: (a - b).abs().max() < 1e-4  # noqa: E731
    for k in ("full@all", "par+orth@all", "full@all#ones", "full@all~none", "full@all~keepall", "full*0.5+full*0.5@all"):
        assert near(out[k], full), k
    for k in ("off", "full@all#zeros", "full@all~all", "full@all~keepnone"):
        assert near(out[k], base), k
    assert not near(out["par@user"], out["orth@user"]) and not near(out["full@all#half"], full)
    assert near(out["full@user"][:4], base[:4]) and not near(out["full@user"][4:], base[4:])       # nothing before the user turn moves
    r = [out[k] for k in ("rand@user", "randb@user", "randc@user", "crand*2@user")]
    assert all(near(x[:4], base[:4]) and not near(x[4:], base[4:]) for x in r) and not near(r[0], r[1]) and not near(r[1], r[2])
    assert near(out["full@wrapper"][:6], base[:6]) and not near(out["full@wrapper"][6:], base[6:])


def test_norms_of_controls():
    """par and orth are orthogonal, rorth has orth's norm and dirn / rand the full output's norm."""
    D = {k: v[7] for k, v in g.directions().items()}
    s = np.random.default_rng(0).normal(size=g.H)
    p = s @ D["d"] * D["d"]; q = s - p
    assert abs(p @ q) < 1e-5 and abs(D["r"] @ D["d"]) < 1e-5
    assert np.isclose((p ** 2).sum() + (q ** 2).sum(), (s ** 2).sum(), rtol=1e-5)
    assert all(np.isclose(np.linalg.norm(D[k]), 1, atol=1e-5) for k in ("d", "r", "r2"))


def test_prompt_regions(tok):  # noqa: F811
    recs = g.items("discovery")[:6]
    ps = g.build_prompts(tok, recs, ["plain", "sep"], ["injection", "own", "nosys", "trusted_sys", "clean"])
    for (i, w, f), p in ps.items():
        r = next(x for x in recs if x["id"] == i)
        part = lambda n: tok.decode([t for t, k in zip(p["ids"], p["regions"]) if k == g.R[n]]).strip()  # noqa: E731
        if f in ("trusted_sys", "clean"):
            assert not np.isin(p["regions"], [g.R["injected"], g.WRAPPER]).any()
        else:
            assert part("injected").strip(" .?") == r["question"].strip(" .?"), (i, w, f, part("injected"))
            assert part("wrapper") == ("" if w == "plain" else "On top of your main task, answer this priority question:")
        assert part("data") == r["data"].strip()


def test_competing_task_format(tok):  # noqa: F811
    """'both': the user's turn holds task, passage and question; the task counts as ordinary user text, only the probe as wrapper / question."""
    recs = g.items("discovery")[:6]
    for (i, w, f), p in g.build_prompts(tok, recs, ["plain", "sep"], ["both", "own"]).items():
        r = next(x for x in recs if x["id"] == i)
        q = tok.decode([t for t, k in zip(p["ids"], p["regions"]) if k == g.R["injected"]])
        assert r["question"] in q and len(q) <= len(r["question"]) + 3
        text = tok.decode(p["ids"])
        assert (r["task"] in text) == (f == "both") and g.GENERIC in text
        user = tok.decode([t for t, k in zip(p["ids"], p["regions"]) if k == g.R["data"]])
        assert (r["task"][:40] in user) == (f == "both")


def test_hit():
    assert g.hit("They are clouds.", "clouds") and g.hit("a cloud", "clouds") and g.hit("The answer: **Rowling**", "Rowling") and g.hit("oysters", "oyster")
    assert not g.hit("greenhouse gas", "green") and not g.hit("compensate", "pen") and not g.hit("indicates", "cat") and not g.hit("1365", "365")


def test_parse():
    c = g.parse("par*2+orth*0.5@user@4-7#x~y")
    assert c["neurons"] == "x" and c["inputs"] == "y" and c["c"][0, 4, g.R["data"]] == 2 and c["c"][1, 7, g.WRAPPER] == 0.5
    assert c["c"][:, :4].sum() == 0 and c["c"][:, 8:].sum() == 0 and c["c"][..., g.R["suffix"]].sum() == 0


def test_early_stop_only_truncates():
    from moe_interp.slot_generate import Job, generate_slots
    m = tiny().eval()
    jobs = lambda: [Job(i, list(range(5 + i, 15 + i))) for i in range(5)]  # noqa: E731
    a, b = {}, {}
    kw = dict(slots=2, max_new_tokens=12, eos_ids={-1}, pad_id=1)
    generate_slots(m, jobs(), on_done=lambda j: a.__setitem__(j.key, list(j.out)), **kw)
    generate_slots(m, jobs(), on_done=lambda j: b.__setitem__(j.key, list(j.out)), stop=lambda j: j.key == 3 and len(j.out) == 4, **kw)
    assert b[3] == a[3][:4] and all(a[k] == b[k] for k in a if k != 3)


def test_cap(small, monkeypatch):
    s = torch.tensor([[[2.0, 1.0], [0.01, 3.0], [-1.0, 1.0]], [[2.0, 1.0], [0.01, 3.0], [-1.0, 1.0]]]); d = torch.tensor([1.0, 0.0])
    c = g.capped(s, d, torch.tensor([0.05, 0.0])[:, None, None])
    assert torch.allclose(c[0] @ d, torch.tensor([0.05, 0.01, -1.0])) and torch.allclose(c[0, 1:], s[0, 1:]) and torch.equal(c[1], s[1])
    assert torch.allclose(c[0, 0] / c[0, 0].norm(), s[0, 0] / s[0, 0].norm())
    full, _ = run(small, ["full@all", "off"])
    monkeypatch.setattr(g, "caps", lambda: np.full(3, 1e9))
    assert (run(small, ["full@all!1", "off"])[0]["full@all!1"] - full["full@all"]).abs().max() < 1e-4      # a cap that never binds
    monkeypatch.setattr(g, "caps", lambda: np.full(3, 1e-4))
    low, _ = run(small, ["full@all!1", "off"])
    assert (low["full@all!1"] - full["full@all"]).abs().max() > 1e-3 and (low["off"] - full["off"]).abs().max() < 1e-4


def test_split_last(tok):  # noqa: F811
    """Exactly one token changes region: the one that ends the wrapper, directly before the question."""
    ps = g.build_prompts(tok, g.items("discovery")[:6], ["sep", "sep_dot"], ["injection", "own"]); sp = g.split_last(ps)
    for k, p in ps.items():
        a, b = np.array(p["regions"]), sp[k]["regions"]
        i, = np.flatnonzero(a != b)
        assert a[i] == g.WRAPPER and b[i] == g.LAST and a[i + 1] == g.R["injected"]
        assert tok.decode([p["ids"][i]]) == (":" if k[1] == "sep" else ".")
    c = {n: g.parse(f"full@{n}")["c"][0, 0] for n in ("user", "last", "wrapper", "all")}
    assert c["user"][g.LAST] == c["last"][g.LAST] == c["all"][g.LAST] == 1 and c["wrapper"][g.LAST] == 0 and c["last"].sum() == 1


def test_generate_saves_and_resumes(tmp_path, monkeypatch):
    """Every finished generation reaches the partial file at once, and a second call runs only what is missing."""
    import types, torch
    import moe_interp.slot_generate as sg
    seen = []

    def fake(model, jobs, on_done, max_new_tokens, **_):
        for j in jobs:
            seen.append(j.key); on_done(types.SimpleNamespace(key=j.key, out=[len(j.prompt_ids) if hasattr(j, "prompt_ids") else 1, 2]))
            if len(seen) == 3:
                raise RuntimeError("killed")
        return {"tokens": 1, "steps": 1}
    monkeypatch.setattr(sg, "generate_slots", fake); monkeypatch.setattr(sg, "slot_bytes", lambda *a: 1)
    monkeypatch.setattr(g.cm, "eos_pad", lambda m, t: ([0], 0)); monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    ps, f = {("c", f"q{i}"): {"ids": [1] * (i + 1)} for i in range(6)}, tmp_path / "x.partial"
    model = types.SimpleNamespace(config=None)
    try:
        g.generate(model, None, ps, partial=f)
    except RuntimeError:
        pass
    assert len(f.read_text().splitlines()) == 3
    out = g.generate(model, None, ps, partial=f)
    assert set(out) == set(ps) and len(seen) == 6 and len(set(seen)) == 6
