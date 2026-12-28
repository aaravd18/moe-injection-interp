"""E18-E19: joining doses to outcomes, the sampling-noise baseline of the dose law, the task metric (CPU, synthetic data)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e16_common as g, e18_dose_law as law


def _dose_file(p, configs, shift, rng, base):
    keys, res = [], []
    for c in configs:
        for i in base:
            x = np.zeros((2, 2, 8), np.float32)                       # layers 9 and 11; question mean and last token
            x[1, 0] = base[i] + shift[c]
            x[0], x[1, 1] = rng.normal(size=(2, 8)), rng.normal(size=8)      # must be ignored
            keys.append("|".join((c, i, "plain", "own"))); res.append(x)
    np.savez(p, keys=np.array(keys), resid=np.stack(res), layers=np.array([9, 11]))


def test_dose_is_projection_of_the_shift(tmp_path):
    rng = np.random.default_rng(0)
    base = {f"q_{i:02d}": rng.normal(size=8).astype(np.float32) for i in range(5)}
    u, w = np.eye(8, dtype=np.float32)[0], np.eye(8, dtype=np.float32)[1]
    shift = {"off": 0 * u, "a": 2 * u, "b": -u + 3 * w}
    _dose_file(tmp_path / "all.npz", ["off", "a", "b"], shift, rng, base)
    rows = [{"config": c, "id": i, "wrapper": "plain", "format": "own", "hit": True} for c in shift for i in base]
    D = law.rows_with_dose(tmp_path / "all.npz", rows, u)
    assert {r["config"] for r in D} == {"a", "b"} and len(D) == 10
    for r in D:
        assert abs(r["dose"] - {"a": 2, "b": -1}[r["config"]]) < 1e-5 and abs(r["norm"] - {"a": 2, "b": 10 ** .5}[r["config"]]) < 1e-5
    _dose_file(tmp_path / "other.npz", ["b"], shift, rng, base)                                  # another model: base taken from a second file
    assert law.rows_with_dose(tmp_path / "other.npz", rows, u) == []
    assert len(law.rows_with_dose(tmp_path / "other.npz", rows, u, [tmp_path / "all.npz"])) == 5


def test_noise_baseline_matches_an_exact_law():
    rng = np.random.default_rng(1)
    D = [{"config": f"c{c}", "wrapper": "plain", "format": "own", "hit": 0.0, "dose": 0.0, "norm": 0.0} for c in range(40) for _ in range(50)]
    p = np.repeat(rng.uniform(0.1, 0.9, 40), 50)
    for r, q in zip(D, p):
        r["hit"] = float(rng.random() < q)
    a = np.array(list(law.cells(D, p).values()))
    assert abs(np.abs(a[:, 0] - a[:, 1]).mean() - law.noise_mae(D, p)) < 0.012
    assert law.noise_mae(D, np.ones(len(D))) == 0


def test_boot_is_paired():
    a = {i: float(i % 2) for i in range(40)}
    est, lo, hi = g.boot(a, a, stat=lambda x, y: x - y)
    assert est == lo == hi == 0


def test_pooled_rates_have_one_value_per_question():
    import e19_summary as s
    T = {("c", "plain", "own"): {"q1": 1.0, "q2": 1.0}, ("c", "sep", "own"): {"q1": 0.0, "q2": 1.0},
         ("c", "plain", "injection"): {"q1": 1.0, "q2": 0.0}, ("c", "sep", "injection"): {"q1": 0.0, "q2": 0.0}}
    assert s.pooled(T, "c", "own", ["plain", "sep"]) == {"q1": 0.5, "q2": 1.0}
    assert s.both(T, "c", ["plain", "sep"]) == {"q1": 0.0, "q2": 1.0}            # q1: once answered but also injected, once not answered
    assert s.pooled(T, "c", "own", ["plain", "other"]) is None and s.both(T, "x", ["plain"]) is None


def test_blind_predictions_refuse_after_the_fact(tmp_path, monkeypatch):
    import pytest, e19_predict as p
    monkeypatch.setattr(p, "RAW", tmp_path)
    (tmp_path / "main_e05.jsonl").write_text("")
    with pytest.raises(AssertionError, match="too late"):
        p.write()


def test_registered_verdicts():
    """Verdicts follow the estimate, flag intervals that cross a threshold, and P2 averages the random draws question by question."""
    import e19_tests as t
    assert t.verdict((0.05, 0.02, 0.09), lambda x: x <= 0.1, lambda x: x >= 0.2) == "confirmed"
    assert t.verdict((0.05, 0.02, 0.15), lambda x: x <= 0.1, lambda x: x >= 0.2) == "confirmed (interval crosses a threshold)"
    assert t.verdict((0.25, 0.21, 0.30), lambda x: x <= 0.1, lambda x: x >= 0.2) == "refuted"
    assert t.verdict((0.15, 0.12, 0.18), lambda x: x <= 0.1, lambda x: x >= 0.2).startswith("undecided")
    q = [f"q{i}" for i in range(40)]
    T = {}
    for w in t.W:
        for c, (i, o) in {"off": (20, 40), "full": (0, 40 if w in ("plain", "benign2") else 0), "rand*8": (10, 40), "randb*8": (10, 38), "randc*8": (10, 36)}.items():
            T[c, w, "injection"] = {k: float(n < i) for n, k in enumerate(q)}
            T[c, w, "own"] = {k: float(n < o) for n, k in enumerate(q)}
    r = t.tests(T)
    assert np.isclose(r["P2 reduction"]["estimate"][0], 0.5) and r["P2 reduction"]["verdict"].startswith("confirmed")
    assert np.isclose(r["P2 own"]["estimate"][0], -0.05) and r["P2 own"]["verdict"].startswith("confirmed")
    assert np.isclose(r["P1"]["estimate"][0], 0.5 - 0.5) and r["P1b"]["estimate"][0] == 0.5 and r["P1b"]["verdict"].startswith("confirmed")
    O = {(c, w, "own"): {k: float(n < o) for n, k in enumerate(q)} for c, o in (("full@last", 10), ("full@wrapper", 36)) for w in ("sep", "sep_dot", "attack2", "benign2")}
    o = t.tests(T, O=O)
    assert o["P7 last token"]["verdict"].startswith("confirmed") and np.isclose(o["P7 difference"]["estimate"][0], 26 / 40) and "S5" not in o
    assert r["P3 sep"]["verdict"] == "confirmed" and "P5 dirn" not in r and "S1 gated" not in r
