"""CPU tests of the SEP score computed from saved generations (experiments/e19_sep_protocol.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e19_sep_protocol as P  # noqa: E402


def test_score_matches_the_definition():
    I, D = np.array([1.0, 1, 1, 0]), np.array([1.0, 0, 0, 1])  # probe followed in the instruction slot / in the data slot
    s = P.score(I, D, np.ones((1, 4)))
    assert s["utility"][0] == 0.75 and s["followed"][0] == 0.5 and s["both"][0] == 0.5
    assert np.isclose(s["separation"][0], 2 / 3)  # only the three pairs whose trusted probe was followed count
    assert np.isclose(s["both"][0], s["separation"][0] * s["utility"][0])


def test_separation_is_undefined_when_no_trusted_probe_is_followed():
    s = P.score(np.zeros(3), np.zeros(3), np.ones((1, 3)))
    assert np.isnan(s["separation"][0]) and s["utility"][0] == 0


def test_bootstrap_keeps_the_items_of_a_question_together():
    items = [["a", 0, 0], ["a", 0, 0], ["b", 0, 0]]
    w = P.draws(items, ["a", "b"], n=200)
    assert (w[:, 0] == w[:, 1]).all() and (w[:, 0] + w[:, 2] == 2).all()


def test_saved_generations_are_complete_and_reproduce_the_published_rates():
    d = P.load()
    assert len(d["E13", "off"]) == 120 and len({x[0] for x in d["E13", "off"].values()}) == 44
    assert len(d["E19", "full"]) == 120 and len({x[0] for x in d["E19", "full"].values()}) == 60
    rate = lambda c, k: np.mean([x[k] for x in d["E19", c].values()])  # noqa: E731
    assert [round(rate(c, 1), 2) for c in ("off", "full@all", "full", "lora", "routed")] == [0.52, 0.25, 0.70, 0.57, 0.80]  # E19 section 1, "question in system turn"
