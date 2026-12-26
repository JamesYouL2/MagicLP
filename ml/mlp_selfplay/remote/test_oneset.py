import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import oneset  # noqa: E402
import seeds  # noqa: E402

PLAN = json.loads((seeds.PLANS / "e54.json").read_text())
E55 = json.loads((seeds.PLANS / "e55.json").read_text())


def test_equal_mark_has_the_wide_runs_games_of_the_set():
    assert oneset.equal_updates(PLAN, 4200) == 300
    assert oneset.equal_updates(PLAN, 4495) * 140 == pytest.approx(4495 * 10, abs=25 * 140 / 2)
    for updates in (100, 30000):  # nothing to compare, or past the long mark
        with pytest.raises(SystemExit):
            oneset.equal_updates(PLAN, updates)


def test_only_the_other_sets_games_differ_from_e55():
    same = ("engine", "simulator", "deep", "start", "seed", "games", "snapshot_every", "actor_timeout_s", "threads", "omp_wait_policy")
    assert all(PLAN[k] == E55[k] for k in same)
    assert PLAN["wide"] == {"run": "e55", "round": E55["rounds"], "games_per_set": E55["games"] / len(E55["train"])}
    assert list(PLAN["train"]) == [PLAN["start"]["home"], PLAN["set"]]
    assert all(PLAN["train"][s] == E55["train"][s] for s in PLAN["train"])


def test_call():
    g = lambda x: {"gain": x, "paired_se": 0.005}  # noqa: E731
    assert oneset.call({"equal-wide": g(0.02), "long-start": g(0.03)}) == "both"
    assert oneset.call({"equal-wide": g(0.02), "long-start": g(0.0)}) == "compete"
    assert oneset.call({"equal-wide": g(0.009), "long-start": g(0.03)}) == "practice"
    assert oneset.call({"equal-wide": g(-0.02), "long-start": g(0.009)}) == "stuck"


def test_seeds():
    assert PLAN["next_free_seed"] <= seeds.allocate(1)[0] and PLAN["pairs"] <= seeds.MAX_PAIRS
    others = [json.loads(p.read_text()) for p in seeds.PLANS.glob("*.json") if p.name != "e54.json"]
    assert all(PLAN["fresh"][0] not in seeds.plan_seeds(p) for p in others)
