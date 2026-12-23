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
E53 = json.loads((seeds.PLANS / "e53.json").read_text())


def test_equal_mark_has_the_six_set_arms_games_of_the_set():
    assert oneset.equal_updates(PLAN, 2400) == 400
    assert oneset.equal_updates(PLAN, 2325) * 120 == pytest.approx(2325 * 20, abs=25 * 120 / 2)
    for updates in (50, 9000):  # nothing to compare, or past the long mark
        with pytest.raises(SystemExit):
            oneset.equal_updates(PLAN, updates)


def test_only_the_other_sets_games_differ_from_e53s_arm():
    assert PLAN["start"]["iteration"] == E53["start"]["iteration"] and PLAN["start"]["run"] == "e53/init"
    assert all(PLAN[k] == E53[k] for k in ("engine", "simulator", "deep", "seed", "games", "snapshot_every"))
    assert PLAN["partner"] == E53["arms"][PLAN["six"]["arm"]] and PLAN["six"]["round"] == E53["rounds"]
    assert PLAN["six"]["games_per_set"] * 6 == E53["games"]


def test_call():
    g = lambda x: {"gain": x, "paired_se": 0.005}  # noqa: E731
    assert oneset.call({"equal-six": g(0.02), "long-start": g(0.0)}) == "compete"
    assert oneset.call({"equal-six": g(0.009), "long-start": g(0.03)}) == "practice"
    assert oneset.call({"equal-six": g(-0.02), "long-start": g(0.009)}) == "stuck"


def test_seeds():
    assert PLAN["next_free_seed"] <= seeds.allocate(1)[0] and PLAN["pairs"] <= seeds.MAX_PAIRS
    others = [json.loads(p.read_text()) for p in seeds.PLANS.glob("*.json") if p.name != "e54.json"]
    assert all(PLAN["fresh"][0] not in seeds.plan_seeds(p) for p in others)
