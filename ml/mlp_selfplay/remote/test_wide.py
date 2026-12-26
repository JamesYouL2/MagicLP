import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("numpy")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import seeds  # noqa: E402
import wide  # noqa: E402

PLAN = json.loads((seeds.PLANS / "e55.json").read_text())
E53 = json.loads((seeds.PLANS / "e53.json").read_text())
SIX = PLAN["old_sets"]


def gains(se=0.007, **changed):
    return {s: {"gain": changed.get(s, 0.0), "paired_se": se} for s in SIX}


def test_plan_goes_on_from_e53_on_all_sets():
    assert len(PLAN["train"]) == 14 and set(SIX) == {*E53["target_sets"], *E53["guard_sets"]}
    assert list(PLAN["train"])[0] == PLAN["start"]["home"]
    assert PLAN["games"] % len(PLAN["train"]) == 0
    assert PLAN["start"]["run"] == "e53/nodeep"
    assert PLAN["fresh"][0] == E53["next_free_seed"]


def test_no_change_keeps_every_set():
    assert wide.regressions(PLAN, gains()) == []


def test_a_small_drop_everywhere_is_a_regression():
    # SE of the mean of six: 0.007 / sqrt(6) = 0.0029
    assert wide.regressions(PLAN, gains(**{s: -0.005 for s in SIX})) == []
    assert len(wide.regressions(PLAN, gains(**{s: -0.007 for s in SIX}))) == 1


def test_one_set_must_fall_by_enough_and_for_sure():
    up = {s: 0.01 for s in SIX}
    assert wide.regressions(PLAN, gains(**{**up, "HOB": -0.019})) == []
    assert wide.regressions(PLAN, gains(se=0.009, **{**up, "HOB": -0.021})) == []
    assert [w.split()[0] for w in wide.regressions(PLAN, gains(**{**up, "HOB": -0.021}))] == ["HOB"]


def test_collapse():
    track = lambda x: {s: {"score": x} for s in SIX}  # noqa: E731
    assert wide.collapsed(PLAN, track(0.449)) and not wide.collapsed(PLAN, track(0.451))
