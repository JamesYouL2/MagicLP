import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("numpy")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import longer  # noqa: E402
import seeds  # noqa: E402

PLAN = json.loads((HERE / "plans" / "e52.json").read_text())


def test_marks_double_the_training_and_end_on_snapshots():
    marks = PLAN["marks"]
    assert marks == sorted(marks) and marks[0] > PLAN["start"]["iteration"]
    assert all(m % PLAN["snapshot_every"] == 0 for m in marks)
    last = PLAN["start"]["iteration"] // PLAN["snapshot_every"] * PLAN["snapshot_every"]
    assert marks[-1] == 2 * last


def test_call():
    assert longer.call(PLAN, {"gain": 0.02, "paired_se": 0.004}) == "train on"
    assert longer.call(PLAN, {"gain": 0.0199, "paired_se": 0.001}) == "stop"


def test_a_match_may_hold_a_few_refused_moves_but_no_errors():
    report = lambda **t: {"engine": "e", "pairs": 10, "totals": {"games": 20, **t}}  # noqa: E731
    assert longer.valid(report(), "e", 10) and not longer.valid(report(invalid=1), "e", 10)
    assert longer.valid(report(invalid=1, internal=1), "e", 10, 2) and not longer.valid(report(invalid=3), "e", 10, 2)
    assert not longer.valid(report(errors=1), "e", 10, 2)
    assert not longer.valid(report(), "other", 10, 2) and not longer.valid(report(), "e", 11, 2)


def test_result_before_and_after_the_matches(tmp_path):
    r = lambda x: {"score": x, "paired_se": 0.007}  # noqa: E731
    sets = [*PLAN["target_sets"], *PLAN["guard_sets"]]
    mark = {"mark": 4250, "updates": 843, "hours": 3.0, "decisions": 10, "hung": 0, "invalid_updates": 0, "alarms": [],
            "track": {s: r(0.51) for s in PLAN["target_sets"]}}
    summary = {"marks": {"4250": mark}, "reports": {}, "set_gain": {}}
    longer.write_result(tmp_path, PLAN, summary)
    assert "Call" not in (tmp_path / "RESULT.md").read_text()
    g = {"gain": 0.03, "paired_se": 0.004}
    summary.update(reports={f"{a}:{s}": r(0.52 if s == "TMT" else 0.45) for a in ("start", "new") for s in sets},
                   set_gain={s: g for s in sets}, gain=g, score={"start": 0.45, "new": 0.48}, call="train on")
    longer.write_result(tmp_path, PLAN, summary)
    text = (tmp_path / "RESULT.md").read_text()
    assert "**Call: train on.**" in text and "on: TMT." in text


def test_seeds():
    assert PLAN["next_free_seed"] == seeds.allocate(1)[0]
    others = [json.loads(p.read_text()) for p in seeds.PLANS.glob("*.json") if p.name != "e52.json"]
    assert all(PLAN["fresh"][0] not in seeds.plan_seeds(p) for p in others)
