"""E43's rule and its seeding from E42: cost bands, the climb call from paired SE, a fresh verdict seed, copied state."""
import json
from pathlib import Path

import pytest

import humanlong
import seeds

PLAN = json.loads((Path(humanlong.__file__).parent / "plans" / "e43.json").read_text())
DEEP = PLAN["deep"]


def rep(scores: dict) -> dict:
    return {k: {"score": s, "paired_se": 0.006} for k, s in scores.items()}


def test_rule_bands_and_climb():
    r = humanlong.rule(PLAN, rep({f"human:{DEEP}": 0.60, f"mark6:{DEEP}": 0.46, "human:mark6": 0.60}))
    assert (r["cost"], r["climb"]) == ("cheap", True)
    r = humanlong.rule(PLAN, rep({f"human:{DEEP}": 0.51, f"mark6:{DEEP}": 0.46, "human:mark6": 0.513}))
    assert (r["cost"], r["climb"]) == ("partial", True)
    r = humanlong.rule(PLAN, rep({f"human:{DEEP}": 0.50, f"mark6:{DEEP}": 0.46, "human:mark6": 0.511}))
    assert (r["cost"], r["climb"]) == ("costly", False)


def test_verdict_seed_is_new_to_earlier_plans():
    rows = humanlong.verdict_matches(PLAN)
    assert {m["seed"] for m in rows} == set(PLAN["fresh"]) and len(rows) == 3
    earlier = [json.loads(p.read_text()) for p in seeds.PLANS.glob("e*.json") if int(p.stem[1:]) < 43]
    assert len(earlier) > 10
    assert PLAN["fresh"][0] > max(max(seeds.plan_seeds(p), default=0) for p in earlier)
    assert PLAN["marks"] > PLAN["extends"]["marks"]


def make_run(src: Path, marks: int, failed: bool = False) -> None:
    train = src / "human" / "train"
    (train / "pool").mkdir(parents=True)
    for sub in ("init", "nets", "evals"):
        (src / sub).mkdir()
    (train / "pool" / "snap-000025.bin").write_bytes(b"w")
    (train / "state.json").write_text(json.dumps({"iteration": 25, "pool": [str(train / "pool" / "snap-000025.bin")]}))
    (src / "nets" / "human-k01.bin").write_bytes(b"n")
    for name in ("k01-human-vs-deep.json", "verdict-human-vs-deep.json"):
        (src / "evals" / name).write_text("{}")
    for name in ("encoder.json", "cardfeat.npz"):
        (src / name).write_text("{}")
    summary = {"start": {"human": {"score": 0.28, "se": 0.01}}, "marks": {str(k): {"human": {}} for k in range(1, marks + 1)},
               "reports": {"human:deep": {}}, "failed": {"human": {}} if failed else {}, "rule": {"cost": "costly"}}
    (src / "summary.json").write_text(json.dumps(summary))


def test_seed_from_copies_state_and_repoints_the_pool(tmp_path):
    src, out = tmp_path / "e42", tmp_path / "e43"
    make_run(src, 2)
    (out / "evals").mkdir(parents=True)
    humanlong.seed_from(src, out, 2)
    state = json.loads((out / "human" / "train" / "state.json").read_text())
    assert state["pool"] == [str(out / "human" / "train" / "pool" / "snap-000025.bin")] and Path(state["pool"][0]).exists()
    assert [p.name for p in (out / "evals").iterdir()] == ["k01-human-vs-deep.json"]  # the verdict evals stay behind
    summary = json.loads((out / "summary.json").read_text())
    assert sorted(summary["marks"]) == ["1", "2"] and summary["reports"] == {} and "rule" not in summary
    assert (out / "seeded").exists() and (out / "nets" / "human-k01.bin").exists()


def test_seed_from_refuses_an_unfinished_or_failed_run(tmp_path):
    for k, (marks, failed) in enumerate([(1, False), (2, True)]):
        src, out = tmp_path / f"src{k}", tmp_path / f"out{k}"
        make_run(src, marks, failed)
        (out / "evals").mkdir(parents=True)
        with pytest.raises(SystemExit):
            humanlong.seed_from(src, out, 2)
