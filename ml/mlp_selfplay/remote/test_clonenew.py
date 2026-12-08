"""E40's rule: cost from the best arm, routes and body from paired SE."""
import json
from pathlib import Path

import clonenew

PLAN = json.loads((Path(clonenew.__file__).parent / "plans" / "e40.json").read_text())
DEEP = PLAN["deep"]


def rep(scores: dict) -> dict:
    return {k: {"score": s, "paired_se": 0.006} for k, s in scores.items()}


def test_rule_cheap_clone_route():
    r = clonenew.rule(PLAN, rep({f"cont:{DEEP}": 0.45, f"clone:{DEEP}": 0.62, f"clone-warm:{DEEP}": 0.58,
                                 "clone:cont": 0.70, "clone-warm:cont": 0.66, "clone-warm:clone": 0.47}))
    assert r["best"] == "clone" and r["cost"] == "cheap"
    assert (r["clone_route"], r["clone_warm_route"], r["body"]) == ("yes", "yes", "no, worse")


def test_rule_partial_and_costly():
    base = {"clone:cont": 0.505, "clone-warm:cont": 0.49, "clone-warm:clone": 0.5}
    r = clonenew.rule(PLAN, rep({f"cont:{DEEP}": 0.45, f"clone:{DEEP}": 0.51, f"clone-warm:{DEEP}": 0.48, **base}))
    assert r["cost"] == "partial" and r["clone_route"] == "no" and r["body"] == "no"
    r = clonenew.rule(PLAN, rep({f"cont:{DEEP}": 0.45, f"clone:{DEEP}": 0.49, f"clone-warm:{DEEP}": 0.48, **base}))
    assert r["cost"] == "costly"


def test_verdict_matches_use_fresh_seed():
    rows = clonenew.verdict_matches(PLAN)
    assert {m["seed"] for m in rows} == set(PLAN["fresh"]) and len(rows) == 6
