"""E42's rule and deck pool: cost bands from E39, the pool call from paired SE, no reserved deck trained on."""
import json
from pathlib import Path

import hob_pool
import humanpool

PLAN = json.loads((Path(humanpool.__file__).parent / "plans" / "e42.json").read_text())
DEEP = PLAN["deep"]


def rep(scores: dict) -> dict:
    return {k: {"score": s, "paired_se": 0.006} for k, s in scores.items()}


def test_rule_bands_and_pool():
    r = humanpool.rule(PLAN, rep({f"human:{DEEP}": 0.61, f"e39warm:{DEEP}": 0.40, "human:e39warm": 0.60}))
    assert (r["cost"], r["pool"]) == ("cheap", True)
    r = humanpool.rule(PLAN, rep({f"human:{DEEP}": 0.52, f"e39warm:{DEEP}": 0.40, "human:e39warm": 0.511}))
    assert (r["cost"], r["pool"]) == ("partial", False)
    r = humanpool.rule(PLAN, rep({f"human:{DEEP}": 0.50, f"e39warm:{DEEP}": 0.40, "human:e39warm": 0.513}))
    assert (r["cost"], r["pool"]) == ("costly", True)


def test_verdict_matches_use_fresh_seed():
    rows = humanpool.verdict_matches(PLAN)
    assert {m["seed"] for m in rows} == set(PLAN["fresh"]) and len(rows) == 3
    assert len(PLAN["e39_track"]) == PLAN["marks"] + 1


def test_pool_keeps_only_unreserved_decks_in_row_order():
    ids = [f"draft{k}" for k in range(40)]
    held = [{"draft_id": i, "main": [k, k], "row_order": k} for k, i in enumerate(ids) if hob_pool.reserved(i)][:3]
    pool = [{"draft_id": i, "main": [k, k], "row_order": 100 - k} for k, i in enumerate(ids)]
    twin = next(d for d in pool if not hob_pool.reserved(d["draft_id"]))
    twin["main"] = list(held[0]["main"])  # an unreserved deck with a held-out deck's cards
    out = hob_pool.build(pool, held)
    assert out and all(not hob_pool.reserved(d["draft_id"]) for d in out) and twin not in out
    assert [d["row_order"] for d in out] == sorted(d["row_order"] for d in out)
