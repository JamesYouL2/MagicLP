import json
from pathlib import Path
import random
import sys

import pytest

pytest.importorskip("numpy")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import mix  # noqa: E402
import opponents  # noqa: E402
import seeds  # noqa: E402

PLAN = json.loads((seeds.PLANS / "e56.json").read_text())
E55 = json.loads((seeds.PLANS / "e55.json").read_text())
SETS = list(PLAN["train"])
GAMES = (PLAN["games"], *PLAN["games_range"])
EVEN = {s: 10 for s in SETS}


def rates(se=0.004, **gains):
    return {s: {"rate": gains.get(s, 0.0) / 6000, "se": se / 6000} for s in SETS}


def test_only_the_games_per_set_differ_from_e55():
    same = ("engine", "simulator", "deep", "train", "seed", "games", "snapshot_every", "actor_timeout_s")
    assert all(PLAN[k] == E55[k] for k in same)
    assert len(SETS) == 14 and SETS[0] == PLAN["start"]["home"] and PLAN["baseline"] == "even"


def test_deal_gives_every_game_within_the_range():
    assert mix.deal({s: 1.0 for s in SETS}, *GAMES) == EVEN
    rng = random.Random(1)
    for _ in range(200):
        n = mix.deal({s: 2 ** rng.gauss(0, 2) for s in SETS}, *GAMES)
        assert sum(n.values()) == 140 and min(n.values()) >= 4 and max(n.values()) <= 30
        # what the trainer makes of them as --shares
        assert [int(140 * float(x) / sum(map(float, n.values()))) for x in n.values()] == list(n.values())
    with pytest.raises(SystemExit):
        mix.deal({s: 1.0 for s in SETS}, 50, 4, 30)


def test_weak_sets_get_more():
    n = mix.deal(mix.weak_weights({**{s: 0.5 for s in SETS}, "HOB": 0.42, "TLA": 0.7}), *GAMES)
    assert n["HOB"] > n["ECL"] > n["TLA"]
    assert mix.weak_weights({s: 0.5 for s in SETS}) == {s: 1.0 for s in SETS}


def test_improving_ignores_noise_and_follows_a_real_lead():
    assert mix.deal(mix.improving_weights(rates(HOB=0.004, TLA=-0.004)), *GAMES) == EVEN  # one SE apart: noise
    n = mix.deal(mix.improving_weights(rates(HOB=0.04, ECL=0.03, TLA=-0.03)), *GAMES)
    assert n["HOB"] > n["ECL"] > n["FRA"] > n["TLA"]


def test_improving_stays_near_even_when_all_sets_gain_alike():
    rng, moved = random.Random(2), []
    for _ in range(300):
        n = mix.deal(mix.improving_weights(rates(**{s: 0.01 + rng.gauss(0, 0.004) for s in SETS})), *GAMES)
        moved.append(sum(abs(n[s] - 10) for s in SETS) / 2)
    assert sum(moved) / len(moved) < 0.1 * 140


def test_goal_is_the_plain_mean_of_every_set():
    r = lambda x: {"score": x, "paired_se": 0.0066}  # noqa: E731
    t = mix.total({**{s: r(0.5) for s in SETS}, "TLA": r(0.7), "HOB": r(0.4)})
    assert t["score"] == pytest.approx(0.5 + 0.1 / 14) and t["goal"]
    assert not mix.total({s: r(0.503) for s in SETS})["goal"]


def test_call_needs_a_clear_lead_over_even():
    g = lambda x: {"gain": x, "paired_se": 0.002}  # noqa: E731
    score = {"even": 0.5, "weak": 0.503, "improving": 0.506}
    assert opponents.call(PLAN, score, {"weak": g(0.003), "improving": g(0.003)}) == "even"
    assert opponents.call(PLAN, score, {"weak": g(0.005), "improving": g(0.006)}) == "improving"


def test_arms_share_the_machine_and_seeds_are_new():
    for r in range(1, PLAN["rounds"] + 1):
        used = [c for block in opponents.cpus(PLAN, r).values() for c in block]
        assert len(used) == len(set(used)) and max(used) < 16
    others = [json.loads(p.read_text()) for p in seeds.PLANS.glob("*.json") if p.name != "e56.json"]
    assert all(PLAN["fresh"][0] not in seeds.plan_seeds(p) for p in others)
    assert PLAN["fresh"][0] >= E55["next_free_seed"] + seeds.STEP  # E54 has the one between
