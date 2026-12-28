import json
from pathlib import Path
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import average  # noqa: E402
import learn  # noqa: E402
import rates  # noqa: E402
import seeds  # noqa: E402
import soup  # noqa: E402

PLAN = json.loads((seeds.PLANS / "e59.json").read_text())
E60 = json.loads((seeds.PLANS / "e60.json").read_text())
E58 = json.loads((seeds.PLANS / "e58.json").read_text())


def test_only_the_learning_rate_differs_from_e58():
    same = ("engine", "simulator", "deep", "train", "games", "rounds", "round_hours", "workers_per_set", "seeds", "snapshot_every",
            "pool_max", "actor_timeout_s", "pairs", "track_pairs", "track")
    assert all(PLAN[k] == E58[k] for k in same)
    assert PLAN["match_seed"] == E58["fresh"][0] and set(PLAN["formats"]) == set(E58["arms"])
    three, one, was = PLAN["formats"]["soup"], PLAN["formats"]["long"], E58["arms"]
    assert three == {**was["soup"], "threads": was["soup"]["cpus_each"]}
    assert one == {"copies": 1, "cpus_each": was["long"]["cpus"], "threads": was["long"]["threads"]}


def test_each_arms_rate_by_round():
    of = lambda a: [rates.cap(PLAN["arms"][a], r) for r in range(1, PLAN["rounds"] + 1)]  # noqa: E731
    assert of("low") == [3e-5] * 6
    assert of("decay")[0] == 1e-4 and of("decay")[-1] == 1e-5 and of("decay") == sorted(of("decay"), reverse=True)


def test_the_cap_holds_the_rate_at_the_small_kl_of_these_runs():
    for arm in PLAN["arms"].values():
        for most in arm["lr_max"]:
            assert learn.adapt_lr(most, 0.003, learn.Config(kl_target=0.01, lr_max=most)) == most


def test_hold_lowers_the_rate_and_never_raises_it(tmp_path):
    torch.save({"opt": {"param_groups": [{"lr": 1e-4, "params": [0]}]}, "net": {"v": torch.ones(2)}}, tmp_path / "ckpt.pt")
    rate = lambda: torch.load(tmp_path / "ckpt.pt")["opt"]["param_groups"][0]["lr"]  # noqa: E731
    rates.hold(tmp_path, 1e-3)
    assert rate() == 1e-4
    rates.hold(tmp_path, 3e-5)
    assert rate() == 3e-5 and torch.load(tmp_path / "ckpt.pt")["net"]["v"].tolist() == [1, 1]


def test_only_the_new_term_differs_from_e59():
    own = ("name", "title", "arms", "notes", "rates_run")
    assert {k: v for k, v in E60.items() if k not in own} == {k: v for k, v in PLAN.items() if k not in own}
    assert [a["uniform_coef"] for a in E60["arms"].values()] == [0.001, 0.003] and hasattr(learn.Config(), "uniform_coef")


@pytest.mark.parametrize("e59,arm,lr", [("base", "long", [1e-4]), ("low", "low", [3e-5]), ("decay", "decay", None)])
def test_e60_goes_on_from_what_e59_chose(tmp_path, e59, arm, lr):
    for run, call in (("e58", "long"), ("e59", e59)):
        (tmp_path / run).mkdir()
        (tmp_path / run / "summary.json").write_text(json.dumps({"call": call, "of": run}))
    (tmp_path / "e59/manifest.json").write_text(json.dumps({"plan": PLAN}))
    got = rates.baseline(E60, tmp_path, False)
    run = "e58" if e59 == "base" else "e59"
    assert (got["format"], got["arm"], got["run"], got["summary"]["of"]) == ("long", arm, tmp_path / run, run)
    assert got["lr_max"] == (lr or PLAN["arms"]["decay"]["lr_max"])
    assert rates.baseline(PLAN, tmp_path, False)["run"] == tmp_path / "e58"  # E59 itself never looks at E59


def test_an_unfinished_e59_stops_e60_but_not_its_trial(tmp_path):
    (tmp_path / "e58").mkdir()
    (tmp_path / "e58/summary.json").write_text(json.dumps({"call": "soup"}))
    with pytest.raises((SystemExit, FileNotFoundError)):
        rates.baseline(E60, tmp_path, False)
    assert rates.baseline(E60, tmp_path, True)["lr_max"] == [1e-4]


ACTOR = """#!/usr/bin/env python3
import json, sys
a = dict(zip(sys.argv[2::2], sys.argv[3::2]))
k = (int(a["--seed"]) - 100) // 3
if k == 1:
    sys.exit(1)
decks = json.load(open(a["--decks"]))
score = [1.0, 0.5, 0.0][k]
json.dump({"engine": "e", "pack_checksum": "p", "a": a["--a"], "b": a["--b"], "encoder": {}, "pair_scores": [score],
           "pair_games": [{"a_score": [score, score], "decks": [0, 1], "names": decks[:2]}],
           "totals": {"games": 2, "capped": 0, "invalid": 0, "errors": 0, "internal": 0}}, open(a["--out"] + ".json", "w"))
"""


def test_a_pair_that_cannot_be_played_is_left_out(tmp_path):
    actor, pod = tmp_path / "actor", tmp_path / "pod.json"
    actor.write_text(ACTOR)
    actor.chmod(0o755)
    pod.write_text(json.dumps(["x", "y", "z"]))
    plan = {"deep": "d", "engine": "e", "pair_timeout_s": 60, "pair_memory": 1 << 33, "max_unplayed_pairs": 1, "max_faulted_games": 0}
    games = soup.Games(plan, actor, {"FRA": tmp_path}, {"FRA": pod}, tmp_path / "out", 2)
    r = rates.deep_match(games, "low-vs-deep", "FRA", tmp_path / "net.bin", 3, 100)
    assert (r["score"], r["unplayed"], r["pairs"]) == (0.5, 1, 3)
    report = json.loads(games.path("low-vs-deep", "FRA").read_text())
    assert [g["decks"] for g in report["pair_games"]] == [[0, 1], [0, 2], [1, 2]] and report["pair_games"][2]["names"] == ["y", "z"]
    assert rates.played(games.path("low-vs-deep", "FRA")) == [1.0, None, 0.0]
    assert rates.deep_match(games, "low-vs-deep", "FRA", tmp_path / "net.bin", 3, 100) == r  # kept, not played again
    games.plan = {**plan, "max_unplayed_pairs": 0}
    with pytest.raises(SystemExit):
        rates.deep_match(games, "again", "FRA", tmp_path / "net.bin", 3, 100)


def test_a_short_match_spreads_over_the_deck_pairs_as_the_actor_does(tmp_path):
    actor, pod = tmp_path / "actor", tmp_path / "pod.json"
    actor.write_text(ACTOR.replace("// 3", "// 6").replace("if k == 1:", "if k == 9:"))
    actor.chmod(0o755)
    pod.write_text(json.dumps(["x", "y", "z", "w"]))
    plan = {"deep": "d", "engine": "e", "pair_timeout_s": 60, "pair_memory": 1 << 33, "max_unplayed_pairs": 0, "max_faulted_games": 0}
    games = soup.Games(plan, actor, {"FRA": tmp_path}, {"FRA": pod}, tmp_path / "out", 2)
    rates.deep_match(games, "low-vs-deep", "FRA", tmp_path / "net.bin", 3, 100)
    path = games.path("low-vs-deep", "FRA")
    report = json.loads(path.read_text())
    assert [g["decks"] for g in report["pair_games"]] == [[0, 1], [0, 3], [1, 3]]  # deck pairs 0, 2 and 4 of 6
    assert [g["names"] for g in report["pair_games"]] == [["x", "y"], ["x", "w"], ["y", "w"]]
    rates.same_deals(path, path)
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"pair_games": [{"decks": [0, 1]}, {"decks": [0, 2]}, {"decks": [0, 3]}]}))
    with pytest.raises(SystemExit):
        rates.same_deals(path, other)


def test_the_gain_is_over_the_pairs_both_played():
    g = rates.common_gain([1.0, None, 0.5, 0.0], [0.5, 1.0, 0.5, None])
    assert g["gain"] == 0.25
    with pytest.raises(SystemExit):
        rates.common_gain([1.0], [1.0, 0.5])


def test_the_last_nets_are_averaged(tmp_path):
    for k in range(3):
        average.write_weights(tmp_path / f"{k}.bin", b"MLPW1", [("v.weight", np.full((2, 2), k * 3, "f4"))])
    got = rates.average_nets([tmp_path / f"{k}.bin" for k in range(3)], tmp_path / "nets/average/FRA.bin")
    assert np.allclose(dict(average.read_weights(got)[1])["v.weight"], 3)
