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
import seeds  # noqa: E402
import soup  # noqa: E402

PLAN = json.loads((seeds.PLANS / "e58.json").read_text())
E56 = json.loads((seeds.PLANS / "e56.json").read_text())


def run(tmp_path, name, value, iteration, shift=0):
    """A run folder whose four snapshots hold value + 0, 1, 2, 3."""
    work = tmp_path / name
    (work / "pool").mkdir(parents=True)
    pool = []
    for k in range(4):
        snap = work / "pool" / f"snap-{iteration - iteration % 25 - 25 * (3 - k):06d}"
        average.write_weights(f"{snap}-FRA.bin", b"MLPW1", [("emb.weight", np.zeros((3, 2), "f4")), ("v.weight", np.full((2, 2), value + k, "f4"))])
        np.savez(f"{snap}-w.npz", w=np.arange(8, dtype="f4").reshape(4, 2) + value + k)
        Path(f"{snap}-HOB.bin").write_bytes(b"x")
        pool.append(str(snap))
    net = {"emb.table": torch.ones(3, 4), "emb.proj.weight": torch.zeros(2, 4), "v.weight": torch.zeros(2, 2)}
    opt = {"state": {0: {"step": torch.tensor(float(iteration)), "exp_avg": torch.full((2,), float(value))}}, "param_groups": [{"lr": 1e-4, "params": [0]}]}
    torch.save({"net": net, "ref": net, "opt": opt, "sizes": {}, "encoder": {}}, work / "ckpt.pt")
    (work / "state.json").write_text(json.dumps({"iteration": iteration, "seconds": 3600.0, "pool": pool, "sets": [{"name": "FRA"}], "kl": []}))
    return work


def test_only_the_arms_and_seeds_differ_from_e56():
    same = ("engine", "simulator", "deep", "train", "games", "snapshot_every", "actor_timeout_s", "pairs", "track")
    assert all(PLAN[k] == E56[k] for k in same)
    assert PLAN["fresh"][0] == E56["next_free_seed"] and PLAN["start"]["seed"] == E56["fresh"][0]
    assert set(PLAN["start"]["runs"]) == set(E56["arms"]) and PLAN["start"]["round"] == E56["rounds"]
    assert len(set(PLAN["seeds"])) == PLAN["arms"]["soup"]["copies"] and E56["seed"] not in PLAN["seeds"]
    assert PLAN["games"] % len(PLAN["train"]) == 0  # an even split without --shares


def test_merge_averages_the_runs_nets_and_optimizers(tmp_path):
    runs = [run(tmp_path, n, v, it) for n, v, it in (("a", 0, 1010), ("b", 3, 1049), ("c", 6, 1000))]
    soup.merge(runs, tmp_path / "m", "FRA", 25, 6)
    ckpt, state = torch.load(tmp_path / "m/ckpt.pt"), json.loads((tmp_path / "m/state.json").read_text())
    assert torch.allclose(ckpt["net"]["v.weight"], torch.full((2, 2), 4.5))  # runs 0, 3, 6 plus snapshots 0 to 3
    assert torch.allclose(ckpt["net"]["emb.proj.weight"], (torch.arange(8.0).reshape(4, 2) + 4.5).T)
    assert torch.equal(ckpt["net"]["emb.table"], torch.ones(3, 4)) and torch.equal(ckpt["ref"]["v.weight"], ckpt["net"]["v.weight"])
    assert ckpt["opt"]["state"][0]["exp_avg"].tolist() == [3.0, 3.0] and ckpt["opt"]["param_groups"][0]["lr"] == pytest.approx(1e-4)
    assert state["iteration"] == 1050 and state["seconds"] == 0
    assert len(state["pool"]) == 6 and [int(p[-6:]) for p in state["pool"]] == [975, 975, 1000, 1000, 1000, 1025]


def test_the_merged_net_is_the_scored_net(tmp_path):
    runs = [run(tmp_path, n, v, 1000) for n, v in (("a", 0), ("b", 3))]
    soup.merge(runs, tmp_path / "m", "FRA", 25, 20)
    net = torch.load(tmp_path / "m/ckpt.pt")["net"]
    table = np.ones((3, 4), "f4")
    scored = soup.fold([s for r in runs for s in soup.last_snaps(r, 25, False)], table, "FRA", tmp_path / "s.bin")
    got = dict(average.read_weights(scored)[1])
    assert np.allclose(got["emb.weight"], table @ net["emb.proj.weight"].numpy().T) and np.allclose(got["v.weight"], net["v.weight"])


def test_prune_keeps_the_same_number_of_another_run(tmp_path):
    a, b = run(tmp_path, "a", 0, 1000), run(tmp_path, "b", 0, 1000)
    soup.prune([a / "pool", b / "pool"], {str(a / "pool/snap-001000")}, "FRA")
    left = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.glob("*/pool/*-HOB.bin"))
    assert left == ["a/pool/snap-001000-HOB.bin"]
    assert len(list(tmp_path.glob("*/pool/*-FRA.bin"))) == 8


def test_a_run_is_not_begun_twice(tmp_path):
    start = run(tmp_path, "a", 0, 1000)
    soup.begin(start, tmp_path / "w")
    (tmp_path / "w/state.json").write_text("{}")
    soup.begin(start, tmp_path / "w")
    assert (tmp_path / "w/state.json").read_text() == "{}"
