import json
from pathlib import Path
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import opponents  # noqa: E402
import seeds  # noqa: E402
import train_multi  # noqa: E402

PLAN = json.loads(opponents.PLAN.read_text())


def test_every_arm_gets_every_round_and_each_goes_first():
    got = opponents.turns(list(PLAN["arms"]), PLAN["rounds"])
    assert sorted(got) == sorted((r, a) for r in range(1, PLAN["rounds"] + 1) for a in PLAN["arms"])
    assert [a for r, a in got][::3] == ["deep67", "deep20", "nodeep"] * (PLAN["rounds"] // 3)
    assert PLAN["rounds"] % PLAN["track_every"] == 0 and PLAN["rounds"] * PLAN["round_hours"] == pytest.approx(6)
    assert [r for r, _ in got] == sorted(r for r, _ in got)


def test_call():
    g = lambda x, se=0.004: {"gain": x, "paired_se": se}  # noqa: E731
    score = {"deep67": 0.43, "deep20": 0.45, "nodeep": 0.46}
    assert opponents.call(PLAN, score, {"deep20": g(0.02), "nodeep": g(0.03)}) == "nodeep"
    assert opponents.call(PLAN, score, {"deep20": g(0.02), "nodeep": g(0.03, 0.02)}) == "deep20"
    assert opponents.call(PLAN, score, {"deep20": g(0.008), "nodeep": g(-0.1)}) == "deep67"


def test_mean_gain():
    got = opponents.mean_gain([{"gain": 0.01, "paired_se": 0.006}, {"gain": 0.03, "paired_se": 0.008}])
    assert got["gain"] == pytest.approx(0.02) and got["paired_se"] == pytest.approx(0.005)


def test_prune_keeps_the_pool_and_what_refolds_the_rest(tmp_path):
    for snap in ("snap-000025", "snap-000050"):
        for end in ("FRA.bin", "HOB.bin", "w.npz"):
            (tmp_path / f"{snap}-{end}").write_text("x")
    opponents.prune(tmp_path, {"snap-000050"}, "FRA")
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "snap-000025-FRA.bin", "snap-000025-w.npz", "snap-000050-FRA.bin", "snap-000050-HOB.bin", "snap-000050-w.npz"]


def test_retable_refuses_other_columns():
    state = {"emb.table": torch.zeros(3, 5), "x": 1}
    assert opponents.retable(state, torch.ones(4, 5))["emb.table"].shape == (4, 5)
    with pytest.raises(SystemExit):
        opponents.retable(state, torch.ones(4, 6))


def test_card_rows_once_is_the_same_function():
    torch.manual_seed(0)
    emb = train_multi.FeatureEmbedding(np.random.default_rng(0).random((40, 7)), 5)
    idx = torch.randint(0, 40, (300,))
    once = emb(idx)
    once.square().sum().backward()
    got, emb.proj.weight.grad = emb.proj.weight.grad.clone(), None
    each = emb.proj(emb.table[idx])
    each.square().sum().backward()
    assert torch.allclose(once, each, atol=1e-6) and torch.allclose(got, emb.proj.weight.grad, rtol=1e-4)


def test_seeds():
    assert PLAN["next_free_seed"] == seeds.allocate(1)[0]
    others = [json.loads(p.read_text()) for p in seeds.PLANS.glob("*.json") if p.name != "e50.json"]
    assert all(PLAN["fresh"][0] not in seeds.plan_seeds(p) for p in others)
