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

PLAN = json.loads((seeds.PLANS / "e50.json").read_text())
E53 = json.loads((seeds.PLANS / "e53.json").read_text())


def test_arms_never_share_a_cpu_and_every_arm_gets_every_block_equally():
    seen = {a: [] for a in PLAN["arms"]}
    for r in range(1, PLAN["rounds"] + 1):
        got = opponents.cpus(PLAN, r)
        used = [c for mine in got.values() for c in mine]
        assert len(set(used)) == len(used) == 15 and max(used) < 16
        for a, mine in got.items():
            seen[a].append(mine[0])
    assert all(sorted(x) == [0, 0, 5, 5, 10, 10] for x in seen.values())


def test_e53_uses_the_whole_machine_and_every_arm_gets_every_block_twice():
    seen = {a: [] for a in E53["arms"]}
    for r in range(1, E53["rounds"] + 1):
        got = opponents.cpus(E53, r)
        assert sorted(c for mine in got.values() for c in mine) == list(range(16))
        for a, mine in got.items():
            seen[a].append(mine[0])
    assert all(sorted(x) == [0, 0, 4, 4, 8, 8, 12, 12] for x in seen.values())


def test_e53_goes_on_from_e52_and_keeps_v20_unless_beaten():
    e52 = json.loads((seeds.PLANS / "e52.json").read_text())
    assert E53["start"]["iteration"] == e52["marks"][-1]
    assert all(E53[k] == e52[k] for k in ("engine", "simulator", "seed", "games", "snapshot_every", "target_sets"))
    assert E53["arms"][E53["baseline"]] == e52["partner"]
    g = lambda x: {"gain": x, "paired_se": 0.004}  # noqa: E731
    score = {"deep10": 0.47, "deep20": 0.46, "deep30": 0.48, "nodeep": 0.45}
    assert opponents.call(E53, score, {"deep10": g(0.01), "deep30": g(0.02), "nodeep": g(-0.01)}) == "deep30"
    assert opponents.call(E53, score, {a: g(0.008) for a in ("deep10", "deep30", "nodeep")}) == "deep20"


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


def test_late_snapshots(tmp_path):
    init, pool = tmp_path / "init", tmp_path / "arm"
    for folder, updates in ((init, range(1525, 2001, 25)), (pool, (2025, 2050))):
        folder.mkdir()
        for i in updates:
            (folder / f"snap-{i:06d}-w.npz").write_text("x")
    of = lambda *a: [(p.parent.name, p.name) for p in opponents.late(*a)]  # noqa: E731
    assert of([init, init], 2000, 25) == [("init", f"snap-{i:06d}") for i in (1925, 1950, 1975, 2000)]
    assert of([init, pool], 2050, 25) == [("init", "snap-001975"), ("init", "snap-002000"), ("arm", "snap-002025"),
                                          ("arm", "snap-002050")]
    (pool / "snap-002025-w.npz").unlink()
    with pytest.raises(SystemExit):
        opponents.late([init, pool], 2050, 25)
    assert len(opponents.late([init, pool], 2050, None)) == 4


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


@pytest.mark.parametrize("plan", [PLAN, E53], ids=["e50", "e53"])
def test_seeds(plan):
    assert plan["next_free_seed"] <= seeds.allocate(1)[0]
    others = [json.loads(p.read_text()) for p in seeds.PLANS.glob("*.json") if p.name != f"{plan['name'].lower()}.json"]
    assert all(plan["fresh"][0] not in seeds.plan_seeds(p) for p in others)
