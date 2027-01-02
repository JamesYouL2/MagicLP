"""zero.py (E60): what has to hold for a run that is left alone for days."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import average  # noqa: E402
import learn  # noqa: E402
import seeds  # noqa: E402
import zero  # noqa: E402

PLAN = json.loads((seeds.PLANS / "e60.json").read_text())


def test_the_arms_differ_only_in_the_new_term():
    assert PLAN["arms"] == {"base": {}, "z001": {"uniform_coef": 0.001}, "z003": {"uniform_coef": 0.003}}
    assert PLAN["baseline"] == "base" and learn.Config().uniform_coef == 0
    assert PLAN["rounds"] % PLAN["track_every"] == 0  # the last nets are made in a tracked round
    assert PLAN["round_hours"] == 1 and 3 * PLAN["cpus_each"] == 12


def test_e63_changes_only_the_passes_and_the_rate():
    plan = json.loads((seeds.PLANS / "e63.json").read_text())
    assert learn.Config().epochs == 2
    assert {a: zero.knobs(plan, a) for a in plan["arms"]} == {
        "base": {"lr_max": 1e-4}, "once": {"lr_max": 1e-4, "epochs": 1}, "once2x": {"lr_max": 2e-4, "epochs": 1}}
    same = set(PLAN) - {"name", "title", "arms", "start", "notes", "fresh", "next_free_seed"}
    assert {k: plan[k] for k in same} == {k: PLAN[k] for k in same}
    with pytest.raises(SystemExit, match="can only set"):
        zero.knobs({**plan, "arms": {"x": {"epoch": 1}}}, "x")


def test_only_a_clear_win_over_the_older_net_goes_on_to_deep():
    assert zero.beats({"score": 0.505, "paired_se": 0.002})
    assert not zero.beats({"score": 0.503, "paired_se": 0.002}) and not zero.beats({"score": 0.49, "paired_se": 0.001})
    gate = json.loads((seeds.PLANS / "e63.json").read_text())["gate"]
    assert gate["name"] == "MagicLP-9" and gate["nets"] == PLAN["start"]["nets"] and "gate" not in PLAN


def folder(work: Path, snaps=(100, 125)) -> Path:
    (work / "pool").mkdir(parents=True)
    torch.save({"net": {}}, work / "ckpt.pt")
    (work / "state.json").write_text(json.dumps({"iteration": snaps[-1], "pool": [str(work / f"pool/snap-{n:06d}") for n in snaps]}))
    for n in snaps:
        for tail in ("-FRA.bin", "-HOB.bin", "-w.npz"):
            (work / f"pool/snap-{n:06d}{tail}").write_text("x")
    (work / "latest-FRA.bin").write_text("x")
    (work / "metrics.jsonl").write_text("{}\n")
    return work


def test_finished_hours_keep_only_logs_and_opponents_in_use(tmp_path):
    work, start = folder(tmp_path / "base-r1-1"), folder(tmp_path / "start")
    zero.tidy([work], {str(work / "pool/snap-000125")})
    assert sorted(p.name for p in work.rglob("*") if p.is_file()) == [
        "metrics.jsonl", "snap-000125-FRA.bin", "snap-000125-HOB.bin", "snap-000125-w.npz", "state.json"]
    assert (start / "ckpt.pt").exists() and len(list((start / "pool").iterdir())) == 6
    zero.tidy([work], {str(work / "pool/snap-000125")})  # again after a restart


@pytest.mark.parametrize("broken", ["ckpt.pt", "state.json", None])
def test_an_hour_cut_off_goes_on_or_starts_again(tmp_path, broken):
    start, work = folder(tmp_path / "start"), folder(tmp_path / "base-r1-1", (150, 175))
    if broken:
        data = (work / broken).read_bytes()
        (work / broken).write_bytes(data[: len(data) // 2])
    zero.recover(start, work)
    assert json.loads((work / "state.json").read_text())["iteration"] == (125 if broken else 175)
    assert (work / "metrics.jsonl").exists() is (broken is None)
    torch.load(work / "ckpt.pt")


def test_training_stops_before_the_disk_is_full(tmp_path, monkeypatch):
    monkeypatch.setattr(zero.shutil, "disk_usage", lambda p: SimpleNamespace(free=11 * 2**30))
    with pytest.raises(SystemExit, match="11.0 GB"):
        zero.check_disk(tmp_path, 12)
    zero.check_disk(tmp_path, 10)


def test_the_cpu_share_can_be_changed_while_it_runs(tmp_path, monkeypatch):
    held = []
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: held.append(len(cpus)), raising=False)
    assert zero.room(PLAN, tmp_path) == 4
    (tmp_path / "cpus_each").write_text("2\n")
    assert zero.room(PLAN, tmp_path) == 2 and held == [12, 6]
    (tmp_path / "cpus_each").write_text("6")
    with pytest.raises(SystemExit):
        zero.room(PLAN, tmp_path)


def parts(runs: Path, nets: float) -> dict:
    for k in range(3):
        run = runs / f"p{k}"
        (run / "pool").mkdir(parents=True)
        v, p = torch.full((2, 2), float(k)), torch.nn.Parameter(torch.zeros(2, 2))
        opt = torch.optim.Adam([p], lr=1e-5 * (k + 1))
        p.grad = v
        opt.step()
        snaps = [str(run / f"pool/snap-{100 * k + n:06d}") for n in range(1, 5)]
        for s in snaps:
            for tail in ("-FRA.bin", "-w.npz"):
                Path(s + tail).write_text(s)
        torch.save({"net": {"v.weight": v, "emb.table": torch.zeros(3, 2)}, "ref": {}, "opt": opt.state_dict()}, run / "ckpt.pt")
        (run / "state.json").write_text(json.dumps({"iteration": 100 * k + 4, "pool": snaps, "seconds": 9, "sets": [{"name": "FRA", "pack": "old"}]}))
    (runs / "nets").mkdir()
    average.write_weights(runs / "nets/FRA.bin", b"MLPW1", [("v.weight", np.full((2, 2), nets, "f4"))])
    return {"start": {"name": "M", "nets": "nets", "parts": ["p0", "p1", "p2"]}, "home": "FRA", "train": {"FRA": {}}, "pool_max": 5, "lr_max": 1e-4}


def test_the_start_is_the_released_net_with_everyones_opponents(tmp_path):
    plan, start, table = parts(tmp_path, 1.0), tmp_path / "out/start", np.ones((3, 2), "f4")
    zero.prepare_start(plan, tmp_path, start, table, {"FRA": "new"})
    ckpt, state = torch.load(start / "ckpt.pt"), json.loads((start / "state.json").read_text())
    assert ckpt["net"]["v.weight"].tolist() == [[1, 1], [1, 1]] and ckpt["net"]["emb.table"].sum() == 6
    assert ckpt["opt"]["param_groups"][0]["lr"] == 1e-4
    assert (state["iteration"], state["seconds"], state["sets"][0]["pack"]) == (204, 0, "new")
    assert [Path(p).name for p in state["pool"]] == ["snap-000004", "snap-000103", "snap-000104", "snap-000203", "snap-000204"]
    for p in state["pool"]:
        assert Path(p + "-FRA.bin").stat().st_nlink == 2 and Path(p + "-w.npz").exists()


def test_parts_that_are_not_the_released_net_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="do not average"):
        zero.prepare_start(parts(tmp_path, 1.1), tmp_path, tmp_path / "out/start", np.ones((3, 2), "f4"), {"FRA": "new"})


def test_every_arm_trains_with_what_the_earlier_run_chose(tmp_path):
    plan = {**PLAN, "arms": {"base": {}, "x": {"refresh_every": 100}},
            "adopt": {"run": "e63", "arms": {"base": {}, "once2x": {"epochs": 1, "lr_max": 2e-4}}}}
    (tmp_path / "e63").mkdir()
    (tmp_path / "e63/summary.json").write_text("{}")
    with pytest.raises(SystemExit, match="not made its call"):
        zero.adopt(plan, tmp_path)
    for chosen, want in (("base", {"lr_max": 1e-4}), ("once2x", {"lr_max": 2e-4, "epochs": 1})):
        (tmp_path / "e63/summary.json").write_text(json.dumps({"call": chosen}))
        p = zero.adopt(plan, tmp_path)
        assert zero.knobs(p, "base") == want and zero.knobs(p, "x") == {**want, "refresh_every": 100}
    assert zero.adopt(PLAN, tmp_path) is PLAN


def test_e64_changes_only_how_the_win_predictor_is_taught():
    e63, plan = (json.loads((seeds.PLANS / f"{n}.json").read_text()) for n in ("e63", "e64"))
    often = {"refresh_every": 200, "refresh_games": 5600}
    assert plan["arms"] == {"base": {}, "refresh": often, "refresh_low": {**often, "value_coef": 0.05}}
    assert learn.Config().value_coef == 0.5
    assert plan["adopt"]["arms"] == e63["arms"] and plan["start"]["parts"] == [f"e63/{a}-r{e63['rounds']}" for a in e63["arms"]]
    same = set(e63) - {"name", "title", "arms", "start", "notes", "fresh", "next_free_seed", "simulator", "engine", "gate"}
    assert {k: plan[k] for k in same} == {k: e63[k] for k in same}
    assert plan["gate"] == {**e63["gate"], "seed": plan["fresh"][0]} and plan["fresh"][0] == e63["next_free_seed"]


def test_the_report_shows_the_win_predictors_error(tmp_path):
    plan = json.loads((seeds.PLANS / "e64.json").read_text())
    row = {"updates": 200, "hours": 1.0, "cpus": 4, "decisions": 9, "kl": 0.003, "entropy": 0.27, "kl_uniform": 2.0, "hung": 0,
           "faults": 0, "alarms": [], "brier": 0.155}
    runs = {f"1:{a}-{i}": {**row, "refreshes": n, "value_error": [0.142, 0.1407] if n else []}
            for a, n in (("base", 0), ("refresh", 2)) for i in (1, 2, 3)}
    summary = {"done": ["1:base", "1:refresh"], "runs": runs, "track": {}, "reports": {}, "total": {}, "gain": {}}
    zero.write_result(tmp_path, plan, summary)
    text = (tmp_path / "RESULT.md").read_text()
    assert "| 1 | refresh | 0.1550 | 6 | 0.1420 | 0.1407 |" in text and "| 1 | base | 0.1550 | 0 |  |  |" in text
    zero.write_result(tmp_path, plan, {**summary, "runs": {}, "done": []})  # as at the start of the run


def test_e65_changes_only_the_block_inputs():
    e64, plan = (json.loads((seeds.PLANS / f"{n}.json").read_text()) for n in ("e64", "e65"))
    assert plan["arms"] == {"base": {"hide_blocks": 1}, "blocks": {}}
    same = set(e64) - {"name", "title", "arms", "start", "notes", "fresh", "next_free_seed", "gate"}
    assert {k: plan[k] for k in same} == {k: e64[k] for k in same}
    assert {k: v for k, v in plan["start"].items() if k != "columns"} == e64["start"]
    assert plan["gate"] == {**e64["gate"], "seed": plan["fresh"][0]} and plan["fresh"][0] == e64["next_free_seed"]
    columns = np.array(json.loads((zero.HERE / plan["start"]["columns"]).read_text())["weights"])
    assert columns.shape[1] == 11 and np.isfinite(columns).all() and (abs(columns).max(axis=0) > 0.01).all()


def test_e66_changes_only_the_mana_and_block_inputs():
    e65, plan = (json.loads((seeds.PLANS / f"{n}.json").read_text()) for n in ("e65", "e66"))
    assert plan["arms"] == {"base": {"hide_blocks": 1, "hide_mana": 1}, "mana": {"hide_blocks": 1}, "both": {}}
    same = set(e65) - {"name", "title", "arms", "start", "notes", "fresh", "next_free_seed", "gate", "simulator", "engine"}
    assert {k: plan[k] for k in same} == {k: e65[k] for k in same}
    assert {**plan["start"], "columns": e65["start"]["columns"]} == e65["start"]
    assert plan["gate"] == {**e65["gate"], "seed": plan["fresh"][0]} and plan["fresh"][0] == e65["next_free_seed"]
    columns = json.loads((zero.HERE / plan["start"]["columns"]).read_text())["weights"]
    assert {k: np.array(v).shape for k, v in columns.items()} == {"a_args.weight": (256, 23), "tr1.weight": (512, 34)}
    assert all(np.isfinite(v).all() for v in columns.values())
    blocks = json.loads((zero.HERE / e65["start"]["columns"]).read_text())["weights"]
    assert np.allclose(np.array(columns["a_args.weight"])[:, :11], blocks, atol=1e-5)
