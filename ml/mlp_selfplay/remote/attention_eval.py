"""Resumable E6 gameplay queue. Waits for Stage A; never trains or runs PPO.

Deploy beside attention.py, attention_results.py, attention_status.py and
ppo_stats.py in a separate directory. --detach escapes the Windows SSH job.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from attention import digest, process_tree_cpu, schedule, verified_attempt, write_json
from attention_results import PODS, deals, markdown, model_name, summarize, tasks, validate_report
from attention_status import snapshot


@contextmanager
def exclusive(path):
    with path.open("a+b") as handle:
        handle.write(b"0")
        handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def status(root, state, **extra):
    value = dict(updated_unix=time.time(), state=state, **extra)
    write_json(root / "status.json", value)
    print(json.dumps(value, allow_nan=False), flush=True)


def pin(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise RuntimeError(f"Frozen evaluation inputs changed: {path}")
    write_json(path, value)


def detach(root):
    if os.name != "nt":
        raise RuntimeError("--detach uses Windows breakaway flags")
    command = [sys.executable, "-u", str(Path(__file__).resolve()),
               *[a for a in sys.argv[1:] if a != "--detach"]]
    with (root / "evaluation.log").open("ab") as out, (root / "evaluation.err").open("ab") as err:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                creationflags=0x01000208)  # breakaway, detached, new process group
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.IsProcessInJob.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    in_job = ctypes.c_int()
    if not kernel.IsProcessInJob(ctypes.c_void_p(int(proc._handle)), None, ctypes.byref(in_job)) or in_job.value:
        proc.terminate()
        raise RuntimeError("Detached evaluator did not escape the SSH job")
    receipt = dict(pid=proc.pid, created_unix=time.time(), is_process_in_job=False,
                   command=command, note="No automatic restart after a crash or reboot")
    write_json(root / "launch.json", receipt)
    print(json.dumps(receipt), flush=True)


def invoke(command, cwd, log, root):
    started = last = time.monotonic()
    phase = log.stem
    with log.open("a", encoding="utf-8") as handle, subprocess.Popen(
            command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT) as proc:
        last_cpu = process_tree_cpu(proc.pid) if os.name == "nt" else {}
        status(root, "running", phase=phase, pid=proc.pid, command=command, elapsed_seconds=0)
        while True:
            try:
                code = proc.wait(timeout=15)
                break
            except subprocess.TimeoutExpired:
                now = time.monotonic()
                busy = process_tree_cpu(proc.pid) if os.name == "nt" else {}
                cores = sum(max(0, s - last_cpu.get(p, 0)) for p, s in busy.items()) / (now - last)
                status(root, "running", phase=phase, pid=proc.pid,
                       elapsed_seconds=now - started, cpu_cores=cores if os.name == "nt" else None)
                last, last_cpu = now, busy
    if code:
        raise subprocess.CalledProcessError(code, command)
    return time.monotonic() - started


def ready(study):
    """Cheap wait check; full artifact hashes are checked once training is idle."""
    for arm, seed in schedule():
        work = study / model_name(arm, seed)
        receipt = work / "trained.json"
        if not receipt.exists():
            return False
        done = json.loads(receipt.read_text())
        if not (work / done["attempt"] / "diagnosis.json").exists():
            return False
    return snapshot(study)["training"]["health"] == "complete"


def prepare(args):
    """Pin the plan and frozen actor now, before any future model completes."""
    root, study, repo, runs = args.work, args.study, args.repo, args.runs
    curated = repo / "docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json"
    training = repo / "docs/research/rsch37-fra-human-pod-2026-10-21/fra-pod-96.json"
    pack = repo / "etl/sim/sim_FRA.json.gz"
    identity = lambda deck: tuple(sorted(deck["main"]))
    curated_decks = json.loads(curated.read_text())
    excluded = {identity(d) for d in curated_decks}
    choices = [d for d in json.loads(training.read_text()) if identity(d) not in excluded]
    import hashlib
    choices.sort(key=lambda d: hashlib.sha256(json.dumps(identity(d)).encode()).hexdigest())
    pods = {"curated10": curated_decks, "training32": choices[:32]}
    for name, decks in pods.items():
        if len(decks) != PODS[name][0] or len({identity(d) for d in decks}) != len(decks):
            raise ValueError(f"Invalid or duplicate decks in {name}")
        pin(root / f"{name}.json", decks)
        left, right = PODS[name][1]
        if deals(name, left) & deals(name, right):
            raise ValueError("Evaluation seeds replay deals")
    held = runs / "e5/r4/data/imit-199.json"
    encoder = json.loads(held.read_text())["encoder"]
    frozen_engine = args.actor.parents[3] / "actor-repo"
    engine_head = subprocess.check_output(["git", "-C", str(frozen_engine), "rev-parse", "HEAD"], text=True).strip()
    if engine_head != "b5439949784d6ed3230b08dfe498a5ade3aa1f74":
        raise ValueError("Evaluation engine is not frozen E5/Deep18")
    sources = [Path(__file__).resolve(), *[Path(__file__).with_name(f) for f in
               ("attention.py", "attention_results.py", "attention_status.py", "ppo_stats.py")]]
    inputs = [args.actor, pack, curated, training, held, study / "manifest.json", study / "dataset.json",
              runs / "e5/r4/bc.pt", runs / "e5/r4/bc-ep6.bin", runs / "e5/r4/bc.jsonl",
              *sorted((study / "source").glob("*.py")), *sources,
              frozen_engine / "src-tauri/sim/examples/mlp_actor/net.rs"]
    study_inputs = json.loads((study / "manifest.json").read_text())["input_sha256"]
    for path in [pack, runs / "e5/r4/bc.pt", runs / "e5/r4/bc-ep6.bin", *sorted((study / "source").glob("*.py"))]:
        if study_inputs.get(str(path)) != digest(path):
            raise ValueError(f"Input differs from Stage A manifest: {path}")
    if json.loads((study / "dataset.json").read_text()).get(str(held)) != digest(held):
        raise ValueError("Holdout metadata differs from frozen corpus")
    manifest = dict(version="attention-evaluation-v1", source_engine=engine_head,
                    input_sha256={str(p): digest(p) for p in inputs},
                    pod_sha256={p: digest(root / f"{p}.json") for p in PODS},
                    plan=tasks(), pairs_per_deck_pair=1000, limit=1000, workers=8,
                    encoder=encoder, knowledge="format-pool-v1",
                    note="Exploratory frozen Deep18; no confirmation seeds, training, PPO or promotion")
    pin(root / "manifest.json", manifest)
    return manifest, pack


def models(args):
    result = {model_name("w4", 24): (args.runs / "e5/r4", args.work / "diagnosis/w4-seed-24.json")}
    for arm, seed in schedule():
        name = model_name(arm, seed)
        receipt = json.loads((args.study / name / "trained.json").read_text())
        if set(receipt["hashes"]) != {"bc.pt", "bc-ep6.bin", "bc.jsonl"}:
            raise ValueError("Incomplete completed-training hashes")
        if Path(receipt["attempt"]).name != receipt["attempt"]:
            raise ValueError("Invalid training attempt path")
        attempt = verified_attempt(args.study / name, 6)
        result[name] = (attempt, attempt / "diagnosis.json")
    return result


def evaluate_task(task, args, manifest, pack, policies, pack_checksum):
    root = args.work
    stem = root / "reports" / task["name"]
    done_path = Path(str(stem) + ".done.json")
    side = lambda name: f"mlp:{policies[name]}" if name in policies else name
    expected = dict(mode="eval", a=side(task["a"]), b=side(task["b"]),
                    encoder=manifest["encoder"], pack_checksum=pack_checksum)
    if done_path.exists():
        done = json.loads(done_path.read_text())
        report_path = root / done["report"]
        if done["task"] != task or digest(report_path) != done["sha256"]:
            raise ValueError(f"Completed report changed: {done_path}")
        stat = validate_report(json.loads(report_path.read_text()), expected)
        if done["statistics"] != stat:
            raise ValueError("Completed report statistics changed")
        return
    # An interrupted actor may leave partial JSON: preserve it and start a new attempt.
    index = 1
    while Path(f"{stem}-attempt-{index:03d}.json").exists() or Path(f"{stem}-attempt-{index:03d}.log").exists():
        index += 1
    out = Path(f"{stem}-attempt-{index:03d}")
    command = [str(args.actor), "eval", "--pack", str(pack), "--decks", str(root / f"{task['pod']}.json"),
               "--a", expected["a"], "--b", expected["b"], "--knowledge", "format-pool-v1",
               "--workers", "8", "--pairs", "1000", "--limit", "1000",
               "--seed", str(task["eval_seed"]), "--out", str(out)]
    elapsed = invoke(command, args.repo, Path(str(out) + ".log"), root)
    path = Path(str(out) + ".json")
    stat = validate_report(json.loads(path.read_text()), expected)
    write_json(done_path, dict(task=task, report=str(path.relative_to(root)), sha256=digest(path),
                              statistics=stat, process_wall_s=elapsed, command=command))


def execute(args):
    root = args.work
    manifest, pack = prepare(args)
    while not ready(args.study):
        if not args.wait:
            raise RuntimeError("Stage A is not complete; use --wait")
        status(root, "waiting-for-training", training=snapshot(args.study)["training"])
        time.sleep(60)
    status(root, "verifying-completed-models")
    # Once idle, recheck the pinned inputs before launching any games.
    for name, expected in manifest["input_sha256"].items():
        if digest(name) != expected:
            raise ValueError(f"Frozen input changed while waiting: {name}")
    source_models = models(args)
    weights = {name: {"weight_sha256": digest(attempt / "bc-ep6.bin"),
                      "checkpoint_sha256": digest(attempt / "bc.pt"),
                      "metrics_sha256": digest(attempt / "bc.jsonl")}
               for name, (attempt, _) in source_models.items()}
    pin(root / "models.json", weights)
    policies = {}
    for name, (attempt, _) in source_models.items():
        path = root / "policies" / f"{name}.bin"
        if not path.exists():
            shutil.copyfile(attempt / "bc-ep6.bin", path)
        if digest(path) != weights[name]["weight_sha256"]:
            raise ValueError(f"Frozen evaluation policy changed: {name}")
        policies[name] = path
    original, diagnosis_path = source_models[model_name("w4", 24)]
    if not diagnosis_path.exists():
        index = 1
        while (root / f"diagnosis/original-w4-attempt-{index:03d}.log").exists():
            index += 1
        prefix = root / f"diagnosis/original-w4-attempt-{index:03d}"
        command = [sys.executable, "-u", str(args.study / "source/diagnose.py"), "--pt", str(original / "bc.pt"),
                   "--data", str(args.runs / "e5/r4/data"), "--holdout", "imit-199", "--threads", "3", "--device", "cpu",
                   "--extra-data", ",".join(str(args.runs / p) for p in ("e1/data", "e4/r1/data", "e4/r2/data", "e4/r3/data")),
                   "--out", str(prefix.with_suffix(".json"))]
        invoke(command, args.repo, prefix.with_suffix(".log"), root)
        write_json(diagnosis_path, json.loads(prefix.with_suffix(".json").read_text()))
    diagnoses = {name: json.loads(path.read_text()) for name, (_, path) in source_models.items()}
    pin(root / "diagnoses.json", diagnoses)
    # Query the actual frozen pack checksum and encoding from this actor.
    out = root / "encoder"
    invoke([str(args.actor), "encoder", "--pack", str(pack), "--decks", str(root / "curated10.json"),
            "--out", str(out)], args.repo, root / "encoder.log", root)
    encoder = json.loads(out.with_suffix(".json").read_text())
    if encoder["encoder"] != manifest["encoder"]:
        raise ValueError("Actor encoder differs from training")
    for task in manifest["plan"]:
        if shutil.disk_usage(root).free < 80 * 1024**3:
            raise RuntimeError("Less than 80 GiB free")
        evaluate_task(task, args, manifest, pack, policies, encoder["pack_checksum"])
        report = summarize(root, manifest["plan"], diagnoses)
        write_json(root / "summary.json", report)
        (root / "RESULT.md").write_text(markdown(report), encoding="utf-8")
    status(root, "complete", reports=len(manifest["plan"]))


def main():
    base = Path(r"C:\Users\simwork\work")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--study", type=Path, default=base / "attention-e6-v2")
    parser.add_argument("--repo", type=Path, default=base / "DeckLogic")
    parser.add_argument("--runs", type=Path, default=base / "runs")
    parser.add_argument("--actor", type=Path, default=base / "attention-e6/target/sim-dev/examples/mlp_actor.exe")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    for key in ("work", "study", "repo", "runs", "actor"):
        setattr(args, key, getattr(args, key).resolve())
    root = args.work
    root.mkdir(exist_ok=True, parents=True)
    if args.detach:
        detach(root)
        return
    with exclusive(root / "evaluation.lock"):
        try:
            if os.name == "nt":
                kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel.GetCurrentProcess.restype = ctypes.c_void_p
                kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
                if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
                    raise ctypes.WinError(ctypes.get_last_error())
            for name in ("reports", "policies", "diagnosis"):
                (root / name).mkdir(exist_ok=True)
            execute(args)
        except Exception:
            status(root, "failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
