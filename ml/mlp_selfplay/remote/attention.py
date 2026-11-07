"""E6 stage A: frozen E5-r4 corpus, one learner, paired architecture seeds.

Deploy beside source/{bc,net,learn,shard,diagnose,compatibility}.py on the Windows worker.
Rerun to resume completed runs; interrupted training restarts in a new attempt.
Does not launch PPO, collect data, change the actor or promote a policy.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ARMS = {"a1": {"emb": 64, "obj": 64, "trunk": 512, "head": 256, "attn": 1, "heads": 4},
        "n64": {"emb": 64, "obj": 64, "trunk": 512, "head": 256, "attn": 0, "heads": 4},
        "w4": {"emb": 64, "obj": 128, "trunk": 512, "head": 256, "attn": 0, "heads": 4}}


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def schedule(seeds=(24, 41)):
    # w4/24 is the frozen original r4, not another fresh training run.
    return [(arm, seed) for seed in seeds for arm in ARMS if (arm, seed) != ("w4", 24)]


def verified_attempt(root, epochs):
    done = root / "trained.json"
    if not done.exists():
        return None
    receipt = json.loads(done.read_text())
    attempt = root / receipt["attempt"]
    for name, expected in receipt["hashes"].items():
        if digest(attempt / name) != expected:
            raise RuntimeError(f"Completed training changed: {attempt / name}")
    rows = [json.loads(line) for line in (attempt / "bc.jsonl").read_text().splitlines()]
    if [r["epoch"] for r in rows] != list(range(1, epochs + 1)):
        raise RuntimeError("Incomplete successful training receipt")
    return attempt


class ProcessEntry(ctypes.Structure):
    _fields_ = [("size", ctypes.c_ulong), ("usage", ctypes.c_ulong),
        ("pid", ctypes.c_ulong), ("heap", ctypes.c_size_t), ("module", ctypes.c_ulong),
        ("threads", ctypes.c_ulong), ("parent", ctypes.c_ulong),
        ("priority", ctypes.c_long), ("flags", ctypes.c_ulong), ("exe", ctypes.c_wchar * 260)]


def process_tree_cpu(pid):
    """Cumulative seconds by live PID, including Windows venv redirector children.

    Toolhelp works without WMI/admin rights. Exited children between samples
    are not observable, so this is a lower bound for short-lived subprocesses.
    """
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = [ctypes.c_ulong, ctypes.c_ulong]
    kernel.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    kernel.Process32FirstW.argtypes = kernel.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessEntry)]
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetProcessTimes.argtypes = [ctypes.c_void_p] * 5
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
    if snapshot == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    parents = {}
    try:
        entry = ProcessEntry()
        entry.size = ctypes.sizeof(entry)
        more = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            parents[entry.pid] = entry.parent
            more = kernel.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)
    selected = {pid}
    while True:
        children = {p for p, parent in parents.items() if parent in selected} - selected
        if not children:
            break
        selected.update(children)
    result = {}
    for child in selected:
        handle = kernel.OpenProcess(0x1000, False, child)
        if not handle:  # process can exit between snapshot and OpenProcess
            continue
        try:
            values = [ctypes.c_ulonglong() for _ in range(4)]
            if kernel.GetProcessTimes(handle, *(ctypes.byref(v) for v in values)):
                result[child] = (values[2].value + values[3].value) / 1e7
        finally:
            kernel.CloseHandle(handle)
    return result


def monitor(command, cwd, log, phase):
    print(json.dumps({"phase": phase, "command": command}), flush=True)
    with log.open("a", encoding="utf-8") as handle, subprocess.Popen(
            command, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT) as proc:
        started = last = time.monotonic()
        last_cpu = process_tree_cpu(proc.pid)
        while True:
            try:
                code = proc.wait(timeout=15)
                break
            except subprocess.TimeoutExpired:
                now, busy = time.monotonic(), process_tree_cpu(proc.pid)
                cores = sum(max(0, seconds - last_cpu.get(pid, 0)) for pid, seconds in busy.items()) / (now - last)
                try:
                    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
                    gpu_reading, gpu_ok = gpu.stdout.strip(), gpu.returncode == 0
                except (OSError, subprocess.TimeoutExpired) as error:
                    gpu_reading, gpu_ok = str(error), False
                print(json.dumps({"version": "experiment-progress-v1", "phase": phase,
                    "elapsed_seconds": now - started, "log": str(log),
                    "utilisation": {"learner_threads": 3, "cores_in_use": cores,
                        "cpu_scope": "live-process-tree", "processes_observed": len(busy),
                        "gpu_percent_usedMiB_totalMiB": gpu_reading, "gpu_query_ok": gpu_ok}}), flush=True)
                last, last_cpu = now, busy
    if code:
        raise subprocess.CalledProcessError(code, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(r"C:\Users\simwork\work\DeckLogic"))
    parser.add_argument("--runs", type=Path, default=Path(r"C:\Users\simwork\work\runs"))
    parser.add_argument("--work", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if os.name != "nt":
        raise SystemExit("The resource monitor requires Windows")
    root, repo, runs = args.work.resolve(), args.repo.resolve(), args.runs.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = root / "source"
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
        raise ctypes.WinError(ctypes.get_last_error())
    import msvcrt
    with (root / "driver.lock").open("a+b") as lock:
        lock.write(b"0")
        lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        execute(root, repo, runs, source)


def execute(root, repo, runs, source):
    actor = repo / "target/release/examples/mlp_actor.exe"
    pack = repo / "etl/sim/sim_FRA.json.gz"
    decks = repo / "docs/research/rsch37-fra-human-pod-2026-10-21/fra-pod-96.json"
    features = runs / "cardfeat/fra.npz"
    data = runs / "e5/r4/data"
    extras = [runs / p for p in ("e1/data", "e4/r1/data", "e4/r2/data", "e4/r3/data")]
    directories = [data, *extras]
    counts = [200, 400, 200, 200, 200]
    files = [actor, pack, decks, features, runs / "e5/r4/bc.pt", runs / "e5/r4/bc-ep6.bin",
             Path(__file__).resolve(), *sorted(source.glob("*.py"))]
    encoder, dataset, last = None, {}, time.monotonic()
    for directory, expected in zip(directories, counts, strict=True):
        names = sorted(directory.glob("imit-*.json"))
        if [p.stem for p in names] != [f"imit-{i:03d}" for i in range(expected)]:
            raise RuntimeError(f"Expected exactly {expected} contiguous shards: {directory}")
        for path in names:
            meta = json.loads(path.read_text())
            if encoder is None:
                encoder = meta["encoder"]
            if meta["encoder"] != encoder or meta.get("teacher") != "deep-format-v18":
                raise RuntimeError(f"Inconsistent encoder/teacher: {path}")
            if any(meta["totals"].get(k, 0) for k in ("invalid", "errors", "internal")):
                raise RuntimeError(f"Invalid source shard: {path}")
            for item in (path, path.with_suffix(".bin")):
                dataset[str(item)] = digest(item)
            if time.monotonic() - last > 15:
                print(json.dumps({"version": "experiment-progress-v1", "phase": "hash-corpus",
                    "files_hashed": len(dataset), "files_total": 2400,
                    "cpu_seconds": time.process_time()}), flush=True)
                last = time.monotonic()
    dataset_hash = hashlib.sha256(json.dumps(dataset, sort_keys=True).encode()).hexdigest()
    manifest = {"experiment": "E6-object-attention-v1", "arms": ARMS, "seeds": [24, 41],
        "schedule": schedule(), "epochs": 6, "minibatch": 2048, "threads": 3,
        "lr": 0.001, "delta_decay": 1.0, "training_shards": 1199, "training_games": 599500,
        "holdout": str(data / "imit-199"), "extra_data": [str(p) for p in extras],
        "input_sha256": {str(p): digest(p) for p in files}, "dataset_sha256": dataset_hash,
        "python": sys.version, "note": "w4 seed 24 is original frozen E5 r4; no PPO auto-launch"}
    receipt = root / "manifest.json"
    if receipt.exists() and json.loads(receipt.read_text()) != json.loads(json.dumps(manifest)):
        raise RuntimeError("Experiment inputs changed; use a new work directory")
    write_json(receipt, manifest)
    write_json(root / "dataset.json", dataset)
    print("MANIFEST READY " + dataset_hash, flush=True)
    for arm, seed in schedule():
        if shutil.disk_usage(root).free < 80 * 1024**3:
            raise RuntimeError("Less than 80 GiB free")
        work = root / f"{arm}-seed-{seed}"
        work.mkdir(exist_ok=True)
        attempt = verified_attempt(work, 6)
        if attempt is None:
            index = 1
            while (work / f"attempt-{index:03d}").exists():
                index += 1
            attempt = work / f"attempt-{index:03d}"
            attempt.mkdir()
            command = [sys.executable, "-u", str(source / "bc.py"), "--actor", str(actor),
                "--pack", str(pack), "--decks", str(decks), "--data", str(data), "--work", str(attempt),
                "--extra-data", ",".join(map(str, extras)), "--teacher", "deep-format-v18",
                "--games", "100000", "--per-shard", "500", "--epochs", "6", "--seed", str(seed),
                "--card-features", str(features), "--delta-decay", "1.0", "--device", "cuda",
                "--threads", "3", "--workers", "8"]
            for key, value in ARMS[arm].items():
                command += [f"--{key}", str(value)]
            monitor(command, repo, attempt / "train.log", f"train-{arm}-seed-{seed}")
            rows = [json.loads(line) for line in (attempt / "bc.jsonl").read_text().splitlines()]
            if [r["epoch"] for r in rows] != list(range(1, 7)):
                raise RuntimeError(f"Incomplete training: {attempt}")
            write_json(work / "trained.json", {"attempt": attempt.name,
                "hashes": {name: digest(attempt / name) for name in ("bc.pt", "bc-ep6.bin", "bc.jsonl")}})
        if not (attempt / "diagnosis.json").exists():
            monitor([sys.executable, "-u", str(source / "diagnose.py"), "--pt", str(attempt / "bc.pt"),
                "--data", str(data), "--holdout", "imit-199", "--device", "cuda", "--threads", "3",
                "--extra-data", ",".join(map(str, extras)),
                "--out", str(attempt / "diagnosis.json")], repo, attempt / "diagnose.log", f"diagnose-{arm}-{seed}")
        print(f"ARM DONE {arm} seed={seed} path={attempt}", flush=True)
    print("ATTENTION STAGE A DONE", flush=True)


if __name__ == "__main__":
    main()
