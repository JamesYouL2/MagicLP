"""Resumable plain-Deep w4 control. Standard library only; invokes bc.py/actor.

Run with the training venv's Python. Interrupted collection keeps completed
shards; interrupted training restarts that seed in a new attempt directory
(bc.py does not save optimizer/RNG state). Successful training/evals are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def invoke(command: list[str], cwd: Path, log: Path) -> None:
    print(subprocess.list2cmdline(command), flush=True)
    with log.open("a", encoding="utf-8") as handle:
        subprocess.run(command, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT, check=True)


def collect(actor: Path, repo: Path, pack: Path, decks: Path, data: Path,
            games: int, workers: int, log: Path) -> None:
    for index in range(games // 500):
        out = data / f"imit-{index:03d}"
        receipt, binary = out.with_suffix(".json"), out.with_suffix(".bin")
        if receipt.exists():
            meta = json.loads(receipt.read_text())
            if (not binary.is_file() or binary.stat().st_size == 0
                    or meta.get("mode") != "imitate"
                    or meta.get("teacher") != "deep-format-v18" or meta.get("student")):
                raise ValueError(f"Invalid completed shard: {out}")
            continue
        if shutil.disk_usage(data).free < 80 * 1024**3:
            raise RuntimeError("Less than 80 GiB free; collection stopped")
        # The actor truncates an incomplete .bin; .json is written only on success.
        invoke([str(actor), "imitate", "--pack", str(pack), "--decks", str(decks),
                "--teacher", "deep-format-v18", "--knowledge", "format-pool-v1",
                "--games", "500", "--seed", "1", "--first-id", str(index * 500),
                "--workers", str(workers), "--out", str(out)], repo, log)
        if not receipt.is_file() or not binary.is_file():
            raise RuntimeError(f"Actor did not complete {out}")


def train(py: Path, repo: Path, actor: Path, pack: Path, decks: Path, features: Path,
          top: Path, games: int, seed: int, workers: int, threads: int) -> Path:
    root = top / f"seed-{seed}"
    root.mkdir(exist_ok=True)
    done = root / "trained.json"
    if done.exists():
        record = json.loads(done.read_text())
        attempt = root / record["attempt"]
        for name, expected in record["hashes"].items():
            if digest(attempt / name) != expected:
                raise ValueError(f"Completed training artifact changed: {attempt / name}")
        return attempt
    index = 1
    while (root / f"attempt-{index:03d}").exists():
        index += 1
    attempt = root / f"attempt-{index:03d}"
    attempt.mkdir()
    invoke([str(py), "-u", "ml/mlp_selfplay/bc.py", "--actor", str(actor),
            "--pack", str(pack), "--decks", str(decks), "--work", str(attempt),
            "--data", str(top / "data"), "--teacher", "deep-format-v18",
            "--games", str(games), "--per-shard", "500", "--epochs", "6",
            "--seed", str(seed), "--card-features", str(features), "--delta-decay", "1.0",
            "--emb", "64", "--obj", "128", "--trunk", "512", "--head", "256",
            "--workers", str(workers), "--threads", str(threads), "--device", "cuda"],
           repo, attempt / "train.log")
    rows = [json.loads(line) for line in (attempt / "bc.jsonl").read_text().splitlines()]
    if [row["epoch"] for row in rows] != list(range(1, 7)):
        raise RuntimeError(f"Incomplete training metrics in {attempt}")
    write_json(done, {"attempt": attempt.name,
                      "hashes": {name: digest(attempt / name)
                                 for name in ("bc.pt", "bc-ep6.bin", "bc.jsonl")}})
    return attempt


def evaluate(actor: Path, repo: Path, pack: Path, decks: Path, net: Path,
             root: Path, workers: int) -> list[dict]:
    results = []
    for opponent in ("deep-format-v18", "quick-blind-v10"):
        for seed in (9001, 9002):
            out = root / f"{opponent}-{seed}"
            receipt = out.with_suffix(".json")
            if not receipt.exists():
                invoke([str(actor), "eval", "--pack", str(pack), "--decks", str(decks),
                        "--a", f"mlp:{net}", "--b", opponent, "--knowledge", "format-pool-v1",
                        "--pairs", "1000", "--limit", "1000", "--seed", str(seed),
                        "--workers", str(workers), "--out", str(out)], repo, root / "eval.log")
            result = json.loads(receipt.read_text())
            results.append({"opponent": opponent, "eval_seed": seed,
                            "score": result["score"], "paired_se": result["paired_se"]})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--runs", type=Path, default=Path(r"C:\Users\simwork\work\runs"))
    parser.add_argument("--work", type=Path, help="new run directory (default RUNS/plain-w4-400k)")
    parser.add_argument("--games", type=int, default=400000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.games < 1000 or args.games % 500 or not 1 <= args.workers <= 12 or not 1 <= args.threads <= 3:
        parser.error("games must be a multiple of 500 >= 1000; workers 1..12; threads 1..3")
    repo, runs = args.repo.resolve(), args.runs.resolve()
    if os.name == "nt":
        import ctypes
        if not ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000):
            raise ctypes.WinError()
    top = (args.work or runs / f"plain-w4-{args.games // 1000}k").resolve()
    top.mkdir(parents=True, exist_ok=True)
    # OS lock releases after a crash; a stale lock file does not block resumption.
    with (top / "driver.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            if lock.read(1) == b"":
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        actor = repo / "target/release/examples/mlp_actor.exe"
        pack = repo / "etl/sim/sim_FRA.json.gz"
        decks = repo / "docs/research/rsch37-fra-human-pod-2026-10-21/fra-pod-96.json"
        eval_decks = repo / "docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json"
        features = runs / "cardfeat/fra.npz"
        inputs = [actor, pack, decks, eval_decks, features, Path(__file__).resolve(), Path(sys.executable)]
        inputs += sorted((repo / "ml/mlp_selfplay").glob("*.py"))
        manifest = {"games": args.games, "collection_seed": 1, "training_seeds": [1, 2],
                    "workers": args.workers, "threads": args.threads,
                    "inputs": {str(path): digest(path) for path in inputs}}
        frozen = top / "manifest.json"
        if frozen.exists():
            if json.loads(frozen.read_text()) != manifest:
                raise ValueError("Run configuration or inputs changed; use a new --work directory")
        else:
            if any(path.name != "driver.lock" for path in top.iterdir()):
                raise ValueError("Existing run has no manifest; use an empty --work directory")
            write_json(frozen, manifest)
        (top / "data").mkdir(exist_ok=True)
        if shutil.disk_usage(top).free < 80 * 1024**3:
            raise RuntimeError("Less than 80 GiB free; free space before resuming")
        # A separate corpus leaves E1 and the sweep's holdout untouched. Completed
        # shards are reused across both training seeds; only collection uses seed 1.
        collect(actor, repo, pack, decks, top / "data", args.games, args.workers, top / "collect.log")
        summary = []
        for seed in (1, 2):
            print(f"TRAINING SEED {seed}", flush=True)
            attempt = train(Path(sys.executable), repo, actor, pack, decks, features,
                            top, args.games, seed, args.workers, args.threads)
            summary.append({"training_seed": seed, "net": str(attempt / "bc-ep6.bin"),
                            "verdicts": evaluate(actor, repo, pack, eval_decks,
                                                 attempt / "bc-ep6.bin", attempt, args.workers)})
            write_json(top / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        print("PLAIN W4 ALL DONE", flush=True)


if __name__ == "__main__":
    main()
