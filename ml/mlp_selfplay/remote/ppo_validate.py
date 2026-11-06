"""Evaluate frozen PPO snapshot blocks on a separate FRA pod; never retrains.

Deploy to work/ppo-e5r4-validation and run with the worker venv Python.
The second pod excludes curated10 decks, but is drawn from the training pod.
"""
import ctypes
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parent
    base = root.parent
    repo = base / "DeckLogic"
    original = base / "ppo-e5r4-5m"
    pack = repo / "etl/sim/sim_FRA.json.gz"
    actor = repo / "target/release/examples/mlp_actor.exe"
    curated = repo / "docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json"
    training = repo / "docs/research/rsch37-fra-human-pod-2026-10-21/fra-pod-96.json"
    identity = lambda d: tuple(sorted(d["main"]))
    excluded = {identity(d) for d in json.loads(curated.read_text())}
    decks = [d for d in json.loads(training.read_text()) if identity(d) not in excluded]
    decks.sort(key=lambda d: hashlib.sha256(json.dumps(identity(d)).encode()).hexdigest())
    pod = root / "fra-training32-excluding-curated10.json"
    pod.write_text(json.dumps(decks[:32], indent=2))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.GetProcessTimes.argtypes = [ctypes.c_void_p] * 5
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
        raise ctypes.WinError(ctypes.get_last_error())

    def cpu(handle):
        values = [ctypes.c_ulonglong() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(v) for v in values)):
            raise ctypes.WinError(ctypes.get_last_error())
        return (values[2].value + values[3].value) / 1e7

    comparison = json.loads((original / "comparison.json").read_text())
    weights = [Path(p) for s in comparison["seeds"] for p in s["late_snapshots"]]
    controls = [original / f"seed-{s}/control/policy.bin" for s in (31, 47)]
    inputs = [actor, pack, curated, training, pod, *weights, *controls]
    manifest = {"inputs": {str(p): digest(p) for p in inputs}, "eval_seeds": [750000000, 760000000],
                "pairs_per_deck_pair": 1000, "limit": 1000,
                "source_sha256": digest(Path(__file__)), "training_exposure": "second pod is from training96"}
    receipt = root / "manifest.json"
    if receipt.exists() and json.loads(receipt.read_text()) != manifest:
        raise RuntimeError("Validation inputs changed")
    receipt.write_text(json.dumps(manifest, indent=2))
    runs = []
    for run in comparison["seeds"]:
        seed = run["training_seed"]
        control = original / f"seed-{seed}/control/policy.bin"
        for eval_seed in manifest["eval_seeds"]:
            for name, policy in [("control", control), *[(f"ppo-{Path(p).stem}", Path(p)) for p in run["late_snapshots"]]]:
                opponents = ["deep-format-v18", "quick-blind-v10"]
                if name != "control":
                    opponents.append(f"mlp:{control}")
                for opponent in opponents:
                    label = "control" if opponent.startswith("mlp:") else opponent
                    out = root / f"seed-{seed}-{name}-vs-{label}-{eval_seed}"
                    path = Path(str(out) + ".json")
                    if not path.exists():
                        command = [str(actor), "eval", "--pack", str(pack), "--decks", str(pod),
                                   "--a", f"mlp:{policy}", "--b", opponent, "--knowledge", "format-pool-v1",
                                   "--workers", "8", "--pairs", "1000", "--limit", "1000",
                                   "--seed", str(eval_seed), "--out", str(out)]
                        started = last = time.monotonic()
                        with subprocess.Popen(command) as proc:
                            last_cpu = cpu(proc._handle)
                            while True:
                                try:
                                    code = proc.wait(timeout=15)
                                    break
                                except subprocess.TimeoutExpired:
                                    now, busy = time.monotonic(), cpu(proc._handle)
                                    print(json.dumps({"version": "experiment-progress-v1", "phase": "eval",
                                          "output": str(out), "elapsed_seconds": now - started,
                                          "utilisation": {"workers": 8, "cores_in_use": (busy-last_cpu)/(now-last),
                                                          "recent_games_per_second": None}}), flush=True)
                                    last, last_cpu = now, busy
                        if code:
                            raise subprocess.CalledProcessError(code, command)
                    report = json.loads(path.read_text())
                    if report["pairs"] != 1000 or any(report["totals"].get(k, 0) for k in ("invalid", "errors", "internal")):
                        raise RuntimeError(f"Invalid report: {path}")
                    print(f"{path.stem} score={report['score']:.4f}", flush=True)
                    runs.append({"pod": "fra-training32", "training_seed": seed, "eval_seed": eval_seed,
                                 "policy": name, "opponent": label, "report": report})
        for path in sorted((original / f"seed-{seed}/verdict").glob("*.json")):
            policy, suffix = path.stem.split("-vs-")
            opponent, eval_seed = suffix.rsplit("-", 1)
            runs.append({"pod": "fra-curated10", "training_seed": seed, "eval_seed": int(eval_seed),
                         "policy": policy, "opponent": opponent, "report": json.loads(path.read_text())})
    with gzip.open(root / "evidence.json.gz", "wt", encoding="utf-8") as handle:
        json.dump({"manifest": manifest, "comparison": comparison,
                   "training_manifests": {str(s): json.loads((original / f"seed-{s}/manifest.json").read_text())
                                          for s in (31, 47)}, "runs": runs}, handle)
    print(f"VALIDATION DONE reports={len(runs)} evidence_sha256={digest(root / 'evidence.json.gz')}", flush=True)


if __name__ == "__main__":
    main()
