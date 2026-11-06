"""Read-only E6 health snapshot. No credentials, process killing or restarts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time


def tail(path, size=65536):
    try:
        with path.open("rb") as handle:
            handle.seek(max(0, path.stat().st_size - size))
            return handle.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def snapshot(study: Path, evaluation: Path | None = None, now=None, stale_seconds=180):
    now = time.time() if now is None else now
    log = study / "experiment.log"
    age = max(0, now - log.stat().st_mtime) if log.exists() else None
    text = tail(log)
    progress = None
    for line in reversed(text.splitlines()):
        try:
            row = json.loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(row, dict) and "phase" in row:
            progress = row
            break
    arms = []
    for work in sorted(study.glob("*-seed-*")):
        attempts = sorted(work.glob("attempt-*"))
        attempt = attempts[-1] if attempts else None
        rows = tail(attempt / "bc.jsonl").splitlines() if attempt else []
        epoch = None
        for line in reversed(rows):
            try:
                r = json.loads(line)
                epoch = {k: r[k] for k in ("epoch", "ce", "acc", "train_s")}
                break
            except (ValueError, KeyError):
                continue  # tolerate a partially written final line
        arms.append(dict(arm=work.name, attempt=attempt.name if attempt else None,
                         trained_receipt=(work / "trained.json").exists(), latest_epoch=epoch))
    complete = "ATTENTION STAGE A DONE" in text
    health = "complete" if complete else "missing" if age is None else "stale" if age > stale_seconds else "active"
    error_path = study / "experiment.err"
    error = tail(error_path, 3000)
    if not complete and error_path.exists() and log.exists() and error_path.stat().st_mtime >= log.stat().st_mtime and "Traceback" in error:
        health = "failed"
    # Heartbeat freshness is observable. It is not a claim of process liveness.
    result = dict(checked_unix=now, training=dict(health=health, heartbeat_age_seconds=age,
                  last_progress=progress, arms=arms, stderr_tail=error))
    if evaluation:
        path = evaluation / "status.json"
        try:
            state = json.loads(path.read_text())
            state["heartbeat_age_seconds"] = max(0, now - state["updated_unix"])
            if state["state"] not in ("complete", "failed") and state["heartbeat_age_seconds"] > stale_seconds:
                state["state"] = "stale"
            result["evaluation"] = state
        except FileNotFoundError:
            result["evaluation"] = {"state": "not-started"}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--evaluation", type=Path)
    args = parser.parse_args()
    result = snapshot(args.study, args.evaluation)
    print(json.dumps(result, indent=2, allow_nan=False))
    bad = result["training"]["health"] in ("missing", "stale", "failed") or result.get("evaluation", {}).get("state") in ("failed", "stale")
    raise SystemExit(1 if bad else 0)
