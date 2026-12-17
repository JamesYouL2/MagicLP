"""E44 deck pools: for one set, human trophy decks to train on and a held-out pod, by BOT-94's partition.

Input: the seatable pool `decklogic-etl sim-trophy --set SET ... --out SET-trophy.json` writes (every 17Lands
trophy deck of the set that the pinned pack models).

BOT-94 reserves decks whose `sha256(draft_id)` starts with a byte below 128 for benchmark pods, taken in export
row order (hob-heldout-v1 is the first 64 of HOB's). Here, for any set:

    <set>-heldout-64.json  the first 64 reserved decks in row order (skipped with --heldout: the pod exists)
    <set>-pool-all.json    every unreserved deck in row order, less any with the same cards as a held-out deck

so no benchmark pod, present or future, is trained on. Membership depends only on draft ids and row order,
never on a result. `--no-pool` writes only the pod (a set that is never trained on). Standard library only:

    python -I set_pools.py --set ECL --pool ECL-trophy.json --out DIR [--heldout POD.json] [--no-pool]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

POD = 64


def reserved(draft_id: str) -> bool:
    return hashlib.sha256(draft_id.encode()).digest()[0] < 128


def decks_of(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else data["decks"]


def heldout(pool: list[dict], size: int = POD) -> list[dict]:
    pod = sorted((d for d in pool if reserved(d["draft_id"])), key=lambda d: d["row_order"])[:size]
    if len(pod) < size:
        raise SystemExit(f"only {len(pod)} reserved decks; the pod needs {size}")
    return pod


def training(pool: list[dict], pod: list[dict]) -> list[dict]:
    if not all(reserved(d["draft_id"]) for d in pod):
        raise SystemExit("a held-out deck is not reserved; this is not a BOT-94 pod")
    seen = {tuple(sorted(d["main"])) for d in pod}
    keep = [d for d in pool if not reserved(d["draft_id"]) and tuple(sorted(d["main"])) not in seen]
    return sorted(keep, key=lambda d: d["row_order"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--heldout", help="an existing BOT-94 pod for this set; none is written")
    parser.add_argument("--no-pool", action="store_true", help="write only the held-out pod")
    args = parser.parse_args()
    out, name = Path(args.out), args.set.lower()
    out.mkdir(parents=True, exist_ok=True)
    pool = decks_of(Path(args.pool))
    if args.heldout:
        pod = decks_of(Path(args.heldout))
    else:
        pod = heldout(pool)
        (out / f"{name}-heldout-{POD}.json").write_text(json.dumps(pod), encoding="utf-8")
    report = {"set": args.set, "trophy": len(pool), "heldout": len(pod)}
    if not args.no_pool:
        decks = training(pool, pod)
        (out / f"{name}-pool-all.json").write_text(json.dumps(decks), encoding="utf-8")
        report["train"] = len(decks)
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
