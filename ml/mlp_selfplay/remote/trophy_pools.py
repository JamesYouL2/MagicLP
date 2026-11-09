"""E9 deck pools: a wider FRA trophy training pool and a held-out evaluation pod.

Input: the full seatable pool `decklogic-etl sim-trophy ... --out fra-trophy.json`
writes (every 17Lands FRA PremierDraft trophy deck whose cards the frozen pack
models) and the committed `fra-pod-96.json` every MLP run so far trained on.

BOT-94 (`etl/src/sim_trophy.rs::partition_heldout`) reserves decks whose
`sha256(draft_id)` starts with a byte below 128 for benchmark pods, taken in
export row order. pod-96 is the first 96 of those. This script keeps that
reservation:

* `heldout-64.json`: the next 64 reserved decks after pod-96 in row order,
  i.e. BOT-94's pod-160 minus pod-96. No MLP run (E5's imitation data, E7, E8
  or E9) has trained on them.
* `pool-1000.json`: pod-96 plus the first 904 unreserved decks by
  `sha256(draft_id)`.
* `pool-all.json`: pod-96 plus every unreserved deck.

The training pools never take a reserved deck other than pod-96's own, so
every later BOT-94 pod stays clean. Membership depends only on draft ids and
row order, never on a result. Standard library only:

    python -I trophy_pools.py --pool fra-trophy.json --pod96 fra-pod-96.json --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

EVAL_N = 64
SMALL_N = 1000


def digest(draft_id: str) -> bytes:
    return hashlib.sha256(draft_id.encode()).digest()


def reserved(deck: dict) -> bool:
    return digest(deck["draft_id"])[0] < 128


def select(pool: list[dict], pod96: list[dict]) -> dict:
    if any(not d.get("draft_id") for d in [*pool, *pod96]):
        raise ValueError("every deck needs a draft_id")
    ids = [d["draft_id"] for d in pool]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate draft_id in the mined pool")
    by_id = {d["draft_id"]: d for d in pool}
    pod_ids = [d["draft_id"] for d in pod96]
    for d in pod96:
        mined = by_id.get(d["draft_id"])
        if mined is None or sorted(mined["main"]) != sorted(d["main"]):
            raise ValueError(f"pod-96 deck {d['draft_id']} is missing from, or differs in, the mined pool")
    in_rows = sorted(pool, key=lambda d: d["row_order"])
    first_reserved = [d["draft_id"] for d in in_rows if reserved(d)][:len(pod96)]
    heldout = [d for d in in_rows if reserved(d) and d["draft_id"] not in set(pod_ids)][:EVAL_N]
    if len(heldout) < EVAL_N:
        raise ValueError(f"only {len(heldout)} reserved decks remain after pod-96")
    free = sorted((d for d in pool if not reserved(d)), key=lambda d: digest(d["draft_id"]))
    small = [*pod96, *free[:SMALL_N - len(pod96)]]
    if len(small) != SMALL_N:
        raise ValueError(f"only {len(free)} unreserved decks")
    return {"heldout-64": heldout, "pool-1000": small, "pool-all": [*pod96, *free],
            "pod96_is_first_reserved": first_reserved == pod_ids}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", required=True, help="sim-trophy --out file (a MinedPool)")
    parser.add_argument("--pod96", required=True, help="fra-pod-96.json (bare deck array)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    mined = json.loads(Path(args.pool).read_text())
    pod96 = json.loads(Path(args.pod96).read_text())
    chosen = select(mined["decks"], pod96)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"schema": "e9-trophy-pools-v1", "mined_decks": len(mined["decks"]),
              "mined_sha256": hashlib.sha256(Path(args.pool).read_bytes()).hexdigest(),
              "pod96_is_first_reserved": chosen.pop("pod96_is_first_reserved"), "files": {}}
    for name, decks in chosen.items():
        path = out / f"{name}.json"
        path.write_text(json.dumps(decks))
        cards = {c for d in decks for c in d["main"]}
        report["files"][path.name] = {"decks": len(decks), "distinct_cards": len(cards),
                                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    train_cards = {c for d in chosen["pool-all"] for c in d["main"]}
    pod_cards = {c for d in pod96 for c in d["main"]}
    held_cards = {c for d in chosen["heldout-64"] for c in d["main"]}
    report["heldout_cards_absent_from_pod96"] = len(held_cards - pod_cards)
    report["heldout_cards_absent_from_pool_all"] = len(held_cards - train_cards)
    (out / "selection.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
