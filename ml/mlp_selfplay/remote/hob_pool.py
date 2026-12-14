"""E42 deck pool: HOB human trophy decks to train on, by FRA's pool-all convention (trophy_pools.py).

Input: the full seatable pool `decklogic-etl sim-trophy --set HOB ... --out hob-trophy.json` writes (every 17Lands
HOB PremierDraft trophy deck the pinned pack models) and DeckLogic's committed hob-heldout-v1.decks.json.

BOT-94 reserves decks whose `sha256(draft_id)` starts with a byte below 128 for benchmark pods, taken in export
row order; hob-heldout-v1 is the first 64 of those. `hob-pool-all.json` is every unreserved deck, in row order,
so no benchmark pod, present or future, is trained on. A deck with the same cards as a held-out deck is dropped
too. Membership depends only on draft ids and row order, never on a result. Standard library only:

    python -I hob_pool.py --pool hob-trophy.json --heldout hob-heldout-v1.decks.json --out hob-pool-all.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def reserved(draft_id: str) -> bool:
    return hashlib.sha256(draft_id.encode()).digest()[0] < 128


def build(pool: list[dict], heldout: list[dict]) -> list[dict]:
    if not all(reserved(d["draft_id"]) for d in heldout):
        raise SystemExit("a held-out deck is not reserved; this is not a BOT-94 pod")
    seen = {tuple(sorted(d["main"])) for d in heldout}
    keep = [d for d in pool if not reserved(d["draft_id"]) and tuple(sorted(d["main"])) not in seen]
    return sorted(keep, key=lambda d: d["row_order"])


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--pool", "--heldout", "--out"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))["decks"]
    heldout = json.loads(Path(args.heldout).read_text(encoding="utf-8"))["decks"]
    decks = build(pool, heldout)
    Path(args.out).write_text(json.dumps(decks), encoding="utf-8")
    print(f"{len(pool)} trophy decks, {len(decks)} unreserved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
