"""E37: does MagicLP's card embedding carry to cards it never saw? Build the nets that test it.

MagicLP's embedding table is, almost exactly, a linear map of `card_features.py`'s static features
(train.py's `split` fits it and keeps a per-card residual `delta`, which training barely moves). So a
net trained on one set can be handed another set's cards with no training: compute each new card's
row as W . features and keep the rest of the net. This script writes, for one net, a source pack and
a target pack:

    feat      W . features of the target pack's cards (W is the least-squares fit on the source);
              on the source pack this is the net with its deltas dropped
    blank     every card and token row set to the source's mean card row: the net knows no card
    shuffle   the `feat` rows permuted among the target's cards and among its tokens (fixed seed):
              real-looking embeddings attached to the wrong cards

Features are built in card_features.py's full column space, so both packs share columns; a column the
source never uses gets weight 0. `report.json` records the fit (in-sample and 10-fold held-out R^2 on
the source) and the target's coverage.

    python transfer.py --net magiclp-6.bin --source sim_FRA.json.gz --target sim_TRK.json.gz --out DIR
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import average
import card_features

ARMS = ("feat", "blank", "shuffle")


def features(pack_path: Path) -> tuple[np.ndarray, int, set]:
    """(table in the full column space, number of card rows after row 0, unmatched op names)."""
    with gzip.open(pack_path) as handle:
        pack = json.load(handle)
    table, _, unmatched = card_features.build(pack)
    return table.astype(np.float64), len(pack["cards"]), unmatched


def held_out_r2(x: np.ndarray, e: np.ndarray, folds: int = 10, ridge: float = 1e-3) -> float:
    idx = np.arange(1, e.shape[0])
    np.random.default_rng(0).shuffle(idx)
    sse = sst = 0.0
    for k in range(folds):
        test = idx[k::folds]
        train = np.setdiff1d(idx, test)
        mu = e[train].mean(0)
        a = x[train]
        w = np.linalg.solve(a.T @ a + ridge * np.eye(a.shape[1]), a.T @ (e[train] - mu))
        sse += float(((e[test] - (x[test] @ w + mu)) ** 2).sum())
        sst += float(((e[test] - mu) ** 2).sum())
    return 1 - sse / sst


def tables(emb: np.ndarray, src: np.ndarray, tgt: np.ndarray, tgt_cards: int, seed: int) -> dict[str, np.ndarray]:
    w = np.linalg.lstsq(src, emb, rcond=None)[0]
    feat = tgt @ w
    feat[0] = emb[0]
    blank = np.repeat(emb[1:].mean(0, keepdims=True), tgt.shape[0], axis=0)
    blank[0] = emb[0]
    rng = np.random.default_rng(seed)
    order = np.arange(tgt.shape[0])
    order[1:tgt_cards + 1] = 1 + rng.permutation(tgt_cards)
    order[tgt_cards + 1:] = tgt_cards + 1 + rng.permutation(tgt.shape[0] - tgt_cards - 1)
    return {"feat": feat, "blank": blank, "shuffle": feat[order]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", required=True)
    parser.add_argument("--source", required=True, help="the pack the net was trained on")
    parser.add_argument("--target", required=True, help="the pack to write nets for (may equal --source)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    header, tensors = average.read_weights(args.net)
    emb = dict(tensors)["emb.weight"].astype(np.float64)
    src, _, _ = features(Path(args.source))
    tgt, tgt_cards, unmatched = features(Path(args.target))
    if src.shape[0] != emb.shape[0]:
        raise SystemExit(f"source pack has {src.shape[0]} vocab rows, the net {emb.shape[0]}")
    resid = emb - src @ np.linalg.lstsq(src, emb, rcond=None)[0]
    centred = emb[1:] - emb[1:].mean(0)
    src_used, tgt_used = (src != 0).any(0), (tgt != 0).any(0)
    report = {
        "net": args.net, "net_sha256": hashlib.sha256(Path(args.net).read_bytes()).hexdigest(),
        "source": args.source, "target": args.target, "seed": args.seed,
        "source_rows": int(src.shape[0]), "target_rows": int(tgt.shape[0]), "target_cards": tgt_cards,
        "r2_in_sample": 1 - float((resid[1:] ** 2).sum() / (centred ** 2).sum()),
        "r2_held_out": held_out_r2(src, emb),
        "target_columns_unseen_in_source": [n for n, s, t in zip(card_features.columns(), src_used, tgt_used) if t and not s],
        "target_other_ops": len(unmatched),
        "target_rows_with_other": int((tgt[:, [i for i, n in enumerate(card_features.columns()) if n.endswith(":other")]] != 0).any(1).sum()),
        "nets": {},
    }
    for arm, table in tables(emb, src, tgt, tgt_cards, args.seed).items():
        path = out / f"{arm}.bin"
        average.write_weights(path, header, [(n, table.astype(np.float32) if n == "emb.weight" else a) for n, a in tensors])
        report["nets"][arm] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "nets"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
