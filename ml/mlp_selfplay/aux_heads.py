"""Training-only auxiliary heads: the opponent's next action kind and the opponent's hand.

Jaxcalibur reports an opponent-action auxiliary loss as "substantially stronger";
predicting hidden state (the opponent's hand) is the matching imperfect-information
target. Both heads read the trunk output, so their gradient shapes the shared
representation; neither changes what the policy or value outputs are, and the heads
are not exported: `save_weights` writes only `MlpNet`, and the Rust actor never sees them.

Labels come from the shard alone. A self-play game against the current net (header
`mask` 3) records both seats, so for a decision of seat s the opponent's next recorded
decision is in the same game block:

* `kind`: the action kind the opponent chose there (`N_KINDS` classes);
* `hand`: the cards in the opponent's own hand there (object group 2 of its
  observation), as a multi-hot over the encoder vocabulary.

The hand is read at the opponent's next decision, so it can include cards drawn since
the labeled decision; that is the information a model could act on next. Decisions
with no later opponent decision, and every decision in a game with one recorded seat
(pool and gauntlet games), have no label and add no loss.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from shard import Batch

HAND_GROUP = 2  # encode.rs `group_of`: ZoneKind::Hand (not the extra-choice rows)
HAND_NORM = 10.0  # the hand loss is the per-decision BCE summed over the vocabulary, over this


def labels(batch: Batch) -> dict:
    """Per-decision targets: `kind` [D] int64 (-1: none) and `hand` [D, vocab] uint8, from
    the opponent's next recorded decision in a game that recorded both seats."""
    n = len(batch.dec)
    kind = np.full(n, -1, dtype=np.int64)
    nxt = np.full(n, -1, dtype=np.int64)
    both = (batch.games["mask"] & 3) == 3
    seat = batch.dec["seat"].astype(np.int64)
    offsets = np.concatenate([[0], np.cumsum(batch.dec["nact"].astype(np.int64))[:-1]]).astype(np.int64)
    chosen_kind = batch.act["kind"][offsets + batch.dec["chosen"].astype(np.int64)] if n else np.zeros(0)
    starts = np.flatnonzero(np.r_[True, batch.game[1:] != batch.game[:-1]]) if n else np.zeros(0, np.int64)
    ends = np.r_[starts[1:], n]
    for lo, hi in zip(starts, ends):
        if not both[batch.game[lo]]:
            continue
        upcoming = [-1, -1]  # the next decision index of each seat, walking backward
        for d in range(hi - 1, lo - 1, -1):
            other = upcoming[1 - seat[d]]
            if other >= 0:
                nxt[d] = other
                kind[d] = chosen_kind[other]
            upcoming[seat[d]] = d
    return {"kind": kind, "next": nxt}


def hand_targets(batch: Batch, nxt: np.ndarray, vocab: int) -> np.ndarray:
    """[len(nxt), vocab] multi-hot of the hand at each `nxt` decision (rows of -1 stay zero)."""
    out = np.zeros((len(nxt), vocab), dtype=np.float32)
    hand = batch.obj["group"] == HAND_GROUP
    rows_of = {}
    for o in np.flatnonzero(hand):
        rows_of.setdefault(int(batch.obj_dec[o]), []).append(int(batch.obj["vocab"][o]))
    for i, e in enumerate(nxt):
        if e >= 0:
            for v in rows_of.get(int(e), ()):
                out[i, v] = 1.0
    return out


class AuxHeads(nn.Module):
    def __init__(self, trunk: int, head: int, n_kinds: int, vocab: int):
        super().__init__()
        self.vocab = vocab
        self.kind1 = nn.Linear(trunk, head)
        self.kind2 = nn.Linear(head, n_kinds)
        self.hand1 = nn.Linear(trunk, head)
        self.hand2 = nn.Linear(head, vocab)
        with torch.no_grad():
            self.hand2.bias.fill_(-4.0)  # a hand holds a few of the vocabulary's cards

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.kind2(torch.relu(self.kind1(h))), self.hand2(torch.relu(self.hand1(h)))


def loss(heads: AuxHeads, h: torch.Tensor, kind: torch.Tensor, hand: torch.Tensor,
         kind_coef: float, hand_coef: float) -> tuple[torch.Tensor, dict]:
    """The weighted auxiliary loss over the labeled rows of one minibatch, and its parts."""
    keep = kind >= 0
    if not bool(keep.any()):
        return h.new_zeros(()), {"labeled": 0}
    kind_logits, hand_logits = heads(h[keep])
    kind_ce = nn.functional.cross_entropy(kind_logits, kind[keep])
    hand_bce = nn.functional.binary_cross_entropy_with_logits(
        hand_logits, hand[keep], reduction="none").sum(1).mean() / HAND_NORM
    total = kind_coef * kind_ce + hand_coef * hand_bce
    return total, {"labeled": int(keep.sum()), "kind_ce": float(kind_ce.detach()), "hand_bce": float(hand_bce.detach())}
