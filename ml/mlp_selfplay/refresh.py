"""Retrain the win predictor on many fresh games at once, with the play held still (E64).

PPO teaches the value from one small batch at a time, through layers it shares with the policy. A refresh plays more games
with the current net, keeps a few decisions of each seat in each game (decisions of one game share its result, so more of
them add little), and fits the value to the results. KL(policy before || policy now) is added to the loss, so what the net
plays stays put while the shared layers move. The card embedding is left alone: it is most of a step's cost to update.
Only the decisions of one step are ever expanded into tensors: all of them at once would fill the box's memory.
A share of the games is held out, to report the error on games the fit never saw. The idea is from DeckLogic's BOT-200.
"""
from __future__ import annotations

import numpy as np
import torch

from learn import outcomes, segment_log_softmax
from net import MlpNet, tensors
from shard import Batch, subset


def thin(batch: Batch, keep: int, rng: np.random.Generator) -> Batch:
    """At most `keep` random decisions of each seat in each game."""
    key = batch.game.astype(np.int64) * 2 + batch.dec["seat"]
    order = np.lexsort((rng.random(len(key)), key))
    k = key[order]
    new = np.r_[True, k[1:] != k[:-1]][: len(k)]
    start = np.maximum.accumulate(np.where(new, np.arange(len(k)), 0))
    return subset(batch, np.sort(order[np.arange(len(k)) - start < keep]))


def rows_of(count: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the rows of decisions `idx` are when decision d has count[d] rows in a row, whose they are, and where each starts."""
    n = count[idx]
    start = np.cumsum(n) - n
    dec = np.repeat(np.arange(len(idx)), n)
    return ((np.cumsum(count) - count)[idx] - start)[dec] + np.arange(len(dec)), dec, start


def cut(batch: Batch, idx: np.ndarray) -> Batch:
    """`subset`, at a cost that goes with `idx` and not with the batch: a refresh cuts hundreds of parts from a large one."""
    obj, obj_dec, obj_start = rows_of(batch.dec["nobj"].astype(np.int64), idx)
    act, act_dec, _ = rows_of(batch.dec["nact"].astype(np.int64), idx)
    return Batch(batch.games, batch.game[idx], batch.dec[idx], batch.obj[obj], batch.act[act], obj_dec, act_dec, obj_start)


def refit(net: MlpNet, batch: Batch, *, lr: float, epochs: int, minibatch: int, held_out: float = 0.1, seed: int = 0) -> dict:
    """Fit `net`'s value to the results of `batch`'s games, in place. Errors are mean squared, on the held-out games."""
    rng = np.random.default_rng(seed)
    n_games = len(batch.games)
    test_games = np.zeros(n_games, dtype=bool)
    test_games[rng.permutation(n_games)[: max(1, round(held_out * n_games))]] = True
    test = np.flatnonzero(test_games[batch.game])
    train = np.flatnonzero(~test_games[batch.game])
    y = torch.as_tensor(outcomes(batch), dtype=torch.float32)
    parts = lambda rows: [np.sort(rows[i: i + minibatch]) for i in range(0, len(rows), minibatch)]  # noqa: E731

    def look(rows: np.ndarray) -> tuple[torch.Tensor, list[torch.Tensor]]:
        value, logp = [], []
        with torch.no_grad():
            for idx in parts(rows):
                t = tensors(cut(batch, idx))
                v, logits = net(t)
                value.append(v)
                logp.append(segment_log_softmax(logits, t["act_dec"], len(idx)))
        return torch.cat(value), logp

    first = torch.as_tensor(np.concatenate([[0], np.cumsum(batch.dec["nact"].astype(np.int64))]))
    old_logp = torch.cat(look(np.arange(len(batch.dec)))[1])  # in row order, so a decision's actions are first[i]:first[i + 1]

    def kl_to_old(logits: torch.Tensor, t: dict, idx: np.ndarray) -> torch.Tensor:
        new = segment_log_softmax(logits, t["act_dec"], len(idx))
        at = torch.as_tensor(idx)
        count = first[at + 1] - first[at]
        begin = torch.cumsum(count, 0) - count
        old = old_logp[torch.arange(len(new)) + (first[at] - begin)[t["act_dec"]]]
        return new.new_zeros(len(idx)).index_add(0, t["act_dec"], old.exp() * (old - new))

    def error() -> float:
        return float(((look(test)[0] - y[torch.as_tensor(test)]) ** 2).mean())

    before = error()
    params = [p for k, p in net.named_parameters() if not k.startswith("emb.")]
    held = [p for k, p in net.named_parameters() if k.startswith("emb.")]
    for p in held:
        p.requires_grad_(False)
    opt, steps, skipped = torch.optim.Adam(params, lr=lr), 0, 0
    for _ in range(epochs):
        for idx in parts(rng.permutation(train)):
            t = tensors(cut(batch, idx))
            value, logits = net(t)
            loss = ((value - y[torch.as_tensor(idx)]) ** 2).mean() + kl_to_old(logits, t, idx).mean()
            opt.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not (torch.isfinite(loss) and torch.isfinite(norm)):
                skipped += 1
                continue
            opt.step()
            steps += 1
    for p in held:
        p.requires_grad_(True)
    net.zero_grad(set_to_none=True)
    moved = []
    with torch.no_grad():
        for idx in parts(test):
            t = tensors(cut(batch, idx))
            moved.append(kl_to_old(net(t)[1], t, idx))
    return {"games": n_games, "decisions": len(train), "error_before": before, "error_after": error(),
            "kl": float(torch.cat(moved).mean()), "steps": steps, "skipped": skipped}
