"""One learner update over one self-play shard, and its tier 1 metrics.

NashPG with eta = 0 is PPO: clipped surrogate on GAE advantages (gamma 1,
lambda 0.98, per game-and-seat trajectory, terminal reward only), a value
regression to the lambda-returns and an entropy bonus. With eta > 0 the loss
adds eta * KL(pi || pi_ref) against a reference net (NashPG's magnet); v0
runs eta = 0 and keeps the hook.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from net import MlpNet, tensors
from shard import Batch, subset


@dataclass
class Config:
    lr: float = 3e-4
    epochs: int = 2
    minibatch: int = 2048
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    eta: float = 0.0
    lam: float = 0.98
    max_grad_norm: float = 1.0


def segment_log_softmax(logits: torch.Tensor, seg: torch.Tensor, n: int) -> torch.Tensor:
    index = seg
    peak = logits.new_full((n,), -torch.inf).scatter_reduce(0, index, logits, "amax", include_self=True)
    shifted = logits - peak[index]
    total = shifted.new_zeros(n).index_add(0, index, shifted.exp())
    return shifted - total.log()[index]


def outcomes(batch: Batch) -> np.ndarray:
    """Each decision's final reward for the deciding seat."""
    return batch.games["reward"][batch.game, batch.dec["seat"]].astype(np.float64)


def gae(batch: Batch, lam: float) -> tuple[np.ndarray, np.ndarray]:
    values = batch.dec["value"].astype(np.float64)
    reward = outcomes(batch)
    adv = np.zeros_like(values)
    key = batch.game.astype(np.int64) * 2 + batch.dec["seat"]
    # Decisions are in play order within a game; walk each trajectory backward.
    order = np.lexsort((np.arange(len(key)), key))
    running, next_value, last_key = 0.0, 0.0, -1
    for d in order[::-1]:
        if key[d] != last_key:
            running, next_value, last_key = 0.0, reward[d], key[d]
        delta = next_value - values[d]
        running = delta + lam * running
        adv[d] = running
        next_value = values[d]
    return adv, adv + values


def auc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]), kind="stable"), kind="stable") + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def describe(batch: Batch) -> dict:
    """Tier 1 numbers read off the shard alone (the acting net's own outputs)."""
    value = batch.dec["value"].astype(np.float64)
    y = outcomes(batch)
    brier = float(np.mean((value - y) ** 2)) if len(y) else float("nan")
    ref = float(np.mean((y - y.mean()) ** 2)) if len(y) else float("nan")
    decisive = (y == 0) | (y == 1)
    logits = torch.as_tensor(batch.act["logit"].astype(np.float64))
    seg = torch.as_tensor(batch.act_dec, dtype=torch.int64)
    logp = segment_log_softmax(logits, seg, len(batch.dec))
    entropy = -torch.zeros(len(batch.dec), dtype=torch.float64).index_add(0, seg, logp.exp() * logp)
    games = batch.games
    return {
        "games": int(len(games)),
        "recorded": int(len(batch.dec)),
        "capped_rate": float(games["capped"].mean()) if len(games) else float("nan"),
        "brier": brier,
        "brier_skill": 1.0 - brier / ref if ref > 0 else float("nan"),
        "auc": auc(value[decisive], y[decisive]),
        "entropy": float(entropy.mean()) if len(entropy) else float("nan"),
        "offered_mean": float(batch.dec["nact"].mean()) if len(batch.dec) else float("nan"),
    }


def update(net: MlpNet, opt: torch.optim.Optimizer, batch: Batch, cfg: Config,
           ref: MlpNet | None = None, seed: int = 0) -> dict:
    adv, ret = gae(batch, cfg.lam)
    old_logp = batch.dec["logp"].astype(np.float32)
    rng = np.random.default_rng(seed)
    n = len(batch.dec)
    clipped, steps = 0.0, 0
    for _ in range(cfg.epochs):
        perm = rng.permutation(n)
        for start in range(0, n, cfg.minibatch):
            idx = np.sort(perm[start : start + cfg.minibatch])
            part = subset(batch, idx)
            t = tensors(part)
            value, logits = net(t)
            seg = t["act_dec"]
            logp_all = segment_log_softmax(logits, seg, len(idx))
            offsets = torch.as_tensor(np.concatenate([[0], np.cumsum(part.dec["nact"].astype(np.int64))[:-1]]))
            chosen = offsets + torch.as_tensor(part.dec["chosen"].astype(np.int64))
            logp = logp_all[chosen]
            a = torch.as_tensor(adv[idx], dtype=torch.float32)
            a = (a - a.mean()) / (a.std() + 1e-8)
            ratio = torch.exp(logp - torch.as_tensor(old_logp[idx]))
            surrogate = torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a)
            entropy = -torch.zeros(len(idx)).index_add(0, seg, logp_all.exp() * logp_all)
            loss = -surrogate.mean() - cfg.entropy_coef * entropy.mean()
            loss = loss + cfg.value_coef * ((value - torch.as_tensor(ret[idx], dtype=torch.float32)) ** 2).mean()
            if cfg.eta > 0 and ref is not None:
                with torch.no_grad():
                    _, ref_logits = ref(t)
                ref_logp = segment_log_softmax(ref_logits, seg, len(idx))
                kl = torch.zeros(len(idx)).index_add(0, seg, logp_all.exp() * (logp_all - ref_logp))
                loss = loss + cfg.eta * kl.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            opt.step()
            clipped += float(((ratio - 1).abs() > cfg.clip).float().mean())
            steps += 1

    # Exact KL(old || new) over every offered action, after the update.
    with torch.no_grad():
        t = tensors(batch)
        value, logits = net(t)
        seg = t["act_dec"]
        new = segment_log_softmax(logits.double(), seg, n)
        old = segment_log_softmax(torch.as_tensor(batch.act["logit"].astype(np.float64)), seg, n)
        kl = torch.zeros(n, dtype=torch.float64).index_add(0, seg, old.exp() * (old - new))
    v_old = batch.dec["value"].astype(np.float64)
    resid = np.var(ret - v_old)
    return {
        "kl": float(kl.mean()) if n else float("nan"),
        "clip_frac": clipped / max(steps, 1),
        "adv_std": float(adv.std()) if n else float("nan"),
        "explained_variance": float(1 - resid / np.var(ret)) if n and np.var(ret) > 0 else float("nan"),
        "steps": steps,
    }
