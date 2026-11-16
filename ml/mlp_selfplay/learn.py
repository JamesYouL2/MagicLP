"""One learner update over one self-play shard, and its tier 1 metrics.

NashPG with eta = 0 is PPO: clipped surrogate on GAE advantages (gamma 1,
lambda 0.98, per game-and-seat trajectory, terminal reward only), a value
regression to the lambda-returns and an entropy bonus. With eta > 0 the loss
adds eta * KL(pi || pi_ref) against a reference net (NashPG's magnet), which
`train.py` replaces with the current net every `ref_refresh` updates (0: never,
the fixed imitation anchor). `uniform_coef` adds KL(uniform || pi), the
zero-avoiding pull Jaxcalibur uses: its gradient on a decision's logits is
pi - uniform, so it lifts near-zero actions instead of only flattening the top.
`aux_kind` / `aux_hand` / `aux_card` weight the training-only opponent heads of
`aux_heads.py` on the trunk. With kl_target > 0 an update also stops early
once a minibatch's KL to the acting policy passes kl_stop * kl_target.

A sharp policy (the behaviour-cloned warm start spreads logits over 100 nats)
can move one action's log-probability far in a step; the log-ratio is clamped
before exp, and a step whose loss or gradient is not finite is skipped and
counted (`skipped`), never applied. A final minibatch of one decision is dropped
(its advantage std is undefined).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import aux_heads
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
    max_log_ratio: float = 20.0  # clamp log(pi/pi_old) before exp: past ~88 the f32 ratio overflows and NaNs the step
    kl_target: float = 0.0  # > 0: adapt lr each update toward this KL(old || new)
    kl_stop: float = 1.5  # with kl_target > 0, end the update once a minibatch's KL passes kl_stop * kl_target (0: never)
    lr_min: float = 1e-5
    lr_max: float = 3e-3
    ref_refresh: int = 0  # with eta > 0, replace the reference by the current net every this many updates (0: never)
    uniform_coef: float = 0.0  # weight of KL(uniform || pi) per decision
    aux_kind: float = 0.0  # weight of the opponent next-action-kind head (aux_heads.py)
    aux_hand: float = 0.0  # weight of the opponent-hand head (aux_heads.py)
    aux_card: float = 0.0  # weight of the opponent next-action source- and target-card heads (aux_heads.py)
    gap_coef: float = 0.0  # weight of the logit-gap penalty (DeepStruggle R34): mean relu(top - z - gap)^2 per decision
    gap: float = 7.0  # logits an offered action may sit below the decision's top one before the penalty acts


def adapt_lr(lr: float, kl: float, cfg: Config) -> float:
    """The adaptive-KL PPO rule: x1.5 below half the target, /1.5 above twice it."""
    if cfg.kl_target <= 0 or kl != kl:
        return lr
    if kl < cfg.kl_target / 2:
        lr *= 1.5
    elif kl > cfg.kl_target * 2:
        lr /= 1.5
    return min(max(lr, cfg.lr_min), cfg.lr_max)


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


def kl_from_uniform(logp_all: torch.Tensor, seg: torch.Tensor, nact: torch.Tensor) -> torch.Tensor:
    """KL(uniform || pi) per decision: -log n - mean of the offered actions' log pi."""
    mean_logp = logp_all.new_zeros(len(nact)).index_add(0, seg, logp_all) / nact
    return -nact.log() - mean_logp


def gap_penalty(logits: torch.Tensor, seg: torch.Tensor, nact: torch.Tensor, gap: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per decision: the mean over offered actions of relu(top - z - gap)^2, and the share of
    offered actions more than `gap` below the top one. A saturated action has a policy gradient
    of about e^-gap, so PPO alone cannot revisit it; this term is the only force that can."""
    top = torch.full_like(nact, float("-inf")).scatter_reduce(0, seg, logits, "amax")
    excess = torch.relu(top[seg] - logits - gap)
    zero = torch.zeros_like(nact)
    return zero.index_add(0, seg, excess * excess) / nact, zero.index_add(0, seg, (excess > 0).to(nact.dtype)) / nact


def update(net: MlpNet, opt: torch.optim.Optimizer, batch: Batch, cfg: Config,
           ref: MlpNet | None = None, seed: int = 0, heads: aux_heads.AuxHeads | None = None) -> dict:
    adv, ret = gae(batch, cfg.lam)
    use_aux = heads is not None and (cfg.aux_kind > 0 or cfg.aux_hand > 0 or cfg.aux_card > 0)
    lab = aux_heads.labels(batch) if use_aux else None
    aux_sums = {"labeled": 0, "kind_ce": 0.0, "hand_bce": 0.0, "card_ce": 0.0, "target_ce": 0.0}
    params = [*net.parameters(), *(heads.parameters() if use_aux else [])]
    old_logp = batch.dec["logp"].astype(np.float32)
    rng = np.random.default_rng(seed)
    n = len(batch.dec)
    dev = next(net.parameters()).device
    clipped, steps, stopped, skipped = 0.0, 0, False, 0
    gap_loss_sum, gap_share_sum = 0.0, 0.0
    for _ in range(cfg.epochs):
        if stopped:
            break
        perm = rng.permutation(n)
        for start in range(0, n, cfg.minibatch):
            idx = np.sort(perm[start : start + cfg.minibatch])
            if len(idx) < 2:
                # A one-decision tail (the batch is 1 more than a multiple of the minibatch) has no
                # advantage spread: its std is NaN, which made the step non-finite, skipped, and
                # stopped the run on the health rule (E8 refresh100 s31, the E10 pilot and three
                # E10 arms). Dropping it loses one decision per epoch.
                continue
            part = subset(batch, idx)
            t = tensors(part, dev)
            if use_aux:
                value, logits, h = net(t, trunk=True)
            else:
                value, logits = net(t)
            seg = t["act_dec"]
            logp_all = segment_log_softmax(logits, seg, len(idx))
            if cfg.kl_target > 0 and cfg.kl_stop > 0 and steps > 0:
                # PPO early stop: exact KL(old || current) on this minibatch, before stepping.
                with torch.no_grad():
                    old_mb = segment_log_softmax(torch.as_tensor(part.act["logit"].astype(np.float32), device=dev), seg, len(idx))
                    mb_kl = torch.zeros(len(idx), device=dev).index_add(0, seg, old_mb.exp() * (old_mb - logp_all)).mean()
                if float(mb_kl) > cfg.kl_stop * cfg.kl_target:
                    stopped = True
                    break
            offsets = torch.as_tensor(np.concatenate([[0], np.cumsum(part.dec["nact"].astype(np.int64))[:-1]]), device=dev)
            chosen = offsets + torch.as_tensor(part.dec["chosen"].astype(np.int64), device=dev)
            logp = logp_all[chosen]
            a = torch.as_tensor(adv[idx], dtype=torch.float32, device=dev)
            a = (a - a.mean()) / (a.std() + 1e-8)
            ratio = torch.exp((logp - torch.as_tensor(old_logp[idx], device=dev)).clamp(-cfg.max_log_ratio, cfg.max_log_ratio))
            surrogate = torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a)
            entropy = -torch.zeros(len(idx), device=dev).index_add(0, seg, logp_all.exp() * logp_all)
            loss = -surrogate.mean() - cfg.entropy_coef * entropy.mean()
            loss = loss + cfg.value_coef * ((value - torch.as_tensor(ret[idx], dtype=torch.float32, device=dev)) ** 2).mean()
            if cfg.eta > 0 and ref is not None:
                with torch.no_grad():
                    _, ref_logits = ref(t)
                ref_logp = segment_log_softmax(ref_logits, seg, len(idx))
                kl = torch.zeros(len(idx), device=dev).index_add(0, seg, logp_all.exp() * (logp_all - ref_logp))
                loss = loss + cfg.eta * kl.mean()
            if cfg.uniform_coef > 0:
                nact = torch.as_tensor(part.dec["nact"].astype(np.float32), device=dev)
                loss = loss + cfg.uniform_coef * kl_from_uniform(logp_all, seg, nact).mean()
            if cfg.gap_coef > 0:
                nact = torch.as_tensor(part.dec["nact"].astype(np.float32), device=dev)
                gap_loss, gap_share = gap_penalty(logits, seg, nact, cfg.gap)
                loss = loss + cfg.gap_coef * gap_loss.mean()
            aux_parts = {}
            if use_aux:
                kind = torch.as_tensor(lab["kind"][idx], device=dev)
                hand = torch.as_tensor(aux_heads.hand_targets(batch, lab["next"][idx], heads.vocab), device=dev)
                card = torch.as_tensor(lab["card"][idx], device=dev)
                target = torch.as_tensor(lab["target"][idx], device=dev)
                aux_loss, aux_parts = aux_heads.loss(heads, h, kind, hand, cfg.aux_kind, cfg.aux_hand,
                                                     card, target, cfg.aux_card)
                loss = loss + aux_loss
            opt.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            if not (torch.isfinite(loss) and torch.isfinite(norm)):
                skipped += 1
                continue
            opt.step()
            clipped += float(((ratio - 1).abs() > cfg.clip).float().mean())
            steps += 1
            if cfg.gap_coef > 0:
                gap_loss_sum += float(gap_loss.detach().mean())
                gap_share_sum += float(gap_share.mean())
            if aux_parts.get("labeled"):
                aux_sums["labeled"] += aux_parts["labeled"]
                aux_sums["kind_ce"] += aux_parts["kind_ce"] * aux_parts["labeled"]
                aux_sums["hand_bce"] += aux_parts["hand_bce"] * aux_parts["labeled"]
                for part in ("card_ce", "target_ce"):
                    aux_sums[part] += aux_parts.get(part, 0.0) * aux_parts["labeled"]

    # Exact KL(old || new) over every offered action, after the update.
    with torch.no_grad():
        t = tensors(batch, dev)
        value, logits = net(t)
        seg = t["act_dec"]
        new = segment_log_softmax(logits.double(), seg, n)
        old = segment_log_softmax(torch.as_tensor(batch.act["logit"].astype(np.float64), device=dev), seg, n)
        kl = torch.zeros(n, dtype=torch.float64, device=dev).index_add(0, seg, old.exp() * (old - new))
        nact = torch.as_tensor(batch.dec["nact"].astype(np.float64), device=dev)
        kl_uniform = kl_from_uniform(new, seg, nact)
    v_old = batch.dec["value"].astype(np.float64)
    resid = np.var(ret - v_old)
    return {
        "kl": float(kl.mean()) if n else float("nan"),
        "clip_frac": clipped / max(steps, 1),
        "adv_std": float(adv.std()) if n else float("nan"),
        "explained_variance": float(1 - resid / np.var(ret)) if n and np.var(ret) > 0 else float("nan"),
        "steps": steps,
        "early_stop": stopped,
        "skipped": skipped,
        "kl_uniform": float(kl_uniform.mean()) if n else float("nan"),
        # Before the coefficient, averaged over the applied steps: the penalty and the share of offered actions past the gap.
        **({"gap_loss": gap_loss_sum / max(steps, 1), "gap_share": gap_share_sum / max(steps, 1)} if cfg.gap_coef > 0 else {}),
        **({"aux_labeled_share": float((lab["kind"] >= 0).mean()) if n else float("nan"),
            "aux_kind_ce": aux_sums["kind_ce"] / max(aux_sums["labeled"], 1),
            "aux_hand_bce": aux_sums["hand_bce"] / max(aux_sums["labeled"], 1),
            **({"aux_card_ce": aux_sums["card_ce"] / max(aux_sums["labeled"], 1),
                "aux_target_ce": aux_sums["target_ce"] / max(aux_sums["labeled"], 1)} if cfg.aux_card > 0 else {})}
           if use_aux else {}),
    }
