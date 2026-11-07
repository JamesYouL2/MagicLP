"""Training-health alarms for the two PPO failure modes DeepStruggle documented.

Both come from its research record (research/findings/training/ in that repo):

* **Side collapse** (`side_collapse.md`): learning stops while the critic looks
  excellent. On entry the raw advantage spread falls an order of magnitude
  (0.004-0.031 against 0.087-0.198 in clean runs) and explained variance goes
  to 0.999-1.000 (clean 0.974-0.991). The thresholds did not transfer between
  their lineages, so these alarms compare each run with its own early updates,
  not with their numbers.
* **Entropy inflation** (`entropy_inflation.md`): -330 Elo while every collapse
  indicator stayed healthy; the policy turned indecisive, and its entropy rose
  and stayed up (1.27 -> 1.96). Healthy runs rise transiently and come back, so
  only a sustained rise alarms. A sustained fall alarms too: a saturating
  policy cannot relearn a move it has pushed to near-zero probability.

The baseline is the median of updates BASELINE_SKIP .. BASELINE_SKIP +
BASELINE_UPDATES (the first few are skipped while the learning rate adapts).
Signals are exponential moving averages, alpha EMA. These are alarms, not
stops: five of seven collapsed DeepStruggle runs recovered, and neither
detector predicted which, so the run continues and the alarm is in
`metrics.jsonl` for a person to read.
"""

from __future__ import annotations

import numpy as np

BASELINE_SKIP = 5
BASELINE_UPDATES = 20
EMA = 0.1
ADV_COLLAPSE = 0.25  # advantage-spread EMA below this fraction of baseline
EV_SATURATED = 0.995  # explained-variance EMA at or above this
ENTROPY_HIGH = 1.25  # entropy EMA above this multiple of baseline ...
ENTROPY_LOW = 0.5  # ... or below this multiple ...
SUSTAINED = 25  # ... for this many consecutive updates

SIGNALS = ("adv_std", "explained_variance", "entropy")


def new_state() -> dict:
    return {"early": {k: [] for k in SIGNALS}, "baseline": None, "ema": {},
            "entropy_high_since": None, "entropy_low_since": None}


def _finite(x) -> bool:
    return x is not None and x == x and abs(x) != float("inf")


def check(state: dict, row: dict, it: int) -> tuple[list[str], dict]:
    """Update `state` with one iteration's metrics row; return (alarms, the numbers to log)."""
    for key in SIGNALS:
        x = row.get(key)
        if not _finite(x):
            continue
        ema = state["ema"].get(key)
        state["ema"][key] = x if ema is None else (1 - EMA) * ema + EMA * x
        if state["baseline"] is None and it >= BASELINE_SKIP:
            state["early"][key].append(float(x))
    if state["baseline"] is None and all(len(state["early"][k]) >= BASELINE_UPDATES for k in SIGNALS):
        state["baseline"] = {k: float(np.median(state["early"][k])) for k in SIGNALS}
        state["early"] = {k: [] for k in SIGNALS}
    logged = {"ema": dict(state["ema"]), "baseline": state["baseline"]}
    base = state["baseline"]
    if base is None:
        return [], logged

    alarms = []
    ema = state["ema"]
    if base["adv_std"] > 0 and ema.get("adv_std", base["adv_std"]) < ADV_COLLAPSE * base["adv_std"]:
        alarms.append("advantage_collapse")
    if ema.get("explained_variance", 0.0) >= EV_SATURATED:
        alarms.append("explained_variance_saturated")
    entropy = ema.get("entropy")
    if entropy is not None and base["entropy"] > 0:
        for key, outside, name in (("entropy_high_since", entropy > ENTROPY_HIGH * base["entropy"], "entropy_inflation"),
                                   ("entropy_low_since", entropy < ENTROPY_LOW * base["entropy"], "entropy_collapse")):
            if outside:
                state[key] = state[key] if state[key] is not None else it
                if it - state[key] + 1 >= SUSTAINED:
                    alarms.append(name)
            else:
                state[key] = None
    return alarms, logged
