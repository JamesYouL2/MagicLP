# How quickly can MagicLP learn a new set?

For the per-set strength target, see [Beating Deep v100 on every Limited set](DEEP-V100-PLAN.md). It uses the adaptation results below and adds a direct match requirement on every set.

**Step 1 is done ([E47](research/magiclp-e47-2026-12-17/RESULT.md)): on TRK, 1,000 updates come within two points of 1,500 from the six-set start, but not from MagicLP-7.** Next, confirm that recipe on two sets outside the six-set training (section 2), and measure whether the savings justify maintaining a multi-set model.

This proposal prioritizes single-pass play on new Limited sets. Keep MagicLP-7 as the FRA specialist. Evaluate search separately for players who can afford extra thinking time.

## Evidence as of 2026-12-17

| Experiment | Result | Implication |
|---|---|---|
| [E36](research/magiclp-e36-2026-12-04/summary.json), v431 | MagicLP-7 scored 50.6% head to head against MagicLP-6 on FRA. | A longer FRA run has a small demonstrated payoff. |
| [E42](research/magiclp-e42-2026-12-12/summary.json), v431 | At 1,500 updates on HOB, training on 2,719 human trophy decks beat training on 64 generated decks head to head, 57.8%. | Use human pools throughout. Pool size and deck source changed together. |
| [E43](research/magiclp-e43-2026-12-13/summary.json), v431 | Raising the HOB budget from 1,500 to 4,500 updates improved the score against Deep v67 from 46.9% to 52.9% on matched deals. | Keep a full-budget specialist as a reference on each set. |
| E44, v460 | The six-set model beat its blank-card version 56.7% on unseen TRK, but scored 45.0% against MagicLP-7 on FRA. | A useful starting point can still be a weaker specialist. |
| E45, v460 | On TRK, the six-set start scored 64.9% against the MagicLP-7 start at zero updates on tracking deals. Fresh deals gave 52.4% ± 0.6 points at 250 updates and 49.6% ± 0.6 at 1,500. | The early advantage is real on these deals. The evidence for a lasting advantage is weak. |
| [E47](research/magiclp-e47-2026-12-17/summary.json), v460 | On TRK, against the full 1,500-update recipe, 1,000 updates scored 49.1% ± 0.3 from the six-set start and 48.4% ± 0.3 from MagicLP-7. | Only the six-set start clears the 48% bar. Confirm it before shortening the recipe. |
| [E46](research/magiclp-e46-2026-12-17/summary.json), v460 | E44 repeated with every card mechanic mapped to shared concepts. On unseen TRK it scored 50.5% ± 0.6 against E44's net. | Richer mechanic features alone do not carry more to a new set. Keep E44's net as the six-set start. |

The E44 and E45 write-ups are in PRs #45 and #46. E44 completed its decision matches, but a TLA timeout interrupted the remaining opponent comparisons. E46's write-up is in PR #47.

## 1. Use the existing checkpoints before training again (done: E47)

**Result: confirm `six-k04`.** It scored 49.1% ± 0.3 against `m7-k06`, so its lower bound (48.6%) passes. `m7-k04` scored 48.4% ± 0.3, and its lower bound (47.8%) narrowly misses. `six-k04` also beat `m7-k04`, 51.0% ± 0.3. The head-to-head matches used 8,064 pairs instead of the 2,000 proposed below, because at 2,000 a net truly one point weaker would pass only about 40% of the time. The original proposal follows.

E45 compared starts at equal budgets. Its estimate of updates saved depended on one noisy tracking score against Deep. Directly play **unequal budgets** on the same withheld decks.

| TRK candidate | Opponent | Question |
|---|---|---|
| `six-k04.bin` | `m7-k06.bin` | Can the six-set start save 500 updates? |
| `m7-k04.bin` | `m7-k06.bin` | Would stopping early work anyway? |
| `six-k04.bin` | `m7-k04.bin` | Which start plays better at the cheaper budget? |

Use E45's `nets/` artifacts, verify their provenance, and extend `remote/race.py` to take a mark per side. Both `m7` files are TRK fine-tunes. Each mark represents 250 updates at 100 games per update. Also play all three models against `deep-format-v67` on matched deals. Use the v460 actor with `format-pool-v1` and the original `trk-heldout-64` pod. The default Deep on this pin is v100.

**Proposed decision rule.** Reserve fresh seeds in [the ledger](../ml/mlp_selfplay/remote/seeds.py) after including E44–E46. Use 2,000 mirrored pairs per match. Accept a cheaper candidate for confirmation if its head-to-head score minus two paired standard errors exceeds 48% against the longer run. This allows a two-point loss for one-third fewer training games. Report the paired change against Deep as a separate check.

- If both qualify, prefer the simpler MagicLP-7 start unless `six` beats it by more than two paired standard errors at equal budget.
- If only one qualifies, confirm that recipe. If neither qualifies, retain 1,500 updates as the TRK reference and test the next candidate from section 3. An interval crossing the boundary leaves the saving unproven.
- Report games, recorded decisions, wall time and one-time pretraining cost. For example, a 28-hour pretrain saving one hour per set would need 28 sets to break even. A checkpoint already available costs less to reuse.

## 2. Make the next result predictive

Treat TRK as development data after repeated comparisons. Freeze one candidate, its training budget and the decision rule before evaluating two additional sets excluded from its pretraining. FDN is a candidate if its human pool is sufficient. Use SOS only after replaying the known engine stalls successfully, or reserve the next supported set. FDN has prior exploratory results in [E37](research/magiclp-e37-2026-12-06/RESULT.md), so reserve a genuinely new set for a prospective claim.

For each set, build the same draft-ID split as [HOB](../ml/mlp_selfplay/remote/hob_pool.py), remove matching deck lists across splits and freeze the pack, deck and weight hashes. Measure zero-shot play, 250 updates, the proposed budget and the full baseline. Repeat with two independent training seeds per set. Report each set and seed separately. Paired deal errors measure match noise only. Require the budget test to pass on both sets and both seeds before changing the default. Keep an absolute score against Deep alongside the budget test so a weak baseline is visible.

Record timed-out deals, invalid actions and caps by set. Replay failures on their original seeds. Leave required matches incomplete until resolved. If an engine fix changes the pin, replay both sides on it. Keep public-library results in a separate table when engine or seated knowledge differs.

## 3. Choose the next training experiment

**First try a change to the deals if the short runs fall behind.** E42 makes training coverage worth testing independently of the network. Compare uniform human-deck sampling with a mix of 80% uniform and 20% decks containing underrepresented mechanics for the first 500 updates. Define rarity from the training pool alone, cap repeated decks, then return to uniform sampling for 500 updates. Hold the start, opponent mix, game count and optimizer fixed. Check that rare mechanics actually appear in more decisions. Drop the sampler if exposure improves without a head-to-head gain over uniform sampling on ordinary held-out decks.

**Use E46 to decide whether to change the network (done: [E46](research/magiclp-e46-2026-12-17/RESULT.md) is a "no", so the second case below applies).** Keep E46's original rule. Also read its direct TRK match against E44. The ratio of card value on TRK to FRA can rise when FRA gets weaker. A direct win over E44 by more than two paired standard errors earns a short adaptation trial.

- **If E46 wins**, compare its start with E44 using identical target-set training first. Then change only the target feature table from v1 to v2. E45's driver builds v1 and [`net.split`](../ml/mlp_selfplay/net.py) refits the projection with per-card residuals. Verify identical initial logits before comparing adaptation. This separates the benefit of a better starting policy from continuing to learn with richer features.
- **If E46 stalls**, check whether missing feature combinations occur often in actual play. The v2 registry maps all TRK cards, yet **11 of 178 active mechanics columns** never fire in any of the six training packs. They occur on **36 of 336** TRK cards. Nine of the 11 have the same concept in another role. For example, 17 cards use `cost:counter_kind`. Those unseen columns start at zero and receive no training signal. In the 64 human TRK test decks they are on 122 of 1,654 non-basic cards, about two a deck, so the likely gain is small. If frequent in play, add one shared weight per concept alongside the role-specific weights and compare with v2 under the same budget. Keep the folded Rust weight format.
- **Before a larger encoder rewrite**, count decisions where distinct legal alternatives produce the same action input. [The typed encoder](../src-tauri/sim/examples/mlp_actor/encode.rs) gives keyword choices the same row and maps several actions to the pass slot. Separate equivalent choices from consequential ones using paired rollouts on a sample. Only change the encoding if those choices cost measurable wins. Update [the JSON encoder](../src-tauri/sim/examples/mlp_actor/encode_json.rs) and parity tests together.

## 4. Measure stronger play with search separately

[E35](research/magiclp-e35-2026-12-03/matches.txt) measured a paired gain of 8.8 points against Deep v67 on FRA with MagicLP-6. Run a 400-pair pilot on TRK and HOB with each specialist, comparing raw play and `msearch:6:8:16:1:0.99` against the same Deep on the same deals. Record seconds per game and p95 decision latency. Confirm promising results on fresh pairs. This is the quickest test of stronger play if latency permits. Defer another search imitation run given [E33](research/magiclp-e33-2026-12-03/RESULT.md).

<details>
<summary>Reproduce the static feature counts</summary>

Run from the E45 worktree with `PACKS` pointing to the simulator's `etl/sim` at `fc8054f7e`. Training rows include tokens. Target counts cover printed cards only. These counts measure potential coverage, independent of deck frequency.

```sh
PYTHONPATH=ml/mlp_selfplay python - <<'PY'
import os
from pathlib import Path
import mechanics
import numpy as np

def rows(name, cards_only=False):
    pack = mechanics.load(Path(os.environ["PACKS"]) / f"sim_{name}.json.gz")
    table, _, missing = mechanics.build(pack)
    assert not missing
    return table[1:1 + len(pack["cards"])] if cards_only else table[1:]

source = np.vstack([rows(s) for s in "FRA HOB ECL TMT MSH TLA".split()])
target = rows("TRK", cards_only=True)
seen, active = source.any(0), target.any(0)
unseen = active & ~seen
shared = seen.reshape(len(mechanics.ROLES), -1).any(0)
print(active.sum(), unseen.sum(), target[:, unseen].any(1).sum(), len(target))
print((unseen & np.tile(shared, len(mechanics.ROLES))).sum())
print(dict(zip(np.array(mechanics.columns())[unseen], (target[:, unseen] != 0).sum(0))))
PY
```

</details>
