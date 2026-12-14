# E42: the new-set gap and the training decks (HOB, sim-engine-v431, Deep v67)

One arm, human: E39's warm arm (MagicLP-7 with feature card rows, E36's recipe, train.py) trained on 2,719 human trophy decks (hob-pool-all) instead of the 64 generated decks of hob-generated-v1. It is scored against Deep v67 on hob-heldout-v1; nets at each mark are the SWA of the last four snapshots. The E39 warm column is that run's tracking score at the same mark, on the same deals. For reference, MagicLP-7 scores 0.672 ± 0.006 against Deep v67 on FRA (E36).

## Tracking against Deep v67 (seed 770,000,000, 1,000 pairs)

| mark | arm | updates | box hours | decisions | s/update | vs Deep | E39 warm | vs random | alarms |
|---|---|---|---|---|---|---|---|---|---|
| 0 | human | 0 | 0 | 0 | | 0.282 ± 0.009 | 0.282 | | |
| 1 | human | 250 | 0.6 | 1,926,042 | 9.3 | 0.386 ± 0.009 | 0.342 | 0.998 | kl_spike |
| 2 | human | 500 | 1.3 | 3,754,552 | 9.0 | 0.417 ± 0.009 | 0.356 | 0.993 | invalid_action |
| 3 | human | 750 | 1.9 | 5,594,011 | 8.5 | 0.431 ± 0.009 | 0.381 | 0.994 |  |
| 4 | human | 1000 | 2.6 | 7,406,798 | 10.4 | 0.446 ± 0.009 | 0.401 | 0.988 | invalid_action |
| 5 | human | 1250 | 3.3 | 9,212,620 | 10.0 | 0.469 ± 0.009 | 0.407 | 0.993 | invalid_action |
| 6 | human | 1500 | 3.9 | 11,006,334 | 9.0 | 0.467 ± 0.009 | 0.419 | 0.989 |  |

## Verdict matches (fresh seed 1,441,000,000, mark-6 SWAs)

| a | b | pairs | score of a |
|---|---|---|---|
| human | deep-format-v67 | 2000 | 0.460 ± 0.007 |
| e39warm | deep-format-v67 | 2000 | 0.392 ± 0.007 |
| human | e39warm | 2000 | 0.578 ± 0.006 |

## Rule

Rule fixed before training. Pool: human beats the reference head to head by more than 2 paired SE means the training decks are a cause of the new-set gap. Cost (E39's bands): cheap if human scores >= 0.60 against Deep v67; partial if below 0.60 but more than 0.10 above E39 warm's 0.400; costly otherwise. Description only: the tracking curve against E39 warm's at equal updates, and whether human is still climbing at mark 6.

- Cost: human scores 0.460 against Deep v67: **costly**.
- Pool (human beats E39 warm head to head, 0.578): **True**.

## Reading

**The training decks were a cause of the HOB gap, and the human pool gives the best HOB net so far. It is still far from FRA strength.**

| net (mark-6 SWA) | trained on | vs Deep v67 on hob-heldout-v1 (2,000 pairs) | box hours |
|---|---|---|---|
| human (E42) | 2,719 human trophy decks | 0.460 ± 0.007 | 3.9 |
| E39 warm | 64 generated decks | 0.392 ± 0.007 (same deals) | 4.7 |
| E40 clone-warm | 64 generated decks | 0.438 ± 0.007 (E40's seed) | 4.2 + 7.8 |

The two nets share a start, a recipe and a seed; only the decks differ. Head to head, human scores 0.578 ± 0.006 against E39 warm, about 13 SE. It leads at every mark from the first, by 0.04–0.06. The three verdict matches and the seven tracking matches had no errors and no invalid actions; 11–22 of 4,000 verdict games hit the length cap.

**Why the decks mattered (hobwhy, box-only, seed 1,431,000,000, 1,000 pairs against Deep v67).** Before E42, each net was scored on the decks it trained on:

| net | set | on its training decks | on held-out decks | gap |
|---|---|---|---|---|
| MagicLP-7 | FRA | 0.663 ± 0.009 | 0.672 ± 0.006 | −0.01 |
| equal-budget clone of Deep v67 (hobcheck) | FRA | 0.306 ± 0.009 | 0.293 ± 0.009 | +0.01 |
| E40 clone-warm | HOB | 0.528 ± 0.008 | 0.438 ± 0.007 | +0.09 |
| E40 clone | HOB | 0.440 ± 0.009 | 0.360 ± 0.006 | +0.08 |
| E39 warm | HOB | 0.463 ± 0.009 | 0.400 ± 0.006 | +0.06 |
| equal-budget clone of Deep v67 (hobcheck) | HOB | 0.269 ± 0.008 | 0.214 ± 0.008 | +0.06 |
| Deep v20 (fixed bot, control) | HOB | 0.413 ± 0.008 | 0.412 ± 0.008 | 0.00 |

- FRA trains on 2,139 human trophy decks and has no such gap. HOB trained on 64 bot-drafted decks: 10.8% of the held-out decks' nonbasic card slots are cards those decks never play (17 cards, mostly the set's nonbasic lands), and every held-out deck has at least one.
- A fixed bot scores the same on both HOB pools, so the human decks are not simply harder to win with.
- E42's net scores 0.460 on the held-out decks, which is what E39 warm scored on its own training decks (0.463). Training on human decks recovers the whole gap for this arm.
- The specialisation runs both ways. On the generated decks, on the same deals, E42's net scores 0.428 ± 0.009 against E39 warm's 0.463. It gives up about 0.035 off its own pool; E39 warm gives up 0.065.

**The clone shows the same thing at smaller size.** An equal-budget clone of Deep v67 (20,000 games, 6 epochs, seed 43; hobcheck's recipe) trained on the human pool scores 0.252 ± 0.008 on hob-heldout-v1, against 0.214 ± 0.008 from the generated pool and 0.293 ± 0.009 for the FRA clone on FRA. The human pool closes about half of the clone's set gap. Its held-out imitation accuracy is lower than the generated-pool clone's (0.786 against 0.809): accuracy on 64 decks flattered that clone.

**What is left.** 0.46 on HOB against 0.67 on FRA. The decks were worth about 0.07 of a gap of 0.28.
- With matched human pools and equal budgets, the HOB clone still trails the FRA clone by 0.04. Blocks remain the largest share of its misses outside priority (17% of misses, 51% accuracy).
- PPO on the human pool added +0.18 over the zero-shot start in 11M decisions. Tracking reads 0.446, 0.469 and 0.467 at marks 4–6: the last mark is flat, but one mark at ± 0.009 cannot tell a plateau from noise.
- Training self-play raised `invalid_action` in three of the six marks, as in E39 and E40; none reached evaluation.

**E38–E40 read again.** Their HOB scores are low by 0.06–0.09 for a reason that has nothing to do with the start or the recipe. Their arms all trained on the same 64 decks, so the order between arms stands, and so does "costly": E42 is still under 0.50. What doesn't stand is E40's guess that only the long climb is missing; part of what was missing was the decks.

## Decision

- **Train new sets on human trophy decks.** `remote/hob_pool.py` builds the pool from a `decklogic-etl sim-trophy` export of 17Lands' game data, by FRA's pool-all convention (unreserved drafts only). hob-generated-v1 should not be used for training again.
- **New-set cost stays costly by the rule** (0.460 < 0.50), but the bar moved: 0.46 in 3.9 box hours with no imitation stage, against E40's 0.44 in 12.
- **Next: E43, the long run E40 asked for, on the human pool.** Continue this arm past mark 6 with the same recipe and see whether it keeps climbing toward 0.60.
- Shards of the human-pool clone are deleted except `imit-039`; `~/work/runs/hobwhy` holds the phase-1 evals.
