# E43: the long run on human decks (HOB, sim-engine-v431, Deep v67)

One arm, human: E42's arm (MagicLP-7 with feature card rows, E36's recipe, train.py, 2,719 human trophy decks) continued from its mark 6 to mark 18. Marks 0-6 are E42's. It is scored against Deep v67 on hob-heldout-v1; nets at each mark are the SWA of the last four snapshots. For reference, MagicLP-7 scores 0.672 ± 0.006 against Deep v67 on FRA (E36).

## Tracking against Deep v67 (seed 770,000,000, 1,000 pairs)

| mark | arm | updates | box hours | decisions | s/update | vs Deep | vs random | alarms |
|---|---|---|---|---|---|---|---|---|
| 0 | human | 0 | 0 | 0 | | 0.282 ± 0.009 | | |
| 1 | human | 250 | 0.6 | 1,926,042 | 9.3 | 0.386 ± 0.009 | 0.998 | kl_spike |
| 2 | human | 500 | 1.3 | 3,754,552 | 9.0 | 0.417 ± 0.009 | 0.993 | invalid_action |
| 3 | human | 750 | 1.9 | 5,594,011 | 8.5 | 0.431 ± 0.009 | 0.994 |  |
| 4 | human | 1000 | 2.6 | 7,406,798 | 10.4 | 0.446 ± 0.009 | 0.988 | invalid_action |
| 5 | human | 1250 | 3.3 | 9,212,620 | 10.0 | 0.469 ± 0.009 | 0.993 | invalid_action |
| 6 | human | 1500 | 3.9 | 11,006,334 | 9.0 | 0.467 ± 0.009 | 0.989 |  |
| 7 | human | 1750 | 5.5 | 12,798,345 | 22.6 | 0.483 ± 0.009 | 0.998 | invalid_action |
| 8 | human | 2000 | 6.6 | 14,630,824 | 16.0 | 0.501 ± 0.009 | 0.991 |  |
| 9 | human | 2250 | 7.5 | 16,664,961 | 12.7 | 0.506 ± 0.009 | 0.995 | invalid_action |
| 10 | human | 2500 | 8.2 | 18,598,955 | 10.5 | 0.499 ± 0.009 | 0.993 | invalid_action, kl_spike |
| 11 | human | 2750 | 9.2 | 20,468,569 | 13.7 | 0.490 ± 0.009 | 0.998 |  |
| 12 | human | 3000 | 10.0 | 22,405,247 | 11.8 | 0.517 ± 0.009 | 0.998 |  |
| 13 | human | 3250 | 11.1 | 24,623,324 | 16.8 | 0.503 ± 0.009 | 0.994 | invalid_action |
| 14 | human | 3500 | 12.2 | 26,810,328 | 15.8 | 0.508 ± 0.009 | 0.996 |  |
| 15 | human | 3750 | 13.0 | 29,190,933 | 11.5 | 0.522 ± 0.009 | 0.994 | invalid_action |
| 16 | human | 4000 | 14.0 | 31,463,034 | 13.8 | 0.521 ± 0.009 | 0.996 | kl_spike |
| 17 | human | 4250 | 15.0 | 33,482,864 | 14.7 | 0.518 ± 0.009 | 0.996 |  |
| 18 | human | 4500 | 16.3 | 35,472,449 | 18.7 | 0.528 ± 0.009 | 0.999 | invalid_action |

## Verdict matches (fresh seed 1,451,000,000; human is the mark-18 SWA, mark6 is E42's)

| a | b | pairs | score of a |
|---|---|---|---|
| human | deep-format-v67 | 2000 | 0.528 ± 0.006 |
| mark6 | deep-format-v67 | 2000 | 0.469 ± 0.006 |
| human | mark6 | 2000 | 0.542 ± 0.006 |

## Rule

Rule fixed before training. Climb: human beats mark6 head to head by more than 2 paired SE means twelve more marks still made the net stronger. Cost (E39's bands): cheap if human scores >= 0.60 against Deep v67; partial if below 0.60 but above 0.50; costly otherwise. Description only: the slope of the tracking curve over marks 13-18, and what it implies for the distance left to 0.672.

- Cost: human scores 0.528 against Deep v67: **partial**.
- Climb (human beats E42's mark-6 net head to head, 0.542): **True**.

## Reading

Everything above is the driver's own output (`remote/humanlong.py`, plan `plans/e43.json`; box `~/work/runs/e43`,
2026-12-14 02:25–16:04 UTC with a stop at update 1,570 and a restart from the saved state). All 15 matches had no
errors and no invalid actions.

**Twelve more marks made the HOB net stronger, but slowly, and it is still well short of FRA strength.**

- The mark-18 net beats E42's mark-6 net 0.542 ± 0.006 head to head (7 SE) and scores 0.528 ± 0.006 against Deep
  v67 on hob-heldout-v1, against 0.469 ± 0.006 for mark 6 on the same deals: +0.06 for three times the training.
  It is the first HOB net above 0.50 against Deep v67. MagicLP-7 scores 0.672 on FRA.
- The curve bends early. Tracking gained 0.016 per mark over marks 1–6, then 0.004 per mark over marks 7–12 and
  again over 13–18. At the late slope the remaining 0.14 to FRA strength would take about 33 more marks (8,000
  updates, 50 box hours or more), if the slope held; nothing here says it would.
- Training raised `invalid_action` in 7 of the 12 new marks and `kl_spike` twice, as in E39–E42; none reached
  evaluation. Updates were slower than in E42 (11–23 s against 9–10 s) because the box was shared with other work
  for part of the run.

## Decision

E43 is **partial** by its rule. Training a new set from MagicLP-7 on human decks gets to Deep v67's level in about
2,000 updates (8 marks, 0.501) and then climbs at about 0.004 per 250 updates. More of the same run is not a good
use of the box. E44 tests the other route: one net trained on six sets at once, scored also on a set it never trains on (TRK).
