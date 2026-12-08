# E39: what a new set costs (HOB, sim-engine-v431, Deep v67)

Three arms train on HOB only with train.py: warm (MagicLP-7 with feature card rows), blank (MagicLP-7 with every card row its mean FRA card row) and scratch (a fresh net). Each is scored against Deep v67 on hob-heldout-v1. Nets at each mark are the SWA of the last four snapshots. For reference, MagicLP-7 scores 0.672 ± 0.006 against Deep v67 on FRA (E36).

## Tracking against Deep v67 (seed 770,000,000, 1,000 pairs)

| mark | arm | updates | box hours | decisions | s/update | vs Deep | vs random | alarms |
|---|---|---|---|---|---|---|---|---|
| 0 | warm | 0 | 0 | 0 | | 0.282 ± 0.009 | | |
| 0 | blank | 0 | 0 | 0 | | 0.256 ± 0.009 | | |
| 0 | scratch | 0 | 0 | 0 | | 0.000 ± 0.000 | | |
| 1 | warm | 250 | 0.5 | 1,916,008 | 7.7 | 0.342 ± 0.009 | 0.984 | invalid_action |
| 1 | blank | 250 | 0.6 | 1,859,672 | 8.1 | 0.317 ± 0.009 | 0.986 | invalid_action |
| 1 | scratch | 250 | 0.3 | 1,591,536 | 4.3 | 0.105 ± 0.006 | 0.906 | entropy_collapse, invalid_action, kl_spike |
| 2 | warm | 500 | 1.1 | 3,754,303 | 7.7 | 0.356 ± 0.009 | 0.988 | invalid_action |
| 2 | blank | 500 | 1.0 | 3,660,033 | 6.9 | 0.355 ± 0.009 | 0.978 | invalid_action |
| 2 | scratch | 500 | 0.9 | 3,259,701 | 8.5 | 0.116 ± 0.007 | 0.906 | entropy_collapse, invalid_action |
| 3 | warm | 750 | 1.6 | 5,641,300 | 8.0 | 0.381 ± 0.009 | 0.993 |  |
| 3 | blank | 750 | 1.8 | 5,467,190 | 10.7 | 0.372 ± 0.009 | 0.990 |  |
| 3 | scratch | 750 | 1.2 | 5,202,890 | 4.5 | 0.130 ± 0.007 | 0.914 | entropy_collapse, invalid_action, kl_spike |
| 4 | warm | 1000 | 3.0 | 7,567,452 | 20.5 | 0.401 ± 0.009 | 0.991 | invalid_action |
| 4 | blank | 1000 | 2.5 | 7,300,386 | 10.2 | 0.394 ± 0.009 | 0.991 | invalid_action |
| 4 | scratch | 1000 | 1.6 | 8,182,748 | 6.4 | 0.113 ± 0.006 | 0.890 | brier_skill_nonpositive, entropy_collapse, kl_spike |
| 5 | warm | 1250 | 3.6 | 9,481,517 | 8.6 | 0.407 ± 0.009 | 0.994 | invalid_action |
| 5 | blank | 1250 | 3.2 | 9,144,946 | 9.6 | 0.408 ± 0.009 | 0.994 | invalid_action |
| 5 | scratch | 1250 | 2.3 | 11,722,889 | 9.8 | 0.098 ± 0.006 | 0.886 | brier_skill_nonpositive, entropy_collapse, invalid_action, kl_spike |
| 6 | warm | 1500 | 4.7 | 11,425,797 | 14.8 | 0.419 ± 0.009 | 0.993 | invalid_action |
| 6 | blank | 1500 | 3.7 | 10,999,206 | 7.2 | 0.402 ± 0.009 | 0.991 | invalid_action |
| 6 | scratch | 1500 | 2.9 | 15,094,385 | 7.6 | 0.078 ± 0.006 | 0.895 | brier_skill_nonpositive, entropy_collapse, invalid_action, kl_spike |

## Verdict matches (fresh seed 1,361,000,000, mark-6 SWAs)

| a | b | pairs | score of a |
|---|---|---|---|
| warm | deep-format-v67 | 2000 | 0.400 ± 0.006 |
| blank | deep-format-v67 | 2000 | 0.393 ± 0.006 |
| scratch | deep-format-v67 | 2000 | 0.083 ± 0.004 |
| warm | scratch | 2000 | 0.845 ± 0.005 |
| warm | blank | 2000 | 0.497 ± 0.006 |

## Rule

Rule fixed before training. Cost: cheap if warm scores >= 0.60 against Deep v67 (a new set costs at most 1,500 updates from MagicLP-7); partial if warm is below 0.60 but more than 0.10 above its own mark-0 tracking score; costly otherwise. Body: warm beats scratch by more than 2 paired SE means MagicLP's trained body carries to a new set through fine-tuning. Start: warm beats blank by more than 2 paired SE means the card-feature start matters. Description only: the first mark at which each arm's tracking score reaches 0.60, in updates and box hours.

- Cost: warm scores 0.400 against Deep v67, +0.118 on its start: **partial**.
- Body (warm beats scratch): **True**.
- Start (warm beats blank): **False**.

## Reading

Everything above is the driver's own output (`remote/newset.py`, plan `plans/e39.json`; box `~/work/runs/e39`,
2026-12-07 20:43 – 2026-12-08 08:57 UTC). No match failed. The `invalid_action` alarm fired on 8–11 of each arm's 1,500
updates, one invalid action each time (about 1 in 15,000 games), as in E38.

- **A new set is not cheap from MagicLP-7.** After 1,500 updates (11.4M decisions, 4.7 box hours) warm scores 0.400 ± 0.006
  against Deep v67 on HOB. MagicLP-7 scores 0.672 against the same Deep on FRA. Fine-tuning closed about 30% of that gap
  (0.282 → 0.400 out of 0.282 → 0.672).
- **It had not stopped climbing.** warm's tracking score gained +0.060, +0.015, +0.025, +0.020, +0.006 and +0.012 over the
  six marks, so about +0.01 per 250 updates at the end. At that pace 0.60 is many more marks away, but a longer run would
  still gain. The lr cap of 1e-4 (E36's fine-tuning recipe) may be what holds the pace down; MagicLP-1's PPO used 3e-4.
- **The card-feature start does not matter.** warm starts 0.027 above blank (0.282 vs 0.256), but by mark 2 the two are
  level and the verdict match is even (warm vs blank 0.497 ± 0.006). Learned per-card rows catch up with the feature rows
  within ~500 updates, so E37's feature map is not needed to start a new set.
- **The body matters, but the scratch arm is a weak baseline.** warm beats scratch 0.845 ± 0.005, and scratch reaches only
  0.083 against Deep. But scratch's run was unhealthy throughout (entropy 0.08 against warm's 0.27, entropy_collapse and
  kl_spike alarms at every mark, Brier skill below zero from mark 4), and its score against Deep fell from 0.130 at mark 3
  to 0.078 at mark 6. So "body = True" says that MagicLP-7's body beats pure PPO from a blank net at lr cap 3e-3, which
  MagicLP itself never used: every MagicLP descends from a clone of Deep (E11: clone + one DAgger round scored 0.483
  against its teacher before any PPO).
- **That makes a clone the missing arm.** E11's clone + DAgger start (0.483 against the teacher) is already above where
  warm ends (0.400). On HOB, a verdict match against Deep v67 (4,000 games, half of them with Deep seated) took under 4
  minutes, so 100,000 Deep v67 self-play games for cloning are about 3 box hours, less than warm's 4.7.

## Decision (2026-12-08)

By the rule, a new set's cost from MagicLP-7 is **partial**: fine-tuning on HOB lifts warm by 0.118 but leaves it at 0.400
against Deep v67, far from the 0.60 bar and from MagicLP-7's 0.672 on FRA. MagicLP-7's body carries (warm ≫ scratch),
but the card-feature start does not (warm = blank). Because the scratch arm collapsed and is not the recipe MagicLP was
built with, E39 does not show that fine-tuning MagicLP-7 is the cheapest way to a new set. The next test is the original
recipe on HOB: clone Deep v67 (bc.py, plus one DAgger round), then PPO, against warm continued at the same box hours. No
net from E39 is promoted.
