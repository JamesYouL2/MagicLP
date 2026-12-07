# E38: training on several sets, TRK held out (sim-engine-v431, deep-format-v67)

Three arms continue MagicLP-6 with a feature-only card embedding (train_multi.py): fra (FRA only), multi (FRA, HOB, FDN) and multi-ops (the same plus one column per operation name). TRK is never trained on. zeroshot is E37's MagicLP-6 feature net on TRK. Nets at each mark are the SWA of the last four snapshots.

## Tracking (seed 770,000,000)

| mark | arm | decisions | s/update | TRK vs zeroshot | FRA vs magiclp6 | alarms |
|---|---|---|---|---|---|---|
| 1 | fra | 2,860,767 | 7.4 | 0.506 ± 0.007 | 0.500 ± 0.007 |  |
| 1 | multi | 2,278,401 | 16.2 | 0.538 ± 0.007 | 0.491 ± 0.007 |  |
| 1 | multi-ops | 2,291,810 | 13.4 | 0.533 ± 0.008 | 0.493 ± 0.007 |  |
| 2 | fra | 5,683,369 | 8.6 | 0.515 ± 0.007 | 0.491 ± 0.007 |  |
| 2 | multi | 4,498,289 | 10.9 | 0.551 ± 0.008 | 0.481 ± 0.008 |  |
| 2 | multi-ops | 4,504,047 | 11.5 | 0.534 ± 0.008 | 0.489 ± 0.008 | invalid_action |
| 3 | fra | 8,472,057 | 12.5 | 0.527 ± 0.007 | 0.492 ± 0.008 | invalid_action |
| 3 | multi | 6,758,412 | 13.1 | 0.540 ± 0.008 | 0.478 ± 0.008 |  |
| 3 | multi-ops | 6,731,949 | 12.7 | 0.534 ± 0.008 | 0.489 ± 0.007 | invalid_action |
| 4 | fra | 11,319,305 | 8.3 | 0.520 ± 0.007 | 0.505 ± 0.008 |  |
| 4 | multi | 9,068,076 | 20.4 | 0.557 ± 0.008 | 0.485 ± 0.008 | invalid_action |
| 4 | multi-ops | 8,996,540 | 17.1 | 0.535 ± 0.008 | 0.473 ± 0.008 |  |
| 5 | fra | 14,206,854 | 8.5 | 0.500 ± 0.007 | 0.486 ± 0.008 | invalid_action |
| 5 | multi | 11,375,202 | 12.2 | 0.546 ± 0.008 | 0.461 ± 0.008 | invalid_action |
| 5 | multi-ops | 11,261,506 | 12.6 | 0.550 ± 0.008 | 0.478 ± 0.008 | invalid_action |
| 6 | fra | 17,045,763 | 12.5 | 0.498 ± 0.008 | 0.482 ± 0.008 |  |
| 6 | multi | 13,641,821 | 20.0 | 0.545 ± 0.008 | 0.480 ± 0.008 | invalid_action |
| 6 | multi-ops | 13,544,813 | 22.3 | 0.549 ± 0.008 | 0.463 ± 0.008 | invalid_action |

## Verdict matches (fresh seeds 1,341,000,000 TRK, 1,351,000,000 FRA)

| set | a | b | pairs | score of a |
|---|---|---|---|---|
| TRK | multi | fra | 2000 | 0.550 ± 0.006 |
| TRK | multi-ops | fra | 2000 | 0.560 ± 0.006 |
| TRK | multi-ops | multi | 2000 | 0.505 ± 0.006 |
| TRK | fra | fra:blank | 2000 | 0.482 ± 0.006 |
| TRK | fra | fra:shuffle | 2000 | 0.534 ± 0.006 |
| TRK | fra | zeroshot | 2000 | 0.493 ± 0.005 |
| FRA | fra | fra:blank | 2000 | 0.689 ± 0.006 |
| FRA | fra | magiclp6 | 2000 | 0.489 ± 0.006 |
| TRK | multi | multi:blank | 2000 | 0.530 ± 0.006 |
| TRK | multi | multi:shuffle | 2000 | 0.579 ± 0.006 |
| TRK | multi | zeroshot | 2000 | 0.552 ± 0.006 |
| FRA | multi | multi:blank | 2000 | 0.678 ± 0.006 |
| FRA | multi | magiclp6 | 2000 | 0.469 ± 0.006 |
| TRK | multi-ops | multi-ops:blank | 2000 | 0.528 ± 0.006 |
| TRK | multi-ops | multi-ops:shuffle | 2000 | 0.582 ± 0.006 |
| TRK | multi-ops | zeroshot | 2000 | 0.566 ± 0.006 |
| FRA | multi-ops | multi-ops:blank | 2000 | 0.679 ± 0.006 |
| FRA | multi-ops | magiclp6 | 2000 | 0.467 ± 0.006 |
| TRK | fra | deep-format-v67 | 1000 | 0.245 ± 0.008 |
| TRK | multi | deep-format-v67 | 1000 | 0.281 ± 0.008 |
| TRK | multi-ops | deep-format-v67 | 1000 | 0.296 ± 0.009 |
| TRK | zeroshot | deep-format-v67 | 1000 | 0.249 ± 0.008 |

## Rule

Rule fixed before training: for arm X in {multi, multi-ops}, X helps if X beats fra on TRK by more than 2 paired SE. r_X = ((X vs X-blank on TRK) - 0.5) / ((X vs X-blank on FRA) - 0.5). X works if it helps, r_X >= 0.5 and X beats X-shuffle on TRK by more than 2 SE; helps-not-enough if it helps otherwise; no if it does not help. The call is the better of the two arms' (works > helps, not enough > no). Works: a learned feature encoder trained across sets is a viable phase card encoder. No: multi-set training does not fix E37's collapse with these features.

- fra: card value on FRA +0.189; r_TRK = -0.10 ± 0.03; beats its shuffle True.
- multi: card value on FRA +0.178; r_TRK = 0.17 ± 0.03; beats its shuffle True; beats fra on TRK True.
- multi-ops: card value on FRA +0.179; r_TRK = 0.16 ± 0.03; beats its shuffle True; beats fra on TRK True.
- multi: helps, not enough.
- multi-ops: helps, not enough.

**Call: helps, not enough.**

## Reading

Everything above is the driver's own output (`remote/multiset.py`, plan `plans/e38.json`; box `~/work/runs/e38`,
2026-12-07 00:53–18:25 UTC). No match failed. The `invalid_action` alarm fired on a handful of the 1,500 updates in
every arm, fra included; KL, entropy and explained variance stayed normal.

- **Training on more sets helps on the held-out set.** On TRK, multi beats fra 0.550 ± 0.006 and multi-ops beats it
  0.560 ± 0.006 (9–10 SE). The operation-count columns add nothing measurable (multi-ops vs multi 0.505 ± 0.006).
- **But the card rows still carry little on TRK.** Each arm beats its own blank net by 0.03 on TRK against 0.18 on FRA,
  so r_TRK is 0.17 (multi) and 0.16 (multi-ops). That is the same fraction E37's zero-shot net got on HOB and FDN. fra
  repeats E37's TRK result (r −0.10: its card rows are worse than none there). The features are not noise: every arm beats its
  shuffled net on TRK, multi by 0.58.
- **Part of the gain is not card knowledge.** multi beats fra by 0.050 on TRK but beats its own blank by only 0.030, so
  the body trained on three sets plays the unseen set somewhat better as well.
- **TRK play is still far below FRA play.** Against Deep v67 on TRK: fra 0.245, zeroshot 0.249, multi 0.281,
  multi-ops 0.296. On FRA, MagicLP-6 scores 0.678 against the same opponent (E37). Multi-set training closes about a tenth
  of that gap.
- **More training would not change this.** multi's TRK score against zeroshot was 0.538 at mark 1 and stayed between 0.540
  and 0.557 through mark 6; fra's stayed between 0.498 and 0.527. Whatever three sets teach, they teach in the first 250
  updates.
- **It costs some FRA strength.** Against MagicLP-6 on FRA: fra 0.489, multi 0.469, multi-ops 0.467. Some of that is the
  feature-only embedding itself (fra also lost its per-card deltas); about 0.02 more is the cost of sharing the
  training with HOB and FDN.

## Decision (2026-12-07)

By the rule, multi-set training **helps, not enough**: training on FRA, HOB and FDN makes TRK play measurably better, but a
card encoder built on these features still carries a sixth of its home-set value to a set it has not seen. That rules out a
shared card encoder trained on a few sets as the way to make a phase bot work across formats. Training the net in each
format's own cards, the hybrid route in the engine-port notes, stays the way forward. A shared encoder would need much
richer card inputs (rules text or the parsed ability tree rather than operation families) or far more training sets, and
the flat tracking says a longer run on these three would not get there. No net from E38 is promoted.
