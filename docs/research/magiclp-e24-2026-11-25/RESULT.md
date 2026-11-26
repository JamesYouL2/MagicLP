# E24: MagicLP on sim-engine-v277, retrained against Deep v26

Simulator f1a18443d (sim-engine-v277); seated Deep deep-format-v26. The incumbent is magiclp5 (`magiclp/magiclp-5.bin`, sha256 3a1682127342…).

## Baseline on the new engine, seeds 770,000,000 / 780,000,000

- magiclp5 against Deep v26: 0.717 ± 0.006.
- magiclp5 against Deep v21: 0.728 ± 0.006.
- Deep v26 against Deep v21: 0.526 ± 0.007 (seed 770,000,000 only).

## Retraining from magiclp5

L_k is the soup of both seeds' SWAs at mark k (250 updates per mark). Tracking against magiclp5 on both seeds (4,000 deals each); Deep v26 on 770,000,000 only (1,000 deals).

| mark | decisions/seed | vs magiclp5 | vs Deep v26 | vs 4 marks back | adv std | expl. var | s/update |
|---|---|---|---|---|---|---|---|
| 1 | 2,874,752 | 0.504 ± 0.002 | 0.716 ± 0.009 |  | 0.130 | 0.844 | 6.5 |
| 2 | 5,646,179 | 0.503 ± 0.003 | 0.710 ± 0.009 |  | 0.131 | 0.839 | 6.5 |
| 3 | 8,421,943 | 0.503 ± 0.003 | 0.716 ± 0.009 |  | 0.131 | 0.838 | 6.1 |
| 4 | 11,271,712 | 0.507 ± 0.003 | 0.716 ± 0.009 |  | 0.131 | 0.840 | 5.9 |
| 5 | 14,127,716 | 0.511 ± 0.003 | 0.708 ± 0.009 | 0.500 ± 0.005 | 0.131 | 0.838 | 5.7 |
| 6 | 16,953,007 | 0.504 ± 0.003 | 0.710 ± 0.009 | 0.499 ± 0.005 | 0.130 | 0.843 | 5.8 |
| 7 | 19,802,516 | 0.503 ± 0.003 | 0.724 ± 0.009 | 0.503 ± 0.005 | 0.130 | 0.841 | 5.7 |
| 8 | 22,641,955 | 0.506 ± 0.003 | 0.718 ± 0.009 | 0.497 ± 0.005 | 0.131 | 0.841 | 5.7 |
| 9 | 25,453,049 | 0.501 ± 0.003 | 0.717 ± 0.009 | 0.510 ± 0.005 | 0.129 | 0.840 | 5.7 |
| 10 | 28,279,671 | 0.504 ± 0.003 | 0.718 ± 0.009 | 0.497 ± 0.005 | 0.130 | 0.845 | 6.0 |
| 11 | 31,073,578 | 0.506 ± 0.003 | 0.732 ± 0.009 | 0.511 ± 0.005 | 0.130 | 0.842 | 5.8 |
| 12 | 33,848,603 | 0.504 ± 0.003 | 0.726 ± 0.009 | 0.510 ± 0.005 | 0.130 | 0.844 | 5.7 |
| 13 | 36,648,249 | 0.511 ± 0.003 | 0.707 ± 0.009 | 0.506 ± 0.005 | 0.131 | 0.841 | 5.8 |
| 14 | 39,436,723 | 0.507 ± 0.003 | 0.706 ± 0.009 | 0.504 ± 0.005 | 0.131 | 0.839 | 5.9 |
| 15 | 42,184,949 | 0.509 ± 0.003 | 0.716 ± 0.009 | 0.513 ± 0.005 | 0.131 | 0.842 | 5.7 |
| 16 | 44,998,247 | 0.511 ± 0.003 | 0.728 ± 0.009 | 0.499 ± 0.005 | 0.131 | 0.839 | 6.0 |

Stopped after mark 16: budget. Best mark: 16.

## Verdict, fresh seeds 1,030,000,000 / 1,040,000,000

- L_16 against magiclp5: 0.504 ± 0.003 (4,000 deals per seed; seeds 0.500 / 0.508): no win.
- Same seeds, description only: against Deep v26 0.719 ± 0.006.

Heldout-64, mirrored deals. Fixed budget of 16 marks. The verdict rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

## Reading

Everything above is the driver's own output (`remote/retrain.py --plan plans/e24.json`; box `~/work/runs/e24`).
Launched 2026-11-25 about 17:45 UTC, finished 2026-11-26 07:34 UTC (13.8 hours). No run stopped on a
skipped, invalid or KL-spike update (`failed` is empty).

- **No win: MagicLP-5 stays.** L_16 scores 0.504 ± 0.003 against magiclp5 on unused seeds 1030M/1040M
  (0.500 / 0.508). The rule needs more than 2 pooled standard errors (0.006) above 0.5 and a score above
  0.5 on both seeds; it meets neither.
- **The new engine did not open anything up.** On sim-engine-v277 MagicLP-5 scores 0.717 ± 0.006 against
  Deep v26 and 0.728 ± 0.006 against Deep v21, and Deep v26 beats Deep v21 only 0.526 ± 0.007. About 45M
  more decisions per seed on that engine moved the tracking score against magiclp5 to 0.506 on average
  (0.505 over marks 1–8, 0.507 over marks 9–16), and the verdict seeds give 0.504.
- **The lookback says the same.** Against the soup four marks back it averages 0.504 over marks 5–16
  (0.497–0.513 per mark), so the runs drift around MagicLP-5 rather than climb. Against Deep v26 the
  tracking score stays at 0.706–0.732, within its ± 0.009 per mark.
- adv std and explained variance stay flat (0.129–0.131 and 0.838–0.845). Per-update times are 5.7–6.5 s.

## Decision (2026-11-26)

MagicLP-5 (`magiclp-5.bin`, sha256 `3a168212…`) stays MagicLP; nothing is promoted. This confirms E23's
conclusion on the current engine: the fixed recipe (GAE λ 0.9, learning-rate cap 1e-4, two seeds, SWA
soup, Deep as a 30% gauntlet partner) is spent, whichever Deep it trains against. The next runs change what
MagicLP trains against rather than how long: E25, an exploiter trained only against a frozen MagicLP-5
(`remote/train_arms.py`), then E26, a league of past MagicLPs, Deep and the exploiter beside a control arm,
then E27, larger nets.
