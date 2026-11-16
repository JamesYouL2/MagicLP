# E17: a wider and a deeper network, from MagicLP, CPU only

Soup of both seeds' SWAs per arm. Tracking seeds 770M/780M (Deep on 770M only).

| mark | decisions/seed | arm | vs MagicLP | vs Deep v21 | vs control |
|---|---|---|---|---|---|
| 1 | 2,691,814 | control | 0.511 ± 0.005 | 0.699 ± 0.009 |  |
| 1 | 2,697,693 | deep | 0.509 ± 0.005 | 0.697 ± 0.009 | 0.501 ± 0.005 |
| 1 | 2,682,760 | wide | 0.510 ± 0.005 | 0.692 ± 0.009 | 0.498 ± 0.005 |
| 2 | 5,314,563 | control | 0.519 ± 0.005 | 0.698 ± 0.009 |  |
| 2 | 5,327,230 | deep | 0.511 ± 0.005 | 0.702 ± 0.009 | 0.505 ± 0.005 |
| 2 | 5,234,104 | wide | 0.504 ± 0.005 | 0.697 ± 0.009 | 0.501 ± 0.005 |
| 3 | 7,877,118 | control | 0.519 ± 0.005 | 0.707 ± 0.009 |  |
| 3 | 7,931,353 | deep | 0.505 ± 0.005 | 0.704 ± 0.009 | 0.494 ± 0.005 |
| 3 | 7,733,623 | wide | 0.505 ± 0.005 | 0.696 ± 0.009 | 0.493 ± 0.005 |
| 4 | 10,427,710 | control | 0.515 ± 0.005 | 0.701 ± 0.009 |  |
| 4 | 10,475,652 | deep | 0.511 ± 0.005 | 0.698 ± 0.009 | 0.495 ± 0.005 |
| 4 | 10,242,990 | wide | 0.515 ± 0.005 | 0.696 ± 0.009 | 0.500 ± 0.005 |
| 5 | 13,031,611 | control | 0.514 ± 0.005 | 0.698 ± 0.009 |  |
| 5 | 13,068,345 | deep | 0.515 ± 0.006 | 0.699 ± 0.009 | 0.496 ± 0.005 |
| 5 | 12,796,041 | wide | 0.516 ± 0.005 | 0.699 ± 0.009 | 0.497 ± 0.005 |
| 6 | 15,571,324 | control | 0.508 ± 0.005 | 0.698 ± 0.009 |  |
| 6 | 15,649,123 | deep | 0.512 ± 0.005 | 0.707 ± 0.009 | 0.500 ± 0.005 |
| 6 | 15,314,246 | wide | 0.515 ± 0.005 | 0.701 ± 0.009 | 0.499 ± 0.005 |

## Verdict, fresh seeds 890,000,000 / 900,000,000

- `wide` against `control`: 0.492 ± 0.005 (seeds 0.491 / 0.493): no win.
- `deep` against `control`: 0.492 ± 0.006 (seeds 0.493 / 0.490): no win.

Same seeds, description only:

- control: vs MagicLP 0.519 ± 0.005, vs Deep v21 0.705 ± 0.006.
- deep: vs MagicLP 0.503 ± 0.006, vs Deep v21 0.699 ± 0.006.
- wide: vs MagicLP 0.504 ± 0.005, vs Deep v21 0.695 ± 0.006.

Speed, last mark trained:

- control: 5.2 s per update (actor 1.2 s, learner 3.8 s), 1,951 recorded decisions per second.
- deep: 5.5 s per update (actor 1.4 s, learner 4.0 s), 1,864 recorded decisions per second.
- wide: 12.0 s per update (actor 2.5 s, learner 9.2 s), 842 recorded decisions per second.

Heldout-64, 1,000 mirrored deals per report. The rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

## Reading (2026-11-16)

- **A larger network did not help.** Starting from MagicLP (`magiclp-2.bin`), the
  wide arm (object 256, trunk 1024, head 512, against 128/512/256) and the deep arm
  (three trunk layers against two) each scored 0.492 against the control after
  15.3-15.6M decisions per seed. Both are below 0.5 on both seeds, by about 1.5
  standard errors, so the rule reads no win and the data do not show a loss either.
  MagicLP stays `magiclp-2.bin`.
- **The arms started level.** `grow.py` enlarges a net without changing what it
  plays: the old weights are copied, weights from new inputs to old units are zero,
  and an added trunk layer is the identity. Before launch each grown net scored
  exactly 0.500 against MagicLP over 200 mirrored deals. Any difference at mark 6
  therefore comes from training.
- **The larger nets moved further per update and gained nothing from it.** Median
  KL per update was 0.0013 for the control and 0.0018 for both grown arms (clip
  fraction 0.0044 against 0.0064-0.0067), at the same learning-rate cap of 1e-4.
  No run stopped early or skipped an update in 1,500 updates.
- **Only the control improved on MagicLP on the fresh seeds:** 0.519 ± 0.005,
  against 0.503 (deep) and 0.504 (wide). On the tracking seeds the three arms
  stayed within 0.015 of each other at every mark, and the order changed from
  mark to mark, so the tracking tables carry no ranking.
- **Width is expensive on CPU.** The wide arm took 12.0 s per update against 5.2 s
  (learner 9.2 s against 3.8 s) and recorded 842 decisions per second against
  1,951. The deep arm cost 6% more than the control. The whole run took 21 hours
  on 16 virtual cores.
- **What this does not test.** Every arm continued an already-trained network for
  15M decisions. A larger network cloned from Deep and trained from the start, as
  in E11, could behave differently; that run was not made.
- **Taken with E13, E14 and E16:** step size, batch size, the logit-gap penalty, a
  frozen teacher, the gauntlet opponent and now network size are each worth 0.02
  or less from this starting point.
