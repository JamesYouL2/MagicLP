# E16: training against deep-format-v21, from MagicLP, CPU only

Soup of both seeds' SWAs per arm. Tracking seeds 770M/780M (Deep on 770M only).

| mark | decisions/seed | arm | vs MagicLP | vs v21 | vs v20 | v21 arm vs control |
|---|---|---|---|---|---|---|
| 1 | 2,670,507 | v21 | 0.512 ± 0.004 | 0.698 ± 0.009 | 0.728 ± 0.009 | 0.502 ± 0.004 |
| 1 | 2,662,533 | control | 0.509 ± 0.005 | 0.706 ± 0.009 | 0.737 ± 0.009 |  |
| 2 | 5,269,118 | v21 | 0.519 ± 0.005 | 0.698 ± 0.009 | 0.721 ± 0.009 | 0.501 ± 0.005 |
| 2 | 5,214,039 | control | 0.511 ± 0.005 | 0.688 ± 0.009 | 0.723 ± 0.009 |  |
| 3 | 7,866,592 | v21 | 0.516 ± 0.005 | 0.699 ± 0.009 | 0.723 ± 0.009 | 0.505 ± 0.005 |
| 3 | 7,767,563 | control | 0.508 ± 0.005 | 0.694 ± 0.009 | 0.719 ± 0.009 |  |
| 4 | 10,439,706 | v21 | 0.520 ± 0.005 | 0.701 ± 0.009 | 0.732 ± 0.009 | 0.512 ± 0.005 |
| 4 | 10,322,149 | control | 0.508 ± 0.005 | 0.705 ± 0.009 | 0.738 ± 0.009 |  |

## Verdict, fresh seeds 870,000,000 / 880,000,000

- `v21` against `control`: 0.507 ± 0.005 (seeds 0.508 / 0.506): no win.

Same seeds, description only:

- v21: vs MagicLP 0.512 ± 0.005, vs v21 0.702 ± 0.006, vs v20 0.734 ± 0.006.
- control: vs MagicLP 0.515 ± 0.005, vs v21 0.697 ± 0.006, vs v20 0.730 ± 0.006.

Speed: 5.4 s per update (actor 1.2 s, learner 4.0 s), 1,902 recorded decisions per second.

Heldout-64, 1,000 mirrored deals per report. The rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

## Reading (2026-11-15)

- **The gauntlet opponent does not matter here.** Swapping deep-format-v20 for
  deep-format-v21 as the fixed training opponent gave 0.507 ± 0.005 head to head,
  inside the rule's two standard errors, and no gain against v21 itself
  (0.702 against the control's 0.697). MagicLP stays `magiclp-2.bin`.
- **Neither arm moved far from MagicLP.** After 10.4M decisions per seed both
  score 0.512-0.515 against their starting net. The learning-rate cap of 3e-5
  held every run at a median KL of 0.00018 per update and a clip fraction of
  0.0003 (E13's lrdown at 1e-4: 0.0012; E11 at 3e-4: 0.005). No alarms in 4,000
  updates.
- **The tracking seeds overstated the head-to-head.** It rose from 0.502 to 0.512
  across the marks on seeds 770M/780M and came back at 0.507 on the fresh seeds,
  the same pattern as E14.
- **Taken with E13 and E14:** on this network and recipe, step size, batch size,
  the logit-gap penalty, a frozen teacher and the gauntlet opponent are each worth
  0.02 or less, and more training is worth about 0.01 per 10M decisions. Further
  runs of this kind are unlikely to pay.
- **CPU cost.** 5.4 s per update on 16 virtual cores without a GPU (the RTX 5090
  machine: about 2.0 s), so a 250-update mark for one seed takes about 23 minutes.
