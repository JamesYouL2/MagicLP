# E51: The six-set net trained twice as long, against Deep v20 (sim-engine-v474)

## Training

| update | new updates | hours | decisions | games played again after a stall | updates with an invalid action | alarms | HOB vs start | ECL vs start | MSH vs start | TMT vs start |
|---|---|---|---|---|---|---|---|---|---|---|
| 4,250 | 843 | 5.2 | 9,970,376 | 2 | 1 | invalid_action | 0.506 ± 0.007 | 0.495 ± 0.007 | 0.503 ± 0.008 | 0.503 ± 0.007 |
| 5,100 | 1,693 | 10.2 | 19,993,664 | 7 | 3 | invalid_action | 0.518 ± 0.008 | 0.516 ± 0.007 | 0.488 ± 0.008 | 0.499 ± 0.008 |
| 5,950 | 2,543 | 14.3 | 29,996,243 | 9 | 3 | invalid_action | 0.522 ± 0.008 | 0.531 ± 0.008 | 0.510 ± 0.008 | 0.514 ± 0.008 |
| 6,800 | 3,393 | 17.7 | 40,110,302 | 11 | 3 | invalid_action | 0.533 ± 0.008 | 0.522 ± 0.008 | 0.525 ± 0.008 | 0.531 ± 0.008 |

## Raw against deep-format-v100 (fresh seed 1,571,000,000)

| net | HOB | ECL | MSH | TMT | FRA | TLA | mean of HOB, ECL, MSH, TMT |
|---|---|---|---|---|---|---|---|
| start | 0.419 ± 0.006 | 0.450 ± 0.006 | 0.450 ± 0.006 | 0.482 ± 0.007 | 0.614 ± 0.009 | 0.665 ± 0.009 | 0.4500 |
| new | 0.444 ± 0.006 | 0.472 ± 0.006 | 0.465 ± 0.006 | 0.509 ± 0.007 | 0.613 ± 0.009 | 0.723 ± 0.009 | 0.4726 |
| new minus start | +0.025 ± 0.007 | +0.023 ± 0.007 | +0.015 ± 0.008 | +0.027 ± 0.008 | -0.001 ± 0.010 | +0.057 ± 0.011 | +0.0225 ± 0.0038 |

## Rule

Rule fixed before training. Both nets play Deep v100 raw on the same fresh deals, 2,000 pairs on each of HOB, ECL, MSH and TMT. If the mean of the four rises by at least 0.02, the doubling paid and the next one (to 13,600) is proposed; otherwise longer training of this net stops and a wider net is the next thing to try.

**Call: train on.**

Raw, the new net beats deep-format-v100 on: FRA, TLA.

## Reading (2026-12-21)

- **The doubling paid.** The mean of HOB, ECL, MSH and TMT rose by 0.0225 ± 0.0038, over the 0.02 the rule asked for.
- **FRA stood still and TLA rose by 0.057.** Both were already won.
- **v2 is still open.** TMT (0.509 ± 0.007) is not a clear win; HOB, ECL and MSH are below even.

## Limits

- One training run. The errors cover the deals, not a retraining.
- All 11 stalled calls were on TLA. Three updates had an invalid action. The matches had none.

## Decision

Train on to 13,600 updates (E52).
