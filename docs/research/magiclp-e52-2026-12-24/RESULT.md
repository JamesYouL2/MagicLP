# E52: The six-set net doubled again, to 13,600 updates, against Deep v20 (sim-engine-v487)

## Training

| update | new updates | hours | decisions | games played again after a stall | updates with an invalid action | alarms | HOB vs start | ECL vs start | MSH vs start | TMT vs start |
|---|---|---|---|---|---|---|---|---|---|---|
| 8,500 | 1,700 | 7.0 | 20,251,206 | 3 | 0 |  | 0.509 ± 0.008 | 0.518 ± 0.008 | 0.503 ± 0.008 | 0.501 ± 0.008 |
| 10,200 | 3,400 | 13.7 | 40,552,663 | 4 | 2 | invalid_action | 0.499 ± 0.008 | 0.506 ± 0.008 | 0.510 ± 0.008 | 0.504 ± 0.008 |
| 11,900 | 5,100 | 20.0 | 60,877,355 | 7 | 3 | invalid_action | 0.500 ± 0.008 | 0.517 ± 0.007 | 0.513 ± 0.008 | 0.512 ± 0.008 |
| 13,600 | 6,800 | 25.5 | 81,275,158 | 8 | 3 | invalid_action | 0.516 ± 0.008 | 0.531 ± 0.008 | 0.516 ± 0.008 | 0.521 ± 0.008 |

## Raw against deep-format-v100 (fresh seed 1,581,000,000)

| net | HOB | ECL | MSH | TMT | FRA | TLA | mean of HOB, ECL, MSH, TMT |
|---|---|---|---|---|---|---|---|
| start | 0.448 ± 0.007 | 0.457 ± 0.006 | 0.456 ± 0.007 | 0.509 ± 0.007 | 0.619 ± 0.009 | 0.704 ± 0.009 | 0.4675 |
| new | 0.462 ± 0.006 | 0.490 ± 0.006 | 0.490 ± 0.006 | 0.518 ± 0.006 | 0.611 ± 0.009 | 0.698 ± 0.009 | 0.4899 |
| new minus start | +0.015 ± 0.008 | +0.033 ± 0.007 | +0.034 ± 0.008 | +0.009 ± 0.008 | -0.008 ± 0.010 | -0.006 ± 0.010 | +0.0224 ± 0.0038 |

## Rule

Rule fixed before training. Both nets play Deep v100 raw on the same fresh deals, 2,000 pairs on each of HOB, ECL, MSH and TMT. If the mean of the four rises by at least 0.02, the doubling paid and the next one (to 27,200) is proposed; otherwise longer training of this net stops and a wider net is the next thing to try.

**Call: train on.**

Raw, the new net beats deep-format-v100 on: TMT, FRA, TLA.

## Reading (2026-12-24)

- **The doubling paid again, by the same amount.** The mean of HOB, ECL, MSH and TMT rose by 0.0224 ± 0.0038, against
  0.0225 ± 0.0038 in E51. The rule asked for 0.02. It took twice as many updates, so each update bought half as much.
- **ECL and MSH gained most** (+0.033 ± 0.007 and +0.034 ± 0.008) and now stand at 0.490. HOB gained 0.015 ± 0.008.
- **TMT is won raw for the first time** (0.518 ± 0.006). Its gain over the start is within noise (+0.009 ± 0.008).
- **FRA and TLA did not move** (-0.008 and -0.006, both ± 0.010). Both are still won clearly.
- **v2 is still open** on HOB (0.462), ECL (0.490) and MSH (0.490).
- **The matches against the start did not foretell this.** Their mean over the four sets was 0.508, 0.505, 0.511 and
  0.521 at the four marks: flat for 5,100 updates, then up.

## Limits

- One training run. The errors cover the deals, not a retraining.
- The gain clears the bar by less than one standard error.
- The start scored 0.4675 here and 0.4726 in E51: other deals and another engine. Compare the gains, not the scores.
- All 8 stalled calls were on TLA. One is traced: paying Waterbend {X} with a land creature sent the engine into a very
  long payment search. Three updates had an invalid action. The matches had none.
- Other jobs ran beside parts of the training, at the lowest priority. Hours are not comparable with other runs.

## Decision

Longer training still pays, so the rule proposes 27,200 updates next and a wider net is not called for. E53 (Deep v10,
v20, v30 or no Deep, for the same hours) goes first, from this net, to choose the training partner.
