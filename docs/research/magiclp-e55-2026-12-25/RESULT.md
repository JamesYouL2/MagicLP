# E55: The six-set net trained on against itself on all 14 sets (sim-engine-v491)

## Training

| round | updates | hours | decisions | calls played again after a stall | engine faults | alarms | FRA vs start | HOB vs start | ECL vs start | TMT vs start | MSH vs start | TLA vs start |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1,080 | 1.50 | 16,492,459 | 1 | 0 | kl_spike | 0.504 ± 0.008 | 0.493 ± 0.008 | 0.487 ± 0.007 | 0.490 ± 0.007 | 0.495 ± 0.008 | 0.489 ± 0.008 |
| 2 | 2,106 | 3.00 | 32,218,103 | 1 | 0 | kl_spike | 0.488 ± 0.008 | 0.487 ± 0.008 | 0.486 ± 0.008 | 0.499 ± 0.008 | 0.491 ± 0.008 | 0.502 ± 0.008 |
| 3 | 3,075 | 4.50 | 46,743,883 | 2 | 0 | kl_spike | 0.490 ± 0.008 | 0.470 ± 0.008 | 0.511 ± 0.007 | 0.497 ± 0.008 | 0.488 ± 0.008 | 0.497 ± 0.008 |
| 4 | 3,989 | 6.00 | 60,614,374 | 2 | 0 | kl_spike | 0.496 ± 0.008 | 0.485 ± 0.008 | 0.500 ± 0.008 | 0.486 ± 0.008 | 0.487 ± 0.008 | 0.496 ± 0.008 |

## Raw against deep-format-v100 (fresh seed 1,601,000,000)

| set | in the start's training | start | new net | new minus start |
|---|---|---|---|---|
| FRA | yes | 0.631 ± 0.007 | 0.614 ± 0.007 | -0.0171 ± 0.0074 |
| HOB | yes | 0.474 ± 0.007 | 0.457 ± 0.007 | -0.0174 ± 0.0077 |
| ECL | yes | 0.499 ± 0.006 | 0.491 ± 0.006 | -0.0077 ± 0.0077 |
| TMT | yes | 0.521 ± 0.007 | 0.531 ± 0.007 | +0.0095 ± 0.0076 |
| MSH | yes | 0.488 ± 0.006 | 0.482 ± 0.006 | -0.0057 ± 0.0075 |
| TLA | yes | 0.725 ± 0.006 | 0.722 ± 0.006 | -0.0027 ± 0.0071 |
| SOS | no | 0.421 ± 0.009 | 0.500 ± 0.009 | +0.0793 ± 0.0106 |
| TRK | no | 0.406 ± 0.009 | 0.493 ± 0.009 | +0.0872 ± 0.0113 |
| TDM | no | 0.344 ± 0.009 | 0.462 ± 0.009 | +0.1180 ± 0.0112 |
| FDN | no | 0.393 ± 0.009 | 0.449 ± 0.009 | +0.0560 ± 0.0103 |
| DFT | no | 0.448 ± 0.009 | 0.513 ± 0.009 | +0.0650 ± 0.0110 |
| EOE | no | 0.292 ± 0.009 | 0.441 ± 0.009 | +0.1487 ± 0.0117 |
| FIN | no | 0.372 ± 0.009 | 0.455 ± 0.009 | +0.0828 ± 0.0111 |
| OM1 | no | 0.420 ± 0.009 | 0.485 ± 0.009 | +0.0653 ± 0.0112 |
| mean of the old sets | | 0.5562 | 0.5493 | -0.0069 ± 0.0031 |
| mean of the new sets | | 0.3871 | 0.4748 | +0.0878 ± 0.0039 |

## Rule

Rule fixed before training. The start and the new net play Deep v100 raw on the same fresh deals, 2,000 pairs on each of the six old sets. Go back to the old sets if the mean over the six falls by more than 2 paired SE, or any one of them falls by more than 0.02 and more than 2.5 paired SE, or the new net scores under 0.45 on the mean of the six against the start after any round (collapse; the run stops there). Otherwise every set stays.

**Call: go back to the old sets.** Because of: mean -0.0069 ± 0.0031.
The new net beats deep-format-v100 raw on: FRA, TMT, TLA.

## Reading (2026-12-25)

- **The rule says go back to six sets, narrowly.** The mean of the six old sets fell by 0.0069 ± 0.0031 (2.2 SE; the
  line was 2). FRA and HOB fell most, by 0.017 each. No set fell by enough to call it alone, and nothing collapsed.
- **The eight new sets gained far more.** Every one rose, by 0.056 (FDN) to 0.149 (EOE). Over all 14 sets, each counted
  once, the net went from 0.4595 to 0.5068, a gain of 0.0472 ± 0.0026.
- **The net beats Deep v100 raw on the mean of all 14 sets:** 0.5068 ± 0.0022, 3.1 SE above one half. It wins clearly on
  three of them (FRA, TMT and TLA).
- **TLA carries that win.** Deep v100 is unusually weak there. Without TLA the other 13 sets average 0.4902 ± 0.0023,
  which is below one half.
- **Later Deeps repair TLA.** MagicLP-8, the start, played four versions there on the same 120 development pairs: 0.762 ± 0.024
  against v100, 0.771 ± 0.024 against v117, 0.515 ± 0.029 against v119 and 0.510 ± 0.028 against v128. v119 is v117 plus
  a guard against plain misplays. So beating v100 on the mean does not yet show that the net beats v119.
- **Four rounds against the start said the same as Deep did.** The old sets averaged 0.493, 0.493, 0.493 and 0.492: a small
  early loss, then level.
- **Limits.** One training run. There is no six-set run of the same hours, so this does not say what six sets would have
  gained on the old ones.

## Decision (2026-12-25)

**Training stays on all 14 sets, against the rule.** The rule only looked at the old sets. While the matches on the old
sets were still running and before any on the new sets, the user set a new goal: beat Deep on the mean over every set we
have decks for, each counted once. By that measure the 14-set net is clearly the stronger one.

- E56 goes on from this net and asks whether a changing mix of games beats an even split.
- Before calling the goal met against Deep in general, the winner should also play v119 on all 14 sets.
