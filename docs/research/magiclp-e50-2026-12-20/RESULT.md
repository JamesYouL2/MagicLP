# E50: The six-set net trained on against Deep v67, Deep v20 or no Deep, the same hours each (sim-engine-v474)

## Training

| round | arm | updates | hours | decisions | games played again after a stall | updates with an invalid action | alarms | HOB vs start | ECL vs start | MSH vs start | TMT vs start |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | deep67 | 106 | 1.50 | 1,244,555 | 0 | 0 |  | 0.488 ± 0.007 | 0.516 ± 0.007 | 0.491 ± 0.007 | 0.500 ± 0.007 |
| 1 | deep20 | 275 | 1.50 | 3,239,821 | 0 | 0 |  | 0.512 ± 0.007 | 0.495 ± 0.007 | 0.507 ± 0.008 | 0.485 ± 0.007 |
| 1 | nodeep | 347 | 1.55 | 4,645,597 | 2 | 1 | invalid_action | 0.509 ± 0.008 | 0.505 ± 0.007 | 0.507 ± 0.008 | 0.500 ± 0.008 |
| 2 | deep67 | 180 | 3.01 | 2,125,836 | 0 | 0 |  | 0.499 ± 0.007 | 0.503 ± 0.006 | 0.506 ± 0.007 | 0.496 ± 0.007 |
| 2 | deep20 | 469 | 3.00 | 5,549,213 | 1 | 0 |  | 0.509 ± 0.007 | 0.506 ± 0.008 | 0.492 ± 0.008 | 0.517 ± 0.007 |
| 2 | nodeep | 653 | 3.00 | 8,777,044 | 3 | 1 | invalid_action | 0.511 ± 0.008 | 0.504 ± 0.007 | 0.503 ± 0.008 | 0.513 ± 0.008 |
| 3 | deep67 | 245 | 4.50 | 2,890,620 | 2 | 0 |  | 0.509 ± 0.007 | 0.501 ± 0.007 | 0.503 ± 0.007 | 0.505 ± 0.007 |
| 3 | deep20 | 668 | 4.52 | 7,911,291 | 2 | 1 | invalid_action | 0.527 ± 0.007 | 0.517 ± 0.007 | 0.510 ± 0.008 | 0.515 ± 0.008 |
| 3 | nodeep | 1,099 | 4.50 | 14,751,391 | 3 | 1 | invalid_action | 0.517 ± 0.008 | 0.527 ± 0.007 | 0.500 ± 0.008 | 0.514 ± 0.008 |
| 4 | deep67 | 336 | 6.00 | 3,962,937 | 2 | 0 |  | 0.517 ± 0.007 | 0.518 ± 0.007 | 0.515 ± 0.007 | 0.502 ± 0.007 |
| 4 | deep20 | 907 | 6.01 | 10,707,539 | 3 | 2 | invalid_action | 0.523 ± 0.008 | 0.516 ± 0.008 | 0.525 ± 0.008 | 0.519 ± 0.008 |
| 4 | nodeep | 1,537 | 6.00 | 20,589,324 | 4 | 1 | invalid_action | 0.533 ± 0.008 | 0.530 ± 0.007 | 0.503 ± 0.008 | 0.521 ± 0.008 |
| 5 | deep67 | 426 | 7.50 | 5,031,916 | 2 | 0 |  | 0.499 ± 0.007 | 0.511 ± 0.008 | 0.520 ± 0.007 | 0.487 ± 0.008 |
| 5 | deep20 | 1,168 | 7.53 | 13,763,058 | 3 | 2 | invalid_action | 0.523 ± 0.008 | 0.525 ± 0.008 | 0.516 ± 0.008 | 0.524 ± 0.008 |
| 5 | nodeep | 1,925 | 7.50 | 25,721,944 | 5 | 1 | invalid_action | 0.516 ± 0.008 | 0.532 ± 0.007 | 0.507 ± 0.008 | 0.526 ± 0.008 |
| 6 | deep67 | 516 | 9.01 | 6,112,337 | 2 | 0 |  | 0.500 ± 0.008 | 0.524 ± 0.007 | 0.519 ± 0.008 | 0.500 ± 0.007 |
| 6 | deep20 | 1,407 | 9.00 | 16,634,159 | 3 | 2 | invalid_action | 0.509 ± 0.008 | 0.532 ± 0.008 | 0.515 ± 0.008 | 0.530 ± 0.008 |
| 6 | nodeep | 2,268 | 9.00 | 30,230,369 | 7 | 1 | invalid_action | 0.520 ± 0.008 | 0.543 ± 0.008 | 0.509 ± 0.008 | 0.520 ± 0.008 |

## Raw against deep-format-v100 (fresh seed 1,561,000,000)

| arm | HOB | ECL | MSH | TMT | FRA | TLA | mean of HOB, ECL, MSH, TMT | minus deep67 |
|---|---|---|---|---|---|---|---|---|
| start | 0.407 ± 0.007 | 0.430 ± 0.006 | 0.432 ± 0.007 | 0.449 ± 0.007 |  |  | 0.4296 | -0.0082 ± 0.0035 |
| deep67 | 0.408 ± 0.006 | 0.440 ± 0.006 | 0.440 ± 0.006 | 0.463 ± 0.007 | 0.622 ± 0.009 | 0.653 ± 0.009 | 0.4377 |  |
| deep20 | 0.414 ± 0.006 | 0.454 ± 0.006 | 0.452 ± 0.006 | 0.490 ± 0.007 | 0.623 ± 0.009 | 0.674 ± 0.009 | 0.4526 | +0.0148 ± 0.0037 |
| nodeep | 0.414 ± 0.006 | 0.458 ± 0.006 | 0.456 ± 0.006 | 0.478 ± 0.007 | 0.602 ± 0.009 | 0.672 ± 0.009 | 0.4514 | +0.0137 ± 0.0037 |

## Rule

Rule fixed before training. An arm's score is the mean over HOB, ECL, MSH and TMT of its raw win rate against Deep v100 on the same fresh deals. deep20 or nodeep replaces deep67 if its score is higher by more than 2 paired SE; if both are, the higher score is taken. Otherwise Deep v67 stays.

**Call: deep20.**

## Reading (2026-12-20)

Paired on the same deals, mean of HOB, ECL, MSH and TMT:

| comparison | difference |
|---|---|
| deep67 minus start | +0.0082 ± 0.0035 |
| deep20 minus start | +0.0230 ± 0.0037 |
| nodeep minus start | +0.0218 ± 0.0038 |
| deep20 minus nodeep | +0.0012 ± 0.0038 |

- **Deep v67 costs more than it teaches.** In the same 9 hours both cheaper arms gained about 2.7 times as much against
  Deep v100 as the arm that trained against v67, which fitted in 516 updates against 1,407 and 2,268.
- **deep20 and nodeep are tied.** The rule takes the higher score, but 0.0012 is well inside the error. On the two guard
  sets deep20 did better than nodeep on FRA (+0.021 ± 0.011) and the same on TLA. Both still beat Deep v100 on both.
- **v2 is still open.** The best scores are HOB 0.414, ECL 0.454, MSH 0.452 and TMT 0.490. HOB did not clearly move
  in any arm (at most +0.007 ± 0.007).
- **More games alone did not buy more.** nodeep recorded 30.2M decisions against deep20's 16.6M and ended level.
- **What the comparison is.** It is per hour on this box, not per update. An update costs about 63 s with v67, 23 s with
  v20 and 14 s with no Deep, all three training at once on 5 CPUs each.

## Limits

- One training seed per arm. The errors above cover the deals, not a retraining.
- Every stalled call was on TLA: 2 for deep67, 3 for deep20, 7 for nodeep. Updates over 5 minutes took 32, 37 and 98
  minutes of the 540, so nodeep lost the most time. The rule counts that as part of the arm's cost.
- Three updates had one invalid action each: 2 in deep20, 1 in nodeep. The matches had none.
- The box's speed changes with load outside the VM. The arms trained at the same time and swapped CPU blocks each round,
  so they shared it.
- A trial of the driver had played the first 4 of the fresh deals; nothing was chosen from it.
- The 64 held-out decks per set were never trained on, but they also judged E46 and E49.

## Decision

Deep v20 replaces Deep v67 as the training opponent for the long six-set run.
