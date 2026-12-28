# E56: Fourteen sets with an even split of the games, or more for the weak or the fast-improving sets (sim-engine-v491)

## Games per set in an update

| round | arm | FRA | HOB | ECL | TMT | MSH | TLA | SOS | TRK | TDM | FDN | DFT | EOE | FIN | OM1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | even | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |
| 1 | weak | 4 | 13 | 10 | 7 | 11 | 4 | 9 | 9 | 13 | 14 | 8 | 15 | 13 | 10 |
| 1 | improving | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |
| 2 | even | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |
| 2 | weak | 4 | 15 | 9 | 7 | 12 | 4 | 8 | 9 | 12 | 16 | 7 | 13 | 14 | 10 |
| 2 | improving | 6 | 8 | 8 | 4 | 7 | 4 | 18 | 17 | 12 | 7 | 15 | 11 | 8 | 15 |
| 3 | even | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |
| 3 | weak | 4 | 14 | 10 | 7 | 11 | 4 | 10 | 8 | 10 | 15 | 9 | 14 | 15 | 9 |
| 3 | improving | 4 | 5 | 8 | 5 | 10 | 4 | 10 | 11 | 17 | 15 | 17 | 17 | 10 | 7 |
| 4 | even | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |
| 4 | weak | 4 | 14 | 11 | 7 | 11 | 4 | 8 | 9 | 10 | 14 | 7 | 15 | 16 | 10 |
| 4 | improving | 4 | 4 | 5 | 8 | 7 | 8 | 19 | 12 | 21 | 10 | 20 | 11 | 6 | 5 |
| 5 | even | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |
| 5 | weak | 4 | 13 | 13 | 8 | 11 | 4 | 8 | 9 | 11 | 13 | 9 | 12 | 15 | 10 |
| 5 | improving | 6 | 6 | 5 | 11 | 5 | 7 | 21 | 10 | 18 | 8 | 10 | 11 | 7 | 15 |
| 6 | even | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |
| 6 | weak | 4 | 14 | 11 | 7 | 12 | 4 | 8 | 10 | 11 | 13 | 8 | 14 | 14 | 10 |
| 6 | improving | 9 | 8 | 7 | 9 | 7 | 7 | 8 | 8 | 30 | 11 | 6 | 8 | 10 | 12 |

## Training, and each round's net against the start

| round | arm | updates | hours | calls played again after a stall | engine faults | alarms | FRA | HOB | ECL | TMT | MSH | TLA | SOS | TRK | TDM | FDN | DFT | EOE | FIN | OM1 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | even | 477 | 2.00 | 0 | 0 |  | 0.499 | 0.502 | 0.506 | 0.511 | 0.488 | 0.484 | 0.510 | 0.500 | 0.502 | 0.497 | 0.500 | 0.508 | 0.501 | 0.510 | 0.5013 |
| 1 | weak | 509 | 2.00 | 0 | 0 |  | 0.508 | 0.491 | 0.509 | 0.501 | 0.490 | 0.497 | 0.510 | 0.505 | 0.506 | 0.493 | 0.511 | 0.523 | 0.501 | 0.500 | 0.5033 |
| 1 | improving | 489 | 2.00 | 0 | 0 |  | 0.501 | 0.504 | 0.504 | 0.496 | 0.503 | 0.494 | 0.513 | 0.512 | 0.509 | 0.503 | 0.512 | 0.508 | 0.504 | 0.511 | 0.5054 |
| 2 | even | 1,064 | 4.00 | 0 | 0 |  | 0.505 | 0.496 | 0.504 | 0.493 | 0.512 | 0.497 | 0.506 | 0.509 | 0.510 | 0.508 | 0.517 | 0.506 | 0.518 | 0.491 | 0.5053 |
| 2 | weak | 1,109 | 4.00 | 0 | 1 | invalid_action, kl_spike | 0.491 | 0.507 | 0.506 | 0.504 | 0.504 | 0.502 | 0.497 | 0.518 | 0.532 | 0.503 | 0.492 | 0.522 | 0.499 | 0.516 | 0.5069 |
| 2 | improving | 1,055 | 4.00 | 0 | 0 | kl_spike | 0.495 | 0.496 | 0.502 | 0.496 | 0.505 | 0.491 | 0.507 | 0.509 | 0.514 | 0.510 | 0.514 | 0.513 | 0.505 | 0.501 | 0.5042 |
| 3 | even | 1,688 | 6.00 | 0 | 0 | kl_spike | 0.507 | 0.502 | 0.521 | 0.509 | 0.501 | 0.509 | 0.512 | 0.522 | 0.518 | 0.501 | 0.521 | 0.522 | 0.522 | 0.514 | 0.5131 |
| 3 | weak | 1,780 | 6.00 | 0 | 1 | invalid_action, kl_spike | 0.497 | 0.510 | 0.498 | 0.494 | 0.510 | 0.491 | 0.519 | 0.511 | 0.536 | 0.516 | 0.515 | 0.515 | 0.492 | 0.512 | 0.5084 |
| 3 | improving | 1,693 | 6.00 | 0 | 0 | kl_spike | 0.491 | 0.497 | 0.499 | 0.498 | 0.503 | 0.495 | 0.531 | 0.522 | 0.529 | 0.509 | 0.532 | 0.516 | 0.502 | 0.507 | 0.5094 |
| 4 | even | 2,332 | 8.00 | 0 | 0 | kl_spike | 0.500 | 0.512 | 0.503 | 0.513 | 0.504 | 0.494 | 0.498 | 0.525 | 0.516 | 0.505 | 0.520 | 0.524 | 0.527 | 0.515 | 0.5113 |
| 4 | weak | 2,418 | 8.00 | 0 | 1 | invalid_action, kl_spike | 0.504 | 0.519 | 0.489 | 0.495 | 0.513 | 0.491 | 0.517 | 0.518 | 0.528 | 0.525 | 0.496 | 0.539 | 0.510 | 0.514 | 0.5113 |
| 4 | improving | 2,277 | 8.00 | 0 | 0 | kl_spike | 0.489 | 0.493 | 0.496 | 0.501 | 0.499 | 0.490 | 0.526 | 0.516 | 0.533 | 0.512 | 0.523 | 0.521 | 0.505 | 0.512 | 0.5084 |
| 5 | even | 2,995 | 10.00 | 0 | 0 | kl_spike | 0.507 | 0.498 | 0.499 | 0.513 | 0.511 | 0.496 | 0.528 | 0.512 | 0.518 | 0.504 | 0.515 | 0.529 | 0.514 | 0.516 | 0.5115 |
| 5 | weak | 3,022 | 10.00 | 1 | 1 | invalid_action, kl_spike | 0.493 | 0.511 | 0.498 | 0.497 | 0.502 | 0.489 | 0.520 | 0.505 | 0.528 | 0.526 | 0.512 | 0.525 | 0.515 | 0.517 | 0.5099 |
| 5 | improving | 2,878 | 10.00 | 0 | 0 | kl_spike | 0.492 | 0.493 | 0.490 | 0.494 | 0.494 | 0.485 | 0.519 | 0.516 | 0.538 | 0.509 | 0.519 | 0.508 | 0.504 | 0.510 | 0.5050 |
| 6 | even | 3,571 | 12.00 | 1 | 0 | kl_spike | 0.517 | 0.501 | 0.500 | 0.491 | 0.507 | 0.489 | 0.527 | 0.522 | 0.518 | 0.519 | 0.519 | 0.520 | 0.512 | 0.520 | 0.5117 |
| 6 | weak | 3,581 | 12.00 | 1 | 1 | invalid_action, kl_spike | 0.511 | 0.521 | 0.504 | 0.502 | 0.505 | 0.482 | 0.517 | 0.515 | 0.543 | 0.520 | 0.519 | 0.536 | 0.510 | 0.507 | 0.5138 |
| 6 | improving | 3,446 | 12.00 | 0 | 0 | kl_spike | 0.503 | 0.498 | 0.494 | 0.502 | 0.494 | 0.496 | 0.517 | 0.518 | 0.546 | 0.508 | 0.523 | 0.519 | 0.515 | 0.517 | 0.5107 |

## Raw against deep-format-v100 (fresh seed 1,621,000,000, 2,000 pairs a set)

| set | even | weak | improving |
|---|---|---|---|
| FRA | 0.606 ± 0.007 | 0.604 ± 0.007 | 0.597 ± 0.007 |
| HOB | 0.471 ± 0.006 | 0.488 ± 0.006 | 0.474 ± 0.006 |
| ECL | 0.500 ± 0.006 | 0.506 ± 0.007 | 0.492 ± 0.006 |
| TMT | 0.527 ± 0.007 | 0.525 ± 0.007 | 0.520 ± 0.007 |
| MSH | 0.488 ± 0.006 | 0.488 ± 0.007 | 0.485 ± 0.006 |
| TLA | 0.723 ± 0.006 | 0.719 ± 0.006 | 0.722 ± 0.006 |
| SOS | 0.527 ± 0.006 | 0.528 ± 0.006 | 0.528 ± 0.006 |
| TRK | 0.493 ± 0.007 | 0.489 ± 0.007 | 0.472 ± 0.007 |
| TDM | 0.468 ± 0.007 | 0.479 ± 0.006 | 0.482 ± 0.006 |
| FDN | 0.467 ± 0.006 | 0.472 ± 0.006 | 0.456 ± 0.006 |
| DFT | 0.529 ± 0.007 | 0.521 ± 0.007 | 0.527 ± 0.007 |
| EOE | 0.459 ± 0.007 | 0.469 ± 0.007 | 0.453 ± 0.007 |
| FIN | 0.459 ± 0.006 | 0.456 ± 0.006 | 0.454 ± 0.006 |
| OM1 | 0.510 ± 0.007 | 0.494 ± 0.006 | 0.504 ± 0.007 |
| **mean of all sets** | 0.5162 ± 0.0017 | 0.5170 ± 0.0017 | 0.5118 ± 0.0017 |

- weak minus even: +0.0008 ± 0.0020
- improving minus even: -0.0044 ± 0.0020

Beats deep-format-v100 on the mean of all sets: even, weak, improving.

## Rule

Rule fixed before training. An arm's score is the mean over all 14 sets of its raw win rate against Deep v100 on the same fresh deals, 2,000 pairs a set. weak or improving replaces the even split if its score is higher by more than 2 paired SE; if both are, the higher one is taken. Otherwise training stays even.

**Call: even.**

## Reading (2026-12-26)

- **The game mix made no useful difference; stay even.** After twelve hours `weak` scored 0.0008 ± 0.0020 above `even`,
  which is a tie. `improving` scored 0.0044 ± 0.0020 below it.
- **All three nets beat Deep v100 raw on the mean of the 14 sets:** 0.516, 0.517 and 0.512, each ± 0.002. E55's net, where
  they all started, scored 0.507 on other deals.
- **Without TLA the 13 other sets are even with Deep v100:** `even` averages 0.500 ± 0.002, up from 0.490 for E55's net.
  Deep v100 is unusually weak on TLA, and later Deeps repair that (see E55).
- **Extra games may have moved strength around, not added any.** The six sets `weak` favoured (HOB, MSH, TDM, FDN, EOE, FIN)
  came out about 0.007 above `even`, and the five it cut came out about 0.003 below. This split was made after the
  results were in, and both differences are close to their errors.
- **`improving` chased noise.** Its games per set swung widely between rounds (TDM 12, 17, 21, 18, then 30; SOS 18, 10, 19,
  21, then 8), and the five sets it favoured most did not end above `even`.
- **Most of the gain came in the first six hours.** Against the start, `even` scored 0.501, 0.505, 0.513, 0.511, 0.512 and
  0.512 after rounds one to six.
- **Limits.** One training seed per arm. The errors cover the deals and not the training, so a second seed could move any
  of these by a few thousandths. That is enough to doubt that `improving` is truly worse, but no reason to prefer it.
- **Engine.** One invalid action (TDM, in `weak`) in about 1.5 million training games over the three arms, not yet explained.
  The 84,000 pairs against Deep had no faults. About 0.8% of those games hit the decision cap and count as draws, often
  because the net repeats a cancelled play; that is fixed separately (#60).

## Decision (2026-12-26)

**Training stays on an even split of the games over all 14 sets.** The next run compares ways of averaging several runs
(E58), with an even split in every arm.
