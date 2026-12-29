# E59: Lower and falling learning rates (sim-engine-v491)

Format: 3 runs averaged after every round. base is E58's soup arm at 1e-4.

## Training

| round | run | updates | hours | learning rate, first to last | mean rate | median KL | calls played again after a stall | engine faults | alarms |
|---|---|---|---|---|---|---|---|---|---|
| 1 | low-1 | 268 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0006 | 0 | 0 |  |
| 1 | low-2 | 277 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0005 | 0 | 0 |  |
| 1 | low-3 | 274 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0005 | 0 | 0 |  |
| 1 | decay-1 | 303 | 1.00 | 1.0e-04 to 1.0e-04 | 1.0e-04 | 0.0030 | 0 | 0 |  |
| 1 | decay-2 | 305 | 1.00 | 1.0e-04 to 1.0e-04 | 1.0e-04 | 0.0031 | 0 | 0 |  |
| 1 | decay-3 | 297 | 1.00 | 1.0e-04 to 1.0e-04 | 1.0e-04 | 0.0031 | 0 | 0 | kl_spike |
| 2 | low-1 | 300 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0005 | 0 | 0 |  |
| 2 | low-2 | 285 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0005 | 0 | 0 |  |
| 2 | low-3 | 300 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0005 | 0 | 0 |  |
| 2 | decay-1 | 262 | 1.00 | 6.3e-05 to 6.3e-05 | 6.3e-05 | 0.0016 | 0 | 0 |  |
| 2 | decay-2 | 255 | 1.00 | 6.3e-05 to 6.3e-05 | 6.3e-05 | 0.0016 | 1 | 0 |  |
| 2 | decay-3 | 256 | 1.00 | 6.3e-05 to 6.3e-05 | 6.3e-05 | 0.0016 | 0 | 0 |  |
| 3 | low-1 | 175 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0005 | 0 | 0 |  |
| 3 | low-2 | 176 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0005 | 0 | 0 |  |
| 3 | low-3 | 177 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0005 | 0 | 0 |  |
| 3 | decay-1 | 284 | 1.00 | 4.0e-05 to 4.0e-05 | 4.0e-05 | 0.0008 | 0 | 0 |  |
| 3 | decay-2 | 300 | 1.00 | 4.0e-05 to 4.0e-05 | 4.0e-05 | 0.0008 | 0 | 0 |  |
| 3 | decay-3 | 308 | 1.00 | 4.0e-05 to 4.0e-05 | 4.0e-05 | 0.0008 | 0 | 0 |  |
| 4 | low-1 | 274 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0005 | 0 | 0 |  |
| 4 | low-2 | 269 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0005 | 0 | 0 |  |
| 4 | low-3 | 267 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0006 | 0 | 0 |  |
| 4 | decay-1 | 317 | 1.00 | 2.5e-05 to 2.5e-05 | 2.5e-05 | 0.0004 | 0 | 0 |  |
| 4 | decay-2 | 319 | 1.00 | 2.5e-05 to 2.5e-05 | 2.5e-05 | 0.0004 | 0 | 0 |  |
| 4 | decay-3 | 305 | 1.00 | 2.5e-05 to 2.5e-05 | 2.5e-05 | 0.0004 | 1 | 0 |  |
| 5 | low-1 | 302 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0005 | 0 | 1 | invalid_action |
| 5 | low-2 | 294 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0005 | 0 | 0 |  |
| 5 | low-3 | 286 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0006 | 1 | 0 |  |
| 5 | decay-1 | 281 | 1.00 | 1.6e-05 to 1.6e-05 | 1.6e-05 | 0.0002 | 3 | 1 | invalid_action |
| 5 | decay-2 | 287 | 1.00 | 1.6e-05 to 1.6e-05 | 1.6e-05 | 0.0002 | 0 | 0 |  |
| 5 | decay-3 | 281 | 1.00 | 1.6e-05 to 1.6e-05 | 1.6e-05 | 0.0002 | 0 | 0 |  |
| 6 | low-1 | 283 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0006 | 0 | 1 | invalid_action |
| 6 | low-2 | 267 | 1.00 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0005 | 1 | 0 |  |
| 6 | low-3 | 283 | 1.01 | 3.0e-05 to 3.0e-05 | 3.0e-05 | 0.0005 | 0 | 0 |  |
| 6 | decay-1 | 272 | 1.00 | 1.0e-05 to 1.0e-05 | 1.0e-05 | 0.0001 | 0 | 0 |  |
| 6 | decay-2 | 257 | 1.00 | 1.0e-05 to 1.0e-05 | 1.0e-05 | 0.0001 | 1 | 0 |  |
| 6 | decay-3 | 263 | 1.00 | 1.0e-05 to 1.0e-05 | 1.0e-05 | 0.0001 | 0 | 0 |  |

## Against the start (1,000 pairs a set, tracking seed)

| round | net | FRA | HOB | ECL | TMT | MSH | TLA | SOS | TRK | TDM | FDN | DFT | EOE | FIN | OM1 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | base | 0.502 | 0.506 | 0.502 | 0.504 | 0.509 | 0.508 | 0.508 | 0.506 | 0.503 | 0.495 | 0.492 | 0.514 | 0.483 | 0.502 | 0.5026 ± 0.0018 |
| 2 | low | 0.506 | 0.503 | 0.500 | 0.514 | 0.510 | 0.517 | 0.497 | 0.494 | 0.510 | 0.503 | 0.501 | 0.498 | 0.507 | 0.504 | 0.5047 ± 0.0017 |
| 2 | decay | 0.492 | 0.502 | 0.517 | 0.498 | 0.510 | 0.508 | 0.512 | 0.501 | 0.486 | 0.498 | 0.504 | 0.510 | 0.499 | 0.508 | 0.5033 ± 0.0018 |
| 4 | base | 0.500 | 0.494 | 0.496 | 0.501 | 0.507 | 0.514 | 0.513 | 0.506 | 0.498 | 0.496 | 0.508 | 0.516 | 0.496 | 0.523 | 0.5050 ± 0.0019 |
| 4 | low | 0.507 | 0.501 | 0.501 | 0.505 | 0.503 | 0.521 | 0.513 | 0.505 | 0.506 | 0.496 | 0.510 | 0.522 | 0.499 | 0.505 | 0.5069 ± 0.0017 |
| 4 | decay | 0.508 | 0.517 | 0.507 | 0.506 | 0.502 | 0.506 | 0.507 | 0.506 | 0.507 | 0.505 | 0.517 | 0.518 | 0.486 | 0.521 | 0.5082 ± 0.0018 |
| 6 | base | 0.503 | 0.497 | 0.505 | 0.499 | 0.514 | 0.501 | 0.515 | 0.506 | 0.504 | 0.494 | 0.512 | 0.515 | 0.495 | 0.512 | 0.5052 ± 0.0019 |
| 6 | low | 0.510 | 0.502 | 0.498 | 0.516 | 0.507 | 0.517 | 0.507 | 0.513 | 0.505 | 0.499 | 0.508 | 0.517 | 0.494 | 0.515 | 0.5079 ± 0.0018 |
| 6 | decay | 0.506 | 0.511 | 0.503 | 0.506 | 0.507 | 0.515 | 0.512 | 0.503 | 0.510 | 0.499 | 0.510 | 0.514 | 0.489 | 0.533 | 0.5085 ± 0.0018 |

## Raw against deep-format-v100 (seed 1,631,000,000, 2,000 pairs a set)

| set | base | low | decay |
|---|---|---|---|
| FRA | 0.638 ± 0.006 | 0.635 ± 0.007 | 0.641 ± 0.007 |
| HOB | 0.489 ± 0.006 | 0.501 ± 0.006 | 0.500 ± 0.006 |
| ECL | 0.530 ± 0.006 | 0.528 ± 0.006 | 0.524 ± 0.006 |
| TMT | 0.557 ± 0.007 | 0.564 ± 0.007 | 0.560 ± 0.007 |
| MSH | 0.504 ± 0.007 | 0.508 ± 0.007 | 0.510 ± 0.007 |
| TLA | 0.734 ± 0.006 | 0.735 ± 0.006 | 0.730 ± 0.006 |
| SOS | 0.538 ± 0.006 | 0.547 ± 0.006 | 0.559 ± 0.006 |
| TRK | 0.505 ± 0.007 | 0.513 ± 0.007 | 0.499 ± 0.007 |
| TDM | 0.512 ± 0.007 | 0.508 ± 0.007 | 0.509 ± 0.007 |
| FDN | 0.488 ± 0.006 | 0.499 ± 0.006 | 0.496 ± 0.006 |
| DFT | 0.567 ± 0.007 | 0.566 ± 0.007 | 0.573 ± 0.007 |
| EOE | 0.498 ± 0.006 | 0.491 ± 0.006 | 0.489 ± 0.007 |
| FIN | 0.484 ± 0.006 | 0.496 ± 0.006 | 0.496 ± 0.006 |
| OM1 | 0.540 ± 0.007 | 0.534 ± 0.007 | 0.540 ± 0.007 |
| **mean of all sets** | 0.5417 ± 0.0017 | 0.5447 ± 0.0017 | 0.5449 ± 0.0017 |

- low minus base: +0.0029 ± 0.0017
- decay minus base: +0.0032 ± 0.0018

## The average of base, low and decay, whatever the rule says

| set | average |
|---|---|
| FRA | 0.647 ± 0.007 |
| HOB | 0.497 ± 0.006 |
| ECL | 0.522 ± 0.006 |
| TMT | 0.559 ± 0.007 |
| MSH | 0.513 ± 0.006 |
| TLA | 0.734 ± 0.006 |
| SOS | 0.558 ± 0.006 |
| TRK | 0.516 ± 0.007 |
| TDM | 0.512 ± 0.007 |
| FDN | 0.496 ± 0.006 |
| DFT | 0.574 ± 0.007 |
| EOE | 0.505 ± 0.006 |
| FIN | 0.495 ± 0.006 |
| OM1 | 0.539 ± 0.007 |
| **mean of all sets** | 0.5477 ± 0.0017 |

- average minus base: +0.0059 ± 0.0016
- average minus low: +0.0030 ± 0.0015
- average minus decay: +0.0028 ± 0.0015

## Rule

Rule fixed before training. An arm's score is the mean over all 14 sets of its raw win rate against Deep v100, 2,000 pairs a set. low or decay replaces 1e-4 if its score is higher by more than 2 paired SE; if both are, the higher one is taken. Otherwise the rate stays 1e-4.

**Call: base.**

## Reading (2026-12-28)

- **Neither a lower nor a falling learning rate clearly beats 1e-4.** Both scored a little higher (+0.0029 ± 0.0017 and
  +0.0032 ± 0.0018), but short of the 2 SE the rule asks for. They finished level with each other.
- **The average of all three nets is the best net so far.** It scores 0.548 ± 0.002 raw against Deep v100, which is
  0.0059 ± 0.0016 above base and about 0.003 ± 0.0015 above each of the other two. Without TLA, where v100 is unusually
  weak, it scores 0.533, against 0.527 for base.
- **It is no longer clearly below one half on any set.** HOB (0.497), FDN (0.496) and FIN (0.495) are the lowest, all
  within one SE of 0.5.
- **The average is not a comparison at equal cost.** It took three times the training of one arm: base's six hours and
  another twelve here.
- **Six more hours still add little.** Against the start, low and decay score 0.508 and 0.509 after round six, and base
  0.505. Decay was already at 0.508 after round four, before its rate fell to its lowest.
- **Limits.** One trial of each arm, and the errors cover the deals and not the training. base was picked on these same
  deals, which leans slightly in its favour. One pair (low, TDM) could not be played and is left out.
- **Engine.** Three refused actions in training, two in low and one in decay, not explained.

## Decision (2026-12-28)

The rate stays 1e-4. The averaged net becomes the one to beat and the start of the next run. It has not played Deep v119,
the strongest Deep, which the goal is about; base scored 0.500 ± 0.008 against it. No further experiment is queued.
