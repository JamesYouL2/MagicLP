# E58: Three short runs averaged every hour, or one long run (sim-engine-v491)

Start: soup.

## Training

| round | run | updates | hours | decisions | calls played again after a stall | engine faults | alarms |
|---|---|---|---|---|---|---|---|
| 1 | soup-1 | 278 | 1.00 | 4,233,639 | 0 | 0 |  |
| 1 | soup-2 | 280 | 1.01 | 4,294,860 | 0 | 0 |  |
| 1 | soup-3 | 283 | 1.00 | 4,309,249 | 0 | 0 |  |
| 1 | long | 800 | 1.00 | 12,088,535 | 0 | 0 | kl_spike |
| 2 | soup-1 | 297 | 1.00 | 4,509,611 | 0 | 0 |  |
| 2 | soup-2 | 291 | 1.00 | 4,438,930 | 0 | 0 |  |
| 2 | soup-3 | 278 | 1.00 | 4,276,657 | 1 | 0 |  |
| 2 | long | 1,508 | 2.00 | 22,590,118 | 0 | 0 | kl_spike |
| 3 | soup-1 | 225 | 1.00 | 3,492,373 | 0 | 0 |  |
| 3 | soup-2 | 232 | 1.00 | 3,509,972 | 0 | 0 |  |
| 3 | soup-3 | 226 | 1.00 | 3,426,397 | 1 | 0 |  |
| 3 | long | 2,190 | 3.00 | 33,205,932 | 0 | 2 | invalid_action, kl_spike |
| 4 | soup-1 | 286 | 1.00 | 4,478,226 | 0 | 0 |  |
| 4 | soup-2 | 283 | 1.00 | 4,419,850 | 0 | 0 |  |
| 4 | soup-3 | 281 | 1.00 | 4,387,228 | 1 | 0 |  |
| 4 | long | 2,849 | 4.00 | 43,278,631 | 0 | 2 | invalid_action, kl_spike |
| 5 | soup-1 | 321 | 1.00 | 4,941,749 | 0 | 1 | invalid_action |
| 5 | soup-2 | 309 | 1.00 | 4,744,947 | 1 | 0 |  |
| 5 | soup-3 | 300 | 1.00 | 4,632,974 | 0 | 0 |  |
| 5 | long | 3,680 | 5.00 | 56,087,009 | 0 | 2 | invalid_action, kl_spike |
| 6 | soup-1 | 288 | 1.00 | 4,417,223 | 0 | 1 | invalid_action |
| 6 | soup-2 | 275 | 1.00 | 4,315,057 | 0 | 0 | kl_spike |
| 6 | soup-3 | 273 | 1.00 | 4,226,010 | 0 | 0 |  |
| 6 | long | 4,370 | 6.00 | 66,567,381 | 1 | 2 | invalid_action, kl_spike |

## Against the start (1,000 pairs a set, tracking seed)

long12 is the long run averaged over its last twelve snapshots, as many as the soup holds.

| round | net | FRA | HOB | ECL | TMT | MSH | TLA | SOS | TRK | TDM | FDN | DFT | EOE | FIN | OM1 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | soup | 0.498 | 0.505 | 0.494 | 0.498 | 0.508 | 0.494 | 0.503 | 0.500 | 0.499 | 0.487 | 0.493 | 0.514 | 0.491 | 0.507 | 0.4994 ± 0.0018 |
| 1 | long | 0.501 | 0.492 | 0.502 | 0.501 | 0.487 | 0.481 | 0.496 | 0.499 | 0.486 | 0.486 | 0.488 | 0.495 | 0.476 | 0.493 | 0.4918 ± 0.0020 |
| 1 | long12 | 0.494 | 0.490 | 0.498 | 0.485 | 0.501 | 0.491 | 0.498 | 0.491 | 0.491 | 0.481 | 0.488 | 0.486 | 0.476 | 0.493 | 0.4902 ± 0.0020 |
| 2 | soup | 0.502 | 0.506 | 0.502 | 0.504 | 0.509 | 0.508 | 0.508 | 0.506 | 0.503 | 0.495 | 0.492 | 0.514 | 0.483 | 0.502 | 0.5026 ± 0.0018 |
| 2 | long | 0.483 | 0.485 | 0.497 | 0.504 | 0.483 | 0.491 | 0.501 | 0.491 | 0.481 | 0.474 | 0.466 | 0.490 | 0.479 | 0.475 | 0.4859 ± 0.0020 |
| 2 | long12 | 0.490 | 0.500 | 0.500 | 0.493 | 0.486 | 0.486 | 0.483 | 0.501 | 0.485 | 0.483 | 0.481 | 0.496 | 0.489 | 0.482 | 0.4898 ± 0.0020 |
| 3 | soup | 0.510 | 0.501 | 0.493 | 0.500 | 0.506 | 0.514 | 0.499 | 0.503 | 0.500 | 0.512 | 0.515 | 0.518 | 0.487 | 0.507 | 0.5047 ± 0.0018 |
| 3 | long | 0.485 | 0.487 | 0.489 | 0.497 | 0.495 | 0.497 | 0.488 | 0.488 | 0.471 | 0.490 | 0.485 | 0.493 | 0.483 | 0.489 | 0.4886 ± 0.0021 |
| 3 | long12 | 0.486 | 0.481 | 0.497 | 0.498 | 0.498 | 0.501 | 0.492 | 0.489 | 0.469 | 0.480 | 0.494 | 0.483 | 0.480 | 0.490 | 0.4883 ± 0.0020 |
| 4 | soup | 0.500 | 0.494 | 0.496 | 0.501 | 0.507 | 0.514 | 0.513 | 0.506 | 0.498 | 0.496 | 0.508 | 0.516 | 0.496 | 0.523 | 0.5050 ± 0.0019 |
| 4 | long | 0.483 | 0.479 | 0.480 | 0.496 | 0.503 | 0.476 | 0.489 | 0.483 | 0.496 | 0.494 | 0.493 | 0.491 | 0.496 | 0.484 | 0.4890 ± 0.0020 |
| 4 | long12 | 0.489 | 0.486 | 0.489 | 0.507 | 0.507 | 0.485 | 0.490 | 0.490 | 0.493 | 0.498 | 0.494 | 0.488 | 0.473 | 0.490 | 0.4915 ± 0.0020 |
| 5 | soup | 0.508 | 0.503 | 0.497 | 0.506 | 0.513 | 0.497 | 0.505 | 0.504 | 0.506 | 0.493 | 0.502 | 0.506 | 0.487 | 0.510 | 0.5027 ± 0.0019 |
| 5 | long | 0.491 | 0.493 | 0.483 | 0.507 | 0.493 | 0.496 | 0.501 | 0.499 | 0.497 | 0.493 | 0.477 | 0.504 | 0.474 | 0.493 | 0.4931 ± 0.0020 |
| 5 | long12 | 0.480 | 0.489 | 0.485 | 0.498 | 0.496 | 0.507 | 0.493 | 0.493 | 0.501 | 0.495 | 0.493 | 0.501 | 0.478 | 0.479 | 0.4921 ± 0.0020 |
| 6 | soup | 0.503 | 0.497 | 0.505 | 0.499 | 0.514 | 0.501 | 0.515 | 0.506 | 0.504 | 0.494 | 0.512 | 0.515 | 0.495 | 0.512 | 0.5052 ± 0.0019 |
| 6 | soup-1 | 0.497 | 0.488 | 0.480 | 0.487 | 0.500 | 0.491 | 0.499 | 0.495 | 0.499 | 0.487 | 0.505 | 0.508 | 0.492 | 0.507 | 0.4953 ± 0.0020 |
| 6 | soup-2 | 0.487 | 0.493 | 0.495 | 0.498 | 0.509 | 0.505 | 0.498 | 0.500 | 0.491 | 0.497 | 0.498 | 0.503 | 0.486 | 0.504 | 0.4976 ± 0.0020 |
| 6 | soup-3 | 0.495 | 0.492 | 0.490 | 0.510 | 0.513 | 0.498 | 0.506 | 0.489 | 0.495 | 0.490 | 0.512 | 0.502 | 0.495 | 0.503 | 0.4994 ± 0.0020 |
| 6 | long | 0.484 | 0.491 | 0.483 | 0.496 | 0.494 | 0.505 | 0.499 | 0.491 | 0.495 | 0.500 | 0.489 | 0.510 | 0.497 | 0.504 | 0.4956 ± 0.0021 |
| 6 | long12 | 0.502 | 0.490 | 0.483 | 0.499 | 0.497 | 0.504 | 0.495 | 0.501 | 0.513 | 0.498 | 0.489 | 0.504 | 0.492 | 0.502 | 0.4980 ± 0.0021 |

## Raw against deep-format-v100 (fresh seed 1,631,000,000, 2,000 pairs a set)

| set | soup | long |
|---|---|---|
| FRA | 0.638 ± 0.006 | 0.616 ± 0.007 |
| HOB | 0.489 ± 0.006 | 0.481 ± 0.006 |
| ECL | 0.530 ± 0.006 | 0.506 ± 0.006 |
| TMT | 0.557 ± 0.007 | 0.550 ± 0.007 |
| MSH | 0.504 ± 0.007 | 0.481 ± 0.007 |
| TLA | 0.734 ± 0.006 | 0.725 ± 0.006 |
| SOS | 0.538 ± 0.006 | 0.536 ± 0.006 |
| TRK | 0.505 ± 0.007 | 0.502 ± 0.007 |
| TDM | 0.512 ± 0.007 | 0.496 ± 0.007 |
| FDN | 0.488 ± 0.006 | 0.472 ± 0.006 |
| DFT | 0.567 ± 0.007 | 0.554 ± 0.007 |
| EOE | 0.498 ± 0.006 | 0.477 ± 0.007 |
| FIN | 0.484 ± 0.006 | 0.469 ± 0.006 |
| OM1 | 0.540 ± 0.007 | 0.516 ± 0.006 |
| **mean of all sets** | 0.5417 ± 0.0017 | 0.5273 ± 0.0017 |

- soup minus long: +0.0144 ± 0.0019
- Beats deep-format-v100 on the mean of all sets: soup, long.

## Rule

Rule fixed before training. An arm's score is the mean over all 14 sets of its raw win rate against Deep v100 on the same fresh deals, 2,000 pairs a set. Later runs train as soups if the soup scores higher by more than 2 paired SE. Otherwise they stay one long run.

**Call: soup.**

## Reading (2026-12-28)

- **Three runs averaged every hour beat one long run, given the same machine and hours.** The gain is 0.0144 ± 0.0019 on
  the mean of the 14 sets, and the averaged net scores higher on every one of them.
- **It is the best net so far.** It scores 0.542 ± 0.002 raw against Deep v100, and 0.527 without TLA, where v100 is
  unusually weak. It is still below one half on FIN, FDN, HOB and EOE.
- **It gained only a little on its start.** After six hours it scores 0.505 ± 0.002 against the net it started from,
  which was already an average of three. Most of that was there after three hours (0.505, 0.505, 0.503, 0.505 in rounds
  three to six). The start scored 0.537 against v100, but on other deals.
- **The long run lost ground first.** It scored 0.492 against the start after one hour and 0.496 after six. Averaging its
  last twelve snapshots, as many as the soup holds, gives 0.498. So the gain comes from separate runs and not only from
  averaging more snapshots. This agrees with E57.
- **Each run inside the soup is weaker than the average.** After round six the three alone score 0.495, 0.498 and 0.499
  against the start, and 0.505 averaged.
- **Limits.** One trial of each arm. The errors cover the deals and not the training. The three small runs also got more
  out of the machine: 5,000 updates in total against 4,370. How often to average was not tested.
- **Engine.** Two refused actions in each arm's training games, not yet explained. No faults in the matches that count.

## Decision (2026-12-28)

Later runs train as three runs averaged every hour. E59 does so, from the same start, and uses this net as its baseline.
E58's averaged net is the one to beat, and the candidate for the next release.

These matches are against Deep v100. The goal is now one net that beats the strongest Deep on all 14 sets without search,
and Deep v119 repairs v100's weakness on TLA, so this net still has to be measured against v119.
