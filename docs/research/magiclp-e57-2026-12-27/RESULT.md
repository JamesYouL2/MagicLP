# E57: Averaging separate training runs, tested on saved nets (sim-engine-v491)

Averaging the weights of several runs that share a starting point makes a better net than any one of them. For the same
machine time, two to four short runs averaged also beat one long run in most tests. No training was done for this: every
net was already saved from an earlier experiment.

The strongest case is E56. The average of its three final nets scores **0.5365 ± 0.0017** against Deep v100 over 14 sets, 0.020 above
`even`, the net E56's rule chose, and is the strongest net so far.

All errors are one standard error over the deals. They do not cover the luck of a training run.

## E56's three final nets, averaged, against Deep v100

Raw, 2,000 pairs a set, on the deals E56's own nets played (seed 1,621,000,000).

| set | average of the three | even | weak | improving |
|---|---|---|---|---|
| FRA | 0.628 ± 0.007 | 0.606 | 0.604 | 0.597 |
| HOB | 0.495 ± 0.006 | 0.471 | 0.488 | 0.474 |
| ECL | 0.520 ± 0.006 | 0.500 | 0.506 | 0.492 |
| TMT | 0.550 ± 0.007 | 0.527 | 0.525 | 0.520 |
| MSH | 0.504 ± 0.006 | 0.488 | 0.488 | 0.485 |
| TLA | 0.747 ± 0.006 | 0.723 | 0.719 | 0.722 |
| SOS | 0.552 ± 0.006 | 0.527 | 0.528 | 0.528 |
| TRK | 0.500 ± 0.007 | 0.493 | 0.489 | 0.472 |
| TDM | 0.499 ± 0.006 | 0.468 | 0.479 | 0.482 |
| FDN | 0.486 ± 0.006 | 0.467 | 0.472 | 0.456 |
| DFT | 0.551 ± 0.007 | 0.529 | 0.521 | 0.527 |
| EOE | 0.488 ± 0.007 | 0.459 | 0.469 | 0.453 |
| FIN | 0.469 ± 0.006 | 0.459 | 0.456 | 0.454 |
| OM1 | 0.521 ± 0.007 | 0.510 | 0.494 | 0.504 |
| **mean of all sets** | **0.5365 ± 0.0017** | 0.5162 | 0.5170 | 0.5118 |
| average minus this net | | +0.0203 ± 0.0019 | +0.0195 ± 0.0019 | +0.0246 ± 0.0019 |

- Without TLA, where Deep v100 is unusually weak, the average scores 0.5202 ± 0.0018 over the other 13 sets.
  `even` scores 0.5003.
- This is not a fair test of machine time: the average uses three 12-hour runs. The next section is.
- **One pair is not a real result.** In FDN pair 1546, Bloodthirsty Conqueror and Marauding Blight-Priest trigger each other
  without end while Herald of Eternal Dawn keeps the opponent from losing. Deep's look-ahead then used up all the
  memory and the match was killed. That pair is entered as half a point a game; leaving it out gives the same 0.486.
  FDN, DFT, OM1, FIN and EOE were played one pair per process (`scripts/singles.py`), which plays the same games.

## Equal machine time: short runs averaged against one long run

Above 0.5, the average wins. The nets play each other, not Deep.

| experiment | averaged | against | score |
|---|---|---|---|
| E11 to E36, FRA, 30 pairs of runs | 2 runs at half length | each of the two at full length | 0.5163 ± 0.0025 (29 of 30 above 0.5) |
| E20, FRA, 12 runs | 3 runs at a third | each of the three at full length | 0.5200 ± 0.0032 |
| E19, FRA, 6 runs | 3 runs at a third | each of the three at full length | 0.5172 ± 0.0045 |
| E20, FRA, 12 runs | 6 runs at a sixth | each of the six at full length | 0.5123 ± 0.0032 |
| E19, FRA, 6 runs | 6 runs at a sixth | each of the six at full length | 0.5134 ± 0.0046 |
| E53, six sets | 4 runs of 3 hours | each run at 12 hours | 0.5084 ± 0.0026 |
| E56, 14 sets | 3 runs of 4 hours | each run at 12 hours | 0.5100 ± 0.0019 |
| E56, 14 sets | 3 runs of 2 hours | each run at 6 hours | 0.5000 ± 0.0019 |

The first row's error is the spread over the 30 pairs. The two shortest E56 runs only tied: after two hours each they had not
learned enough for averaging to make up the difference.

## How many runs to average

Every run of E20 (12) and E19 (6), at full length, in groups of n that do not overlap, against MagicLP-2 on FRA. Each column
is 6,000 pairs.

| runs averaged | 1 | 2 | 3 | 4 | 6 | 12 |
|---|---|---|---|---|---|---|
| E20 | 0.495 | 0.511 | 0.511 | 0.521 | 0.524 | 0.525 |
| E19 | 0.507 | 0.521 | 0.526 | | 0.522 | |

Each score is ± 0.003. Three or four runs get most of the gain.

## Averages against their own members

| experiment | averaged | score against the members |
|---|---|---|
| E11 to E36, FRA, 39 pairs of runs | 2 runs at the end | 0.5186 ± 0.0019 (37 of 39 above 0.5) |
| E50, six sets | 3 runs | 0.5168 ± 0.0025 |
| E53, six sets | 2 runs | 0.5152 ± 0.0021 |
| E53, six sets | 4 runs | 0.5244 ± 0.0022 |

## Nets from one run or one line of releases

- **Over a longer stretch of each run:** the three E56 runs after ten hours, averaged over their last 1, 2, 3 or 5 two-hour rounds,
  score 0.5142, 0.5169, 0.5165 and 0.5162 (each ± 0.0020) against `even`'s net of the same round. Going back one round may help a little
  (+0.0026 ± 0.0019 over the last round alone). Going further back does not.
- **Older releases:** averaging MagicLP-7 with 1, 2 or 4 releases before it does not help: 0.501, 0.502 and 0.490
  (each ± 0.007) against MagicLP-7.
- **Successive six-set nets:** E52's, E53's and E55's final nets, averaged, score 0.5197 ± 0.0045 against
  E55's on the six old sets. E55 had lost ground on those sets, so part of this may only be getting that back.

## Reading (2026-12-27)

- **Average three runs.** It is where most of the gain is, and splitting the time further leaves each run too short.
- **The runs must share a starting point.** Every average here is of nets from one line of training.
- **Each average here was made once, at the end.** Averaging again and again during training is a different question, which
  E58 (#59) is testing now, starting from the averaged net above.
- **Limits.** Most of the tests are on FRA, at older learning rates, and many share runs or an opponent, so they are not
  independent.
  The plan for the saved nets was fixed before its matches. The two E56 and E53 rows at equal time and the lengths were run
  first, on tracking deals.

## Files

- `e56-average-vs-deep.json`: the match against Deep v100.
- `results.json`: the score of each of the 465 matches between nets (604,000 games, no engine faults).
- `jobs.json`, `inputs.json`: the plan's matches and the digests of the saved nets (seed 1,641,000,000).
- `scripts/`: as they were run. They expect the saved nets and match program on the machines used here.
