# E12: does MagicLP's result hold up? (2026-11-09)

MagicLP is the no-search neural-network bot from E11
(`../magiclp-e11-2026-11-09/index.html`). E12 asked three questions about it.
The run finished on 2026-11-09 at 23:00 on the training box; this page is its
final result.

| Question | Answer |
|---|---|
| Does the 70.1% win rate against Deep v20 hold on fresh games? | Mostly. It is 68.5% ± 0.6. |
| Can a bot trained only to beat MagicLP find a weakness? | No. After 10M decisions per seed it wins 50.0%. |
| Does more training with MagicLP as the teacher make a stronger bot? | No. The best candidate is +1.2 points ± 0.9, inside the noise. |

Every score below is a win rate over 1,000 mirrored deals per report on the
held-out deck pod. "±" is one standard error.

## A. Robustness

The 70.1% in E11 was the best of nine checkpoints, so it was biased upward.
On two seeds that played no part in picking the checkpoint, MagicLP scores
68.5% against Deep v20, 1.6 points lower.

| Opponent | MagicLP score |
|---|---|
| Deep v20, fresh seed 790M | 0.685 ± 0.009 |
| Deep v20, fresh seed 800M | 0.684 ± 0.009 |
| Deep v20, both fresh seeds pooled | 0.685 ± 0.006 |
| Deep v18 | 0.698 ± 0.009 |
| Deep v10 | 0.720 ± 0.009 |
| `racing-exploiter-v1` | 0.810 ± 0.008 |
| Its starting point (the Deep v20 clone) | 0.732 ± 0.009 |
| Its mark 1 soup | 0.566 ± 0.008 |
| Its mark 3 soup | 0.515 ± 0.008 |
| Seed 31 alone at mark 9 | 0.519 ± 0.008 |
| Seed 47 alone at mark 9 | 0.538 ± 0.008 |

MagicLP never trained against Deep v18, Deep v10 or the racing exploiter, and
it beats all three by about as much as it beats Deep v20, or more. It beats its own
mark 3 soup by only 1.5 points, which agrees with E11's finding that training
had flattened.

Not run: `deep-blind-v2` and `beginner-blind-v3`. Both need the
`blind-public-v1` knowledge setting, the evaluation passes
`format-pool-v1` to both seats, and the actor then plays zero games. Scoring
MagicLP against them needs a per-seat knowledge option in the evaluation.

## B. Exploiter

Two seeds started from MagicLP and trained only against a frozen MagicLP.
"X" is the average (soup) of the two seeds. The rule fixed before launch: X at
or below 0.55 at every mark means no cheap exploit; 0.60 or more at any mark
means exploitable.

| Mark | Decisions per seed | X vs MagicLP | Seed 31 / 47 vs MagicLP | X vs Deep v20 |
|---|---|---|---|---|
| 1 | 2.5M | 0.505 ± 0.005 | 0.488 / 0.482 | 0.689 |
| 2 | 5.0M | 0.500 ± 0.006 | 0.457 / 0.465 | 0.692 |
| 3 | 7.5M | 0.503 ± 0.005 | 0.478 / 0.473 | 0.694 |
| 4 | 10.0M | 0.500 ± 0.006 | 0.473 / 0.479 | 0.676 |

**No cheap exploit found.** Each seed on its own loses to MagicLP, and their
soup only draws level. This rules out an exploit that 10M decisions of this
training recipe can find. It does not rule out one found by search or by a
much longer run. During training the frozen MagicLP sampled its moves; in
these reports it plays its top move.

## C. MagicLP as a frozen teacher

Two seeds started from MagicLP and kept training with a penalty for drifting
from the frozen MagicLP. "F" is their soup. The rule fixed before launch: from
mark 4, stop once four marks in a row fail to beat the best earlier score
(MagicLP's 0.701 included) by 0.01.

| Mark | Decisions per seed | F vs Deep v20 | Seed 31 / 47 vs Deep v20 | F vs MagicLP |
|---|---|---|---|---|
| 1 | 2.5M | 0.705 ± 0.006 | 0.699 / 0.700 | 0.511 |
| 2 | 5.0M | 0.699 ± 0.006 | 0.694 / 0.694 | 0.507 |
| 3 | 7.5M | 0.702 ± 0.006 | 0.692 / 0.689 | 0.511 |
| 4 | 10.0M | 0.702 ± 0.006 | 0.698 / 0.701 | 0.505 |

No mark cleared 0.711, so the run stopped at mark 4. The best soup (mark 1)
scores 0.697 ± 0.006 against Deep v20 on the fresh seeds, against MagicLP's
0.685: a difference of +0.012 ± 0.009 (z = 1.37). The bar was two standard
errors, so **it does not beat MagicLP**, and `e11\nets\best.bin` stays the
MagicLP net.

The teacher soups do score 0.505-0.511 head to head against MagicLP at every
mark, and the single seeds now match the soup's old score against Deep. Both
point to a small real gain of about one point, too small for this test to
confirm.

## What this means

- Quote MagicLP at **68.5%** against Deep v20, not 70.1%.
- This recipe has reached its ceiling: neither an adversary nor more training
  moved the result by more than about a point.
- A stronger bot probably needs a different ingredient (search on top of the net, a
  larger net, or new training opponents), not more of the same run.

## Reproducing

Driver: `ml/mlp_selfplay/remote/magiclp_checks.py`; design in
`ml/mlp_selfplay/remote/README.md` under E12. Raw reports are in
`C:\Users\simwork\work\e12` on the training box (`RESULT.md`,
`summary.json`, `evals\`).
