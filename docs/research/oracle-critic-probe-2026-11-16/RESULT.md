# Oracle-critic probe: how much does seeing the opponent's hand help the value?

**Question.** Would a value function that also sees hidden information (the opponent's
hand) explain much more of the game outcome than one on MagicLP's own view? PerfectDou-style
oracle critics pay when hidden information drives the result. Build one only if the gain is
large.

**Answer: no, the gain is small.** Adding everything the opponent knew (its whole trunk
output at its previous decision, its hand included) raises the share of outcome variance
explained from 0.362 to 0.374. Log-loss improves by 0.0074 ± 0.0009 over a control with the
same number of extra inputs and no hidden information. Most of what the value cannot explain
is the future (draws and later play), not the opponent's hand: one decision of the future
(the opponent's view at its *next* decision) is worth three times as much (+0.035 R²). No
oracle critic is planned.

## Setup

- 20,000 self-play games of MagicLP (`magiclp-2.bin`, sha256 94c7d2d1…) against itself, both
  seats recorded, pool-all decks, sim at DeckLogic b0be6af0b (`run.sh`: 200 shards of 100,
  seed 9100). 2.73M recorded decisions; 3 draws.
- `extract.py`: per decision, the frozen trunk output `h` (512), MagicLP's value, the outcome,
  the hand, and the indices of the opponent's previous and next decisions and of the seat's
  own previous decision.
- `fit.py`: each variant is a residual on MagicLP's value, `logit p = logit v + g(x)`,
  with `g` a 256-unit MLP whose output starts at zero, trained with BCE. Games are split
  70/10/20 into train, early-stopping and test sets. All variants score the same 524,032 test
  decisions from 4,000 games (decisions with an own previous decision and an opponent decision
  before and after). Standard errors are over test games.

## Result (`report.json`)

| variant | R² | log-loss | gain vs `h+mine` |
|---|---|---|---|
| MagicLP's own value | 0.3601 | 0.4770 | −0.0014 ± 0.0004 |
| `h` (refit on own view) | 0.3618 | 0.4759 | −0.0002 ± 0.0001 |
| `h+mine` (control: own previous view) | 0.3621 | 0.4756 | — |
| `h+hand_prev` (opponent's hand, its previous decision) | 0.3655 | 0.4736 | +0.0020 ± 0.0010 |
| `h+hand_next` (opponent's hand, its next decision) | 0.3683 | 0.4717 | +0.0040 ± 0.0011 |
| `h+opp_prev` (opponent's whole view, previous) | 0.3738 | 0.4683 | +0.0074 ± 0.0009 |
| `h+opp_next` (opponent's view, next: one step of future) | 0.3967 | 0.4524 | +0.0232 ± 0.0011 |

R² by quarter of the game (`h+mine` → `h+opp_prev`): 0.052 → 0.067, 0.205 → 0.221,
0.457 → 0.466, 0.764 → 0.769. The hidden information matters most early, where little is
explained at all.

## Caveats

- These are fits on frozen features. A critic trained end to end with the hand could use it
  better. But the opponent's own trunk output already encodes its hand in the form its value
  head uses, and adding it is worth only +0.012 R².
- The residual heads overfit quickly: validation loss was best after the first epoch for
  every variant. The multi-hot hand variants overfit most, so they are lower bounds.
- At GAE λ = 0.98 the value already does real work in PPO's advantages. On these 20,000
  games, λ = 0.98 cuts the advantage standard deviation from 0.395 (Monte Carlo, λ = 1) to
  0.249, and in the first quarter of the game from 0.486 to 0.260. Its correlation with the
  Monte Carlo advantage is 0.91. A better critic would still change the advantages only a
  little, because it explains little more.
- An earlier 4,000-game run that refit the value from scratch (`report-4k-refit.json`) was
  limited by data: refitting alone lost to MagicLP's own value (R² 0.374 vs 0.382). That is
  why the final design fits a residual.
