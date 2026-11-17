# Noise probe: same-deal replays and paired rollouts

**Questions.**

1. How much of a game's outcome does the deal decide?
2. Would duplicate training (a baseline from sibling games of the same deal) clean up PPO's
   advantages?
3. Would paired rollouts with shared random numbers give a better training signal per CPU
   second than more self-play?
4. As a side result: what does lowering GAE λ do to the signal-to-noise ratio?

**Answers.**

1. **The deal decides a lot: 40% of outcome variance.** The value at the first decision
   explains only 3%.
2. **Duplicate training would help little.** A sibling baseline removes 19% of advantage
   variance in the first quarter of the game and 8% overall. The value catches up with the
   deal's luck as the cards are revealed.
3. **Paired rollouts are not worth it on CPU.** Pairing works: it cuts the noise 29-fold. But
   one probe costs as much as 2,540 self-play decisions and is worth only 64 of them at
   λ = 0.98 (19 at λ = 0.9).
4. **Lowering λ is the cheap win.** The signal-to-noise ratio of the advantage rises 3.4-fold
   from λ = 0.98 to λ = 0.9, with no measurable added bias.

## Setup

- `mlp_actor noise`:
  - Source: `src-tauri/sim/examples/mlp_actor/noise.rs`.
  - Net: MagicLP (`magiclp-2.bin`, sha256 94c7d2d1…), playing itself in both seats, sampled at
    temperature 1.
  - Decks: `pool-all.json` (sha256 bf8e78f6…).
  - Simulator: DeckLogic b0be6af0b.
- **Run:** 2,500 deals, seed 9300, 5 workers, 40 minutes (`pilot-summary.json`).
- **Same-deal replays:**
  - Each deal (deck pair, game seed, who is on the play) is played 4 times, each time with
    different policy randomness.
  - The seed fixes the shuffles, so replays share opening hands and draw order. They still
    diverge by about the second decision.
  - 10,000 games; 17 were capped.
- **Paired rollouts:**
  - In each deal's first replay, a decision with a choice is probed with probability 0.006.
    That gave 1,947 probes.
  - Each probe uses 8 worlds built from the true position. Each world keeps the opponent's
    real hand, reshuffles both libraries (cards known to the acting seat keep their slots) and
    reseeds the game RNG.
  - Up to 6 candidate actions are played out in each world: the most probable ones, always
    including the one chosen. The average is 3.8 candidates, covering 99.6% of the policy's
    probability.
  - Every candidate in a world shares one continuation seed.
  - The paired advantage of the chosen action, in world k, is
    `y_k(chosen) − Σ_c π_c y_k(c)`.
- **Analysis** (`analyze.py` → `report.json`):
  - The true advantage variance (the "signal") is the variance of the probe estimates minus
    their sampling noise.
  - GAE's noise at each λ is its advantage variance on the same decisions minus that signal.
  - Signal-to-noise ratio is per decision.

## Same-deal replays

| | value |
|---|---|
| share of outcome variance explained by the deal (intraclass correlation) | **0.404 ± 0.012** |
| the same, after subtracting each seat's first-decision value | 0.385 ± 0.012 |
| R² of the first-decision value | 0.032 |
| deals where all 4 replays had the same winner | 46% |

A leave-one-out baseline from the other 3 replays of the deal was fitted to the GAE advantage,
with the best coefficient for each λ. Share of advantage variance it removes:

| λ | overall | quarter 1 | quarter 2 | quarter 3 | quarter 4 |
|---|---|---|---|---|---|
| 1.0 | 6.6% | 14.3% | 7.9% | 4.1% | 1.2% |
| 0.98 | 7.6% | 19.1% | 9.7% | 4.7% | 1.2% |
| 0.9 | 4.7% | 10.5% | 6.5% | 4.0% | 1.2% |

The deal's luck is large, but it is hidden only at the start. Once the cards are drawn, the
value sees them. Duplicate training would also cut the number of distinct deals per update
fourfold.

## Paired rollouts

| | value |
|---|---|
| probes where every candidate had the same outcome in every world | 29% |
| probes where the policy puts > 0.99 on one action | 54% (their true advantage is ~0) |
| true advantage of the chosen action: variance (std) | 0.00079 (0.028) |
| noise variance of the probe estimate, paired | 0.0010 |
| the same, if each candidate had its own randomness | 0.0295 (pairing gain **29×**) |
| signal-to-noise ratio per probe | 0.77 |
| cost per probe: 30 rollouts, one core | 4.9 s |
| cost per recorded self-play decision | 1.9 ms |
| one probe costs | **2,540 self-play decisions** |

GAE on the same decisions:

| λ | advantage variance | noise variance | signal-to-noise ratio | one probe is worth | slope of GAE on the probe advantage |
|---|---|---|---|---|---|
| 1.0 | 0.163 | 0.162 | 0.0049 | 159 decisions | 0.56 |
| 0.98 | 0.066 | 0.065 | 0.0121 | 64 decisions | 0.63 ± ~0.2 |
| 0.95 | 0.034 | 0.034 | 0.0235 | 33 decisions | 0.64 ± ~0.15 |
| 0.9 | 0.020 | 0.019 | **0.0415** | 19 decisions | 0.62 ± ~0.11 |

**Self-play gives 40× (at λ = 0.98) to 136× (at λ = 0.9) more signal per CPU second than
paired rollouts.** Restricting probes to decisions where the policy is unsure does not close
the gap. For decisions with entropy above 0.3 (35% of decisions), the signal variance is
0.0021, the probe's signal-to-noise ratio 0.78 and GAE's 0.036 at λ = 0.98: one probe is
worth 22 decisions. The candidates' whole spread of action values (0.00053) is no larger than
the chosen action's, so using every candidate's value as a policy target does not change the
result either.

The slope of GAE on the probe advantage stays at about 0.63 from λ = 0.98 down to 0.9. That
is the bias that lowering λ would add, and it does not show up at this precision. GAE's
advantage is noisy, but at every λ it points the same way as the paired rollouts.

**Rollouts cut off at a depth**, reading the value there (the leaf of search-v3): the
correlation with the full rollout is 0.40 / 0.42 / 0.49 / 0.59 at depths 4 / 8 / 16 / 32. The
full rollout's own noise caps that correlation at about 0.66. These would cost several times
less, but that is still far short of the gap.

## What this changes

- **Next experiment: the λ sweep (control 0.98 vs 0.95 vs 0.9).** It is free, and this probe
  shows up to 3.4× the signal-to-noise ratio with no visible added bias.
- **No paired-rollout training signal on CPU.** Revisit it only if rollouts get about 50×
  cheaper, such as batched GPU inference.
- **Duplicate deals: not now.** At best they reduce early-game noise by about 20%. Revisit
  them if the λ sweep leaves the early game as the bottleneck.

## Caveats

- **Signal-to-noise for GAE** assumes GAE's noise is independent of the true advantage. Its
  slope below 1 shows that GAE also shrinks the advantage. The ratio between λ values holds
  because the slope is flat across λ.
- **The rollout worlds keep the opponent's real hand.** That is a sample from the true
  posterior, the same thing the real game continues from. But the opponent's private
  knowledge of its own library (for example after scrying) is shuffled away.
- **One net, one decklist pool.** The signal is measured for MagicLP's own policy. A weaker
  policy has larger advantages.
