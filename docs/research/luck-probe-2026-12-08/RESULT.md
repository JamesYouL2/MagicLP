# Luck probe: how much of PPO's advantage noise is the luck of the draw?

**Question.** Clairo, a two-player Catan bot, subtracts each dice roll's luck from its training signal: the value
after the roll that happened minus the critic's mean over every roll. Its author reports that this cut gradient
noise 57% and made learning 2.3× faster. Would the same correction for card draws help MagicLP's PPO? Decided
before the run: above about 30% of advantage variance removed, build it into training; below about 10%, close
the question; in between, a judgment call.

**Answer: 17% at MagicLP's λ = 0.9, a judgment call, and a weak case.** Subtracting every draw's luck removes
17.2% ± 0.9% of the GAE advantage's variance. Signal to noise improves about 1.2×, against Clairo's 2.3×. Less
than half of the 17% is a seat's own draws (7.9%, close to DeepStruggle's 7.1% for dice and deals); the rest is a
seat's value reacting to what the opponent drew once it is played. No training change is planned.

## Setup

- `mlp_actor luck` (`src-tauri/sim/examples/mlp_actor/luck.rs`), kit `d5cfce40a-2a7f22632` (sim-engine-v431),
  MagicLP-7 (`magiclp-7.bin`, sha256 c5480a05…) in both seats sampled at temperature 1, as in self-play.
- 2,000 games on FRA, `e11/decks/pool-all.json` (sha256 bf8e78f6…), seed 8, 8 workers, 124 s on the box
  (`run.json`).
- Before every decision the game is snapshotted. When a card is drawn before the next decision, the snapshot is
  rebuilt from its true hidden world (`Position::capture` + `HiddenWorld::true_of`, which reproduces the game
  exactly) with only the drawing seat's library order changed, among cards no one has seen:
  - **one card drawn by one seat** (43,017 events): every distinct unseen card is put on top in turn, weighted
    by its count (17 worlds on average);
  - **more cards or both seats** (1,306): 16 worlds reshuffle the unseen cards;
  - **top card already seen** (3,104, e.g. after a scry): no luck. 9 events hit the continuation cap and are
    dropped.
- In each world the chosen action is applied and the net plays both seats greedily until each seat reaches a
  decision with more than one action; that seat's value there is its value after the draw. A seat's luck is the
  true world's value minus the weighted mean, so it is zero in expectation over the unseen order and can be
  subtracted from the advantage without bias. Measured mean −0.0002, standard deviation 0.053.
- The drawing seat's value in the true world equals its next recorded value in 99.1% of events: the replay is
  faithful.
- `ml/mlp_selfplay/luck_probe.py` rebuilds each seat's chain over its decisions with more than one action, as PPO
  trains on them (283,686 decisions): δ_k = V_{k+1} − V_k (reward at the end), A_k = Σ λ^j δ_{k+j}. The
  corrected chain subtracts each seat's luck from the δ of its last decision before the draw. Standard errors
  bootstrap games (`report.json`).

## Result

| λ | Var(A) before | after | removed | own draws only | by quarter of the game |
|---|---|---|---|---|---|
| 0 (one-step δ) | 0.0044 | 0.0036 | 16.6% ± 0.4% | 7.0% | 19.6 / 17.5 / 18.4 / 12.3% |
| **0.9 (MagicLP's)** | 0.0166 | 0.0138 | **17.2% ± 0.9%** | 7.9% | 18.4 / 17.0 / 19.8 / 13.7% |
| 0.95 | 0.0297 | 0.0250 | 15.8% ± 1.1% | 7.4% | 16.0 / 15.2 / 18.3 / 13.1% |
| 0.98 | 0.0584 | 0.0501 | 14.2% ± 1.4% | 6.5% | 12.8 / 13.9 / 16.4 / 12.3% |
| 1.0 (Monte Carlo) | 0.1498 | 0.1319 | 12.0% ± 1.9% | 4.9% | 10.2 / 12.2 / 13.7 / 11.5% |

- **Removed variance is almost all noise.** The noise probe (2026-11-16) put the true advantage's variance at
  about 0.0008 per decision. Against 0.0166 at λ = 0.9, the correction cuts the noise by about 18%. That is a
  signal-to-noise gain of about 1.2×, worth about a fifth fewer games for the same gradient precision.
- **Most of it crosses seats.** A seat's own draws account for 7.9%. The other 9.3 points are a seat's value
  moving when the opponent's draw reaches the board.
- **The share falls as λ rises.** Higher λ carries more of later decisions' action noise, which the correction
  does not touch. At λ = 1 it removes 12%.

## Why Catan's number is larger

Catan's dice pay both players every turn, so most of a Catan return's noise is dice. MTG has one draw per player
per turn, and between draws the choices carry more of the outcome. A seat's own draw luck here (7.9%) is the same
size as DeepStruggle's dice-and-deal estimate (7.1%, plan P2). Draws are the chance this probe covers. The deal
(opening hands) happens before any decision, and coin flips and random discards are not counted.

## Decision (2026-12-08)

In the judgment-call band, and the case for building it is weak:

- the gain is about 1.2× in signal to noise, against Clairo's 2.3×;
- PPO's signal is not what holds MagicLP back (the plateau since MagicLP-5, E31, and HexN's own finding that
  self-play gains show only with search);
- a 20% gain in sample efficiency would be hard to detect in a 1,500-update A/B.

The probe's cost is not the obstacle: replaying every draw adds well under a second per game. If cheaper
training on a new set becomes the goal after E40, this is a modest lever to stack: add a luck column to the shards
and subtract it in `learn.py`'s GAE. It is not an experiment of its own.
