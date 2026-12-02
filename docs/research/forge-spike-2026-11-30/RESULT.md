# Forge spike: MagicLP-6 against Forge's AI

The XMage spike ([RESULT](../xmage-spike-2026-11-29/RESULT.md)) found that XMage's AI couldn't be made stronger with more search. This spike seats `magiclp-6.bin`, unchanged, in [Forge](https://github.com/Card-Forge/forge), whose AI is the stronger of the two open-source rules-engine AIs. As on XMage, MagicLP's seat is the engine's own AI with four kinds of decision handed to the net: priority plays, attacks, blocks and mulligans. Forge's AI makes every other choice.

It played the 50 deck-swapped pairs the XMage runs played, against Forge's AI with its Monte Carlo option off (Forge's default). It then played 150 pairs, the same 50 and 100 more, against the Monte Carlo option at max. Each match has a twin with the net switched off, which checks that the seat is fair. Games are seeded, so each game starts from the same shuffles and the same coin toss in both twins, and they differ only by the net's choices.

## Results

| run | opponent | net | games | score | median turn* | mean game |
|---|---|---|---|---|---|---|
| fb1 | Forge AI, Monte Carlo off | off | 100 | 0.490 ± 0.044 | 20 | 4.0 s |
| f1 | Forge AI, Monte Carlo off | on | 100 | **0.660 ± 0.048** | 18 | 5.0 s |
| fbm1 | Forge AI, Monte Carlo max | off | 300 | 0.523 ± 0.027 | 19 | 40.1 s |
| fm1 | Forge AI, Monte Carlo max | on | 300 | **0.560 ± 0.028** | 19 | 22.1 s |

\* Forge's turn counter, which counts both players' turns. Errors are standard errors over pairs.

- **The seat is fair.** With the net off, MagicLP's seat is Forge's AI playing Forge's AI. fb1 scores 0.490 ± 0.044, and fbm1 0.523 ± 0.027.
- **MagicLP beats Forge's default AI.** f1 scores 0.660, 3.3 standard errors above an even match. Paired with fb1 game by game, 30 games were won only with the net on and 13 only with it off, a difference of +0.17 ± 0.05.
- **Against Forge's Monte Carlo AI, the net is no better than the AI it replaces.** At Monte Carlo max, Forge's AI plays out each candidate play with rollouts before choosing. MagicLP scores 0.560 ± 0.028 against it.
  - The net-off twin scores 0.523. Paired game by game over 150 pairs, 54 games were won only with the net on and 43 only with it off, a difference of +0.037 ± 0.032, 1.2 standard errors.
  - So on the decisions the net makes (priority, attacks, blocks, mulligans), its choices are about as good as Forge's Monte Carlo search, not clearly better.
  - The net is much cheaper. With the net on, a game took 22 s; with Monte Carlo on both seats, 40 s. The opponent's search takes most of that, and MagicLP's seat adds about 2 s.
  - On the first 50 pairs, the Monte Carlo setting costs MagicLP 0.12 ± 0.04 against the default AI (fm1 against f1: 18 games won only against the default AI, 6 only against Monte Carlo max).
  - The Monte Carlo setting applies to both seats' AI, as XMage's skill did. On MagicLP's seat, it affects only the choices the net doesn't make, and every choice in the net-off twin.
- **The runs were clean.** No game failed or timed out, and the decision server had no errors.
  - 28 blocks were illegal (2 in f1, 26 in fm1), almost all a single blocker on a creature with menace. validateBlocks caught each one and the AI blocked instead.

  | decision | f1 (100 games) | fm1 (300 games) |
  |---|---|---|
  | priority | 3,508 | 11,196 |
  | attack | 1,126 | 3,237 |
  | block | 277 | 890 |
  | mulligan | 108 | 327 |
  | all, per game | 50 | 52 |

  Among the priority picks in fm1 there were 4,637 passes, 3,212 casts, 2,184 land plays and 1,163 activations.
- **Speed.** At 2 games at a time on the 6-core laptop (one game per JVM, two JVMs), each 100 games took about 4.5 minutes with Monte Carlo off. At Monte Carlo max they took 19 minutes with the net on and 35 with it off.

### Against the XMage results

| opponent | MagicLP | score | net-off baseline |
|---|---|---|---|
| XMage AI, skill 1 (h1) | MagicLP-5 | 0.690 ± 0.045 | 0.545 ± 0.035 |
| XMage AI, skill 6 (h2) | MagicLP-5 | 0.630 ± 0.045 | |
| Forge AI, default (f1) | MagicLP-6 | 0.660 ± 0.048 | 0.490 ± 0.044 |
| Forge AI, Monte Carlo max (fm1) | MagicLP-6 | 0.560 ± 0.028 | 0.523 ± 0.027 |

On each engine, MagicLP's seat keeps that engine's AI for every decision the net doesn't make, so each score is measured against its own baseline. Forge's default AI and XMage's AI lose to the net by similar margins. Forge's Monte Carlo AI is the first opponent that plays the net's decisions about as well as the net. MagicLP-6 and MagicLP-5 are level in self-play (E28: MagicLP-6 scores 0.511 against MagicLP-5).

### What this does not show

- **The scores belong to a hybrid.** Forge's AI makes MagicLP's choices for triggers, targets during resolution, payments and replacement choices. It also sets up X, modes and targets for any play the net picks without naming a target (see Setup).
- **The net reads Forge's cards through FRA's vocabulary.** Two-part Prepare cards are named by both faces ("Heartwood Crafter // Soul Tether"), as the vocabulary has them. A prepared copy in exile or on the stack has only the spell's name, which three creatures share, so it reads as unknown: about 650 of 132,400 objects in f1's requests.
- **Monte Carlo max is Forge's strongest search.** It raises every search setting to the desktop maximum: 8 candidates, 8 rollouts each, 1.5 s a decision and 6 s a turn, with a look at the opponent's next turn. Forge's Hardest profile, which wasn't tried, differs from Default under max only in a few weights (risk, holding mana, when it counts itself in danger). Forge drops to its phone settings on a heap under 768 MB; these runs had 2 GB.
- **Forge's rollouts fail on Prepare copies.** Forge's game copier can't clone a prepared copy on the stack. When that happens it logs `Flat Monte Carlo rollout failed` and uses its heuristic choice for that decision. fm1 logged 16 of these in 300 games, fbm1 18. It's a Forge bug, and it can hit either seat.

## Search in Forge (2026-12-01)

E29 found that rollout search around MagicLP-6 (`msearch`) wins big in DeckLogic. This section asks whether a Forge version of it adds to the net against Forge's AI.

**The search** (`-Dmagiclp.search=K:W:Z:G[:oracle][:combat or :combat-only]`, `run_forge.py --search`):
- **When.** It runs at the net's own main-phase plays with an empty stack, and only when the net's top play has probability below G (0.9).
- **Candidates.** The net's top K (4) plays.
- **Worlds.** Each candidate is tried in the same W (8) copies of the game. Each copy is made by `GameSimulator.forRollout`, with the hidden cards re-dealt by Forge's `HiddenInfoShuffler`; `:oracle` skips the re-deal.
- **Rollouts.** In each copy the play is made, then Forge's heuristics play on for both players through the opponent's next turn, to its second main phase.
- **Scoring.** The net's value head scores the result, through a new `value_only` request to `decide_server.py` that leaves the seat's memory unchanged.
- **Switch.** The best play replaces the net's only if its paired lead is positive and at least Z (2) standard errors.

Unlike msearch, the rollouts use Forge's heuristics, not the net, and the search doesn't cover responses. Attacks and blocks were added later (`:combat`, below).

Against Forge's default AI (mc off), on the same 150 seeded pairs as f1:

| run | MagicLP | score | game |
|---|---|---|---|
| f1 | net | 0.690 ± 0.027 | 6.4 s |
| **fs1** | net + search 4:8:2:0.9 | **0.740 ± 0.025** | 61 s |
| fs2 | fs1 rerun after the rollout fix below | 0.727 ± 0.025 | 69 s |
| **fc1** | fs2 + search at attacks and blocks (`:combat`) | **0.770 ± 0.025** | 85 s |

- **Search adds about +0.04 (paired): +0.050 ± 0.022 in fs1, +0.037 ± 0.022 in fs2.** Over 300 games it searched 2,801 times (about 9 a game) and switched in 22% of searches.
- **Failed rollouts.** 10% of rollouts failed (8,056 of 78,568), mostly plays Forge could not replay in its copy; those worlds are left out of the comparison.
  - Fixed 2026-12-01, after fs1. Every failure was GameSimulator refusing to replay the play in its copy, for one of two reasons:
    - A Prepare copy's twin in the copy has a longer description (" by Heartwood Crafter (14)"), which the simulator's text match misses. `simAbility` now hands over the twin itself, with the targets moved across.
    - A spell with several targets (Awaken the Inferno) went into the copy with no targets set. The rollout now sets it up the way the real play does, with the AI's `canPlayAndPayFor`.
  - On 5 pairs, failures fell from 240 of 1,848 rollouts to 12 of 2,072. All 12 are plays where the AI declines to target, which the real play also hands back to the AI. `search_failed_<why>` and `search_remap` count them.
  - **fs2 reran fs1 with the fix**, on the same pairs. Failures fell from 10.3% to 0.5% of rollouts (425 of 78,040: 129 where the AI declines to target, 296 where the simulator still can't replay the play, not traced). The score didn't move: fs2 − fs1 is −0.013 ± 0.020. The failed worlds were being dropped from both sides of each comparison, so they cost nothing.
  - The no-op re-equip filter (an Equip or Attach onto the creature it is already on) fired 130 times in fs2.
- **Cost.** A search costs about 6 s, mostly Forge copying the game and its AI playing a turn cycle in the copy, so games are about 10× slower.
- **Not run.** A match against Monte Carlo max with search (fm1 was 0.560 without search) would take about 3 hours.

```
python3 ml/xmage_spike/run_forge.py --out runs/forge/fs1 --pairs 150 --jvms 3 --search 4:8:2:0.9
# fs2: the same with --out runs/forge/fs2, after the fix
python3 ml/xmage_spike/run_forge.py --out runs/forge/fc1 --pairs 150 --jvms 3 --search 4:8:2:0.9:combat
```

### Search at attacks and blocks (2026-12-02)

`:combat` adds search at the net's attack and block declarations; `:combat-only` searches only there.
- **Candidates.** A declaration is a series of the net's choices (one attacker or block at a time, then done), so a candidate is a whole declaration:
  - the net's own, greedy;
  - plus, at the one step where the net was least sure (its pick below G), each other choice there, with the rest completed greedily by the net.
  - Duplicates are dropped, and at most K candidates are kept.
- **Applying a declaration in a copy.** Attacks go in through the AI's attack override, as Forge's own Monte Carlo picker does. Blocks go in through a stand-in controller and Forge's turn-based blocker step, called by reflection.
- **Rollouts.** These play to the second main phase of this turn, then through the next turn to its second main phase. The value head scores the result and the switch rule is the same as before.

**fc1 against fs2, on the same 150 pairs: +0.043 ± 0.016 (0.770 against 0.727). Against the raw net (f1): +0.080 ± 0.021.**
- **How often.** Over 300 games it searched 720 attack declarations and switched 89 (12%), and 160 block declarations and switched 50 (31%). Main-phase search ran 2,808 times as before.
- **Cost.** About 6.5 s a search, as at main-phase plays; mean game 85 s against fs2's 69 s.
- **Failures.** 398 of 95,112 rollouts failed (0.4%), about as in fs2. 16 were a Forge exception copying a keyword (`KeywordInstance.createTraits`).
- **Not separated.** fc1 doesn't split the gain between attacks and blocks; `:combat-only` would.

## Setup

- **The Forge tree, `~/forge-up`**, is upstream Forge at c526d43f, built with Maven and JDK 21 (`forge-gui-desktop` jar-with-dependencies). The spike adds three files, kept in `ml/xmage_spike/forge/`. They go in `forge-gui-desktop/src/main/java/forge/magiclp/` and compile with `javac` against the jar:
  - `PlayerControllerMagicLP` extends Forge's `PlayerControllerAi`. It overrides `chooseSpellAbilityToPlay`, `declareAttackers`, `declareBlockers` and `mulliganKeepHand`, and asks `decide_server.py` over the same JSON protocol as the XMage player. Candidate plays come from Forge's `SpellAbilityPicker`. A play with a single target gets one row per legal target. For other plays that need setup (X, modes, several targets), the AI sets them up.
  - The net answers only in the real game. Forge's simulations copy the game with the same controller class, and in a copy the controller defers to the AI.
  - `LobbyPlayerMagicLP` seats that controller.
  - `MagicLPMatch` plays a schedule of games in one JVM. Each game is a one-game Match with Forge's `MyRandom` seeded from the game number, and it records the winner, turns, starter and the controller's counts. It never runs Forge's `Main`, which starts error reporting to a remote server, so nothing leaves the machine.
- **Decks.** These are the 57 decks from the XMage spike, in Forge's `.dck` format, in `runs/forge/decks`. Forge builds all of them.
- **Match.**

  ```
  python3 ml/xmage_spike/run_forge.py --out runs/forge/f1 --pairs 50 --jvms 2
  python3 ml/xmage_spike/run_forge.py --out runs/forge/fm1 --pairs 150 --jvms 2 --mc max
  python3 ml/xmage_spike/run_forge.py --out runs/forge/fbm1 --pairs 150 --jvms 2 --mc max --no-net
  python3 ml/xmage_spike/run_forge.py --out runs/forge/fb1 --pairs 50 --jvms 2 --no-net
  python3 ml/xmage_spike/run_forge.py --out runs/forge/f1 --summary
  ```

  `run_forge.py` compiles the three files if they changed. It then starts `decide_server.py` on port 17310 with `runs/forge/pilot.json` (magiclp-6) and splits the games over the JVMs. `--dump` writes every request the net receives. `--pairs 150` keeps the first 50 pairs and resumes after the games already recorded. `--profile` picks Forge's AI profile (Default).

## Next

- **Hand the net more of Forge's decisions:** triggers and targets during resolution, as on XMage.
- **Train against Forge's Monte Carlo AI, or with rollouts of its own.** Monte Carlo max matches the net. Search at decision time does add to the net: +0.04 at main-phase plays (fs1, fs2) and +0.08 with attacks and blocks searched too (fc1). Next steps would be search against Monte Carlo max and net rollouts in place of Forge's heuristics.
