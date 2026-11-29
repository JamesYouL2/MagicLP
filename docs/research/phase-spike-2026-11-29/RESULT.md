# Phase spike: FRA in phase-rs, and MagicLP-5 playing inside it

The spike asks three questions about [phase-rs](https://github.com/phase-rs/phase) at 6ffe803 (v0.136.0):

1. Does it know the FRA cards?
2. How fast are headless FRA games?
3. Can MagicLP-5 play in it without retraining?

The third used an adapter that hands MagicLP the priority, attack and block decisions and leaves every other prompt to phase's own AI.

Everything ran on boxadmin alongside E27, which keeps the box's load around 11 on its own (the box has 16 cores). The timings below are therefore pessimistic. Decks are the 64 held-out trophy decks.

## Coverage

phase's `coverage-report` scores whether each card's Oracle text parses into its effect AST. That measures parse coverage; it does not verify the rules.

- **FRA: 287 of 306 supported (93.8%).** The 19 unsupported cards:
  - Clash of Elements, Command the Stage, Danitha, Extrapolate the Impossible, Face Yourself;
  - Flourishing Grapple, Garruk, Veiled Butcher, Hall of Echoes, Ingris Stingerquill, Jace's Machinations;
  - Jiang Yanggu, Loot, Samut, Sanctum Lurker, Seasoned Cryomancer;
  - Sphinx's Approach, The Theorist, Uldaros Theorix, Yuriko.
  - Each has exactly one gap: a misparsed target, object or condition, or an unparsed clause.
- **Held-out decks:** all 241 card names resolve. 13 of them are unsupported, filling 39 of 2,564 slots (1.5%) and appearing in 30 of the 64 decks. An unsupported card still loads, and the parts that did parse still work.

## Throughput

`mlp-spike` plays complete games through phase's public loop (`legal_actions`, `apply`, the AI's `run_ai_actions_bounded_headless`). It runs on a single thread.

| players | games | s/game | turns | actions/game | cost |
|---|---|---|---|---|---|
| random vs random | 40 | 1.36 | 30.1 | 743 (176 with a choice) | `legal_actions` 1.24 ms + `apply` 0.56 ms per action |
| VeryEasy vs VeryEasy | 10 | 1.65 | 23.2 | 574 | 2.8 ms per AI action |
| Medium vs Medium | 6 | 4.0 | 18.0 | 420 | 9.6 ms per AI action |
| Hard vs Hard | 3 | 11.3 | 16.7 | 421 | 26.8 ms per AI action |
| random vs Medium | 10 | 2.5 | 17.4 | 406 | Medium wins 9–1 |

None of the 69 games got stuck or hit a cap, and phase rejected one action in 29,724.

- **The engine runs at about 550 actions per second per core.** DeckLogic runs a whole decision (engine, encoding and net) in under 0.1 ms with about 110 recorded decisions per game. That makes phase roughly two orders of magnitude slower per game.
- **Two things cause most of the gap:**
  - `legal_actions` validates every candidate by cloning the state and applying it.
  - phase stops for priority far more often than DeckLogic: about 75% of its decisions have one legal action.
- **Both have obvious fixes that the spike didn't try:**
  - Generate unvalidated candidates (`candidates::candidate_actions_with_probe`), validate only the chosen action, and resample if it's rejected.
  - Skip priority stops that have nothing to choose.

## Adapter

`mlp-adapter` loads `magiclp-5.bin` unchanged (MLPW3, encoder mlp-enc-v3) and builds the net's inputs straight from phase's `GameState`.

**Card vocabulary.** It maps card names to the 307-row vocabulary: rows 1–290 are FRA cards in sorted grp_id order, rows 291–306 are tokens, and basic lands are 0, as in DeckLogic.

**Inputs.** It fills the same object, global and action columns that MagicLP's own encoder fills.
- Object groups: my and the opponent's battlefield, hand, stack, both graveyards, exile, other.
- Priority windows come from phase's step and stack.
- Pending attackers and blockers are written into the combat columns.

**Prompts the net answers.**
- **Priority:** phase's legal actions, mapped to DeckLogic's PlayLand, Cast, Activate and Pass rows.
- **Attacks:** one AddAttacker at a time, then DoneAttacking. The attack is sent to phase as one whole declaration.
- **Blocks:** the same, with AddBlock and DoneBlocking.

Every other prompt for the net's seat goes to phase's Medium AI: mulligans, targets, modes, X, surveil, cost payment, damage assignment and so on. If phase rejects a declaration, the AI answers that prompt instead.

**Known gaps in the encoding:**
- seven static-ability keyword bits (can't block, can't be blocked, doesn't untap, can't attack, can't attack alone, attacks each combat, max one blocker);
- stack-item target columns;
- mulligan and rarer counter columns;
- Cast rows carry no target or mode.

Seven objects had no vocabulary entry, so they encode as card 0:
- the prepare-spell faces Omit Variables, Seed Suture, Peer Review, Vicious Verse, Unwind History and Enroot (DeckLogic names these faces differently);
- Soul Tether;
- and a few tokens.

The net's forward pass, including encoding, took 1.3–1.7 ms per call on the loaded box. The build used phase's `server-release` profile (opt-level 2). The follow-up below splits that time and compares it with MagicLP's own actor.

## Matchups

All matchups use held-out decks and mirrored deals: each pair is played twice with the seats swapped. Scores carry the paired standard error, and a game that times out at 300 s counts as 0.5. In every row the net's seat sends its non-combat prompts to phase's Medium AI.

- **mlp** is MagicLP-5, greedy, on priority, attacks and blocks.
- **rnd** picks uniformly from the same rows and uses the same fallback.
- **random** is phase's uniform random player on every prompt.

| A vs B | pairs | A's score | turns | s/game | timeouts |
|---|---|---|---|---|---|
| mlp vs Medium | 100 | **0.675 ± 0.029** | 19.0 | 7.5 | 2 |
| rnd vs Medium | 100 | 0.210 ± 0.026 | 21.1 | 4.7 | 0 |
| mlp vs Hard | 60 | **0.675 ± 0.037** | 18.9 | 8.1 | 0 |
| mlp vs rnd | 50 | 0.955 ± 0.020 | 17.1 | 4.8 | 1 |
| mlp vs random | 20 | 0.975 ± 0.025 | 17.1 | 1.5 | 0 |

- On the same 100 deals, mlp minus rnd against Medium is **+0.465 ± 0.038**.
- Of the 660 games, none got stuck. phase rejected 20 block declarations, which went to the fallback AI, and no attack declarations or priority actions.
- By seed group, mlp vs Medium scored 0.61, 0.75, 0.70 and 0.64, and mlp vs Hard 0.67, 0.77, 0.67 and 0.60.

All three timeouts come from one loop. Warrior's Blades has "Equip {3}, costing {1} less for each +1/+1 counter on the target creature", so on a creature with three counters the equip is free. Re-equipping the creature the Blades are already on is legal and does nothing. phase offers that activation at every priority stop, and MagicLP-5 picks it again and again: 3,000–5,000 Activate rows in the jobs that hit it, against about 200 elsewhere. DeckLogic never offers that action, so the net never learned it was worthless.

## Follow-up: the loop fix, and MagicLP on both seats

### Filter and cap

`mlp-adapter` now removes two kinds of priority rows before the net's seat sees them:

- **No-op equips.** An Equip activation is removed when the equipment is already attached to a creature and its controller has no other creature to move it to.
- **Repeats.** The same ability of the same object is removed once that seat has chosen it 4 times this turn (`ACT_CAP`).

Removed rows are counted by reason in the job's summary. Passing is never removed, so the net always has a choice.

The three jobs that timed out, rerun on the same seeds:

| job | pairs | score before | score now | timeouts now | rows removed |
|---|---|---|---|---|---|
| mlp vs Medium, seeds 10000 | 25 | 0.610 | 0.620 | 0 | cap 18 |
| mlp vs Medium, seeds 20000 | 25 | 0.750 | 0.760 | 0 | cap 3 |
| mlp vs rnd, seeds 95000 | 25 | 0.950 | 0.960 | 0 | cap 1, no-op equip 1 |

Each job had one timeout before, scored 0.5, and each score rose by 0.010. Against Medium only the cap fired; the no-op filter caught nothing there.

### Self-play on both seats

This is the setting training would use: MagicLP-5 on both seats, sampling from its softmax (agent `mlps`, temperature 1, which is how DeckLogic self-play samples). The deals are not mirrored. Both engines played the 64 held-out decks on one thread per job, with E27 running.

- phase: 100 games, in 4 jobs of 25, alongside the three reruns above (7 processes).
- DeckLogic: E27's `mlp_actor selfplay`, once alone (200 games) and once while the phase jobs ran (400 games).

**Does one adapter work for both seats?** Yes, so far.
- All 100 games ended normally: no stuck games, no timeouts, mean 18.8 turns.
- Seat A won 45 of 100 (0.36, 0.36, 0.44 and 0.64 by job), within noise of 0.5. In DeckLogic the first player won 95 of 199 decided games alone and 214 of 400 under load.
- The filter removed 35 no-op equips and 12 repeats across the 100 games.
- phase rejected 14 block declarations, which went to the fallback AI, and no attacks or priority actions.
- Objects without a vocabulary entry are the same handful as before (prepare faces, Soul Tether, three tokens).

**What a game costs**, per game:

| | DeckLogic alone | DeckLogic under load | phase under load |
|---|---|---|---|
| wall time | 48.6 ms | 53.8 ms | 980–1,294 ms (mean about 1,140) |
| net decisions | 138 | 137 | 121 |
| forced (one choice, no net call) | 215 | 219 | about 310 |
| other prompts (fallback AI) | none | none | about 20 |
| engine | 14.5 ms | 15.0 ms | `legal_actions` 290–375 ms, `apply` 130–160 ms |
| view and encode | 2.5 ms | 2.6 ms | 2–3 ms |
| net forward | 30.6 ms (0.22 ms/call) | 35.2 ms (0.26 ms/call) | 85–110 ms (0.69–0.76 ms/call) |
| phase's Medium AI on other prompts | n/a | n/a | 450–625 ms (24–29 ms/call) |

- **phase self-play is about 20–25× slower per game than DeckLogic self-play** on the same box and decks. The earlier estimate (1.5–2 s per game) was close; the measurement is about 1.1 s.
- **The biggest single cost is the fallback AI**, about half of each game. phase's Medium AI spends 25 ms answering each of the roughly 20 prompts per game that the net doesn't handle: targets, surveil, mulligans, modes. A port that trains the net on those prompts replaces 25 ms with under 1 ms each, which takes a game to about 0.6 s.
- **The rest is the engine**: `legal_actions` at 0.75–0.9 ms per stop, because it clone-validates every candidate, and `apply`. The fixes in the throughput section aim at this part.
- **The net's forward pass is 3× slower in phase** than in DeckLogic's actor: 0.7 ms against 0.22–0.26 ms for the same weights, same input sizes and same forward code. Encoding is only 0.02 ms. About two thirds of the gap is phase's build profile. Rebuilt at opt-level 3 (`CARGO_PROFILE_SERVER_RELEASE_OPT_LEVEL=3`) and run side by side with the opt-level 2 build on the same 10 self-play deals, the two played identical games, and:
  - the forward pass fell from 0.86 to 0.46 ms per call;
  - `legal_actions` from 0.92 to 0.75 ms per call, `apply` by 20%;
  - the wall time per game from 1,355 to 1,144 ms (−16%).

  The rest of the gap (0.46 against 0.22–0.26 ms) I didn't chase; phase's profile also uses thin LTO and 16 codegen units. Either way the net is under 10% of a phase game, so this matters little for training.

**Cost per update.** One update plays 100 games. At about 1.1 s per game on 12 threads, that is about 9 s of play, against E23's whole update of 5.5 s (play, encoding and the gradient step together). DeckLogic's own play is about 0.4 s of that 5.5 s, so the rest (encoding, the gradient step, data handling) is about 5 s and wouldn't change. That puts an update in phase at about 14 s, about 2.6× E23, a little better than the 3–4× estimated above. With the net answering the fallback prompts, play drops to about 5 s and an update to about 10 s, under 2×, even though each game would still be about 12× slower than in DeckLogic. Building at opt-level 3 would take about 16% off the play. These are estimates from the measured parts, not a training run.

## Reading

- **MagicLP-5 transfers to a different engine without retraining.** On held-out decks it scores 0.675 against phase's Medium AI and also 0.675 against phase's Hard AI, which searches. It decides only priority, attacks and blocks. The uniform policy with the same fallback scores 0.210 against Medium, so those three prompts account for +0.465 ± 0.038 on the same deals.
  - The net learned on DeckLogic's encoding of the game and saw phase's state only through a hand-written adapter. That adapter has known holes: seven keyword bits, stack targets, prepare faces and its own targets, which phase's AI chooses.
  - Hard does no better than Medium against it. Hard spends 2.8× as much time per action, and Medium vs Hard was not measured, so these two rows can't rank the two AIs.
- **phase is robust enough for unattended play.** It went 729 games across both benches with nothing stuck and no crash, using the FRA card pool as phase parses it, and another 250 in the follow-up. The one failure was the policy's no-op loop above. The adapter now filters no-op equips and caps repeated activations at 4 per turn, which removed every timeout; DeckLogic avoids the issue by never offering such actions.
- **One adapter serves both seats.** In 100 self-play games with MagicLP-5 on both seats, every game finished, the seats split 45–55, and the only fallbacks were 14 rejected block declarations.
- **Training in phase would be slower, but not out of reach.**
  - **Cost per game, measured.** A MagicLP-vs-MagicLP self-play game costs about 1.1 s per core on the loaded box, against 50 ms in DeckLogic: 20–25× slower. About half is phase's Medium AI answering the prompts the net doesn't handle, about 40% is the engine, and under 10% is the net.
  - **Cost per update, estimated.** About 9 s of play on 12 threads per 100 games, so an update would take about 2.6× as long as E23's 5.5 s. If the net also answered targets, modes and mulligans, it would be under 2×.
  - **Speed-ups.** The fixes in the throughput section (unvalidated candidates, skipping stops with one action) aim at the engine part; I didn't measure them.
  - **Training would be a new phase.** It needs new input data (phase's own card features and vocabulary) and new prompts for the net (targets, modes, mulligans). The current weights would be a starting point only for the prompts that line up.
  - **For now phase works as an arena.** It gives MagicLP a second, independent rules engine, stronger outside opponents and a UI.
- **Next steps, in order of value per hour:**
  1. ~~Fix the no-op equip loop.~~ Done in the follow-up.
  2. Let the net choose Cast and Activate targets: build target rows from phase's TargetSelection prompts. This is also the biggest cost saving for training, since the fallback AI is half of each self-play game.
  3. Add the static-ability keyword bits.
  4. Rerun mlp vs Hard with 200+ pairs.
  5. To train in phase, prototype the unvalidated-candidate actor and measure it before anything else.

## Files

- `ml/phase_spike/mlp_spike.rs`: the throughput harness, binary `mlp-spike`.
- `ml/phase_spike/mlp_adapter/{main.rs,encode.rs}`: binary `mlp-adapter`, which seats MagicLP in phase.
- `ml/phase_spike/setup_phase.sh <phase checkout>`: copies both binaries into a phase checkout, generates `consts.rs` and `net.rs` from `src-tauri/sim/examples/mlp_actor`, and builds.
- `ml/phase_spike/make_inputs.py <sim_FRA.json.gz> <heldout-64.json> <out>`: writes `fra_vocab.json` and `heldout64_names.json`.
- `ml/phase_spike/adapter_bench.sh` and `agg_adapter.py`: the matchup suite and its aggregation.
- `ml/phase_spike/selfplay_bench.sh`: the follow-up, self-play on both engines plus the reruns of the timed-out jobs.
- Raw output is on the box in `~/work/phase/{spike_out,adapter_out}`, plus `spike_cov_*.txt` for coverage.
- The matchups ran 2026-11-29 01:02–01:13 UTC by the box clock, 8 processes at nice 5. The follow-up output is in `~/work/phase/sp_out`.
