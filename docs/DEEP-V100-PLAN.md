# Beating Deep v100 on every Limited set

Plan for 2026-12-19. **Reuse E44 to learn each set, then keep the strongest validated MagicLP weights for that set.** First measure the specialists we already have against v100. Spend training time where the gap is largest. In parallel, test how much strength a single shared model can retain and how quickly it can learn two sets excluded from pretraining.

The primary target is single-pass MagicLP on all 11 Limited packs. Selecting weights by set is allowed. Report one shared model, zero-shot transfer and search-assisted play separately. A sweep by specialists would establish coverage. Only the shared model can establish that one network covers the field.

## Where we stand

These are **provisional** direct matches from the local `research/e46-features-v2` worktree, `docs/research/magiclp-e46-2026-12-17/summary.json` (SHA-256 prefix `28fc43ac713b`). Each used 1,000 mirrored pairs on v460, with about 0.9 percentage points of standard error. E46 trained one feature-only model on six sets with v67 as a training partner. Its v100 matches were descriptive. There is no v100 specialist result here outside FRA.

| Set | E46 vs v100 | First action |
|---|---:|---|
| FRA | 62.18% | Protect MagicLP-7, which scored **67.50%** on the same deals. |
| TLA | 66.20% | Repeat after the engine fix. Break down the unusually high score by deck and replay suspect games. The timed-out E46 match was against v67. |
| TMT | 46.10% | First test of fine-tuning on a set E44 already saw. |
| MSH | 43.05% | Try the winning recipe after TMT. |
| ECL | 41.85% | Check action coverage and train a specialist. |
| HOB | 38.90% | Test E43's 4,500-update specialist before spending another training run. |
| TRK | 35.90% | Zero-shot here. Test the saved E45 specialists immediately. |
| SOS, FDN, DSK, OM1 | Unmeasured | Prepare separate benchmarks for all four. Keep SOS and a second unseen set for the transfer test. |

**Why start with adaptation?** [E44](research/magiclp-e44-2026-12-13/RESULT.md) spent 2,000 updates at 20 games per set per update, just 40,000 games per set beyond its FRA start. [E45](research/magiclp-e45-2026-12-15/RESULT.md) used 150,000 TRK games per arm. Its six-set start beat the MagicLP-7 start 52.4% head to head after 250 updates and scored 49.6% after 1,500. The shared model's deficit mixes training exposure and interference. E46's richer features scored 50.46% ± 0.57 points against E44 on TRK, too close to justify switching starts.

[E47](research/magiclp-e47-2026-12-17/RESULT.md) found that E44 plus 1,000 updates could save roughly 2.4 machine hours on TRK under a two-point tolerance. That model scored 50.98% against **v67**. [E43](research/magiclp-e43-2026-12-13/summary.json) reached 52.85% against **v67** on HOB. Both are promising candidates for a direct v100 match. Neither clears the new target yet.

## 1. Freeze the benchmark and remove the blockers

1. Start from the [current v460 pin](../Cargo.toml) for reproduction. Qualify DeckLogic `9fb39bcda` (v462) for the whole campaign. It includes the SOS Resonating Lute fix (`762904feb`) and the TLA Great Divide Guide fix. The pack files are unchanged between these commits. Replay the original stalls, including TLA seed 1,482,596,672 on decks 34 and 50 with E44 vs v67, and stress SOS restricted mana in self-play. Run [actor parity](../ml/mlp_selfplay/check_actor.py) and compare identical FRA, HOB and TRK deals across pins. Resolve discrepancies before freezing one build. Rerun all verdicts after any engine change.
2. **Specify `--b deep-format-v100 --knowledge format-pool-v1` on every target match.** The [actor](../src-tauri/sim/examples/mlp_actor/main.rs) reports the default as `deep` and the actual opponent as `b`. On v462 expect `deep-format-v119` in the former and `deep-format-v100` in the latter. Test both fields, the engine, pack checksum, seats, pair count and hashes of weights and decks. A default change must never change the target.
3. Use [set_pools.py](../ml/mlp_selfplay/remote/set_pools.py) for human decks. Keep the historical 64-deck pods for development. Seal **another 64** reserved drafts for final testing in export order, excluding every prior training and development draft ID and sorted main deck, including duplicates within the new pod. Respect [FRA's original 96 training decks](../ml/mlp_selfplay/remote/trophy_pools.py) even though they fall in the reserved half. Check the full ancestry of every model. Freeze all splits before training.
4. Keep one row per set and deck source. The 11 packs come from DeckLogic's `etl/sim/manifest.json`, excluding PRACTICE and STANDARD. A local check of the trophy exports found at least 1,193 additional distinct reserved decks on each of HOB, ECL, TMT, MSH, TLA, TRK and SOS after excluding the current split. Rebuild FRA's extra pod from its full export.

| Remaining data issue | Plan |
|---|---|
| SOS | The local split has 4,219 training decks and 64 development decks. Verify exact replay and no hangs before opening the transfer test. |
| FDN | The bundled 49 decks were used in [E37](research/magiclp-e37-2026-12-06/RESULT.md) and [E38](research/magiclp-e38-2026-12-07/RESULT.md). Mine the full export, exclude those lists and measure seatability. Keep that old pod for diagnostics. |
| OM1 | Mine pick-two human decks as their own format. The bundled ten are synthetic. Validate the import, format and splits before using human results. |
| DSK | The bundled sample seats **0 of 7,444** trophy runs. Scan the full export and rank missing cards by how many entire decks their implementation would unlock. If needed, expand simulator coverage and requalify the pin before final tests. |

If human data are scarce, run a separate modeled-card benchmark with disjoint generated training and test lists, different generator seeds and a held-out deck construction recipe. Report its coverage explicitly. A missing human pod leaves the 11-set human-deck claim open. [E42](research/magiclp-e42-2026-12-12/RESULT.md) found a 57.8% head-to-head win for training on 2,719 human decks over 64 generated ones, with both source and pool size changing.

## 2. Measure before training

Extend [budget.py](../ml/mlp_selfplay/remote/budget.py) to read a per-set list of checkpoints and restart individual matches. Use one pass over all 2,016 unordered deck pairs, mirroring both seats and matching deals across candidates. Reserve disjoint seed blocks through [seeds.py](../ml/mlp_selfplay/remote/seeds.py), including the E46 worktree's allocations. Save per-pair scores, timings, caps, errors and a replay command for every failure.

| Queue | Compare each candidate directly against v100 |
|---|---|
| 1 | TRK E45 `six-k04`, `six-k06`, `m7-k04`, `m7-k06` and HOB E42 mark 6, E43 mark 18 |
| 2 | FRA MagicLP-7, then E44 and E46 on their six training sets and TRK |
| 3 | Once the recipe is locked, fold E44 for the four remaining sets and record zero-shot scores before adaptation. |

Verify saved artifacts against the manifests. For a new pack, rebuild the projection from E44's last four `-w.npz` snapshots and the matching averaged network as in [sixset.py](../ml/mlp_selfplay/remote/sixset.py). Reproduce the existing TRK export first. If those snapshots are missing, restore them or label a rebuilt pretrain separately. Never reuse FRA's row indices on another pack.

**Development rule.** Bank a candidate at 52% or better with a lower bound above 50% (score minus two paired standard errors). Recheck borderline candidates on a fresh development block. Rank remaining work by the weakest set's score. Keep the final pods sealed.

## 3. Find a training recipe that crosses 50%

Run the first controlled comparison on **TRK and HOB**. TRK tests transfer on a familiar development benchmark. HOB tests recovery on a set present in pretraining. If either already passes, put its training budget toward the weakest remaining development set. Use TMT as the first replication when available, then scale to the other misses.

- **Change the training opponent first.** From the same E44 start, compare the E45 v67 gauntlet with `deep-format-v100@format-pool-v1`. Keep self-play, snapshot opponents, adaptive gauntlet weighting, training decks and seed matched. Record actual opponent shares and wall time. Evaluate both against v100 and each other. Adopt v100 training if the paired gain exceeds two standard errors on the pooled, equally weighted development sets and neither loses more than one point. Otherwise keep v67 and test the next change independently.
- **Hold the learner fixed.** Generalize [race.py](../ml/mlp_selfplay/remote/race.py) to separate the training partner from the evaluation opponent. Use [train.py](../ml/mlp_selfplay/train.py), v1 card features plus trainable per-card residuals, E45's optimizer, 100 games per update and the average of the last four snapshots. Measure at 0, 250, 500, 1,000 and 1,500 updates. Choose the partner at 1,500. The four runs cost 600,000 games, roughly 34–36 machine hours at E45's TRK speed before evaluation. Time the first 250 updates to revise this estimate.
- **Spend more only on improving sets.** For a remaining miss, run 1,000 more updates if the last 500 gained at least one point on matched deals. Recheck every 1,000 up to 4,500. Stop sooner on a plateau. Save the cheapest passing checkpoint. Compare a MagicLP-7 feature start at equal budget where E44 stalls. Keep FRA and any other passing specialist intact.

## 4. Prove generalization and improve the weakest sets

**Freeze the recipe before looking at SOS and FDN.** Both are outside E44 training. If FDN lacks independent decks, designate OM1 before seeing scores, or reserve the next supported set. Record each target's previous experimental use. Only a genuinely new set supports a prospective release claim.

1. With two independent training seeds per set, compare E44 and MagicLP-7 feature starts on the same target games and chosen partner. Measure zero-shot, 250, 1,000 and 1,500 updates. Report the score against v100 at each budget, the games and hours to reach 52%, and seed variation. Keep the original [E47 savings test](GENERALIZATION-PLAN.md) separate. Adopt the short recipe only if it also beats v100 with the development margin on **both sets and both seeds**. If it fails, keep adapting for coverage and report the transfer miss.
2. For weak sets, compare actual decisions by mechanic, action type and archetype with the training distribution. On development games, replay a sample of consequential mistakes with alternative legal choices and matched continuations. If rare mechanics dominate, test 20% targeted training decks for the first 500 updates against uniform sampling, then 500 uniform updates in both arms. If distinct consequential choices share an input, fix the [typed](../src-tauri/sim/examples/mlp_actor/encode.rs) and [JSON](../src-tauri/sim/examples/mlp_actor/encode_json.rs) encoders together. Require a paired improvement above two standard errors on ordinary decks and replicate on a second set before rollout.
3. **Test one shared model once specialists work.** From E44, continue [train_multi.py](../ml/mlp_selfplay/train_multi.py) on its six sets with and without trainable per-card residuals. Give both arms 20 games per set per update for 2,000 updates. Compare with six independent 400-update fine-tunes from the same start at 100 games per update. This matches 40,000 additional games per set. Track the worst trained-set score and zero-shot TRK performance with unseen residuals set to zero. If residuals improve the weakest set by more than two paired errors without costing over one point on TRK, scale that arm to the available packs. Otherwise retain the specialists.
4. **If transfer still stalls, teach the model card effects.** Sample training-only positions before and after spells resolve. Add an auxiliary head predicting changes in public life totals, creature counts and hand sizes from the public state and action. Compare to the same shared training run without the extra loss, matching games and initialization. Keep the head out of inference. Require a direct v100 gain beyond two paired errors at 250 updates on each of two excluded sets and no loss over one point at 1,500. Use sets excluded from the entire starting checkpoint's ancestry. A successful probe earns a fresh-set trial.

Retain a shared replacement only if it clears every set's win test. Report a model with learned set tables as such. For a pure zero-shot claim, train a separate model for each held-out set with that set excluded throughout. An FRA holdout requires a fresh initialization because MagicLP-7 already learned FRA.

**Parallel search test.** On TRK and HOB, play the best raw candidate and honest `msearch:6:8:16:1:0.99` on 400 identical mirrored pairs against v100. [E35](research/magiclp-e35-2026-12-03/matches.txt) gained 8.8 points against v67 on FRA. Measure the gain anew, seconds per game, p95 decision time and rollout failures. Expand to remaining misses if the paired gain exceeds two standard errors. Confirm any search-assisted sweep separately using the same rules below. Keep oracle searches out.

## 5. Call the result once

Freeze one candidate per set, mode, engine, deck hashes and unused seeds before opening the final pods. Run four deals per unordered deck pair (`--pairs 4`, no limit), **8,064 mirrored pairs per set**, 177,408 games across 11 sets per mode. Score wins as 1, draws and caps as 0.5 and losses as 0. Count both seats together. Report caps and repeat the calculation with caps scored as losses. Replay timeouts on their exact seeds. Any missing pair, invalid action or engine error leaves the row incomplete.

**Pass only if every set clears 50% after subtracting 2.61 paired standard errors.** This gives approximate simultaneous one-sided 95% lower bounds across 11 fixed pods for the primary campaign. Also report deck-pair clustered errors, a leave-one-deck-out sensitivity check, training costs, latency and the weakest lower bound. Deal errors measure uncertainty on those pods. They do not cover new deck populations or retraining.

Publish a row for every set including failures, the exact checkpoint, opponent and source. Keep the single-pass campaign primary. Mark any later changes as a new campaign with fresh confirmation data. A pooled win, a missing set or a search-only win leaves the primary goal open.
