# E33: pilot: magiclp6 retrained with its own search inside the loop, against magiclp6 retrained

Simulator f1a18443d (sim-engine-v277); seated Deep deep-format-v26. Every arm starts from magiclp6 (`magiclp/magiclp-6.bin`, sha256 2f12027ae784…). An arm's net at mark k is the soup of both seeds' SWAs (250 updates per mark). Tracking seeds 770,000,000 / 780,000,000.

- `teach`: the incumbent's sizes; partners Deep v26; search in the loop 6:8:16:1:0.99 on 0.5 of learner seats, coef 1.0, tau 0.03.
- `control`: the incumbent's sizes; partners Deep v26.

| mark | arm | decisions/seed | vs control | vs magiclp6 | vs Deep v26 | s/update |
|---|---|---|---|---|---|---|
| 1 | teach | 2,617,312 | 0.474 ± 0.003 | 0.480 ± 0.006 | 0.723 ± 0.009 | 50.8 |
| 1 | control | 2,839,597 |  | 0.497 ± 0.005 | 0.724 ± 0.009 | 15.3 |

## Verdict at mark 1, fresh seeds 1,221,000,000 / 1,231,000,000

- `teach` against control: 0.474 ± 0.003 (4,000 deals per seed; seeds 0.476 / 0.471): no win.

Same seeds, description only:

- `control` against magiclp6: 0.503 ± 0.005.
- `teach` against magiclp6: 0.480 ± 0.006.
- `control` against Deep v26: 0.732 ± 0.006.
- `teach` against Deep v26: 0.713 ± 0.006.

Heldout-64, mirrored deals. Fixed budget of 1 marks; the verdict is read at the last. The rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

The question (E32): what search finds is not in the net's features, so the net cannot be distilled toward it after training (E29). Does training with search inside the loop help? In the teach arm each recorded learner seat, with chance 0.5, runs msearch 6:8:16:1:0.99 (E32's recommended setting) on the decisions its gate lets through, but plays its own sampled move, so PPO's data stay on-policy. learn.py adds 1.0 x KL(target || pi) on those decisions, where the target is the acting policy reweighted on the search's candidates by exp(lead / 0.03), keeping their total mass. Everything else is the control's recipe.
A one-mark pilot (250 updates per seed). Rule fixed before launch: go on to a full run only if, at mark 1, teach scores above control on the fresh seeds 1,221,000,000 / 1,231,000,000 (4,000 deals each) by at least one pooled standard error. The usual win rule (two standard errors, above 0.5 on both seeds) is reported but a one-mark pilot is not expected to pass it.

## Reading

**Search inside the training loop made the net worse.** `teach` scores 0.474 ± 0.003 against `control` on the fresh seeds, below 0.5 on both, so by the rule fixed before launch there is no full run. It also fell against MagicLP-6 (0.480 against the control's 0.503) and against Deep v26 (0.713 against 0.732). Each teach update cost 3.3× a control update (50.8 s against 15.3 s).

**The search term made the policy more random.** Training curves per 50 updates ([curves.txt](curves.txt), [scripts/curves.py](scripts/curves.py)):

| updates | teach entropy | control entropy | teach search KL, before → after the update |
|---|---|---|---|
| 0–49 | 0.273 | 0.251 | 0.16 → 0.14 |
| 100–149 | 0.348 | 0.256 | 0.17 → 0.16 |
| 200–249 | 0.418 | 0.257 | 0.18 → 0.17 |

The teach arm's entropy rose steadily on both seeds, and the training monitor raised `entropy_inflation` on 229 of its 500 updates (none on the control's). Each update moved the policy towards that update's search targets, but the next batch's targets were as far away as the last (search KL stayed near 0.17), and the search kept switching on about 29% of searched decisions throughout.

**Why.** The targets themselves are sound. On a 485-search teach shard from MagicLP-6 ([targets.txt](targets.txt), [scripts/targets.py](scripts/targets.py)):
- they line up with the batch: logged candidate probabilities match the batch's to 5e-4, and the search's top move is always the batch's argmax;
- each one is sharper than the policy it reweights (entropy 0.54 against 0.60);
- E32's replay shows they gain on held-out worlds.

But on average they move 4.5% of the argmax's mass onto other candidates: the argmax loses mass on 34% of searches and gains on 39%, and the losses are larger. E32's probe found that the net cannot tell from its features which challenger the search will favour. So the net can only fit the average of the targets over similar positions: less mass on its own first choice, spread over the challengers. The target is rebuilt from the current policy on every update, so the shift compounds, and the policy gets flatter on every position, not only the searched ones.

At τ = 0.1 the average shift is 1.0% rather than 4.5%, but E32's replay gives about half the held-out gain at that temperature. A higher τ would slow the spread without giving the net anything it can learn; the probe says the specific corrections are not learnable from the net's inputs either way. Not run.

**What it means.** Search's gain stays at decision time. Of the routes from search back into the net, distillation after training (E29) and targets inside the loop (E33) have both failed, the second by making the net less sure of itself. Use `msearch 6:8:16:1:0.99` at play time; the net to search around is still MagicLP-6.

**Deviation from the plan.** The driver's default of 12 workers made a teach update take about 120 s. `--workers 16` was added by hand to the box's run script (`~/work/runs/e33-run.sh`), and the first three updates, run at 12, were deleted because the manifest records the worker count. The plan file in the repo is unchanged; both arms ran with 16 workers.

## Reproducing

- `python3 ml/mlp_selfplay/remote/engine_cycle.py ship` then `launch ml/mlp_selfplay/remote/plans/e33.json` (add `--workers 16` to the run script, as above), then `status` and `fetch`.
- `scripts/curves.py RUN_DIR` reads the arms' `train/metrics.jsonl`.
- `scripts/targets.py`: run `mlp_actor selfplay --net magiclp-6.bin --games 8 --seed 7 --teach 6:8:16:1:0.99 --teach-frac 1 --out OUT` (pack and decks as for any selfplay; `mlp_actor encoder --out ENC` for the encoder), then `PYTHONPATH=. python3 targets.py ENC.json OUT` from `ml/mlp_selfplay`.
