# Longer PPO comparison and FRA validation — 2026-11-05

PPO improves over unchanged E5 r4 across both training seeds and both FRA pods.
It does **not** establish consistent superiority over frozen Deep v18: the
weaker training seed's curated10 intervals include .5. Keep this as research;
no policy is promoted and no further training was started after validation.

## Training and evaluation

Both runs start fresh from frozen E5 r4 with the pilot configuration: eta .1
imitation anchor, adaptive KL target .01, maximum learning rate .0003,
100 games/update, 30% Deep gauntlet, existing FRA static features and delta
decay 1. Training seed 31 completed 671 updates / 5,000,522 recorded decisions;
seed 47 completed 674 updates / 5,005,273 decisions. Both had zero invalid
actions and zero skipped optimizer steps. The budget stops after a complete
update, so the decision counts overshoot 5M.

Evaluate snapshots 600, 625, 650 and final, selected by update order rather
than score. Each snapshot plays frozen Deep v18, quick v10 and unchanged r4
on 1,000 paired deals per evaluation seed. Unchanged r4 also plays Deep and
quick on the same deals. The actor, pack, policy and driver hashes are pinned
in the archived manifests. These results do not evaluate main's newer Deep v19.

Curated10 uses seeds 730000000 / 740000000. The second pod uses seeds
750000000 / 760000000 and 32 training96 decks, selected by deck-content hash
after excluding curated10 identities. **The second pod was seen in training**;
it measures another deck mix, not held-out generalization or another format.

## Paired results

Scores count draws as half. Average the four snapshots **within each deal**
before estimating the paired standard error, normal 95% interval and exact
one-sided sign test. Snapshots are correlated, and their 4,000 observations
are not treated as independent. Training seeds and evaluation seeds remain
separate. These are descriptive, unadjusted intervals conditional on fixed
decks, not the decided-share bot22 promotion gate.

| Pod | Training seed | Evaluation seed | vs Deep v18, 95% interval | vs r4, 95% interval | vs quick v10 |
|---|---:|---:|---|---|---:|
| curated10 | 31 | 730000000 | .5144 [.5022, .5267] | .5505 [.5390, .5620] | .7043 |
| curated10 | 31 | 740000000 | .5179 [.5057, .5300] | .5506 [.5391, .5620] | .7114 |
| curated10 | 47 | 730000000 | .5048 [.4932, .5163] | .5516 [.5401, .5631] | .6981 |
| curated10 | 47 | 740000000 | .5086 [.4967, .5205] | .5404 [.5296, .5513] | .7053 |
| training32 | 31 | 750000000 | .5213 [.5086, .5339] | .5514 [.5394, .5634] | .7773 |
| training32 | 31 | 760000000 | .5273 [.5155, .5391] | .5546 [.5428, .5664] | .7763 |
| training32 | 47 | 750000000 | .5268 [.5137, .5398] | .5495 [.5380, .5610] | .7730 |
| training32 | 47 | 760000000 | .5277 [.5158, .5395] | .5581 [.5471, .5692] | .7733 |

All eight r4 head-to-head blocks have lower interval bounds above .5 and exact
sign-test p < .025. Six of eight Deep blocks meet that descriptive bar; the
two seed-47 curated10 blocks do not (sign-test p = .2563 / .2030).
Matched-deal gains over r4's Deep panel range from +.0416 to +.0559, with
positive lower interval bounds in every block. Thus improvement over r4 is
consistent here, while a robust Deep win is not established.

All 112 reports contain 1,000 pairs / 2,000 games and zero invalid, error or
internal counters. The reports contain 744 capped game records out of 224,000
(0.33%); unchanged-control panels are repeated across training seeds, so these
are report totals, not unique games. Cap counts by pod/opponent:

| Pod | Deep panels | quick panels | r4 head-to-head |
|---|---:|---:|---:|
| curated10 | 69 | 51 | 49 |
| training32 | 276 | 67 | 232 |

Individual snapshot intervals, sign tests, cap counts and matched-control
differences are retained in [`statistics.json`](statistics.json). No snapshot
winner was selected, and no cross-format or production promotion gate was run.

## Card vocabulary and next experiment

The existing policy embeds FRA's pack-local sorted card IDs. HOB rejects the
307-row table because it expects 253 rows. Matching table sizes alone would
also be insufficient: different packs can assign different cards to a row.

Keep FRA as the comparable baseline. Before multi-set training, introduce a
shared, versioned vocabulary of canonical card identities, persist its hash
in exported policies and define unseen-card behavior through static features.
HOB is a useful second-format test after that change; this experiment does
not establish a best set. A fresh multi-set model should be a separate study,
preserving these FRA checkpoints. Additional PPO steps alone are not justified
by this result as the immediate next experiment.

## Evidence and reproduction

Raw per-deal reports stay on the research branch, outside the mergeable PR:
[`evidence.json.gz` at 0b9ceec20](https://github.com/Unrealities-Media/DeckLogic/blob/0b9ceec20/docs/research/mlp-selfplay-2026-11-02/ppo-validation/evidence.json.gz).
Branch: `research/ppo-validation-evidence`. Archive SHA-256:
`620d4a3b6f449531c27867466d2db3db1f5501b2357f6946bd7415e4adfcbaec`
(53,407 bytes). Its 112 reports, original comparison and both training
manifests reproduce the compact statistics without Torch:

```bash
python3 ml/mlp_selfplay/remote/ppo_stats.py evidence.json.gz --out statistics.json
python3 -m unittest discover -s ml/mlp_selfplay/remote -p 'test_*.py' -v
```

The worker used `C:\Users\simwork\work\ppo-e5r4-5m` for training and
`C:\Users\simwork\work\ppo-e5r4-validation` for validation. The deployed
validation source SHA-256 was
`873f147ecd639422d72c06836c4751f41794667f1186416d8100370abcfe76bf`.
Archive transfer was verified against the worker's hash. All 11 focused
Python tests pass. The routed governance gate passes, including all 568
script tests; WSL needed a temporary external PowerShell path adapter, and
the unchanged PowerShell tests also passed with native Windows Node.
