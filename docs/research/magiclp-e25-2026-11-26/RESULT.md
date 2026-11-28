# E25: an exploiter of magiclp5

Simulator f1a18443d (sim-engine-v277); seated Deep deep-format-v26. Every arm starts from magiclp5 (`magiclp/magiclp-5.bin`, sha256 3a1682127342…). An arm's net at mark k is the soup of both seeds' SWAs (250 updates per mark). Tracking seeds 770,000,000 / 780,000,000.

- `exploit`: the incumbent's sizes; partners magiclp5; gauntlet share 1.

| mark | arm | decisions/seed | vs magiclp5 | vs Deep v26 | s/update |
|---|---|---|---|---|---|
| 1 | exploit | 1,771,605 | 0.505 ± 0.002 | 0.707 ± 0.009 | 3.6 |
| 2 | exploit | 3,541,952 | 0.505 ± 0.003 | 0.710 ± 0.009 | 3.4 |
| 3 | exploit | 5,325,326 | 0.508 ± 0.003 | 0.721 ± 0.009 | 3.6 |
| 4 | exploit | 7,108,198 | 0.504 ± 0.003 | 0.717 ± 0.009 | 3.4 |
| 5 | exploit | 8,872,797 | 0.499 ± 0.003 | 0.712 ± 0.009 | 3.4 |
| 6 | exploit | 10,628,017 | 0.498 ± 0.003 | 0.723 ± 0.009 | 3.3 |
| 7 | exploit | 12,361,467 | 0.501 ± 0.003 | 0.708 ± 0.009 | 4.8 |
| 8 | exploit | 14,111,657 | 0.504 ± 0.003 | 0.711 ± 0.009 | 3.2 |

## Verdict at mark 8, fresh seeds 1,050,000,000 / 1,060,000,000

- `exploit` against magiclp5: 0.500 ± 0.003 (4,000 deals per seed; seeds 0.498 / 0.503): no win.

Same seeds, description only:

- `exploit` against Deep v26: 0.723 ± 0.006.

Heldout-64, mirrored deals. Fixed budget of 8 marks; the verdict is read at the last. The rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

Every training game is against magiclp5, frozen and playing its top move, as in the reports. E12's reading: above 0.55 is a large hole, above 0.60 an exploitable one; either way the exploiter joins the opponent pool of the next league run. Its score against Deep says what it gave up.

## Reading

Everything above is the driver's own output (`remote/train_arms.py --plan plans/e25.json`; box `~/work/runs/e25`,
kit `f1a18443d-18e7a74f6`). Launched 2026-11-26 19:04 UTC, finished 23:14 UTC (4.2 hours). No run stopped on a
skipped, invalid or KL-spike update (`failed` is empty).

- **No hole found.** After 14.1M decisions per seed, every training game against a frozen MagicLP-5 playing
  its top move, the exploiter scores 0.500 ± 0.003 against it on unused seeds 1050M/1060M (0.498 / 0.503).
  E12's bars are 0.55 for a large hole and 0.60 for an exploitable one; this is nowhere near either.
- **It did not climb on the way.** The tracking score against magiclp5 averages 0.503 over the eight marks
  (0.498–0.508; 0.506 over marks 1–4, 0.501 over marks 5–8). That is the same drift around MagicLP-5 that
  E24's plain retrain showed (0.506 average, 0.504 at its verdict).
- **It gave up nothing against Deep.** 0.723 ± 0.006 against Deep v26 on the verdict seeds, against
  MagicLP-5's own 0.717 ± 0.006 in E24's baseline; the tracking score stays at 0.707–0.723.
- **What this does and does not say.** The exploiter is the incumbent's own weights trained on the same
  recipe (GAE λ 0.9, learning-rate cap 1e-4, two seeds, SWA soup), with only the opponent changed. So the
  result is that this recipe finds no best response to MagicLP-5 in 2,000 updates per seed, not that none
  exists: a higher learning rate, a fresh net or a much longer run was not tried.
- Per-update times are 3.2–4.8 s.

## Decision (2026-11-27)

MagicLP-5 (`magiclp-5.bin`, sha256 `3a168212…`) stays MagicLP; nothing is promoted. The exploiter's final
net (`e25/nets/exploit-k08.bin`, sha256 `9971c53e…`) joins the opponent pool of E26, the league run, as
planned. Since it plays level with MagicLP-5, it adds a second near-copy of the incumbent to that pool
rather than a known weakness to close; the league's news will come from the past MagicLPs and Deep.
