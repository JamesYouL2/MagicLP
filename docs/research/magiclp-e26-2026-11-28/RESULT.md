# E26: magiclp5 trained against an opponent league

Simulator f1a18443d (sim-engine-v277); seated Deep deep-format-v26. Every arm starts from magiclp5 (`magiclp/magiclp-5.bin`, sha256 3a1682127342…). An arm's net at mark k is the soup of both seeds' SWAs (250 updates per mark). Tracking seeds 770,000,000 / 780,000,000.

- `league`: the incumbent's sizes; partners Deep v26, magiclp5, magiclp1, magiclp2, magiclp3, magiclp4, e25exploit; gauntlet share 0.5.
- `control`: the incumbent's sizes; partners Deep v26.

| mark | arm | decisions/seed | vs magiclp5 | vs control | vs Deep v26 | vs e25exploit | s/update |
|---|---|---|---|---|---|---|---|
| 1 | league | 2,506,007 | 0.499 ± 0.003 | 0.498 ± 0.003 | 0.717 ± 0.009 | 0.505 ± 0.005 | 4.7 |
| 1 | control | 2,878,537 | 0.502 ± 0.005 |  | 0.727 ± 0.009 | 0.497 ± 0.005 | 5.6 |
| 2 | league | 4,918,595 | 0.496 ± 0.003 | 0.496 ± 0.003 | 0.717 ± 0.009 | 0.492 ± 0.005 | 4.4 |
| 2 | control | 5,658,686 | 0.506 ± 0.005 |  | 0.722 ± 0.009 | 0.497 ± 0.005 | 6.3 |
| 3 | league | 7,387,858 | 0.499 ± 0.003 | 0.498 ± 0.003 | 0.728 ± 0.009 | 0.501 ± 0.005 | 4.5 |
| 3 | control | 8,504,630 | 0.503 ± 0.005 |  | 0.726 ± 0.009 | 0.499 ± 0.005 | 7.3 |
| 4 | league | 9,864,434 | 0.504 ± 0.003 | 0.502 ± 0.003 | 0.730 ± 0.009 | 0.500 ± 0.005 | 4.8 |
| 4 | control | 11,363,862 | 0.504 ± 0.005 |  | 0.724 ± 0.009 | 0.510 ± 0.005 | 6.3 |
| 5 | league | 12,352,882 | 0.504 ± 0.003 | 0.500 ± 0.003 | 0.720 ± 0.009 | 0.503 ± 0.005 | 4.9 |
| 5 | control | 14,199,792 | 0.509 ± 0.005 |  | 0.724 ± 0.009 | 0.499 ± 0.005 | 6.4 |
| 6 | league | 14,788,928 | 0.502 ± 0.003 | 0.501 ± 0.003 | 0.724 ± 0.009 | 0.504 ± 0.005 | 4.8 |
| 6 | control | 17,002,713 | 0.510 ± 0.005 |  | 0.722 ± 0.009 | 0.507 ± 0.005 | 6.4 |
| 7 | league | 17,256,210 | 0.507 ± 0.003 | 0.500 ± 0.003 | 0.727 ± 0.009 | 0.505 ± 0.005 | 6.1 |
| 7 | control | 19,746,665 | 0.517 ± 0.005 |  | 0.717 ± 0.009 | 0.509 ± 0.005 | 7.2 |
| 8 | league | 19,682,930 | 0.503 ± 0.003 | 0.499 ± 0.003 | 0.731 ± 0.009 | 0.504 ± 0.005 | 4.7 |
| 8 | control | 22,523,961 | 0.512 ± 0.005 |  | 0.714 ± 0.009 | 0.508 ± 0.005 | 7.6 |

## Verdict at mark 8, fresh seeds 1,070,000,000 / 1,080,000,000

- `league` against magiclp5: 0.501 ± 0.003 (4,000 deals per seed; seeds 0.497 / 0.504): no win.
- `league` against control: 0.497 ± 0.003 (4,000 deals per seed; seeds 0.493 / 0.500): no win.

Same seeds, description only:

- `control` against magiclp5: 0.501 ± 0.005.
- `league` against Deep v26: 0.734 ± 0.006.
- `control` against Deep v26: 0.727 ± 0.006.
- `league` against e25exploit: 0.503 ± 0.005.
- `control` against e25exploit: 0.503 ± 0.005.

Heldout-64, mirrored deals. Fixed budget of 8 marks; the verdict is read at the last. The rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

The league arm seats a partner in 50% of games while all are hard, each weighted by how hard it still is (a beaten one at the floor 0.2), and plays itself or its own snapshots otherwise. Partners: Deep, magiclp5, magiclp1, magiclp2, magiclp3, magiclp4, e25exploit. The control arm is the retrain recipe from the same start. Against an exploiter, higher than the incumbent scored means the league closed the hole.

## Reading

Everything above is the driver's own output (`remote/train_arms.py --plan plans/e26.json`; box `~/work/runs/e26`,
kit `f1a18443d-18e7a74f6`). Launched 2026-11-28 00:13 UTC, finished 13:48 UTC (13.6 hours, against the 9–10
estimated). No run stopped on a skipped, invalid or KL-spike update (`failed` is empty).

- **The league did not beat MagicLP-5.** After 19.7M decisions per seed, half of its games against a frozen
  partner while all were hard, the league arm scores 0.501 ± 0.003 against MagicLP-5 on unused seeds
  1070M/1080M (0.497 / 0.504), and 0.497 ± 0.003 against the control (0.493 / 0.500). The control itself
  scores 0.501 ± 0.005 against MagicLP-5: the recipe is level whether it plays itself or a pool.
- **The tracking table drifts and the verdict does not follow.** The league's tracking score against
  magiclp5 averages 0.502 over the eight marks (0.496–0.507); the control's averages 0.508 and reaches
  0.517 ± 0.005 at mark 7, then 0.501 on the fresh seeds. The tracking seeds are reused at every mark, so
  a high mark there is a selected one; E24 (0.506 average, 0.504 verdict) showed the same.
- **It learned to beat the old nets, not the new one.** The partners' weights at the last update (running
  training scores, the learner sampling against a partner's top move; seeds 31 / 47): Deep v26 0.73 / 0.69
  and magiclp1 0.58 / 0.59 were beaten and sat at the 0.2 floor; magiclp2 0.55 / 0.53 and magiclp3
  0.51 / 0.54 were close; magiclp4 0.47 / 0.49, magiclp5 0.47 / 0.48 and e25exploit 0.49 / 0.46 stayed at
  full weight. Most partner games therefore went to near-copies of the incumbent, which E25 had already
  shown give no gradient toward a hole.
- **Against Deep and the exploiter it is level too.** League 0.734 ± 0.006 and control 0.727 ± 0.006
  against Deep v26 on the verdict seeds (MagicLP-5: 0.717 in E24's baseline); both 0.503 ± 0.005 against
  e25exploit. The league closed no hole because E25 found none.
- The league arm records fewer decisions per update (19.7M against 22.5M per seed) because only the
  learner's side of a partner game is trained on. Per-update times: league 4.4–6.1 s, control 5.6–7.6 s.
- **Taken with E24 and E25:** plain self-play (0.504), a best response to MagicLP-5 (0.500) and a seven-net
  league (0.501) all leave MagicLP-5 level after 2,000 updates per seed. On this recipe the plateau does
  not come from the opponent mix.

## Decision (2026-11-28)

MagicLP-5 (`magiclp-5.bin`, sha256 `3a168212…`) stays MagicLP; nothing is promoted. The opponent pool, the
lever the user rated strongest, is spent at this step size and length. E27 runs next as planned: E17's grow
question (one more trunk layer; wider layers) again from MagicLP-5 on v277, to test whether capacity,
rather than opponents, is what holds the recipe level.
