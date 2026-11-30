# E27: magiclp5 grown deeper and wider against itself retrained

Simulator f1a18443d (sim-engine-v277); seated Deep deep-format-v26. Every arm starts from magiclp5 (`magiclp/magiclp-5.bin`, sha256 3a1682127342…). An arm's net at mark k is the soup of both seeds' SWAs (250 updates per mark). Tracking seeds 770,000,000 / 780,000,000.

- `control`: the incumbent's sizes; partners Deep v26.
- `depth3`: depth 3; partners Deep v26.
- `wide`: obj 256, trunk 1024, head 512; partners Deep v26.

Grown starting nets against the incumbent (should be 0.500): depth3 0.500 ± 0.000, wide 0.500 ± 0.000.

| mark | arm | decisions/seed | vs control | vs magiclp5 | vs Deep v26 | s/update |
|---|---|---|---|---|---|---|
| 1 | control | 2,845,438 |  | 0.496 ± 0.005 | 0.724 ± 0.009 | 6.6 |
| 1 | depth3 | 2,861,712 | 0.499 ± 0.002 | 0.506 ± 0.005 | 0.708 ± 0.009 | 6.4 |
| 1 | wide | 2,861,738 | 0.500 ± 0.003 | 0.502 ± 0.005 | 0.719 ± 0.009 | 20.2 |
| 2 | control | 5,635,131 |  | 0.511 ± 0.005 | 0.719 ± 0.009 | 10.3 |
| 2 | depth3 | 5,657,588 | 0.500 ± 0.003 | 0.503 ± 0.005 | 0.725 ± 0.009 | 5.4 |
| 2 | wide | 5,722,535 | 0.497 ± 0.003 | 0.501 ± 0.005 | 0.712 ± 0.009 | 14.5 |
| 3 | control | 8,447,335 |  | 0.508 ± 0.005 | 0.722 ± 0.009 | 7.7 |
| 3 | depth3 | 8,429,896 | 0.499 ± 0.003 | 0.501 ± 0.005 | 0.729 ± 0.009 | 6.5 |
| 3 | wide | 8,571,187 | 0.500 ± 0.003 | 0.503 ± 0.005 | 0.718 ± 0.009 | 14.7 |
| 4 | control | 11,214,080 |  | 0.507 ± 0.005 | 0.707 ± 0.009 | 5.3 |
| 4 | depth3 | 11,165,828 | 0.507 ± 0.003 | 0.512 ± 0.005 | 0.731 ± 0.009 | 5.3 |
| 4 | wide | 11,320,200 | 0.501 ± 0.003 | 0.510 ± 0.005 | 0.717 ± 0.009 | 11.7 |
| 5 | control | 13,980,049 |  | 0.502 ± 0.005 | 0.722 ± 0.009 | 5.4 |
| 5 | depth3 | 13,921,375 | 0.501 ± 0.003 | 0.510 ± 0.005 | 0.720 ± 0.009 | 6.9 |
| 5 | wide | 14,106,173 | 0.499 ± 0.003 | 0.513 ± 0.005 | 0.724 ± 0.009 | 32.2 |
| 6 | control | 16,763,523 |  | 0.505 ± 0.005 | 0.727 ± 0.009 | 7.6 |
| 6 | depth3 | 16,669,794 | 0.500 ± 0.003 | 0.515 ± 0.005 | 0.719 ± 0.009 | 6.5 |
| 6 | wide | 16,882,269 | 0.503 ± 0.003 | 0.505 ± 0.005 | 0.724 ± 0.009 | 14.9 |
| 7 | control | 19,563,163 |  | 0.514 ± 0.005 | 0.714 ± 0.009 | 7.2 |
| 7 | depth3 | 19,407,264 | 0.497 ± 0.003 | 0.510 ± 0.005 | 0.715 ± 0.009 | 6.6 |
| 7 | wide | 19,717,587 | 0.504 ± 0.003 | 0.510 ± 0.005 | 0.715 ± 0.009 | 15.1 |
| 8 | control | 22,351,740 |  | 0.511 ± 0.005 | 0.711 ± 0.009 | 6.4 |
| 8 | depth3 | 22,147,154 | 0.493 ± 0.003 | 0.510 ± 0.005 | 0.718 ± 0.009 | 7.5 |
| 8 | wide | 22,574,570 | 0.502 ± 0.003 | 0.509 ± 0.005 | 0.721 ± 0.009 | 16.7 |

## Verdict at mark 8, fresh seeds 1,090,000,000 / 1,100,000,000

- `depth3` against control: 0.496 ± 0.003 (4,000 deals per seed; seeds 0.498 / 0.495): no win.
- `wide` against control: 0.502 ± 0.003 (4,000 deals per seed; seeds 0.502 / 0.501): no win.

Same seeds, description only:

- `control` against magiclp5: 0.511 ± 0.005.
- `depth3` against magiclp5: 0.510 ± 0.005.
- `wide` against magiclp5: 0.514 ± 0.005.
- `control` against Deep v26: 0.719 ± 0.006.
- `depth3` against Deep v26: 0.721 ± 0.006.
- `wide` against Deep v26: 0.728 ± 0.006.

Heldout-64, mirrored deals. Fixed budget of 8 marks; the verdict is read at the last. The rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

E17 grew MagicLP-1 the same way. The question is whether size pays at the same number of updates; the wide arm is the slowest, so it also costs the most per mark.

## Reading

Everything above is the driver's own output (`remote/train_arms.py --plan plans/e27.json`; box `~/work/runs/e27`,
kit `f1a18443d-18e7a74f6`). Launched 2026-11-28 20:24 UTC, verdict done by 07:00 UTC 2026-11-30 (about 34.5 hours,
against the 28–30 estimated). No run stopped on a skipped, invalid or KL-spike update (`failed` is empty).

- **A larger network still does not help.** After 22.1–22.6M decisions per seed from MagicLP-5, `depth3` (three
  trunk layers) scores 0.496 ± 0.003 against the control on unused seeds 1090M/1100M (0.498 / 0.495), and `wide`
  (object 256, trunk 1024, head 512) 0.502 ± 0.003 (0.502 / 0.501). Neither clears the rule. E17 asked the same
  question from MagicLP-2 and got 0.492 for both; two starting points and two engines now agree that size is not
  what holds the recipe level at this length.
- **All three arms score above MagicLP-5 on the fresh seeds.** Control 0.5115 ± 0.0053 (0.522 / 0.502), wide
  0.514 ± 0.005 (0.514 / 0.515), depth3 0.510 ± 0.005 (0.510 / 0.510). Control and wide clear the rule against the
  incumbent (more than 2 standard errors above 0.5 and above 0.5 on both seeds); depth3 falls just short. The
  control clears it by 0.001, with one seed at 0.502. For comparison, E23's L_34 became MagicLP-5 at
  0.5054 ± 0.0026.
- **The three are not three independent confirmations.** They play the same verdict deals, so deal luck is
  shared, and the same recipe from the same incumbent gave 0.504 in E24 (16 marks on v277) and 0.501 as E26's
  control, on other fresh seeds. Taken together the recipe moves MagicLP-5 by about +0.005 to +0.01 per run.
  Unlike E24 and E26 the verdict here is not below the tracking average: the control's tracking score against
  magiclp5 averages 0.507 over the eight marks (0.496–0.514), and the verdict gives 0.5115.
- **Against Deep v26 all three are level with each other:** control 0.719, depth3 0.721, wide 0.728 (± 0.006),
  against 0.717 for MagicLP-5 in E24's baseline.
- **Width costs about twice the time.** Seconds per update: control 5.3–10.3, depth3 5.3–7.5, wide 11.7–32.2. The
  deep arm costs about the same as the control.
- **Taken with E24–E26:** plain self-play, a best response, a seven-net league and now a larger net each leave
  MagicLP-5 within about 0.01 after 2,000 updates per seed.

## Decision

`control-k08.bin` (sha256 `2f12027a…`) became MagicLP-6 on 2026-11-30. It cleared the rule here by a hair,
so [E28](../magiclp-e28-2026-11-30/RESULT.md) replayed it against MagicLP-5 on two fresh seeds at 4,000
deals each: 0.511 ± 0.003, above 0.5 on both seeds. It was promoted by hand, because
`engine_cycle.py promote` takes only retrain plans. `wide-k08.bin` scored the same in E28 (0.511) and
costs about twice as much per decision, so it was not promoted.
