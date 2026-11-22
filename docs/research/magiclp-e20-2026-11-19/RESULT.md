# E20: GAE lambda 0.9 (control), 0.8, 0.7, 0.6, and caps 2e-4 and 4e-4 at 0.9, from MagicLP, CPU only

Soup of both seeds' SWAs per arm. Tracking seeds 770M/780M (Deep on 770M only).

| mark | decisions/seed | arm | vs MagicLP | vs Deep v21 | vs control |
|---|---|---|---|---|---|
| 1 | 2,658,681 | control | 0.508 ± 0.005 | 0.705 ± 0.009 |  |
| 1 | 2,636,328 | lam80 | 0.508 ± 0.005 | 0.700 ± 0.009 | 0.502 ± 0.005 |
| 1 | 2,618,623 | lam70 | 0.506 ± 0.005 | 0.692 ± 0.009 | 0.488 ± 0.005 |
| 1 | 2,648,835 | lam60 | 0.508 ± 0.005 | 0.706 ± 0.009 | 0.487 ± 0.005 |
| 1 | 2,694,420 | lr2 | 0.510 ± 0.005 | 0.696 ± 0.009 | 0.499 ± 0.005 |
| 1 | 2,683,021 | lr4 | 0.508 ± 0.005 | 0.695 ± 0.009 | 0.490 ± 0.005 |
| 2 | 5,230,113 | control | 0.513 ± 0.005 | 0.697 ± 0.009 |  |
| 2 | 5,167,707 | lam80 | 0.514 ± 0.005 | 0.698 ± 0.009 | 0.502 ± 0.005 |
| 2 | 5,163,249 | lam70 | 0.507 ± 0.005 | 0.703 ± 0.009 | 0.499 ± 0.005 |
| 2 | 5,232,077 | lam60 | 0.507 ± 0.006 | 0.687 ± 0.009 | 0.484 ± 0.005 |
| 2 | 5,333,449 | lr2 | 0.515 ± 0.005 | 0.692 ± 0.009 | 0.495 ± 0.005 |
| 2 | 5,246,440 | lr4 | 0.507 ± 0.006 | 0.690 ± 0.009 | 0.492 ± 0.005 |
| 3 | 7,796,159 | control | 0.522 ± 0.005 | 0.698 ± 0.009 |  |
| 3 | 7,707,279 | lam80 | 0.517 ± 0.005 | 0.701 ± 0.009 | 0.494 ± 0.005 |
| 3 | 7,741,997 | lam70 | 0.517 ± 0.006 | 0.700 ± 0.009 | 0.501 ± 0.005 |
| 3 | 7,824,319 | lam60 | 0.502 ± 0.006 | 0.691 ± 0.009 | 0.487 ± 0.005 |
| 3 | 7,933,725 | lr2 | 0.517 ± 0.005 | 0.700 ± 0.009 | 0.494 ± 0.005 |
| 3 | 7,830,257 | lr4 | 0.501 ± 0.005 | 0.686 ± 0.009 | 0.489 ± 0.005 |
| 4 | 10,369,411 | control | 0.529 ± 0.005 | 0.702 ± 0.009 |  |
| 4 | 10,259,312 | lam80 | 0.526 ± 0.005 | 0.699 ± 0.009 | 0.503 ± 0.005 |
| 4 | 10,287,143 | lam70 | 0.507 ± 0.005 | 0.703 ± 0.009 | 0.490 ± 0.005 |
| 4 | 10,425,531 | lam60 | 0.507 ± 0.006 | 0.698 ± 0.009 | 0.488 ± 0.005 |
| 4 | 10,532,606 | lr2 | 0.510 ± 0.005 | 0.699 ± 0.009 | 0.497 ± 0.005 |
| 4 | 10,345,720 | lr4 | 0.497 ± 0.006 | 0.675 ± 0.009 | 0.480 ± 0.005 |
| 5 | 12,965,293 | control | 0.522 ± 0.006 | 0.697 ± 0.009 |  |
| 5 | 12,828,985 | lam80 | 0.518 ± 0.005 | 0.696 ± 0.009 | 0.494 ± 0.005 |
| 5 | 12,815,249 | lam70 | 0.510 ± 0.006 | 0.691 ± 0.009 | 0.492 ± 0.005 |
| 5 | 13,026,781 | lam60 | 0.505 ± 0.005 | 0.698 ± 0.009 | 0.471 ± 0.005 |
| 5 | 13,114,131 | lr2 | 0.518 ± 0.005 | 0.693 ± 0.009 | 0.499 ± 0.005 |
| 5 | 12,933,176 | lr4 | 0.501 ± 0.005 | 0.688 ± 0.009 | 0.488 ± 0.005 |
| 6 | 15,576,071 | control | 0.530 ± 0.006 | 0.711 ± 0.009 |  |
| 6 | 15,389,871 | lam80 | 0.517 ± 0.005 | 0.697 ± 0.009 | 0.497 ± 0.005 |
| 6 | 15,381,712 | lam70 | 0.515 ± 0.006 | 0.696 ± 0.009 | 0.476 ± 0.005 |
| 6 | 15,618,145 | lam60 | 0.510 ± 0.006 | 0.700 ± 0.009 | 0.471 ± 0.005 |
| 6 | 15,622,859 | lr2 | 0.521 ± 0.005 | 0.697 ± 0.009 | 0.494 ± 0.005 |
| 6 | 15,534,939 | lr4 | 0.506 ± 0.006 | 0.695 ± 0.009 | 0.480 ± 0.005 |

## Verdict, fresh seeds 950,000,000 / 960,000,000

- `lam80` against `control`: 0.488 ± 0.005 (seeds 0.481 / 0.496): no win.
- `lam70` against `control`: 0.487 ± 0.005 (seeds 0.480 / 0.493): no win.
- `lam60` against `control`: 0.475 ± 0.006 (seeds 0.470 / 0.480): no win.
- `lr2` against `control`: 0.500 ± 0.005 (seeds 0.497 / 0.503): no win.
- `lr4` against `control`: 0.462 ± 0.006 (seeds 0.459 / 0.465): no win.

Same seeds, description only:

- control: vs MagicLP 0.536 ± 0.006, vs Deep v21 0.711 ± 0.006.
- lam80: vs MagicLP 0.525 ± 0.005, vs Deep v21 0.699 ± 0.006.
- lam70: vs MagicLP 0.508 ± 0.006, vs Deep v21 0.701 ± 0.006.
- lam60: vs MagicLP 0.495 ± 0.006, vs Deep v21 0.689 ± 0.006.
- lr2: vs MagicLP 0.527 ± 0.006, vs Deep v21 0.703 ± 0.006.
- lr4: vs MagicLP 0.494 ± 0.006, vs Deep v21 0.689 ± 0.006.

Speed, last mark trained:

- control: 5.7 s per update (actor 1.5 s, learner 4.0 s), 1,820 recorded decisions per second, advantage std 0.135, explained variance 0.833.
- lam80: 4.7 s per update (actor 1.3 s, learner 3.3 s), 2,172 recorded decisions per second, advantage std 0.100, explained variance 0.899.
- lam70: 6.5 s per update (actor 1.6 s, learner 4.7 s), 1,575 recorded decisions per second, advantage std 0.085, explained variance 0.924.
- lam60: 6.2 s per update (actor 1.6 s, learner 4.4 s), 1,683 recorded decisions per second, advantage std 0.076, explained variance 0.937.
- lr2: 4.7 s per update (actor 1.3 s, learner 3.3 s), 2,119 recorded decisions per second, advantage std 0.137, explained variance 0.827.
- lr4: 5.2 s per update (actor 1.4 s, learner 3.7 s), 1,999 recorded decisions per second, advantage std 0.135, explained variance 0.825.

Heldout-64, 1,000 mirrored deals per report. The rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

## Reading

Everything above is the driver's own output (`remote/train_lam_lr.py`, box `~/work/runs/e20`).
Finished 2026-11-20 14:35 box time, about 25 hours after launch; no run stopped on a skipped,
invalid or KL-spike update (`failed` is empty).

- **λ 0.9 is the peak.** Every lower λ loses to it on the fresh seeds, and the further below 0.9,
  the worse: 0.8 → 0.488, 0.7 → 0.487, 0.6 → 0.475 (all below 0.5 on both seeds). With E19
  (0.95 → 0.509 and 0.9 → 0.515 against 0.98) the curve rises from 0.98 to 0.9 and falls after.
  λ 0.9 stays the recipe.
- **The bias the noise probe could not see now dominates.** The critic fits the lower-λ targets
  ever better (explained variance 0.83 → 0.90 → 0.92 → 0.94, advantage std 0.135 → 0.076), and
  the probe's signal-to-noise ratio would keep rising, but the policies get worse. Below 0.9,
  leaning on the critic costs more than the noise it removes. The probe's slope (0.62 ± ~0.11 at
  0.9) was too imprecise to show this.
- **A cleaner advantage does not afford bigger steps.** Cap 2e-4 ties the control (0.500, seeds
  0.497 / 0.503); cap 4e-4 loses (0.462), and its score against MagicLP sags across the marks
  (0.508 at mark 1, 0.497–0.506 from mark 3). The cap stays 1e-4.
- **The control beats MagicLP on unused seeds.** `control` is E19's `lam90`, chosen on seeds
  930M/940M (0.524 ± 0.005 against MagicLP there). On 950M/960M, which chose nothing about it,
  it scores 0.536 ± 0.006 against MagicLP and 0.711 ± 0.006 against Deep v21. On the tracking
  seeds it is still drifting up (0.508 → 0.530 over six marks).
- Per-update times differ by arm (4.7–6.5 s) with no pattern in λ or cap; read them as box
  load, not an arm effect.

The `control` soup is E19's `runs/e19/nets/lam90-k06.bin` on boxadmin (sha256
`8f3a5a94fde8303d59b74b1e404bdc095b6642f22fb6ba085fafefb66ccc7e06`).

## Decision (2026-11-21)

The `control` soup is MagicLP from here on: `magiclp-3.bin`, a byte-for-byte copy of E19's
`lam90-k06.bin` (sha256 `8f3a5a94fde8303d59b74b1e404bdc095b6642f22fb6ba085fafefb66ccc7e06`,
mlp-enc-v3, no widening). E19 chose it on seeds 930M/940M; on 950M/960M, which chose nothing
about it, it scores 0.536 ± 0.006 against MagicLP-2 (`magiclp-2.bin`, sha256 `94c7d2d1…`) and
0.711 ± 0.006 against Deep v21. E21 trains it on with the same recipe until a long plateau
(`remote/train_long.py`).
