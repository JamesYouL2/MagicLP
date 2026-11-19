# E19: GAE lambda 0.98 (control), 0.95 and 0.9, from MagicLP, CPU only

Soup of both seeds' SWAs per arm. Tracking seeds 770M/780M (Deep on 770M only).

| mark | decisions/seed | arm | vs MagicLP | vs Deep v21 | vs control |
|---|---|---|---|---|---|
| 1 | 15,884,385 | control | 0.503 ± 0.005 | 0.692 ± 0.009 |  |
| 1 | 2,646,637 | lam95 | 0.504 ± 0.005 | 0.690 ± 0.009 | 0.493 ± 0.005 |
| 1 | 2,658,681 | lam90 | 0.508 ± 0.005 | 0.705 ± 0.009 | 0.497 ± 0.005 |
| 2 | 15,884,385 | control | 0.509 ± 0.005 | 0.686 ± 0.009 |  |
| 2 | 5,231,192 | lam95 | 0.519 ± 0.005 | 0.713 ± 0.009 | 0.510 ± 0.005 |
| 2 | 5,230,113 | lam90 | 0.513 ± 0.005 | 0.697 ± 0.009 | 0.501 ± 0.005 |
| 3 | 15,884,385 | control | 0.514 ± 0.005 | 0.710 ± 0.009 |  |
| 3 | 7,808,957 | lam95 | 0.514 ± 0.005 | 0.708 ± 0.009 | 0.501 ± 0.005 |
| 3 | 7,796,159 | lam90 | 0.522 ± 0.005 | 0.698 ± 0.009 | 0.501 ± 0.005 |
| 4 | 15,884,385 | control | 0.512 ± 0.005 | 0.701 ± 0.009 |  |
| 4 | 10,399,065 | lam95 | 0.522 ± 0.005 | 0.704 ± 0.009 | 0.511 ± 0.005 |
| 4 | 10,369,411 | lam90 | 0.529 ± 0.005 | 0.702 ± 0.009 | 0.513 ± 0.005 |
| 5 | 15,884,385 | control | 0.505 ± 0.005 | 0.696 ± 0.009 |  |
| 5 | 13,007,146 | lam95 | 0.527 ± 0.005 | 0.704 ± 0.009 | 0.511 ± 0.005 |
| 5 | 12,965,293 | lam90 | 0.522 ± 0.006 | 0.697 ± 0.009 | 0.514 ± 0.005 |
| 6 | 15,884,385 | control | 0.504 ± 0.005 | 0.702 ± 0.009 |  |
| 6 | 15,570,209 | lam95 | 0.531 ± 0.005 | 0.711 ± 0.009 | 0.511 ± 0.005 |
| 6 | 15,576,071 | lam90 | 0.530 ± 0.006 | 0.711 ± 0.009 | 0.508 ± 0.005 |

## Verdict, fresh seeds 930,000,000 / 940,000,000

- `lam95` against `control`: 0.509 ± 0.005 (seeds 0.507 / 0.511): no win.
- `lam90` against `control`: 0.515 ± 0.005 (seeds 0.514 / 0.516): wins.

Same seeds, description only:

- control: vs MagicLP 0.512 ± 0.005, vs Deep v21 0.695 ± 0.006.
- lam95: vs MagicLP 0.516 ± 0.006, vs Deep v21 0.711 ± 0.006.
- lam90: vs MagicLP 0.524 ± 0.005, vs Deep v21 0.711 ± 0.006.

Speed, last mark trained:

- control: 5.8 s per update (actor 1.6 s, learner 4.0 s), 1,827 recorded decisions per second, advantage std 0.253, explained variance 0.580.
- lam95: 5.6 s per update (actor 1.5 s, learner 3.9 s), 1,831 recorded decisions per second, advantage std 0.182, explained variance 0.726.
- lam90: 5.7 s per update (actor 1.5 s, learner 4.0 s), 1,820 recorded decisions per second, advantage std 0.135, explained variance 0.833.

Heldout-64, 1,000 mirrored deals per report. The rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

## Reading

A lower λ pays, a little. `lam90` beats `control` on the fresh seeds (0.515 ± 0.005, seeds
0.514 / 0.516). `lam95` falls just short (0.509 ± 0.005; it needed more than 0.511). The order
matches the noise probe's advantage signal-to-noise ratios: 0.012 at λ 0.98, 0.024 at 0.95 and
0.042 at 0.9. Lowering λ to 0.9 costs nothing in speed.

The gain comes early and then stops growing. Against `control`, both treatments are at
0.508–0.514 from mark 2 on. Against MagicLP, the treatments keep climbing (`lam90` 0.508 → 0.530)
while `control` stays at 0.503–0.514. That makes the fresh-seed gap against MagicLP 0.524 for
`lam90` against 0.512 for `control`. Against Deep v21, both treatments reach 0.711 against
`control`'s 0.695.

The critic fits a lower-λ target better: explained variance 0.58 → 0.73 → 0.83 and advantage
standard deviation 0.253 → 0.182 → 0.135. The targets differ by arm, so the explained variances
describe each arm and are not a ranking. No run stopped on a skipped, invalid or KL-spike update.

`control` is E18's runs, copied in and not retrained. Its rows' decisions/seed column shows
those runs' final count (15.9M) at every mark, but its scores are E18's per-mark soups: they
match E18's `control` rows exactly.

The final `lam90` soup is `runs/e19/nets/lam90-k06.bin` on boxadmin (sha256
`8f3a5a94fde8303d59b74b1e404bdc095b6642f22fb6ba085fafefb66ccc7e06`). It is not MagicLP: the
preregistered question was λ against λ, and its margin over MagicLP (0.524) is well short of
E15's lrdown2 margin (0.554), the last time MagicLP changed.
