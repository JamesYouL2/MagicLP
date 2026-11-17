# E18: opponent auxiliary heads (action kind, action cards, hand), from MagicLP, CPU only

Soup of both seeds' SWAs per arm. Tracking seeds 770M/780M (Deep on 770M only).

| mark | decisions/seed | arm | vs MagicLP | vs Deep v21 | vs control |
|---|---|---|---|---|---|
| 1 | 2,721,572 | control | 0.503 ± 0.005 | 0.692 ± 0.009 |  |
| 1 | 2,698,602 | aux | 0.479 ± 0.006 | 0.664 ± 0.009 | 0.466 ± 0.005 |
| 2 | 5,354,891 | control | 0.509 ± 0.005 | 0.686 ± 0.009 |  |
| 2 | 5,346,742 | aux | 0.463 ± 0.006 | 0.654 ± 0.009 | 0.446 ± 0.006 |
| 3 | 7,951,852 | control | 0.514 ± 0.005 | 0.710 ± 0.009 |  |
| 3 | 8,017,458 | aux | 0.442 ± 0.006 | 0.649 ± 0.009 | 0.436 ± 0.006 |
| 4 | 10,591,212 | control | 0.512 ± 0.005 | 0.701 ± 0.009 |  |
| 4 | 10,600,437 | aux | 0.428 ± 0.006 | 0.622 ± 0.009 | 0.416 ± 0.006 |
| 5 | 13,249,185 | control | 0.505 ± 0.005 | 0.696 ± 0.009 |  |
| 5 | 13,251,696 | aux | 0.411 ± 0.006 | 0.628 ± 0.009 | 0.413 ± 0.006 |
| 6 | 15,884,385 | control | 0.504 ± 0.005 | 0.702 ± 0.009 |  |
| 6 | 15,811,252 | aux | 0.394 ± 0.006 | 0.607 ± 0.009 | 0.406 ± 0.006 |

## Verdict, fresh seeds 910,000,000 / 920,000,000

- `aux` against `control`: 0.389 ± 0.006 (seeds 0.378 / 0.399): no win.

Same seeds, description only:

- control: vs MagicLP 0.512 ± 0.005, vs Deep v21 0.706 ± 0.006.
- aux: vs MagicLP 0.411 ± 0.006, vs Deep v21 0.611 ± 0.007.

Auxiliary losses of the `aux` runs (mean over the first and the last 25 updates):

- seed 31: aux_kind_ce 1.849 → 0.953, aux_hand_bce 1.531 → 1.401, aux_card_ce 3.029 → 1.595, aux_target_ce 2.276 → 0.832
- seed 47: aux_kind_ce 1.836 → 0.967, aux_hand_bce 1.523 → 1.382, aux_card_ce 3.042 → 1.563, aux_target_ce 2.299 → 0.837

Speed, last mark trained:

- control: 5.8 s per update (actor 1.6 s, learner 4.0 s), 1,827 recorded decisions per second.
- aux: 6.3 s per update (actor 1.8 s, learner 4.4 s), 1,615 recorded decisions per second.

Heldout-64, 1,000 mirrored deals per report. The rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

## Reading

The auxiliary heads hurt, and more with every mark: `aux` against `control` falls from 0.466
at mark 1 to 0.406 at mark 6, and the fresh-seed verdict is 0.389 ± 0.006. The heads do learn
(their losses roughly halve), so the trunk is spending capacity on predicting the opponent's
next action and hand at a cost to the policy and value, at a weight of 0.1 each. `control`
itself stays level with MagicLP (0.504–0.514), as in E17. No follow-up with smaller weights
is planned: the noise probe (`noise-probe-2026-11-16`) points at the advantage's noise, not
at the representation, as the bottleneck, and E19 tests that with a lower GAE λ. E19 reuses
this experiment's `control` runs.
