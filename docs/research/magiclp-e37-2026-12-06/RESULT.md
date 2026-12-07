# E37: card features across sets (sim-engine-v431, deep-format-v67)

MagicLP-6's trunk and heads, unchanged; only the card embedding table differs. ident is MagicLP-6 itself (FRA only); feat rebuilds every row as W . card features (W fitted on FRA, deltas dropped); blank sets every card row to FRA's mean card row; shuffle permutes feat's rows among the set's cards. Mirrored deals, format-pool-v1 knowledge, one seed per set from the ledger.

## Fit on FRA

- Embedding from features: in-sample R^2 0.999, 10-fold held-out 0.897.

| set | decks | cards | rows with unmapped ops | feature columns unseen on FRA |
|---|---|---|---|---|
| FRA | 64 | 290 | 44 of 307 | 0 |
| TRK | 10 | 336 | 89 of 354 | 12 |
| HOB | 64 | 240 | 88 of 253 | 7 |
| FDN | 49 | 469 | 84 of 499 | 9 |

## Matches

| set | a | b | pairs | score of a |
|---|---|---|---|---|
| FRA | ident | blank | 2000 | 0.692 ± 0.006 |
| FRA | ident | feat | 2000 | 0.503 ± 0.003 |
| FRA | feat | shuffle | 2000 | 0.792 ± 0.006 |
| TRK | feat | blank | 2000 | 0.480 ± 0.006 |
| TRK | feat | shuffle | 2000 | 0.540 ± 0.006 |
| HOB | feat | blank | 2000 | 0.529 ± 0.006 |
| HOB | feat | shuffle | 2000 | 0.592 ± 0.006 |
| FDN | feat | blank | 2000 | 0.533 ± 0.006 |
| FDN | feat | shuffle | 2000 | 0.600 ± 0.006 |
| FRA | ident | deep-format-v67 | 1000 | 0.678 ± 0.009 |
| FRA | blank | deep-format-v67 | 1000 | 0.492 ± 0.009 |
| TRK | feat | deep-format-v67 | 1000 | 0.256 ± 0.008 |
| TRK | blank | deep-format-v67 | 1000 | 0.281 ± 0.008 |
| HOB | feat | deep-format-v67 | 1000 | 0.295 ± 0.009 |
| HOB | blank | deep-format-v67 | 1000 | 0.265 ± 0.009 |
| FDN | feat | deep-format-v67 | 1000 | 0.338 ± 0.009 |
| FDN | blank | deep-format-v67 | 1000 | 0.304 ± 0.009 |

## Rule

Rule fixed before the matches: V = (FRA ident vs blank) - 0.5 must exceed 2 paired SE, else the test is uninformative. On each unseen set T, r_T = ((feat vs blank on T) - 0.5) / V. T holds if r_T >= 0.5 and feat beats both blank and shuffle by more than 2 paired SE; T collapses if r_T < 0.2 or feat does not beat blank by 2 SE. Call: holds if 2 of 3 sets hold (build a phase-native feature encoder), collapses if 2 of 3 collapse (go the hybrid route: rerank phase's own AI), partial otherwise.

- Value of card knowledge on FRA (ident vs blank − 0.5): +0.192 ± 0.006.
- TRK: r = -0.10 ± 0.03; beats blank False, beats shuffle True; holds False, collapses True.
- HOB: r = 0.15 ± 0.03; beats blank True, beats shuffle True; holds False, collapses True.
- FDN: r = 0.17 ± 0.03; beats blank True, beats shuffle True; holds False, collapses True.

**Call: collapses.**

## Reading

Everything above is the driver's own output (`remote/transfer_eval.py`, plan `plans/e37.json`; box `~/work/runs/e37`,
16 workers, 2026-12-07 00:25–00:51 UTC). No invalid actions or errors in any report.

- **MagicLP-6 is already a feature net.** Its 307 × 64 card table is a linear map of `card_features.py`'s columns to
  R² 0.999 in sample and 0.897 on held-out FRA cards, and dropping the per-card deltas changes nothing
  (ident vs feat 0.503 ± 0.003). So it can be handed any set's cards with no training, which is what was tested.
- **On FRA, knowing the cards is worth a lot:** ident beats blank 0.692, and against Deep v67 blank falls from
  0.678 to 0.492. Attaching the rows to the wrong cards is worse than knowing none (feat vs shuffle 0.792).
- **On sets it never saw, the features recover little.** feat beats blank by 0.029 on HOB and 0.033 on FDN, 15–17% of
  FRA's 0.192, and loses to it on TRK (0.480). They do carry real information (feat beats shuffle by 0.04–0.10 on
  every set), just not much of it.
- **The rest of the net does not transfer either.** Against Deep v67 even blank scores 0.27–0.30 on the unseen sets,
  against 0.49 on FRA. Unfamiliar mechanics and decks cost MagicLP far more than its card rows do.
- Why the features fall short: they are coarse (operation families crossed with timing), 25–35% of each unseen set's
  rows hold operations that fall in `other`, and FRA never uses 7–12 of the columns those sets use. W was fitted on
  290 cards of one set.

## Decision (2026-12-07)

By the rule, zero-shot transfer collapses: a net trained on one set does not play unseen sets with its card knowledge
carried by these features. This rules out "MagicLP's card encoder works across phase's formats for free". It does not
rule out a feature encoder trained across many sets from the start, which is the next test (E38: the same net trained on
FRA, HOB and FDN with a feature-only embedding, TRK held out).
