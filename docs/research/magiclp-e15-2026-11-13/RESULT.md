# E15: MagicLP and E14's soups on the simulator at DeckLogic 270627f1e

## A. Replay of E12's MagicLP against deep-format-v20

| seed | E12 (v211, enc v2) | here (v213, widened) | paired difference | deals with the same result |
|---|---|---|---|---|
| 790000000 | 0.6847 | 0.6847 | +0.0000 ± 0.0000 | 1000 of 1000 |
| 800000000 | 0.6845 | 0.6855 | +0.0010 ± 0.0007 | 998 of 1000 |

Both seeds: +0.0005 ± 0.0004: unchanged within two standard errors.

## B. Against Deep, unused seeds 850,000,000 / 860,000,000

| net | vs deep-format-v20 | vs deep-format-v21 | change |
|---|---|---|---|
| magiclp | 0.691 ± 0.006 | 0.664 ± 0.006 | -0.026 |
| lrdown2 | 0.726 ± 0.006 | 0.702 ± 0.006 | -0.023 |
| control | 0.726 ± 0.006 | 0.701 ± 0.006 | -0.025 |
| both | 0.727 ± 0.006 | 0.699 ± 0.006 | -0.028 |

deep-format-v21 against deep-format-v20: 0.526 ± 0.005.

## C. E14 mark-10 soups against MagicLP, same seeds

| soup | vs MagicLP | seeds | wins |
|---|---|---|---|
| lrdown2 | 0.554 ± 0.006 | 0.563 / 0.544 | yes |
| control | 0.541 ± 0.006 | 0.545 / 0.538 | yes |
| both | 0.542 ± 0.006 | 0.552 / 0.533 | yes |

The preregistered candidate is lrdown2; the other two are description.

Heldout-64, 1,000 mirrored deals per report. The rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

## Decision (2026-11-13)

The lrdown2 soup is MagicLP from here on. It is E14's `lrdown2-k10.bin` (sha256 `02559a5e…`,
mlp-enc-v2) widened by `widen.py` to mlp-enc-v3: `magiclp-2.bin`, sha256
`94c7d2d1a0cb074685ce660ebcad95cec4532e54e623e733916dea083252a2ac`. The first MagicLP is E11's
`best.bin` (sha256 `6b895d66…`; widened `86438315…`).

`check_actor.py` on this pin (24 games, 3,403 recorded decisions): value, logit and
log-probability errors below 2e-7, and the 1-worker and 3-worker shards are identical.
