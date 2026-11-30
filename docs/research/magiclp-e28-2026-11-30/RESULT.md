# E28: E27's control-k08 against magiclp5 on fresh seeds

Simulator f1a18443d (sim-engine-v277), kit f1a18443d-18e7a74f6. Seeds 1,110,000,000 / 1,120,000,000, 4,000 mirrored deals each, on heldout-64.

- E27's control arm cleared the rule against magiclp5 by 0.001 (0.5115 ± 0.0053; 0.522 / 0.502 at 1,000 deals per seed). This match replays it on two unused seeds at 4,000 deals each, four times the deals. Rule fixed before launch: control-k08 becomes MagicLP-6 if it is above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

| match | seed 1,110,000,000 | seed 1,120,000,000 | pooled | rule |
|---|---|---|---|---|
| e27control-k08 vs magiclp5 | 0.5106 ± 0.0037 | 0.5114 ± 0.0038 | 0.5110 ± 0.0026 | **passes** |
| e27wide-k08 vs magiclp5 | 0.5096 ± 0.0037 | 0.5126 ± 0.0038 | 0.5111 ± 0.0026 |  |
| e27control-k08 vs deep-format-v26 | 0.7271 ± 0.0044 | 0.7307 ± 0.0044 | 0.7289 ± 0.0031 |  |
| magiclp5 vs deep-format-v26 | 0.7261 ± 0.0044 | 0.7276 ± 0.0044 | 0.7268 ± 0.0031 |  |

The rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on every seed.

Verdict: e27control-k08 beats magiclp5

## What follows

- **control-k08 is MagicLP-6** (`magiclp/magiclp-6.bin`, sha256 2f12027ae784…, promoted 2026-11-30). It is magiclp-5 retrained for 8 marks, about 22M decisions per seed, on sim-engine-v277 with Deep v26 as partners: E27's control arm. It was promoted by hand with a receipt, because `engine_cycle.py promote` takes only retrain plans.
- **Against Deep v26 the two are level**: 0.729 against 0.727, a difference within one standard error. The gain shows only head to head, as E24–E27 found.
- **Growing the net bought nothing.** `wide` (obj 256, trunk 1024, head 512; four times the weights) scores 0.511 against magiclp5, the same as control. That matches E27's verdict at mark 8.
- **`confirm.py`** runs a match like this one from a plan with `"driver": "confirm"`. It plays a verdict pair and any describe pairs on fresh seeds, with no training.
