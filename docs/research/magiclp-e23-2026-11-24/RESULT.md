# E23: E21's lambda 0.9 runs trained on from mark 28, CPU only

Marks continue E21's numbering (the previous stage stopped at mark 28; its best soup, L26, scored 0.532 ± 0.003 against MagicLP-3 here). L_k is the soup of both seeds' SWAs at mark k. Tracking seeds 770M/780M (4,000 deals each against MagicLP-3; Deep on 770M only, 1,000 deals).

| mark | decisions/seed | vs MagicLP-3 | vs Deep v21 | vs 4 marks back | adv std | expl. var | s/update |
|---|---|---|---|---|---|---|---|
| 29 | 77,759,065 | 0.535 ± 0.003 | 0.730 ± 0.009 | 0.516 ± 0.005 | 0.133 | 0.840 | 5.0 |
| 30 | 80,416,176 | 0.531 ± 0.003 | 0.735 ± 0.009 | 0.504 ± 0.005 | 0.134 | 0.832 | 5.8 |
| 31 | 83,050,651 | 0.534 ± 0.003 | 0.728 ± 0.009 | 0.497 ± 0.005 | 0.134 | 0.836 | 5.9 |
| 32 | 85,700,007 | 0.536 ± 0.003 | 0.726 ± 0.009 | 0.490 ± 0.005 | 0.134 | 0.833 | 8.0 |
| 33 | 88,363,211 | 0.535 ± 0.003 | 0.734 ± 0.009 | 0.494 ± 0.005 | 0.133 | 0.832 | 5.5 |
| 34 | 91,062,815 | 0.541 ± 0.003 | 0.732 ± 0.009 | 0.501 ± 0.005 | 0.133 | 0.836 | 5.5 |
| 35 | 93,822,457 | 0.541 ± 0.003 | 0.727 ± 0.009 | 0.507 ± 0.005 | 0.133 | 0.834 | 5.6 |
| 36 | 96,549,881 | 0.538 ± 0.003 | 0.740 ± 0.009 | 0.501 ± 0.005 | 0.133 | 0.835 | 5.5 |
| 37 | 99,288,219 | 0.537 ± 0.003 | 0.722 ± 0.009 | 0.508 ± 0.005 | 0.133 | 0.836 | 5.5 |
| 38 | 102,008,150 | 0.541 ± 0.003 | 0.742 ± 0.009 | 0.499 ± 0.005 | 0.133 | 0.835 | 5.5 |
| 39 | 104,698,360 | 0.538 ± 0.003 | 0.748 ± 0.009 | 0.498 ± 0.005 | 0.132 | 0.841 | 7.1 |
| 40 | 107,362,585 | 0.534 ± 0.003 | 0.738 ± 0.009 | 0.500 ± 0.005 | 0.132 | 0.839 | 5.6 |
| 41 | 110,092,534 | 0.537 ± 0.003 | 0.743 ± 0.009 | 0.501 ± 0.005 | 0.133 | 0.837 | 5.7 |
| 42 | 112,834,495 | 0.538 ± 0.003 | 0.735 ± 0.009 | 0.491 ± 0.005 | 0.133 | 0.838 | 5.4 |
| 43 | 115,551,526 | 0.534 ± 0.003 | 0.743 ± 0.009 | 0.506 ± 0.005 | 0.133 | 0.837 | 5.5 |
| 44 | 118,304,713 | 0.536 ± 0.003 | 0.745 ± 0.009 | 0.500 ± 0.005 | 0.133 | 0.837 | 5.4 |

Stopped after mark 44: budget. Best mark: 34.

## Verdict, fresh seeds 1,010,000,000 / 1,020,000,000

- L_34 against L26: 0.505 ± 0.003 (4,000 deals per seed; seeds 0.505 / 0.505): wins.

Same seeds, description only:

- against MagicLP-3: 0.534 ± 0.006.
- against Deep v21: 0.742 ± 0.006.

Heldout-64, mirrored deals. Fixed budget: marks 29-44, no plateau stop. The verdict rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

## Reading

Everything above is the driver's own output (`remote/train_more.py --stage e23`; box `~/work/runs/e23`).
Launched 2026-11-24 16:14 UTC, finished 2026-11-25 05:53 UTC (13.7 hours). No run stopped on a
skipped, invalid or KL-spike update (`failed` is empty). The runs resumed E22's at update 7,000
with their optimizer, reference net and KL state.

- **L_34 beats MagicLP-4, narrowly.** It scores 0.5054 ± 0.0026 against L_26 on unused seeds
  1010M/1020M (0.5053 / 0.5055). The rule needs more than 2 pooled standard errors (0.0053) above
  0.5 and a score above 0.5 on both seeds. It clears the first by 0.0001 and the second easily, so the
  result is consistent but small. On the same seeds it scores 0.534 ± 0.006 against MagicLP-3 and
  0.742 ± 0.006 against Deep v21. L_26 had 0.529 and 0.739 on 990M/1000M, but those were other seeds.
- **Training with this recipe has stopped paying.** The tracking score against MagicLP-3 averages
  0.534 over marks 29–33 and 0.538 over marks 34–44, with no rise after mark 34. Mark 34 was picked
  from 16 by this score, so its 0.541 leans high. The lookback against the soup four marks back
  averages 0.501 over marks 29–44, against 0.504 in E22 and 0.505 in E21. That is the first stage
  where it gives no sign of improvement. The gain from L_26 to L_34 works out to about +0.0025 head to
  head per 10M decisions per seed, against about +0.004 from L_12 to L_26, and marks 35–44 add nothing measurable.
- Against Deep v21 the tracking score drifts up a little (0.722–0.748, mostly ≥ 0.735 after mark 38),
  within its ± 0.009 per mark.
- adv std and explained variance stay flat (0.132–0.134 and 0.832–0.841). Per-update times are
  5.0–5.9 s, except 8.0 s at mark 32 and 7.1 s at mark 39 (box load).

L_34 is `runs/e23/nets/L34.bin` on boxadmin (sha256
`3a168212734201f66e07103d92e321f223b6299574c9908ab9173d8e803d410b`).

## Decision (2026-11-25)

L_34 is MagicLP from here on: `magiclp-5.bin`, a byte-for-byte copy of E23's `L34.bin` (sha256
`3a168212734201f66e07103d92e321f223b6299574c9908ab9173d8e803d410b`, the plain net, as before). It is
MagicLP-4 (`magiclp-4.bin`, sha256 `28f90eb4…`) trained about 21M more decisions per seed with the
same recipe. It was promoted on the rule, though the margin is small.

The fixed recipe (GAE λ 0.9, learning-rate cap 1e-4, two seeds, SWA soup) is spent on this engine.
No more `train_more.py` stages are planned. The next run is E24, the first engine-cycle run
(`remote/engine_cycle.py`): DeckLogic f1a18443d (sim-engine-v277, Deep v26), with MagicLP-5 as the
incumbent.
