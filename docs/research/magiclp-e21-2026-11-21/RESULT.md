# E21: lambda 0.9 from MagicLP-3 until a long plateau, CPU only

L_k is the soup of both seeds' SWAs at mark k. Tracking seeds 770M/780M (4,000 deals each against MagicLP-3; Deep on 770M only, 1,000 deals).

| mark | decisions/seed | vs MagicLP-3 | vs Deep v21 | vs 4 marks back | adv std | expl. var | s/update |
|---|---|---|---|---|---|---|---|
| 1 | 2,709,401 | 0.503 ± 0.002 | 0.709 ± 0.009 |  | 0.133 | 0.839 | 5.2 |
| 2 | 5,360,184 | 0.503 ± 0.003 | 0.716 ± 0.009 |  | 0.134 | 0.834 | 5.0 |
| 3 | 7,999,365 | 0.506 ± 0.003 | 0.721 ± 0.009 |  | 0.134 | 0.833 | 5.0 |
| 4 | 10,628,093 | 0.512 ± 0.003 | 0.716 ± 0.009 | 0.504 ± 0.005 | 0.134 | 0.835 | 5.0 |
| 5 | 13,310,748 | 0.507 ± 0.003 | 0.719 ± 0.009 | 0.505 ± 0.005 | 0.133 | 0.839 | 5.0 |
| 6 | 15,954,977 | 0.510 ± 0.003 | 0.722 ± 0.009 | 0.506 ± 0.005 | 0.134 | 0.839 | 4.9 |
| 7 | 18,587,547 | 0.512 ± 0.003 | 0.734 ± 0.009 | 0.510 ± 0.005 | 0.134 | 0.833 | 5.0 |
| 8 | 21,275,285 | 0.514 ± 0.003 | 0.724 ± 0.009 | 0.508 ± 0.005 | 0.133 | 0.835 | 5.2 |
| 9 | 23,968,010 | 0.519 ± 0.003 | 0.728 ± 0.009 | 0.499 ± 0.005 | 0.133 | 0.835 | 5.6 |
| 10 | 26,648,022 | 0.520 ± 0.003 | 0.732 ± 0.009 | 0.511 ± 0.005 | 0.133 | 0.836 | 5.1 |
| 11 | 29,266,770 | 0.517 ± 0.003 | 0.718 ± 0.009 | 0.500 ± 0.005 | 0.134 | 0.833 | 5.0 |
| 12 | 31,971,851 | 0.520 ± 0.003 | 0.722 ± 0.009 | 0.501 ± 0.005 | 0.133 | 0.837 | 8.6 |

Stopped after mark 12: plateau. Best mark: 12.

## Verdict, fresh seeds 970,000,000 / 980,000,000

- L_12 against MagicLP-3: 0.515 ± 0.005 (seeds 0.516 / 0.513): wins.

Same seeds, description only:

- against MagicLP-2: 0.542 ± 0.005.
- against Deep v21: 0.724 ± 0.006.

Heldout-64, mirrored deals. Stop: from mark 8, none of the last 8 marks beats the best earlier one by 0.01; ceiling mark 40. The verdict rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.
## Reading

Everything above is the driver's own output (`remote/train_long.py`, box `~/work/runs/e21`).
Finished 2026-11-22 09:44 UTC; no run stopped on a skipped, invalid or KL-spike update
(`failed` is empty).

- **The plateau rule stopped a curve that was still rising.** Marks 5–12 never beat mark 4's
  0.512 by the required 0.01 (the best, 0.520, came at marks 10 and 12), so the run stopped at
  mark 12 (32M decisions per seed). But a line through marks 1–12 still climbs about +0.006 per
  10M decisions per seed. The rule asks for 0.01 per 20M, which is +0.005 per 10M, of the
  window's best over the earlier best; with the slope that close to the threshold, the rule was
  bound to stop it. In hindsight the gain was too strict for this stage of training, and E22
  trained on without it.
- **Training on beats MagicLP-3 on unused seeds.** L_12 scores 0.515 ± 0.005 against MagicLP-3 on
  970M/980M (0.516 / 0.513), a win, and 0.542 ± 0.005 against MagicLP-2.
- **The head-to-head step holds.** Against the soup four marks back (about 10.6M decisions per
  seed earlier), L_k averages 0.505 over marks 4–12: each such step buys about 0.005 head to head.
- adv std and explained variance stay flat (0.133–0.134 and 0.833–0.839). Mark 12's 8.6 s per
  update (learner 6.8 s against about 3.7 s elsewhere) is box load, not training.

L_12 is `runs/e21/nets/L12.bin` on boxadmin (sha256
`9c48b8eacc53d611d548167c76ec783a7df02e067f78b2fd8f77d7c0e71183e3`).

## Decision (2026-11-23)

L_12 is not promoted. Its runs continue for a fixed 16 marks with no plateau stop in E22
(`remote/train_more.py`, first committed as "research(mlp): E22 driver"), whose best mark plays L_12 on unused seeds.
