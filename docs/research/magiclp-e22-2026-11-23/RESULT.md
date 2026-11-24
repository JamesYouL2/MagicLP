# E22: E21's lambda 0.9 runs trained on for a fixed budget, CPU only

Marks continue E21's numbering (E21 stopped at mark 12; its L_12 scored 0.520 ± 0.003 against MagicLP-3 here). L_k is the soup of both seeds' SWAs at mark k. Tracking seeds 770M/780M (4,000 deals each against MagicLP-3; Deep on 770M only, 1,000 deals).

| mark | decisions/seed | vs MagicLP-3 | vs Deep v21 | vs 4 marks back | adv std | expl. var | s/update |
|---|---|---|---|---|---|---|---|
| 13 | 34,667,679 | 0.520 ± 0.003 | 0.718 ± 0.009 | 0.508 ± 0.005 | 0.133 | 0.837 | 5.0 |
| 14 | 37,341,983 | 0.520 ± 0.003 | 0.727 ± 0.009 | 0.501 ± 0.005 | 0.134 | 0.831 | 4.8 |
| 15 | 40,049,750 | 0.526 ± 0.003 | 0.722 ± 0.009 | 0.507 ± 0.005 | 0.133 | 0.835 | 5.0 |
| 16 | 42,772,999 | 0.524 ± 0.003 | 0.721 ± 0.009 | 0.500 ± 0.005 | 0.133 | 0.835 | 5.4 |
| 17 | 45,440,765 | 0.522 ± 0.003 | 0.722 ± 0.009 | 0.506 ± 0.005 | 0.134 | 0.835 | 5.0 |
| 18 | 48,089,246 | 0.524 ± 0.003 | 0.724 ± 0.009 | 0.505 ± 0.005 | 0.133 | 0.839 | 5.1 |
| 19 | 50,713,771 | 0.529 ± 0.003 | 0.728 ± 0.009 | 0.498 ± 0.005 | 0.133 | 0.836 | 5.1 |
| 20 | 53,344,708 | 0.526 ± 0.003 | 0.731 ± 0.009 | 0.507 ± 0.005 | 0.133 | 0.837 | 5.0 |
| 21 | 56,015,344 | 0.529 ± 0.003 | 0.721 ± 0.009 | 0.507 ± 0.005 | 0.132 | 0.838 | 5.1 |
| 22 | 58,785,372 | 0.527 ± 0.003 | 0.725 ± 0.009 | 0.504 ± 0.005 | 0.131 | 0.839 | 5.3 |
| 23 | 61,568,880 | 0.529 ± 0.003 | 0.732 ± 0.009 | 0.506 ± 0.005 | 0.131 | 0.839 | 8.4 |
| 24 | 64,335,338 | 0.522 ± 0.003 | 0.730 ± 0.009 | 0.507 ± 0.005 | 0.131 | 0.841 | 5.3 |
| 25 | 67,034,130 | 0.529 ± 0.003 | 0.733 ± 0.009 | 0.494 ± 0.005 | 0.132 | 0.837 | 5.0 |
| 26 | 69,706,728 | 0.532 ± 0.003 | 0.742 ± 0.009 | 0.500 ± 0.005 | 0.133 | 0.834 | 5.0 |
| 27 | 72,354,395 | 0.531 ± 0.003 | 0.738 ± 0.009 | 0.507 ± 0.005 | 0.134 | 0.836 | 5.1 |
| 28 | 75,085,671 | 0.530 ± 0.003 | 0.730 ± 0.009 | 0.507 ± 0.005 | 0.132 | 0.838 | 5.2 |

Stopped after mark 28: budget. Best mark: 26.

## Verdict, fresh seeds 990,000,000 / 1,000,000,000

- L_26 against E21's L_12: 0.515 ± 0.004 (2,000 deals per seed; seeds 0.518 / 0.512): wins.

Same seeds, description only:

- against MagicLP-3: 0.529 ± 0.005.
- against Deep v21: 0.739 ± 0.006.

Heldout-64, mirrored deals. Fixed budget: marks 13-28, no plateau stop. The verdict rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.
## Reading

Everything above is the driver's own output (`remote/train_more.py` as first committed, "research(mlp): E22
driver", now its `e22` stage; box `~/work/runs/e22`). Launched 2026-11-24 00:47 UTC, finished 13:23 UTC
(12.6 hours); no run stopped on a skipped, invalid or KL-spike update (`failed` is empty).
The runs resumed E21's at update 3,000 with their optimizer, reference net and KL state, and
the first resumed updates matched the last ones before the stop (KL about 0.0015, learning rate
1e-4, explained variance about 0.84).

- **More training beats L_12 on unused seeds.** L_26 scores 0.515 ± 0.004 against L_12 on
  990M/1000M (0.518 / 0.512), a win. On the same seeds it scores 0.529 ± 0.005 against
  MagicLP-3 and 0.739 ± 0.006 against Deep v21 (L_12 had 0.515 and 0.724 on 970M/980M).
- **Against a fixed net the gain is slowing.** The tracking score against MagicLP-3 went from
  0.520 at mark 12 to 0.532 at mark 26 (best) and 0.530 at mark 28: about +0.002 per 10M
  decisions per seed, against +0.006 over marks 1–12 and about +0.01 from E13 to E20. The best
  mark was picked from 16 by this score, so 0.532 leans high; the verdict seeds are not affected.
- **Head to head, it is not slowing yet.** Against the soup four marks back, L_k averages 0.504
  over marks 13–28, against 0.505 over E21's marks 4–12. A score against one fixed net saturates
  in a way the lookback does not, so some of the slowdown above may be that, not training running
  out. Each lookback is ± 0.005 and the marks share nets, so read this as no clear change.
- adv std and explained variance stay flat (0.131–0.134 and 0.831–0.841). Per-update times are
  5.0–5.4 s, except 8.4 s at mark 23 (box load).

L_26 is `runs/e22/nets/L26.bin` on boxadmin (sha256
`28f90eb465a85b74a485b45399a91fee7e3144c161a9a8cef35e54127eb9ecf5`).

## Decision (2026-11-24)

L_26 is MagicLP from here on: `magiclp-4.bin`, a byte-for-byte copy of E22's `L26.bin`
(sha256 `28f90eb465a85b74a485b45399a91fee7e3144c161a9a8cef35e54127eb9ecf5`, the plain net, as
MagicLP-3). It is MagicLP-3 (`magiclp-3.bin`, sha256 `8f3a5a94…`) trained about 70M more decisions
per seed with the same recipe. On 990M/1000M it scores 0.515 ± 0.004 against L_12, 0.529 ± 0.005
against MagicLP-3 and 0.739 ± 0.006 against Deep v21; the last two are on the seeds that decided
the promotion, as with MagicLP-3's 0.536. E23 trains on to mark 44 (`train_more.py --stage e23`)
and plays its best mark against L_26 on unused seeds 1010M/1020M, 4,000 deals each.
