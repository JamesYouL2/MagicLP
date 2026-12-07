# E36: MagicLP on sim-engine-v431, retrained against Deep v67

Simulator d5cfce40a (sim-engine-v431); seated Deep deep-format-v67. The incumbent is magiclp6 (`magiclp/magiclp-6.bin`, sha256 2f12027ae784…).

## Baseline on the new engine, seeds 770,000,000 / 780,000,000

- magiclp6 against Deep v67: 0.667 ± 0.006.
- magiclp6 against Deep v26: 0.718 ± 0.006.
- Deep v67 against Deep v26: 0.576 ± 0.008 (seed 770,000,000 only).

## Retraining from magiclp6

L_k is the soup of both seeds' SWAs at mark k (250 updates per mark). Tracking against magiclp6 on both seeds (4,000 deals each); Deep v67 on 770,000,000 only (1,000 deals).

| mark | decisions/seed | vs magiclp6 | vs Deep v67 | vs 4 marks back | adv std | expl. var | s/update |
|---|---|---|---|---|---|---|---|
| 1 | 2,832,632 | 0.500 ± 0.002 | 0.678 ± 0.009 |  | 0.130 | 0.842 | 55.3 |
| 2 | 5,635,591 | 0.502 ± 0.003 | 0.679 ± 0.009 |  | 0.131 | 0.839 | 11.6 |
| 3 | 8,410,562 | 0.503 ± 0.003 | 0.671 ± 0.009 |  | 0.131 | 0.841 | 9.8 |
| 4 | 11,238,005 | 0.504 ± 0.003 | 0.678 ± 0.009 |  | 0.130 | 0.843 | 9.2 |
| 5 | 14,099,696 | 0.501 ± 0.003 | 0.670 ± 0.009 | 0.507 ± 0.005 | 0.130 | 0.844 | 9.0 |
| 6 | 16,949,532 | 0.500 ± 0.003 | 0.674 ± 0.009 | 0.494 ± 0.005 | 0.130 | 0.839 | 9.2 |
| 7 | 19,757,099 | 0.498 ± 0.003 | 0.667 ± 0.009 | 0.502 ± 0.005 | 0.129 | 0.840 | 13.1 |
| 8 | 22,590,580 | 0.503 ± 0.003 | 0.667 ± 0.009 | 0.495 ± 0.005 | 0.131 | 0.839 | 13.5 |
| 9 | 25,436,310 | 0.502 ± 0.003 | 0.661 ± 0.009 | 0.506 ± 0.005 | 0.131 | 0.837 | 18.9 |
| 10 | 28,241,493 | 0.505 ± 0.003 | 0.674 ± 0.009 | 0.502 ± 0.005 | 0.131 | 0.840 | 19.6 |
| 11 | 31,017,446 | 0.500 ± 0.003 | 0.665 ± 0.009 | 0.499 ± 0.005 | 0.131 | 0.839 | 9.5 |
| 12 | 33,818,461 | 0.501 ± 0.003 | 0.663 ± 0.009 | 0.504 ± 0.005 | 0.130 | 0.841 | 10.9 |
| 13 | 36,645,356 | 0.510 ± 0.003 | 0.676 ± 0.009 | 0.503 ± 0.005 | 0.130 | 0.842 | 7.5 |
| 14 | 39,478,735 | 0.506 ± 0.003 | 0.680 ± 0.009 | 0.509 ± 0.005 | 0.131 | 0.838 | 13.8 |
| 15 | 42,310,038 | 0.509 ± 0.003 | 0.684 ± 0.009 | 0.504 ± 0.005 | 0.130 | 0.841 | 10.4 |
| 16 | 45,163,156 | 0.506 ± 0.003 | 0.669 ± 0.009 | 0.504 ± 0.005 | 0.131 | 0.840 | 8.6 |

Stopped after mark 16: budget. Best mark: 13.

## Verdict, fresh seeds 1,281,000,000 / 1,291,000,000

- L_13 against magiclp6: 0.506 ± 0.003 (4,000 deals per seed; seeds 0.504 / 0.507): wins.
- Same seeds, description only: against Deep v67 0.672 ± 0.006.

Heldout-64, mirrored deals. Fixed budget of 16 marks. The verdict rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

## Reading

Everything above is the driver's own output (`remote/retrain.py --plan plans/e36.json`; box `~/work/runs/e36`,
16 workers). Launched 2026-12-03. The Windows host under the box's VM went down 2026-12-04 05:52 UTC (the journal
stops with no shutdown) and the box came back 17:16; relaunched 17:25 with `engine_cycle.py launch`, it resumed
seed 47 at update 182 and finished 2026-12-05 22:15 UTC. No run stopped on an unhealthy update. The slow early
updates (55 s/update at mark 1, 10–20 s on marks 7–10) were host contention, not Deep v67; after the restart an
update took about 7 s.

- **A win by the rule, and only just.** L_13 scores 0.506 ± 0.003 against magiclp6 on unused seeds 1281M/1291M
  (0.504 / 0.507): above 0.5 by two pooled standard errors and on both seeds.
- **Not a stronger player.** Against Deep v67 on the same seeds it scores 0.672 ± 0.006, against magiclp6's
  baseline 0.667 ± 0.006 on the tracking seeds. Tracking against magiclp6 stays at 0.498–0.510 over all 16 marks,
  and the lookback four marks back at 0.494–0.509: the runs drift around MagicLP-6, as E24 drifted around
  MagicLP-5.
- **The engine bump cost nothing.** On sim-engine-v431 magiclp6 scores 0.667 against Deep v67 and 0.718 against
  Deep v26, the same as E35's 0.680 / 0.726 within noise; Deep v67 beats Deep v26 0.576 ± 0.008.
- adv std and explained variance stay flat (0.129–0.131 and 0.837–0.844).

## Decision (2026-12-07)

L_13 (`~/work/runs/e36/nets/`, the mark-13 soup) is the rule's candidate to replace MagicLP-6. Whether to promote
it is open at the time of this PR: by the numbers it is MagicLP-6 refreshed on v431, not an improvement. The fixed
recipe is spent on this engine too, as on v215 (E23) and v277 (E24).

**Promoted 2026-12-07:** the owner chose to promote L_13 as MagicLP-7 (`magiclp-7.bin`, sha256 `c5480a05…`), so the incumbent is current on v431.
