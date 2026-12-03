# E35: MagicLP-6 and its search on simulator v431, against Deep v67

DeckLogic f1a18443d → d5cfce40a: sim-engine-v277 → **sim-engine-v431**, and the seated Deep deep-format-v26 → **deep-format-v67**. Kit `d5cfce40a-dc0c4d6d1`; its actor check against the torch net passed (logit error 1.8e-7). The encoding and card list are unchanged, so MagicLP-6 (`magiclp/magiclp-6.bin`, sha256 2f12027ae784…) plays as is. Fresh seed 1,271,000,000, heldout-64, mirrored deals, format-pool-v1. These are descriptive measurements; there is no rule to pass.

| MagicLP-6 … | against | score | pairs |
|---|---|---|---|
| raw | Deep v67 | 0.680 ± 0.006 | 2,000 |
| raw | Deep v26 (replayed on v431) | 0.726 ± 0.006 | 2,000 |
| msearch 6:8:16:1:0.99 | Deep v67 | 0.760 ± 0.008 | 1,000 |
| msearch 6:8:16:1:0.99 | raw MagicLP-6 | 0.670 ± 0.008 | 1,000 |

Paired on the same deals, search adds **+0.088 ± 0.012** against Deep v67. Output: [matches.txt](matches.txt). No errors. Between 7 and 20 games per run hit the turn cap, out of 2,000–4,000.

## Reading

**The engine change alone costs MagicLP-6 nothing.** Against Deep v26 replayed on v431, it scores 0.726 ± 0.006; on v277 it scored 0.729 ± 0.003 (E28). That holds although v431 adds new actions and questions that the net reads through neutral slots.

**Deep improved.** MagicLP-6 drops from 0.726 against v26 to 0.680 against v67 on the same deals and engine. Deep v67 also thinks longer: 1.4 s a game against v26's 0.3 s.

**Search still helps as much.** Against Deep v67, msearch's +0.088 is in line with its +0.08 against Deep v26 (E29, E30). Against the raw net it scores 0.670, against 0.65–0.67 on v277. It costs 4.7 s of search a game against Deep v67, against E32's 5.0 s on v277.

From here on, MagicLP scores are measured on sim-engine-v431 against Deep v67. Scores on v277 don't compare.

## Reproducing

On the box, in `~/work/runs/e35`, with kit `d5cfce40a-dc0c4d6d1`, run `scripts/m.sh` (it calls `scripts/ev.sh` once per match; about 37 min on 16 workers). Then run `python3 pair.py raw-v67 raw-v26 search-v67 search-raw search-v67:raw-v67`, with E34's `scripts/pair.py`.
