# E31: magiclp6 retrained with its own search as a partner, against magiclp6 retrained

Simulator f1a18443d (sim-engine-v277); seated Deep deep-format-v26. Every arm starts from magiclp6 (`magiclp/magiclp-6.bin`, sha256 2f12027ae784…). An arm's net at mark k is the soup of both seeds' SWAs (250 updates per mark). Tracking seeds 770,000,000 / 780,000,000.

- `control`: the incumbent's sizes; partners Deep v26.
- `search`: the incumbent's sizes; partners Deep v26, search6 (search 4:8:8:1:0.9).

| mark | arm | decisions/seed | vs control | vs magiclp6 | vs search6 | vs Deep v26 | s/update |
|---|---|---|---|---|---|---|---|
| 1 | control | 2,867,213 |  | 0.508 ± 0.005 | 0.394 ± 0.006 | 0.727 ± 0.009 | 6.0 |
| 1 | search | 2,714,631 | 0.500 ± 0.003 | 0.495 ± 0.005 | 0.382 ± 0.006 | 0.717 ± 0.009 | 9.7 |
| 2 | control | 5,716,726 |  | 0.496 ± 0.005 | 0.389 ± 0.006 | 0.723 ± 0.009 | 5.7 |
| 2 | search | 5,365,832 | 0.494 ± 0.003 | 0.500 ± 0.005 | 0.396 ± 0.006 | 0.724 ± 0.009 | 8.9 |
| 3 | control | 8,549,021 |  | 0.493 ± 0.005 | 0.388 ± 0.006 | 0.716 ± 0.009 | 5.4 |
| 3 | search | 7,996,760 | 0.501 ± 0.003 | 0.504 ± 0.005 | 0.394 ± 0.006 | 0.716 ± 0.009 | 7.9 |
| 4 | control | 11,319,060 |  | 0.496 ± 0.005 | 0.386 ± 0.006 | 0.725 ± 0.009 | 7.9 |
| 4 | search | 10,644,638 | 0.495 ± 0.003 | 0.503 ± 0.005 | 0.394 ± 0.006 | 0.717 ± 0.009 | 9.4 |
| 5 | control | 14,113,969 |  | 0.495 ± 0.005 | 0.388 ± 0.006 | 0.720 ± 0.009 | 5.4 |
| 5 | search | 13,303,761 | 0.499 ± 0.003 | 0.502 ± 0.005 | 0.393 ± 0.006 | 0.731 ± 0.009 | 10.3 |
| 6 | control | 16,942,006 |  | 0.501 ± 0.005 | 0.387 ± 0.006 | 0.724 ± 0.009 | 5.8 |
| 6 | search | 15,938,090 | 0.496 ± 0.003 | 0.502 ± 0.005 | 0.399 ± 0.006 | 0.718 ± 0.009 | 10.3 |

## Verdict at mark 6, fresh seeds 1,140,000,000 / 1,150,000,000

- `search` against control: 0.496 ± 0.003 (4,000 deals per seed; seeds 0.495 / 0.498): no win.

Same seeds, description only:

- `control` against magiclp6: 0.508 ± 0.005.
- `search` against magiclp6: 0.507 ± 0.005.
- `control` against search6: 0.395 ± 0.006.
- `search` against search6: 0.385 ± 0.006.
- `control` against Deep v26: 0.724 ± 0.006.
- `search` against Deep v26: 0.726 ± 0.006.

Heldout-64, mirrored deals. Fixed budget of 6 marks; the verdict is read at the last. The rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on both seeds.

The question: does a stronger fixed partner make PPO self-play learn more? search6 is magiclp-6 frozen, playing with decision-time search (msearch 4:8:8:1:0.9: top 4 moves, 8 worlds, 8-choice horizon, switch at 1 standard error, search when the top move is below 0.9). Before launch it scored 0.613 ± 0.015 against raw magiclp-6 (300 deals, seed 1,202,000,000, ad hoc). It sits in the gauntlet beside Deep, each weighted by how hard it still is, so while it beats the learner it takes about half the gauntlet's 30% of games. Every training game against it costs several plain games of search.
Rule fixed before launch: the search arm wins if, at mark 6 on fresh seeds 1,140,000,000 / 1,150,000,000 (4,000 deals each), it scores above control by more than 2 pooled standard errors and above 0.5 on both seeds. Against search6, the description shows whether training against it closes the gap to it.

## Reading

- **A stronger partner doesn't help.** The search arm scores 0.496 ± 0.003 against control on the fresh seeds
  (0.495 / 0.498), and 0.494–0.501 on the tracking seeds at every mark.
- **Training against search6 doesn't close the gap to it.**
  - Both arms score about 0.39 against search6 at every mark: 0.385 for the search arm on the fresh seeds, 0.395
    for control.
  - In training, the learner's running score against search6 stays at 0.34–0.39 from the first mark to the last.
  - search6 kept its full weight throughout, so it was seated in about 15% of training games. Deep, a beaten
    partner at weight 0.2, was seated in about 3%.
- **Neither arm moves MagicLP-6.** Control 0.508 ± 0.005 and search 0.507 ± 0.005 on the fresh seeds, both
  inside the noise of the recipe's usual +0.005 to +0.01 per run. Against Deep v26 both are level with
  MagicLP-6 (0.724, 0.726).
- **Cost.** Search-partner games made a search-arm update cost 7.9–10.3 s against control's 5.4–7.9 s.
- **Taken with E29.** The net doesn't absorb what its search finds, either by imitating it (E29's students copied
  11–16% of held-out corrections) or by playing against it here. A plasticity check on MagicLP-1 to 6
  ([plasticity-2026-12-02](../plasticity-2026-12-02/RESULT.md)) found no sign that PPO has worn the net out, so
  the limit is not lost plasticity.

## Decision

No change: MagicLP-6 stays. Search partners stay available in `train_arms.py` (a partner's `"search"` key),
but this recipe won't use them.
