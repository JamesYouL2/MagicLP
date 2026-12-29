# MagicLP-9: the release, and its matches against Deep v119, MagicLP-7 and argentum

MagicLP-9 is the average of E59's three final nets, folded for each of its 14 training sets. Its scores against Deep v100
are [E59's](../magiclp-e59-2026-12-28/RESULT.md). It was released on 2026-12-28 as the strongest net on the mean of the 14
sets, not by the promotion rule of MagicLP-2 to MagicLP-7. All matches here are without search, on `sim-engine-v491`.

## Against Deep v119, the strongest Deep

100 deck-swapped pairs a set, a random sample of the deals E58 and E59 played against v100 (seed 1,631,000,000). v119 was
given a fixed amount of work per decision (`DECKLOGIC_DEEP_WORK_CLOCK=12.8`), so a busy machine does not weaken it.
"Previous" is E58's averaged net on the same pairs.

| set | MagicLP-9 | minus previous |
|---|---|---|
| FRA | 0.610 ± 0.028 | +0.022 ± 0.028 |
| HOB | 0.525 ± 0.030 | +0.030 ± 0.027 |
| ECL | 0.485 ± 0.025 | +0.003 ± 0.020 |
| TMT | 0.537 ± 0.027 | +0.013 ± 0.029 |
| MSH | 0.465 ± 0.028 | +0.005 ± 0.024 |
| TLA | 0.530 ± 0.028 | +0.020 ± 0.033 |
| SOS | 0.583 ± 0.028 | +0.043 ± 0.022 |
| TRK | 0.495 ± 0.029 | +0.005 ± 0.023 |
| TDM | 0.475 ± 0.030 | -0.050 ± 0.033 |
| FDN | 0.485 ± 0.032 | +0.045 ± 0.029 |
| DFT | 0.480 ± 0.029 | -0.010 ± 0.026 |
| EOE | 0.480 ± 0.029 | -0.015 ± 0.027 |
| FIN | 0.470 ± 0.030 | +0.015 ± 0.024 |
| OM1 | 0.520 ± 0.027 | +0.020 ± 0.026 |
| **mean of all sets** | 0.5100 ± 0.0077 | +0.0104 ± 0.0072 |

- **Level with v119 on the mean.** 0.510 ± 0.008 is above one half by 1.3 SE, which is not enough to call a win.
- **Two sets are clear wins, FRA and SOS.** No set is a clear loss. With 100 pairs a set, a gap smaller than about 0.06
  does not show.
- **Probably a little better than the previous net,** +0.010 ± 0.007 on the same pairs, 1.4 SE. Against v100, with 20 times
  the pairs, the gain was +0.006 ± 0.002.
- **Not measured:** MagicLP-9 with search. E58's net with search scored 0.632 ± 0.008 against v119 on these pairs.

## Against MagicLP-7 on FRA

2,000 pairs, seed 770,000,000, the 64 held-out FRA decks: **0.468 ± 0.006**. MagicLP-7 is still the stronger
net on FRA. MagicLP-8 scored 0.446 ± 0.006 on the same deals, on `sim-engine-v487`.

## Against argentum-engine's strongest AI

In [argentum-engine](https://github.com/wingedsheep/argentum-engine), another Magic engine, on FRA: **0.480 ± 0.033** over 100
deck-swapped pairs, so level with its search AI (profile `live`). The net chooses plays with at most one target, attacks,
blocks and mulligans. Argentum's own AI handles the other prompts for our seat. On the first 50 pairs E58's net scored 0.500
and MagicLP-9 0.490.

## The published files

Four pairs a set against Deep v100, 56 in all, replayed from these files on another computer, gave E59's results and game
lengths exactly. The 14 files are identical apart from the card table.

`weights.json` lists the files with their hashes and card packs. `vs-deep-v119.json` has every pair's score, and
`fra-vs-magiclp-7.json` is that match without its per-game rows.
