# E49: one six-set net against deep-format-v100 on all six sets (sim-engine-v474)

E46's net, folded for each set, 1,000 pairs a match on the set's 64 held-out decks, fresh seed 1,551,000,000. Search is `msearch:6:8:16:1:0.99`; raw is the net alone on the same deals.

| set | with search | raw | search minus raw | search seconds a game | capped games (search / raw) |
|---|---|---|---|---|---|
| FRA | 0.738 ± 0.009 | 0.627 ± 0.009 | +0.111 ± 0.010 | 4.7 | 8 / 10 |
| HOB | 0.559 ± 0.009 | 0.402 ± 0.009 | +0.158 ± 0.011 | 3.8 | 3 / 11 |
| ECL | 0.585 ± 0.009 | 0.433 ± 0.009 | +0.152 ± 0.011 | 4.6 | 13 / 7 |
| TMT | 0.635 ± 0.009 | 0.456 ± 0.009 | +0.179 ± 0.012 | 4.7 | 15 / 14 |
| MSH | 0.616 ± 0.009 | 0.430 ± 0.009 | +0.186 ± 0.012 | 4.7 | 4 / 3 |
| TLA | 0.800 ± 0.008 | 0.640 ± 0.009 | +0.160 ± 0.011 | 11.8 | 0 / 3 |

## Rule

Rule fixed before these matches. A set is won if the net's score against Deep v100 minus 2 paired SE is above 0.5. v1 is met if all six sets are won with search, v2 if all six are won raw. A set that times out is not won and leaves its goal open.

- v1, with search: beats deep-format-v100 on all six sets **True**.
- v2, without search: beats deep-format-v100 on all six sets **False** (not on HOB, ECL, TMT, MSH).

## Reading (2026-12-20)

- **v1 is met.** One set of weights with decision-time search beats Deep v100 on all six training sets. The weakest is
  HOB, 0.559 ± 0.009.
- **v2 is open on HOB, ECL, TMT and MSH.** Raw, the net wins FRA and TLA and loses those four by 0.04 to 0.10.
- **Search adds 0.11 to 0.19** and takes 4 to 5 seconds a game (TLA 12).
- **The margins do not match the pilot's exactly.** On the pilot's 400 pairs of tracking deals (sim-engine-v460) HOB with
  search scored 0.593 ± 0.013 and ECL 0.613 ± 0.013. Take the numbers here.
- **TLA says less than its score.** Deep v100 looks weak there: in E46's control the net without card knowledge beat it,
  0.555 ± 0.010. The cause is unknown.
- **Only the deals are new.** The 64 held-out decks per set were never trained on, but they had already judged this net
  in E46. A trial of the driver had also played the first 4 of the fresh deals on each set; nothing was chosen from it.

## Decision

Search with this net is the answer to v1. For v2, E50 tests whether cheaper training opponents make the net stronger in
the same hours, before a much longer six-set run.
