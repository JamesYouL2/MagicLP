# E44: one net on six sets, TRK held out (sim-engine-v460, deep-format-v67)

`six` continues MagicLP-7 with a feature-only card embedding (train_multi.py) on FRA, HOB, ECL, TMT, MSH, TLA, human trophy decks for every set. TRK is never trained on. Nets at each mark are the SWA of the last four snapshots, folded for each set; blank has the mean trained card row for every card, shuffle has the held-out set's rows permuted.

## Tracking (seed 770,000,000)

| mark | decisions | s/update | FRA vs blank | TRK vs blank | FRA vs magiclp7 | HOB vs deep-format-v67 | alarms | updates with an invalid action | self-play calls killed as hung |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3,320,646 | 72.8 | 0.675 ± 0.008 | 0.526 ± 0.009 | 0.481 ± 0.008 | 0.326 ± 0.009 |  | 0 | 2 |
| 2 | 6,488,279 | 55.5 | 0.666 ± 0.009 | 0.555 ± 0.009 | 0.478 ± 0.008 | 0.348 ± 0.009 | invalid_action | 1 | 2 |
| 3 | 9,579,973 | 33.9 | 0.675 ± 0.009 | 0.577 ± 0.008 | 0.460 ± 0.008 | 0.363 ± 0.009 |  | 0 | 1 |
| 4 | 12,553,676 | 38.5 | 0.666 ± 0.009 | 0.582 ± 0.009 | 0.468 ± 0.008 | 0.374 ± 0.009 |  | 0 | 2 |
| 5 | 15,487,800 | 54.0 | 0.671 ± 0.009 | 0.565 ± 0.009 | 0.460 ± 0.008 | 0.380 ± 0.009 |  | 0 | 7 |
| 6 | 18,391,916 | 48.4 | 0.672 ± 0.009 | 0.551 ± 0.009 | 0.453 ± 0.008 | 0.392 ± 0.009 | invalid_action | 1 | 4 |
| 7 | 21,321,630 | 57.2 | 0.662 ± 0.009 | 0.560 ± 0.008 | 0.462 ± 0.008 | 0.408 ± 0.009 |  | 0 | 1 |
| 8 | 24,270,105 | 43.6 | 0.662 ± 0.009 | 0.573 ± 0.009 | 0.458 ± 0.008 | 0.426 ± 0.009 |  | 0 | 2 |

## Verdict matches (fresh seeds 1,471,000,000 held-out sets, 1,481,000,000 trained sets)

| pod | a | b | pairs | score of a | capped |
|---|---|---|---|---|---|
| TRK | six | six:blank | 2000 | 0.567 ± 0.006 | 2 |
| TRK | six | six:shuffle | 2000 | 0.624 ± 0.006 | 0 |
| TRK-recipe | six | six:blank | 2000 | 0.566 ± 0.006 | 15 |
| TRK-recipe | six | six:shuffle | 2000 | 0.613 ± 0.006 | 10 |
| FRA | six | six:blank | 2000 | 0.689 ± 0.006 | 12 |
| HOB | six | six:blank | 2000 | 0.620 ± 0.006 | 13 |
| ECL | six | six:blank | 2000 | 0.580 ± 0.006 | 6 |
| TMT | six | six:blank | 2000 | 0.626 ± 0.006 | 11 |
| MSH | six | six:blank | 2000 | 0.644 ± 0.006 | 1 |
| TLA | six | six:blank | 2000 | 0.584 ± 0.006 | 1 |
| HOB | six | e42human | 2000 | 0.434 ± 0.006 | 22 |
| TRK | six | e38multi | 2000 | 0.595 ± 0.006 | 4 |
| TRK-recipe | six | e38multi | 2000 | 0.563 ± 0.006 | 54 |
| FRA | six | magiclp7 | 2000 | 0.450 ± 0.006 | 5 |
| FRA | six | deep-format-v67 | 1000 | 0.623 ± 0.009 | 4 |
| HOB | six | deep-format-v67 | 1000 | 0.416 ± 0.009 | 2 |
| ECL | six | deep-format-v67 | 1000 | 0.424 ± 0.009 | 5 |
| TMT | six | deep-format-v67 | 1000 | 0.448 ± 0.009 | 26 |
| MSH | six | deep-format-v67 | 1000 | 0.444 ± 0.009 | 4 |

## Rule

Rule fixed before training. value(P) = (six against its blank on pod P) - 0.5. r_P = value(P) / value(FRA), E38's ratio: the share of the card knowledge the net has on FRA that it has on a set it never played. works: r_TRK >= 0.5 and six beats its shuffle on TRK by more than 2 paired SE. better, not enough: not works, and r on TRK-recipe is above E38's three-set 0.17 by more than 2 SE of the difference (E38's SE 0.03). no: otherwise. Works: a card-feature encoder trained across six sets on human decks carries to an unseen set, so one net could cover new sets without per-set training. No: more sets and better decks do not fix E37's collapse with these card features; only richer card inputs could.

- FRA: card value +0.189.
- HOB: card value +0.120.
- ECL: card value +0.080.
- TMT: card value +0.126.
- MSH: card value +0.144.
- TLA: card value +0.084.
- TRK: card value +0.067; r = 0.36 ± 0.03; beats its shuffle True.
- TRK-recipe: card value +0.066; r = 0.35 ± 0.03; beats its shuffle True.
- Mean card value over the six trained sets: +0.124.

**Call: better, not enough.**

## Reading

Everything above is the driver's own output (`remote/sixset.py`, plan `plans/e44.json`; box `~/work/runs/e44`).
Training ran 2026-12-14 17:03 UTC to 2026-12-15 21:32 UTC (2,000 updates, 28 box hours), and the verdict matches ran
21:35–23:08. No match had errors or invalid actions. Training raised `invalid_action` on one update each at marks 2
and 6.

**The run did not finish its description matches.** The match of six against Deep v67 on TLA (1,000 pairs, seed
1,481,000,000) ran past its 2,600 s timeout and stopped the driver. The other five Deep matches took 3–12 minutes
each. Not run: six against Deep v67 on TLA, TRK and TRK-recipe; MagicLP-7, e42human and e38multi against Deep v67;
all nine matches against Deep v100. None of these feeds the rule, and every match the rule uses had finished. On
2026-12-16 a line `{"state": "done", "partial": true, ...}` was added by hand to `e44-driver.log` so that E45, which
waits for it, could start. The likely cause is an engine stall on TLA, like E44's first launch on SOS. During
training, 20 of the 21 self-play calls killed as hung (600 s each, replayed on other deals) were TLA games and one
was MSH, so TLA training also leaned slightly away from the deals that stall.

**A net trained on six sets knows something about a seventh it never played, but well short of the 0.5 bar.**

- On TRK, six beats its blank 0.567 ± 0.006 and its shuffle 0.624 ± 0.006 (2,000 pairs each). So it reads TRK's
  card features, and the wrong features hurt more than none. r_TRK = 0.36 ± 0.03, against 0.17 for E38's three-set
  net. TRK-recipe agrees (0.35). On TRK, six beats the E38 net 0.595 ± 0.006 head to head.
- The ratio uses FRA as its yardstick, and FRA is the set MagicLP-7 was trained on for longest (card value +0.189).
  TRK's card value, +0.067, is close to two sets six did train on: ECL (+0.080) and TLA (+0.084). Against the
  trained-set mean (+0.124), TRK's share is about 0.54. This is an after-the-fact reading and does not change the call.
- The tracking ratio by mark (seed 770,000,000, 1,000 pairs, SE about 0.06) was 0.15, 0.33, 0.44, 0.49, 0.38, 0.30,
  0.37 and 0.45. It rose over marks 1–3 and then stayed level around 0.4 within noise. It did not peak and fall.
- Covering six sets costs strength on each one. On FRA, six loses to MagicLP-7 0.450 ± 0.006, and tracking drifted
  from 0.481 to 0.458. On HOB it loses to E42's dedicated human-deck net 0.434 ± 0.006. Against Deep v67 it scores
  0.623 on FRA, where MagicLP-7 scores 0.658 ± 0.020 on this engine, and 0.416–0.448 on HOB, ECL, TMT and MSH.
  HOB tracking against Deep v67 was still rising at mark 8 (0.326 to 0.426, +0.017 over the last mark).

## Decision

E44 is **better, not enough** by its rule. More sets and human decks roughly double how much card knowledge carries to
an unseen set, but a feature-only net does not cover a new set well enough to skip training on it. Two follow-ups
test what the transfer is worth:

- E45 races six (folded for TRK) against MagicLP-7 as starting points for TRK training. It tests whether the head
  start survives training.
- E46 repeats E44 with features v2 (`mechanics.json`: every keyword and printed mechanic of the 11 live packs mapped
  to 83 concepts, 415 more columns). It tests whether richer card inputs lift r_TRK.

The TLA stall is being found with a sequential traced replay of the crashed match. If it is an engine bug, it goes
upstream like SOS's (DeckLogic draft PR #692).
