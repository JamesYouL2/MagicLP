# E46: one net on six sets, TRK held out (sim-engine-v460, deep-format-v67, features v2)

`six` continues MagicLP-7 with a feature-only card embedding (train_multi.py) on FRA, HOB, ECL, TMT, MSH, TLA, human trophy decks for every set. TRK is never trained on. Nets at each mark are the SWA of the last four snapshots, folded for each set; blank has the mean trained card row for every card, shuffle has the held-out set's rows permuted.

## Tracking (seed 770,000,000)

| mark | decisions | s/update | FRA vs blank | TRK vs blank | FRA vs magiclp7 | HOB vs deep-format-v67 | alarms | updates with an invalid action | self-play calls killed as hung |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3,327,365 | 63.6 | 0.679 ± 0.009 | 0.538 ± 0.009 | 0.490 ± 0.008 | 0.336 ± 0.009 |  | 0 | 1 |
| 2 | 6,446,133 | 90.5 | 0.661 ± 0.009 | 0.558 ± 0.009 | 0.490 ± 0.008 | 0.360 ± 0.009 | invalid_action | 1 | 5 |
| 3 | 9,519,927 | 78.6 | 0.686 ± 0.008 | 0.550 ± 0.009 | 0.478 ± 0.008 | 0.375 ± 0.009 |  | 0 | 3 |
| 4 | 12,484,838 | 56.6 | 0.656 ± 0.009 | 0.572 ± 0.009 | 0.475 ± 0.008 | 0.384 ± 0.010 |  | 0 | 2 |
| 5 | 15,491,165 | 36.7 | 0.668 ± 0.009 | 0.565 ± 0.009 | 0.453 ± 0.008 | 0.396 ± 0.009 |  | 0 | 1 |
| 6 | 18,521,276 | 30.8 | 0.664 ± 0.009 | 0.556 ± 0.009 | 0.474 ± 0.008 | 0.403 ± 0.009 |  | 0 | 1 |
| 7 | 21,523,323 | 33.5 | 0.663 ± 0.009 | 0.571 ± 0.009 | 0.464 ± 0.008 | 0.420 ± 0.009 |  | 0 | 3 |
| 8 | 24,431,605 | 36.6 | 0.680 ± 0.009 | 0.575 ± 0.008 | 0.462 ± 0.008 | 0.417 ± 0.009 | invalid_action | 1 | 2 |

## Verdict matches (fresh seeds 1,501,000,000 held-out sets, 1,511,000,000 trained sets)

| pod | a | b | pairs | score of a | capped |
|---|---|---|---|---|---|
| TRK | six | six:blank | 2000 | 0.570 ± 0.006 | 0 |
| TRK | six | six:shuffle | 2000 | 0.635 ± 0.006 | 0 |
| TRK-recipe | six | six:blank | 2000 | 0.597 ± 0.006 | 15 |
| TRK-recipe | six | six:shuffle | 2000 | 0.643 ± 0.006 | 15 |
| FRA | six | six:blank | 2000 | 0.678 ± 0.006 | 12 |
| HOB | six | six:blank | 2000 | 0.634 ± 0.006 | 53 |
| ECL | six | six:blank | 2000 | 0.588 ± 0.006 | 4 |
| TMT | six | six:blank | 2000 | 0.651 ± 0.006 | 13 |
| MSH | six | six:blank | 2000 | 0.661 ± 0.006 | 0 |
| TLA | six | six:blank | 2000 | 0.600 ± 0.006 | 1 |
| HOB | six | e42human | 2000 | 0.444 ± 0.006 | 33 |
| TRK | six | e38multi | 2000 | 0.593 ± 0.006 | 7 |
| TRK-recipe | six | e38multi | 2000 | 0.587 ± 0.006 | 55 |
| TRK | six | e44six | 2000 | 0.505 ± 0.006 | 2 |
| TRK-recipe | six | e44six | 2000 | 0.519 ± 0.006 | 6 |
| FRA | six | magiclp7 | 2000 | 0.445 ± 0.006 | 6 |
| FRA | six | deep-format-v67 | 1000 | 0.638 ± 0.009 | 5 |
| HOB | six | deep-format-v67 | 1000 | 0.411 ± 0.009 | 11 |
| ECL | six | deep-format-v67 | 1000 | 0.425 ± 0.009 | 3 |
| TMT | six | deep-format-v67 | 1000 | 0.469 ± 0.010 | 17 |
| MSH | six | deep-format-v67 | 1000 | 0.454 ± 0.009 | 1 |
| TRK | six | deep-format-v67 | 1000 | 0.369 ± 0.009 | 1 |
| TRK-recipe | six | deep-format-v67 | 1000 | 0.354 ± 0.009 | 2 |
| HOB | e42human | deep-format-v67 | 1000 | 0.465 ± 0.009 | 15 |
| TRK-recipe | e38multi | deep-format-v67 | 1000 | 0.282 ± 0.008 | 24 |
| TRK-recipe | e44six | deep-format-v67 | 1000 | 0.337 ± 0.008 | 7 |
| FRA | magiclp7 | deep-format-v67 | 1000 | 0.675 ± 0.009 | 9 |
| FRA | six | deep-format-v100 | 1000 | 0.622 ± 0.009 | 7 |
| HOB | six | deep-format-v100 | 1000 | 0.389 ± 0.009 | 14 |
| ECL | six | deep-format-v100 | 1000 | 0.418 ± 0.009 | 6 |
| TMT | six | deep-format-v100 | 1000 | 0.461 ± 0.009 | 16 |
| MSH | six | deep-format-v100 | 1000 | 0.430 ± 0.009 | 0 |
| TLA | six | deep-format-v100 | 1000 | 0.662 ± 0.009 | 4 |
| TRK | six | deep-format-v100 | 1000 | 0.359 ± 0.009 | 0 |
| TRK-recipe | six | deep-format-v100 | 1000 | 0.352 ± 0.009 | 6 |
| FRA | magiclp7 | deep-format-v100 | 1000 | 0.675 ± 0.009 | 10 |
| TLA | six | deep-format-v67 | 1000 | timed out, not scored | |

## Rule

Rule fixed before training. r_P = value(P) / value(FRA), value = six against its blank on P minus 0.5 (E44's). works: r_TRK >= 0.5 and six beats its shuffle on TRK by more than 2 paired SE. better, not enough: not works, and six beats e44six on TRK (zero-shot, both never trained on TRK) by more than 2 paired SE. no: otherwise. Works: mapping each set's mechanics to shared concepts is what lets one net play a set it has never seen. Better: the mapping helps but is not enough on its own. No: the mapped concepts do not carry what a new set's cards do; the next input would be the cards' rules text itself.

- FRA: card value +0.178.
- HOB: card value +0.134.
- ECL: card value +0.088.
- TMT: card value +0.151.
- MSH: card value +0.161.
- TLA: card value +0.100.
- TRK: card value +0.070; r = 0.39 ± 0.04; beats its shuffle True.
- TRK-recipe: card value +0.097; r = 0.54 ± 0.04; beats its shuffle True.
- TRK: against e44six 0.505 ± 0.006; beats it False.
- Mean card value over the six trained sets: +0.136.

**Call: no.**

## Reading

The tables and the call above are the driver's output (`remote/sixset.py`, plan `plans/e46.json`; box
`~/work/runs/e46`), with one correction, described under "The run". Everything from here on is written by hand.

**Mapping every mechanic to shared concepts did not make the net measurably better at a set it never played.**

- On TRK, the rule's match, six scores 0.505 ± 0.006 against E44's net. "Better" needed more than 2 SE; this is 0.8.
- The share of card knowledge that carries to TRK is 0.39 ± 0.04, against E44's 0.36 ± 0.03 and a bar of 0.5. The net
  does read TRK's cards: it beats its blank 0.570 and its shuffle 0.635.
- The tracking ratio by mark was 0.21, 0.36, 0.27, 0.46, 0.39, 0.34, 0.44 and 0.42. E44's was 0.15, 0.33, 0.44, 0.49,
  0.38, 0.29, 0.37 and 0.45. With an SE of about 0.06 per mark, the two curves are level.

**TRK-recipe looks better, but the rule does not read it.** There six beats E44's net 0.519 ± 0.006, and its ratio is
0.54 ± 0.04 against E44's 0.35. That pod has only 10 decks, so its 2,000 pairs replay the same 45 match-ups on new
deals, and the SE does not cover the choice of decks. The 64-deck human pod does not show the gain.

**Six sets still cost strength on each one.** On FRA, six loses to MagicLP-7 0.445 ± 0.006. On HOB it loses to E42's
human-deck net 0.444 ± 0.006.

### Against Deep

Scores of six, 1,000 pairs each. The last column is paired on the same deals.

| pod | Deep v100 | Deep v67 | v100 minus v67 |
|---|---|---|---|
| TLA | 0.662 ± 0.009 | timed out | |
| FRA | 0.622 ± 0.009 | 0.638 ± 0.009 | −0.016 ± 0.008 |
| TMT | 0.461 ± 0.009 | 0.469 ± 0.010 | −0.008 ± 0.009 |
| MSH | 0.430 ± 0.009 | 0.454 ± 0.009 | −0.024 ± 0.009 |
| ECL | 0.418 ± 0.009 | 0.425 ± 0.009 | −0.007 ± 0.009 |
| HOB | 0.389 ± 0.009 | 0.411 ± 0.009 | −0.022 ± 0.009 |
| TRK | 0.359 ± 0.009 | 0.369 ± 0.009 | −0.010 ± 0.009 |
| TRK-recipe | 0.352 ± 0.009 | 0.354 ± 0.009 | −0.002 ± 0.008 |

Deep v100 is slightly the harder opponent: six scores lower against it on all seven pods, by 0.013 on average.

**TLA says more about Deep than about six.** After the run, six's blank (one mean card row for every card, so no
knowledge of which card is which) played Deep v100 on the same TLA deals (`tla-control.json`). It also wins,
0.555 ± 0.010. Six adds 0.107 ± 0.012 on top of that. Deep v100 looks weak on TLA, so do not read 0.662 as six being
strong there. Six scores above 0.5 in the pairs of 63 of the 64 decks, so the lead does not come from a few decks. Why
Deep is weak there is open.

### Are the unseen features the problem?

Mostly not, by a static count. Of the 178 mechanics columns TRK's cards use, 11 never fire in a training pack, so their
weights stay at zero. They are on 36 of TRK's 336 cards. In the 64 human decks that is 122 of 1,654 cards that are in
the pack (basic lands excluded), about two a deck, and 67 of the 122 are `cost:counter_kind`. This counts decks, not
how often the cards matter in play. With so few, adding a shared weight per concept can help only a little.

### The run

- Training ran 2026-12-17 11:36 UTC to 2026-12-19 02:11, with a gap: the box rebooted at 07:59 on 12-18 during update
  985, and the run resumed from its checkpoint at 16:18. The verdict matches ended at 05:20.
- **Corrected:** on resuming, the driver rewrote the training numbers of marks 1–3 (decisions, seconds per update,
  alarms, invalid actions, hung calls, gauntlet) from later updates. They are recomputed here from the run's
  `metrics.jsonl`. No match score or rule number was affected. The driver is fixed (`mark_stats`) and tested, so its
  hash no longer matches the one frozen in `manifest.json`.
- Two updates of 2,000 had an invalid action (326 and 1,895); their cause was not looked into. All 18 self-play calls
  killed as hung were TLA games. No scored match had errors or invalid actions.
- Six against Deep v67 on TLA ran past its 2,600 s timeout, as in E44, and was not scored. The rule does not use it.
  The likely cause is the Great Divide Guide stall, fixed upstream in DeckLogic v462 (PR #709); this run is on v460.
- There is one training run per net. The SEs cover match noise only, not what another training seed would change.

## Decision

E46 is a **no** by its rule. Features v2 do no harm, and `mechanics.json` stays available behind `--features v2`, but
they do not earn the adaptation trial the plan reserved for a win over E44.

- E47's candidate stands: confirm 1,000 updates from **E44's** six-set net, on two new sets with two seeds each.
- The rule named the cards' rules text as the next input to try. Before building that, do the cheaper check in section 3
  of `docs/GENERALIZATION-PLAN.md`: count the decisions where different legal choices look identical to the net.
