# E40: a clone of Deep as the start on a new set (HOB, sim-engine-v431, Deep v67)

Three arms train on HOB only: cont (E39's warm run resumed at update 1,500 with lr cap 3e-4), clone (a fresh net cloned from Deep v67's HOB games plus one DAgger round, then PPO) and clone-warm (the same imitation starting from MagicLP-7). Each is scored against Deep v67 on hob-heldout-v1; nets at each mark are the SWA of the last four snapshots. Reference: E39 warm 0.400 ± 0.006 against Deep v67 at update 1,500; MagicLP-7 0.672 ± 0.006 on FRA (E36).

## Imitation

| arm | round | holdout acc | uniform acc | holdout CE | value Brier | box hours |
|---|---|---|---|---|---|---|
| clone | bc0 | 0.842 | 0.341 | 0.515 | 0.154 | 2.8 |
| clone | bc1 | 0.827 | 0.341 | 0.558 | 0.151 | 1.8 |
| clone-warm | bc0 | 0.881 | 0.341 | 0.422 | 0.149 | 1.3 |
| clone-warm | bc1 | 0.861 | 0.339 | 0.470 | 0.148 | 2.9 |

clone after round 0 (no DAgger): 0.285 ± 0.009 against Deep v67.

clone-warm after round 0 (no DAgger): 0.354 ± 0.009 against Deep v67.

## Tracking against Deep v67 (seed 770,000,000, 1,000 pairs)

| mark | arm | updates | PPO box hours | decisions | s/update | entropy | vs Deep | vs random | alarms |
|---|---|---|---|---|---|---|---|---|---|
| 0 | cont | 1500 | 0 | 0 | | | 0.419 ± 0.009 | | |
| 0 | clone | 0 | 0 | 0 | | | 0.311 ± 0.008 | | |
| 0 | clone-warm | 0 | 0 | 0 | | | 0.360 ± 0.009 | | |
| 1 | cont | 1750 | 0.4 | 1,881,194 | 5.8 | 0.272 | 0.406 ± 0.009 | 0.989 | invalid_action |
| 1 | clone | 250 | 0.2 | 1,732,543 | 3.1 | 0.395 | 0.344 ± 0.009 | 0.995 |  |
| 1 | clone-warm | 250 | 0.4 | 1,859,662 | 5.5 | 0.339 | 0.413 ± 0.009 | 0.990 |  |
| 2 | cont | 2000 | 0.8 | 3,757,181 | 6.1 | 0.273 | 0.386 ± 0.009 | 0.990 | invalid_action |
| 2 | clone | 500 | 0.5 | 3,494,308 | 4.3 | 0.356 | 0.368 ± 0.009 | 0.988 | invalid_action |
| 2 | clone-warm | 500 | 2.2 | 3,703,803 | 26.1 | 0.312 | 0.424 ± 0.009 | 0.986 | invalid_action |
| 3 | cont | 2250 | 2.7 | 5,718,656 | 26.4 | 0.254 | 0.393 ± 0.009 | 0.980 | invalid_action |
| 3 | clone | 750 | 0.9 | 5,265,601 | 5.2 | 0.336 | 0.375 ± 0.009 | 0.988 |  |
| 3 | clone-warm | 750 | 3.7 | 5,567,659 | 21.5 | 0.306 | 0.425 ± 0.009 | 0.990 | invalid_action |
| 4 | cont | 2500 | 3.1 | 7,655,165 | 5.7 | 0.256 | 0.408 ± 0.009 | 0.983 | invalid_action, kl_spike |
| 4 | clone | 1000 | 1.1 | 6,990,198 | 3.6 | 0.319 | 0.376 ± 0.009 | 0.998 |  |
| 4 | clone-warm | 1000 | 4.9 | 7,401,800 | 18.1 | 0.290 | 0.441 ± 0.009 | 0.995 |  |
| 5 | cont | 2750 | 4.6 | 9,685,690 | 22.6 | 0.249 | 0.378 ± 0.009 | 0.981 | invalid_action |
| 5 | clone | 1250 | 1.5 | 8,755,967 | 5.3 | 0.315 | 0.386 ± 0.009 | 0.983 |  |
| 5 | clone-warm | 1250 | 7.4 | 9,248,838 | 36.0 | 0.284 | 0.444 ± 0.009 | 0.989 | invalid_action |
| 6 | cont | 3000 | 6.2 | 11,840,737 | 22.2 | 0.235 | 0.380 ± 0.009 | 0.990 | invalid_action |
| 6 | clone | 1500 | 1.8 | 10,536,650 | 3.9 | 0.312 | 0.360 ± 0.009 | 0.991 | invalid_action |
| 6 | clone-warm | 1500 | 7.8 | 11,161,665 | 5.9 | 0.278 | 0.427 ± 0.009 | 0.993 | invalid_action |

## Verdict matches (fresh seed 1,371,000,000, mark-6 SWAs)

| a | b | pairs | score of a |
|---|---|---|---|
| cont | deep-format-v67 | 2000 | 0.384 ± 0.006 |
| clone | deep-format-v67 | 2000 | 0.359 ± 0.006 |
| clone-warm | deep-format-v67 | 2000 | 0.438 ± 0.007 |
| clone | cont | 2000 | 0.476 ± 0.006 |
| clone-warm | cont | 2000 | 0.540 ± 0.006 |
| clone-warm | clone | 2000 | 0.567 ± 0.006 |

## Rule

Rule fixed before training. Cost: cheap if the best arm scores >= 0.60 against Deep v67; partial if below that but more than 0.10 above E39 warm's 0.400; costly otherwise. Clone route: clone beats cont by more than 2 paired SE means a clone of Deep is a better start for a new set than MagicLP-7 at about the same box hours (clone's imitation, ~5 h, against the 4.7 h E39 warm had already trained; both then get 1,500 PPO updates). Body: clone-warm beats clone by more than 2 paired SE means MagicLP-7's weights help on top of a clone. Description only: imitation accuracy and box hours, each clone's score after round 0 and after DAgger, cont's gain per mark against E39 warm's last marks (lr cap effect), the first mark at which each arm reaches 0.60.

- Cost: the best arm, clone-warm, scores 0.438 against Deep v67: **costly**.
- Clone route (clone beats cont): **no, worse**.
- Clone-warm route (clone-warm beats cont): **yes**.
- Body on top of a clone (clone-warm beats clone): **yes**.

## Reading

**A clone of Deep is not a better start than MagicLP-7. A clone *from* MagicLP-7 is the best of the three, but still far from FRA strength.**

| arm | vs Deep v67 (verdict, 2,000 pairs) | box hours (imitation + PPO) |
|---|---|---|
| cont | 0.384 ± 0.006 | 4.7 (E39) + 6.2 |
| clone | 0.360 ± 0.006 | 4.6 + 1.8 |
| clone-warm | 0.438 ± 0.007 | 4.2 + 7.8 |

Paired:
- clone against cont scores 0.476 ± 0.006, about 4 SE worse;
- clone-warm against cont scores 0.540 ± 0.006;
- clone-warm against clone scores 0.567 ± 0.006.

The six verdict matches had no errors and no invalid actions. Games that hit the length cap stayed low: 6–14 of 4,000 for the clone arms, 60–67 in matches with cont.

**Imitation copies Deep's moves, not its strength.**
- The clone matches Deep's move on 84% of held-out decisions, yet scores only 0.285 against Deep.
- DAgger added +0.026, to 0.311. For clone-warm it added +0.006 (0.354 → 0.360).
- PPO then added about +0.05 (clone) and +0.08 (clone-warm) over 1,500 updates.
- MagicLP-1's clone-plus-DAgger start on FRA reached 0.483 against its teacher (E11). On HOB the same recipe gives 0.31.

**The higher learning-rate cap didn't help cont.** E39 warm was still climbing at 1e-4. At 3e-4, cont slid from 0.419 to 0.380–0.384, and its entropy fell from 0.27 to 0.235. It also capped roughly 10× more games than the clones, so it may be drifting into stalling lines. E39's last marks were the peak for that run.

**clone-warm plateaus.** Tracking reads 0.441, 0.444 and 0.427 at marks 4–6, and the verdict gives 0.438. Its gain over E39 warm's 0.400 is about +0.04, not the +0.10 that "partial" needed. It also used the most box time:
- MagicLP-7's larger net costs more per update;
- marks 2–5 ran at 18–36 s per update, against 5.5–5.9 at marks 1 and 6, for reasons I haven't found (the arms train one at a time).

At equal updates its lead over clone is not in doubt.

Training self-play raised `invalid_action` on 6–16 of 1,500 updates per arm, as it did in E39; none reached evaluation.

## Decision

- **New-set cost stays costly.** Of E39's and E40's starts, the best is clone-warm: imitate Deep on the new set starting from MagicLP-7's weights, one DAgger round, then PPO. It reaches 0.44 against Deep v67 on HOB in about 12 box hours. MagicLP-7 scores 0.67 on FRA.
- **If a new set must be supported, use clone-warm**, not continued fine-tuning (cont) and not a fresh clone. Keep E36's lr cap of 1e-4; 3e-4 bought nothing.
- **Don't spend more box time on new-set starts.** All three arms flattened between 0.36 and 0.44 by marks 4–6. What's missing is the long climb FRA got over E21–E36, not a better start. The next step would be a long clone-warm run with tracking, sized like E21, and only if a second set is actually wanted.
- Shards in `~/work/runs/e40/**/data` can be deleted.
