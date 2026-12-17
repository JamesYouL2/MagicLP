# E47: 1,000 updates against 1,500 on TRK (sim-engine-v460)

E45's saved nets on trk-heldout-64, no new training. `m7-k06` is the full recipe (1,500 updates from MagicLP-7). The candidates had 1,000 updates, from E44's six-set net (`six`) or MagicLP-7 (`m7`).

## Matches (fresh seed 1,521,000,000)

| a | b | pairs | score of a | capped games |
|---|---|---|---|---|
| six-k04 | m7-k06 | 8,064 | 0.4913 ± 0.0028 | 16 |
| m7-k04 | m7-k06 | 8,064 | 0.4837 ± 0.0027 | 33 |
| six-k04 | m7-k04 | 8,064 | 0.5105 ± 0.0028 | 29 |
| six-k04 | deep-format-v67 | 2,016 | 0.5098 ± 0.0065 | 5 |
| m7-k04 | deep-format-v67 | 2,016 | 0.4860 ± 0.0065 | 11 |
| m7-k06 | deep-format-v67 | 2,016 | 0.5066 ± 0.0065 | 7 |

## Rule

Rule fixed before any of these matches. A candidate qualifies if its score against m7-k06 minus 2 paired SE is above 0.48: at most two points lost for one third fewer training games. If both qualify, confirm m7-k04 (the simpler start) unless six-k04 beats m7-k04 by more than 2 paired SE. If one qualifies, confirm that one. If neither does, keep 1,500 updates as the TRK reference. Qualifying is for confirmation on new sets and seeds only; it does not change the default recipe.

- six-k04 qualifies: **True**.
- m7-k04 qualifies: **False**.
- The six-set start beats the MagicLP-7 start at 1,000 updates: **True**.
- Candidate to confirm: **six-k04**.
- Description: six-k04 against deep-format-v67, minus m7-k06 on the same deals: +0.0032 ± 0.0079.
- Description: m7-k04 against deep-format-v67, minus m7-k06 on the same deals: -0.0206 ± 0.0070.

## Reading

Everything above is the driver's own output (`remote/budget.py`, plan `plans/e47.json`; box `~/work/runs/e47`,
2026-12-17 20:20 to about 21:39 UTC, at the lowest CPU priority beside E46). No match had errors or invalid actions.
The three net files were rebuilt from E45's snapshots before the plan was written and matched byte for byte.

**On TRK, 1,000 updates come within two points of 1,500 from the six-set start, but not from MagicLP-7.**

- six-k04 scores 0.491 against the full recipe, and its lower bound (0.486) clears the 0.48 bar. It is still the
  weaker net, by about one point and three SE. Against Deep v67 the two are level on the same deals (+0.003 ± 0.008).
- m7-k04 scores 0.484. Its lower bound (0.478) misses the bar narrowly. Deep v67 agrees that stopping early costs
  something from this start: −0.021 ± 0.007 on the same deals.
- At 1,000 updates the six-set start beats the MagicLP-7 start 0.510 ± 0.003. E45's tracking match at that mark read
  0.511 ± 0.008, too noisy to call. By 1,500 updates the two were level (E45: 0.496 ± 0.006).
- Clustering the pairs by deck pair leaves every SE the same to within 0.0001.

**What it saves.** In E45, six-k04 had taken 6.0 box hours and m7-k06 8.4, so about 2.4 hours a set; the box was shared,
so this is rough. E44's net took 28 box hours. Training one only for this saving would need about 12 new sets to break
even. Reusing the one that exists costs nothing.

**What it does not show.** There is one training run per net, and TRK has now been used for E38, E44, E45 and E47. The SEs cover match
noise only, not the difference another training seed would make.

## Decision

Confirm **six-k04's recipe**: 1,000 updates from E44's six-set net. Keep 1,500 updates as the default until it passes
the same test on two sets outside E44's training, with two training seeds each (section 2 of
`docs/GENERALIZATION-PLAN.md`). If E46's net beats E44's on TRK, decide first which of the two to confirm.
