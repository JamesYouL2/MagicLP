# E14: smaller steps from E13's lrdown runs

Soup of both seeds' SWAs per arm. Tracking seeds 770M/780M; mark 0 is E13's mark-10 lrdown soup.

## Against MagicLP

| mark | decisions/seed | control | both | lrdown2 |
|---|---|---|---|---|
| 0 | 47,500,000 | 0.541 ± 0.006 |  |  |
| 1 | 50,000,000 | 0.530 ± 0.006 | 0.532 ± 0.006 | 0.533 ± 0.006 |
| 2 | 52,500,000 | 0.536 ± 0.006 | 0.536 ± 0.005 | 0.537 ± 0.006 |
| 3 | 55,000,000 | 0.537 ± 0.006 | 0.541 ± 0.006 | 0.541 ± 0.006 |
| 4 | 57,500,000 | 0.532 ± 0.006 | 0.531 ± 0.006 | 0.545 ± 0.006 |
| 5 | 60,000,000 | 0.538 ± 0.006 | 0.535 ± 0.006 | 0.540 ± 0.006 |
| 6 | 62,500,000 | 0.538 ± 0.006 | 0.534 ± 0.006 | 0.540 ± 0.006 |
| 7 | 65,000,000 | 0.546 ± 0.006 | 0.533 ± 0.006 | 0.539 ± 0.006 |
| 8 | 67,500,000 | 0.533 ± 0.006 | 0.538 ± 0.005 | 0.545 ± 0.006 |
| 9 | 70,000,000 | 0.541 ± 0.006 | 0.536 ± 0.006 | 0.549 ± 0.006 |
| 10 | 72,500,000 | 0.550 ± 0.006 | 0.544 ± 0.006 | 0.553 ± 0.006 |

## Treatments against the control's soup of the same mark

| mark | both | lrdown2 |
|---|---|---|
| 1 | 0.501 ± 0.005 | 0.511 ± 0.005 |
| 2 | 0.500 ± 0.005 | 0.503 ± 0.005 |
| 3 | 0.505 ± 0.005 | 0.500 ± 0.005 |
| 4 | 0.495 ± 0.005 | 0.499 ± 0.005 |
| 5 | 0.497 ± 0.005 | 0.500 ± 0.005 |
| 6 | 0.495 ± 0.005 | 0.501 ± 0.005 |
| 7 | 0.495 ± 0.005 | 0.499 ± 0.005 |
| 8 | 0.506 ± 0.005 | 0.511 ± 0.005 |
| 9 | 0.508 ± 0.005 | 0.504 ± 0.005 |
| 10 | 0.497 ± 0.005 | 0.492 ± 0.005 |

## Against deep-format-v20 (seed 770M)

| mark | control | both | lrdown2 |
|---|---|---|---|
| 0 | 0.721 ± 0.009 |  |  |
| 1 | 0.723 ± 0.009 | 0.720 ± 0.009 | 0.721 ± 0.009 |
| 2 | 0.709 ± 0.009 | 0.717 ± 0.009 | 0.727 ± 0.009 |
| 3 | 0.722 ± 0.009 | 0.716 ± 0.009 | 0.721 ± 0.009 |
| 4 | 0.726 ± 0.009 | 0.721 ± 0.009 | 0.723 ± 0.009 |
| 5 | 0.703 ± 0.009 | 0.718 ± 0.009 | 0.721 ± 0.009 |
| 6 | 0.719 ± 0.009 | 0.722 ± 0.009 | 0.730 ± 0.009 |
| 7 | 0.717 ± 0.009 | 0.718 ± 0.009 | 0.735 ± 0.009 |
| 8 | 0.710 ± 0.009 | 0.728 ± 0.009 | 0.732 ± 0.009 |
| 9 | 0.710 ± 0.009 | 0.724 ± 0.009 | 0.727 ± 0.009 |
| 10 | 0.711 ± 0.009 | 0.723 ± 0.009 | 0.727 ± 0.009 |

## Verdict at mark 10, fresh seeds 830M/840M

- control against E13's mark-10 lrdown soup (does longer training pay?): 0.511 ± 0.005 (seeds 0.518 / 0.505): wins.
- both against control: 0.514 ± 0.005 (seeds 0.510 / 0.517): wins.
- lrdown2 against control: 0.521 ± 0.006 (seeds 0.520 / 0.522): wins.

Same seeds, description only:

- control: vs MagicLP 0.547 ± 0.006, vs Deep v20 0.733 ± 0.006.
- both: vs MagicLP 0.551 ± 0.006, vs Deep v20 0.730 ± 0.006.
- lrdown2: vs MagicLP 0.556 ± 0.006, vs Deep v20 0.733 ± 0.006.

Heldout-64, 1,000 mirrored deals per report. The rule: above 0.5 by more than two pooled standard errors and above 0.5 on both seeds.

## Reading

Everything above is the driver's own output (`remote/ppo_branch.py --exp e14`, same file as E13, box file sha256 `0b89223c…` with CRLF line ends). Finished 2026-11-13 00:26 box time; the box rebooted four times over 11-11/11-12 and the run was resumed by hand (`work\resume.cmd`), once after a hard freeze zero-filled a run's checkpoints.

- On the fresh verdict seeds every arm clears the bar: longer training pays (control 0.511 against E13's mark-10 `lrdown` soup), and both smaller-step treatments edge the control (`both` 0.514, `lrdown2` 0.521).
- But the wins are a point or two and do not survive the seed change: on the tracking seeds the same mark-10 soups score 0.497 (`both`) and 0.492 (`lrdown2`) against control, and neither arm separates from control across marks 1–10. Read the verdict-seed wins as selection noise, not a real step-size effect.
- The steady signal is slow gain from more training: control against MagicLP drifts 0.541 → 0.550 over 25M more decisions per seed (~+0.01), still rising at mark 10. `lrdown2` leads on the tracking seeds at 9 of 10 marks but inside noise.
- Best soup for a candidate MagicLP is `lrdown2` mark 10: 0.556 ± 0.006 against MagicLP and 0.733 ± 0.006 against Deep v20 on the verdict seeds (slightly high, those seeds selected it). Confirm on unused seeds before replacing the current net.
