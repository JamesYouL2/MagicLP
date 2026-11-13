# E13: late branches from the E11 plateau

Soup of both seeds' SWAs per arm. Tracking seeds 770M/780M; mark 0 is E11's mark-9 soup.

## Against MagicLP

| mark | decisions/seed | control | lrdown | fullbatch | gap |
|---|---|---|---|---|---|
| 0 | 22,500,000 | 0.499 ± 0.006 |  |  |  |
| 1 | 25,000,000 | 0.500 ± 0.006 | 0.505 ± 0.006 | 0.504 ± 0.006 | 0.494 ± 0.006 |
| 2 | 27,500,000 | 0.498 ± 0.006 | 0.510 ± 0.006 | 0.504 ± 0.006 | 0.482 ± 0.006 |
| 3 | 30,000,000 | 0.500 ± 0.006 | 0.517 ± 0.006 | 0.516 ± 0.005 | 0.487 ± 0.006 |
| 4 | 32,500,000 | 0.502 ± 0.005 | 0.510 ± 0.006 | 0.508 ± 0.005 | 0.495 ± 0.006 |
| 5 | 35,000,000 | 0.489 ± 0.006 | 0.519 ± 0.006 | 0.516 ± 0.006 | 0.491 ± 0.006 |
| 6 | 37,500,000 | 0.498 ± 0.006 | 0.524 ± 0.005 | 0.516 ± 0.006 | 0.498 ± 0.006 |
| 7 | 40,000,000 | 0.496 ± 0.006 | 0.518 ± 0.006 | 0.514 ± 0.006 | 0.463 ± 0.006 |
| 8 | 42,500,000 | 0.498 ± 0.006 | 0.530 ± 0.006 | 0.516 ± 0.006 | 0.500 ± 0.006 |
| 9 | 45,000,000 | 0.490 ± 0.006 | 0.531 ± 0.006 | 0.524 ± 0.006 | 0.502 ± 0.006 |
| 10 | 47,500,000 | 0.497 ± 0.006 | 0.541 ± 0.006 | 0.531 ± 0.006 | 0.500 ± 0.006 |

## Treatments against the control's soup of the same mark

| mark | lrdown | fullbatch | gap |
|---|---|---|---|
| 1 | 0.502 ± 0.005 | 0.503 ± 0.005 | 0.495 ± 0.005 |
| 2 | 0.515 ± 0.005 | 0.500 ± 0.005 | 0.481 ± 0.006 |
| 3 | 0.524 ± 0.006 | 0.515 ± 0.006 | 0.499 ± 0.006 |
| 4 | 0.518 ± 0.006 | 0.514 ± 0.005 | 0.492 ± 0.006 |
| 5 | 0.516 ± 0.006 | 0.516 ± 0.006 | 0.487 ± 0.006 |
| 6 | 0.524 ± 0.006 | 0.522 ± 0.006 | 0.496 ± 0.006 |
| 7 | 0.528 ± 0.006 | 0.514 ± 0.006 | 0.473 ± 0.006 |
| 8 | 0.527 ± 0.006 | 0.523 ± 0.006 | 0.497 ± 0.006 |
| 9 | 0.545 ± 0.006 | 0.529 ± 0.006 | 0.502 ± 0.006 |
| 10 | 0.540 ± 0.006 | 0.539 ± 0.006 | 0.503 ± 0.006 |

## Against deep-format-v20 (seed 770M)

| mark | control | lrdown | fullbatch | gap |
|---|---|---|---|---|
| 0 | 0.686 ± 0.009 |  |  |  |
| 1 | 0.690 ± 0.009 | 0.697 ± 0.009 | 0.688 ± 0.009 | 0.691 ± 0.009 |
| 2 | 0.681 ± 0.009 | 0.711 ± 0.009 | 0.688 ± 0.009 | 0.692 ± 0.009 |
| 3 | 0.690 ± 0.009 | 0.699 ± 0.009 | 0.708 ± 0.009 | 0.682 ± 0.009 |
| 4 | 0.682 ± 0.009 | 0.699 ± 0.009 | 0.711 ± 0.009 | 0.694 ± 0.009 |
| 5 | 0.688 ± 0.009 | 0.699 ± 0.009 | 0.714 ± 0.009 | 0.689 ± 0.009 |
| 6 | 0.691 ± 0.009 | 0.691 ± 0.009 | 0.709 ± 0.009 | 0.679 ± 0.009 |
| 7 | 0.682 ± 0.009 | 0.705 ± 0.009 | 0.707 ± 0.009 | 0.650 ± 0.009 |
| 8 | 0.683 ± 0.009 | 0.712 ± 0.009 | 0.700 ± 0.009 | 0.691 ± 0.009 |
| 9 | 0.682 ± 0.009 | 0.711 ± 0.009 | 0.708 ± 0.009 | 0.696 ± 0.009 |
| 10 | 0.696 ± 0.009 | 0.721 ± 0.009 | 0.704 ± 0.009 | 0.689 ± 0.009 |

## Verdict at mark 10, fresh seeds 810M/820M

- control against E11's mark-9 soup (does longer training pay?): 0.492 ± 0.006 (seeds 0.495 / 0.489): does not win.
- lrdown against control: 0.548 ± 0.006 (seeds 0.554 / 0.543): wins.
- fullbatch against control: 0.548 ± 0.006 (seeds 0.552 / 0.544): wins.
- gap against control: 0.504 ± 0.006 (seeds 0.501 / 0.506): does not win.

Same seeds, description only:

- control: vs MagicLP 0.499 ± 0.006, vs Deep v20 0.679 ± 0.006.
- lrdown: vs MagicLP 0.542 ± 0.006, vs Deep v20 0.726 ± 0.006.
- fullbatch: vs MagicLP 0.536 ± 0.006, vs Deep v20 0.719 ± 0.006.
- gap: vs MagicLP 0.507 ± 0.006, vs Deep v20 0.668 ± 0.006.

Heldout-64, 1,000 mirrored deals per report. The rule: above 0.5 by more than two pooled standard errors and above 0.5 on both seeds.

## Reading

Everything above is the driver's own output (`remote/ppo_branch.py`, box file sha256 `63d7cd4f…` with CRLF line ends). Finished 2026-11-11 23:14 box time after two box reboots; the driver resumed both times.

- Cutting the learning-rate cap to 1e-4 (`lrdown`) and taking one step per epoch (`fullbatch`) each beat the unchanged recipe, 0.548 ± 0.006 on seeds that had picked nothing. Both were still rising at mark 10.
- Ten more marks of E11's recipe did not improve it (0.492 against its own mark-9 soup), so E11's plateau was real at that step size.
- The logit-gap penalty did nothing measurable (0.504) and raised entropy from 0.31 to 0.46.
- Median KL per update at mark 10: control 0.0050, lrdown 0.0012, fullbatch 0.0005. Both winners move the net less per update.
- The `lrdown` mark-10 soup scores 0.542 ± 0.006 against MagicLP and 0.726 ± 0.006 against Deep v20 on the verdict seeds. Those seeds chose it among three treatments, so read both as slightly high.

E14 (`--exp e14`) continues the two `lrdown` runs with smaller steps again.
