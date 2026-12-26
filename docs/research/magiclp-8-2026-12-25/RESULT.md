# MagicLP-8: the release, and its match against MagicLP-7 (sim-engine-v487)

MagicLP-8 is the net of E53's arm without Deep, the average of its snapshots at updates 17,600 to 17,675, folded for
each of its six training sets. Its scores against Deep v100 are [E53's](../magiclp-e53-2026-12-24/RESULT.md). It was
released on 2026-12-25 for covering six sets, not by the promotion rule of MagicLP-2 to MagicLP-7.

| set | a | b | pairs | score of a | capped games |
|---|---|---|---|---|---|
| FRA | MagicLP-8 | MagicLP-7 | 2,000 | 0.446 ± 0.006 | 15 |

- **MagicLP-7 is still the stronger net on FRA.** The six-set nets of E44 and E46 scored about the same against it
  (0.450 and 0.445, on other deals and an older engine), so the later training did not close that gap.
- **Deals:** the 64 held-out FRA decks of E53, the tracking seed 770,000,000. E53 chose nothing on FRA, but earlier
  six-set runs were tracked on these deals.
- **The published files are the ones E53 scored.** Four deck pairings per set against Deep v100, replayed from these
  files on another computer, gave E53's results and game lengths exactly. The six files are identical apart from the
  card table.

`weights.json` lists the files with their hashes and card packs. `fra-vs-magiclp-7.json` is the match record without
its per-game rows.
