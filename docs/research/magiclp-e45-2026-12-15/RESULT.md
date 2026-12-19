# E45: new-set race on TRK (sim-engine-v460, Deep v67)

Two starts train on TRK only with train.py, same decks (trk-pool-all, human trophy decks), recipe, seed and budget: m7 (MagicLP-7 with feature card rows) and six (E44's six-set net folded for TRK). Each is scored against Deep v67 and against the other on trk-heldout-64. Nets at each mark are the SWA of the last four snapshots.

## Tracking (seed 770,000,000, 1,000 pairs)

| mark | updates | m7 vs Deep v67 | six vs Deep v67 | six vs m7 | box hours (m7 / six) | s/update | alarms |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.266 ± 0.009 | 0.362 ± 0.009 | 0.649 ± 0.009 | | | |
| 1 | 250 | 0.420 ± 0.009 | 0.451 ± 0.009 | 0.521 ± 0.008 | 0.9 / 1.2 | 12.6 / 17.7 |  |
| 2 | 500 | 0.461 ± 0.009 | 0.471 ± 0.010 | 0.525 ± 0.008 | 2.1 / 2.5 | 17.6 / 17.7 |  |
| 3 | 750 | 0.475 ± 0.009 | 0.488 ± 0.009 | 0.514 ± 0.008 | 3.9 / 4.4 | 26.5 / 28.2 |  |
| 4 | 1000 | 0.486 ± 0.009 | 0.492 ± 0.010 | 0.511 ± 0.008 | 5.8 / 6.0 | 26.8 / 22.3 |  |
| 5 | 1250 | 0.508 ± 0.009 | 0.504 ± 0.009 | 0.515 ± 0.008 | 7.2 / 7.5 | 20.1 / 22.0 |  |
| 6 | 1500 | 0.534 ± 0.009 | 0.519 ± 0.009 | 0.498 ± 0.008 | 8.4 / 9.0 | 17.5 / 21.0 |  |

## Verdict matches (fresh seed 1,491,000,000)

| mark | a | b | pairs | score of a |
|---|---|---|---|---|
| 1 | six | m7 | 2000 | 0.524 ± 0.006 |
| 6 | six | m7 | 2000 | 0.496 ± 0.006 |
| 6 | m7 | deep-format-v67 | 2000 | 0.511 ± 0.007 |
| 6 | six | deep-format-v67 | 2000 | 0.517 ± 0.007 |

## Rule

Rule fixed before training. Head start: six beats m7 at mark 1 by more than 2 paired SE. Lasting: six beats m7 at mark 6 by more than 2 paired SE. Verdict: works if lasting (a multi-set start is the better way into a new set); head start only if head start and not lasting (it saves early updates but the two meet); no otherwise. Description only: each arm's tracking curve against Deep v67, and the first mark at which six's tracking score reaches m7's mark-6 score (updates saved).

- Head start (six beats m7 at mark 1): **True**.
- Lasting (six beats m7 at mark 6): **False**.
- Verdict: **head start only**.

## Reading

Everything above is the driver's own output (`remote/race.py`, plan `plans/e45.json`; box `~/work/runs/e45`,
2026-12-16 15:54 UTC to 2026-12-17 11:36 UTC). Each arm trained 1,500 updates on TRK, 8.4 box hours for m7 and 9.0
for six. No update raised an alarm and no self-play call was killed as hung. Every match finished with no errors or
invalid actions. From 2026-12-16 about 20:40 UTC the box also ran DeckLogic builds and diagnostics at the lowest
priority. That may explain the slower updates at marks 3 and 4 (22–28 s, against 13–18 s at marks 1 and 2). It does
not touch any score.

**E44's six-set net is a better place to start a new set, but only for the first few hundred updates.**

- At the start, six is clearly ahead on TRK. It beats m7 0.649 ± 0.009 head to head, and against Deep v67 it scores
  0.362 to m7's 0.266.
- After 250 updates the lead is small but real. On the fresh seed, six beats m7 0.524 ± 0.006, 4 paired SE: the head
  start the rule asks for. Against Deep v67, six is ahead by +0.031 at mark 1, then by +0.010, +0.013, +0.006, −0.004
  and −0.015 at marks 2–6.
- At mark 6 the two are level. Six against m7 scores 0.496 ± 0.006 on the fresh seed. Both beat Deep v67 by a little
  on the same deals: m7 0.511 ± 0.007, six 0.517 ± 0.007. In tracking, six never reaches m7's mark-6 score (0.534),
  so the catch-up mark is empty.
- The saving is about one mark. Six at mark 1 (0.451 against Deep v67) sits between m7 at mark 1 (0.420) and m7 at
  mark 2 (0.461): roughly 200 updates, about one box hour of the nine. By marks 4–5 the curves meet.

## Decision

E45 is **head start only** by its rule. Starting a new set from the multi-set net saves the first few hundred updates
and costs nothing later, but it is not a lasting advantage and not by itself a reason to maintain a multi-set net. A
new set still needs its own 1,500 or so updates to reach Deep v67, from either start. E46 (E44 on features v2) asks
whether richer card inputs carry more to an unseen set. If its TRK share rises well above E44's 0.36, the race is
worth repeating from the E46 net. If not, new sets start from MagicLP-7 as before, or from the multi-set net when one
exists anyway.
