# E41: sequence search: whole-turn plans among msearch's candidates (pilot)

Simulator d5cfce40a (sim-engine-v431), actor built from this branch. Net MagicLP-7 (`magiclp/magiclp-7.bin`, sha256 c5480a0588bb…) throughout. Heldout-64 (sha256 8354652a…), mirrored deals, format-pool-v1 knowledge. Fresh seed 1,411,000,000. Run locally on 5 workers while E40 held the box.

## Verdict

**No gain, so no box run.** Planning whole turns and adding the plans to msearch's candidates does not beat plain msearch. On 80 pairs against raw MagicLP-7, the best variant is level with msearch at more than twice its search time, and following picked plans without re-searching is slightly worse.

| arm (all vs raw MagicLP-7, 80 pairs) | score | paired vs msearch | search s/game |
|---|---|---|---|
| msearch 6:8:16:1:0.99 | 0.688 ± 0.031 | | 10.4 |
| mseq all:p:**f**:4:8:8 (follow plans) | 0.656 ± 0.030 | −0.031 ± 0.029 | 13.6 |
| mseq all:p:**r**:4:8:8 (re-search every decision) | 0.694 ± 0.034 | +0.006 ± 0.026 | 25.3 |
| mseq all:p:**fc**:4:8:8 (follow, common horizon) | 0.662 ± 0.033 | −0.025 ± 0.028 | 26.8 |
| mseq all:p:**rc**:4:8:8 (re-search, common horizon) | 0.691 ± 0.031 | +0.003 ± 0.023 | 23.0 |

All mseq arms keep msearch's six single-action candidates and its rule (6:8:16:1:0.99), adding up to four plans each. No errors and no refused searches. Paired SEs of about 0.025 mean a real gain of +0.05 would have shown at 2 SE. Times are from a laptop under WSL and are noisy: `fc` should cost less than `r`, not more. The ordering msearch < follow < re-search holds in both pairs of runs, though.

The 20-pair pilot before it ([matches.txt](matches.txt)) is description only:
- combat-only plans played every one of the 20 pairs exactly as msearch did;
- main-phase plans scored −0.050 ± 0.034 and value-ranked plans −0.062 ± 0.044;
- msearch with ten single candidates, the compute control, scored −0.013 ± 0.038.

The rule planned for the 400-pair box run was: mseq beats msearch with ten candidates by more than 2 paired SEs, at no more than 2× msearch's search time. The pilot gives no reason to spend the box on it.

## The question

msearch ([search.rs](../../../src-tauri/sim/examples/mlp_actor/search.rs)) searches one decision at a time:
- it compares the net's top actions by paired rollouts;
- after the candidate, the net plays greedily.

DeckLogic offers attacks one creature at a time (`AddAttacker`, then `DoneAttacking`), and blocks the same way. So msearch never compares whole attack configurations or main-phase lines, such as land-then-cast against cast-then-land, or holding an activation until after combat. Clairo (Catan) plans whole turns and reports about 65% over its bare network. Do whole-turn plans add to MagicLP's search?

## What was built

[plan.rs](../../../src-tauri/sim/examples/mlp_actor/plan.rs) and the plan path in search.rs, as the side `mseq:SCOPE:RANK:FOLLOW:P:D:B:K:W:H:Z:G:<weights>`, or `searchplay --plan SCOPE:RANK:FOLLOW:P:D:B`.

**Beam.**
- It runs at each searched decision, in the search's first honest world.
- It goes over the seat's own decisions to the end of a chunk of the turn:
  - `all`: to the end of the turn;
  - `combat`: the attack or block declaration;
  - `main`: up to a combat declaration;
  - at most D own decisions in every scope.
- Forced decisions are applied as they come; the opponent plays the net's argmax in that world.
- At each own decision it keeps the argmax and, where the net is unsure (top probability below the gate), every action with probability ≥ 0.02. The B most probable partial plans go on.

**Candidates.**
- Plans that differ from the net only at the first decision are dropped, since msearch already has them as single actions.
- Up to P of the rest are added, ranked by log-probability (`p`) or by the net's value where the plan ends (`v`).

**Rollouts.**
- A plan's actions are played while they are offered that turn, then the net takes over.
- The horizon of 16 choices counts from the plan's end; with `c`, it counts from the searched decision for every candidate, the plan's own moves included.
- Pairing and the switch rule are msearch's.

**When a plan wins.**
- `f`: the seat plays its later actions without searching while they are offered on the same turn.
- `r`: the seat plays only the first action and searches afresh at the next decision.

**Checks.**
- Plain msearch is unchanged: the same three pairs give identical games and identical search counters with main's actor and this branch's, checked after each change.
- Logged plans read as real turns ([searchplay](#reproducing)):
  - play a land, then cast, then attack with both, against the cast-first order;
  - the same removal spell on different targets;
  - an activation held until after combat.

## Reading

**What the plans did.**
- In `f`, 556 of 3,306 searches picked a plan, and 2,027 decisions were then played from plans without searching.
- 157 picked plans were dropped early: their next action wasn't offered, or the turn changed.
- 26% of plan rollouts went off-plan: in that world, the next planned action wasn't offered.

**Following loses a little, re-searching costs a lot for nothing.**
- `f` is −0.03 with either horizon, about 1 SE each time. Plans are built in one sampled world, and the opponent's replies in that world depend on a hand it doesn't really hold. Executing them blindly replaces searches that would have helped.
- `r` keeps every search, so it ends up being msearch plus a bigger candidate set. It matches msearch at 2.2–2.4× the time.

**Combat isn't where the net loses.** With combat-only plans, only 280 of 1,186 searches planned and 27 picked a plan. All 20 pilot pairs had the same outcome as msearch. msearch, deciding one creature at a time with greedy completion, already covers what combat plans would find. That differs from Forge's combat search (+0.043 over Forge's own AI), but Forge's baseline attacker is a heuristic, not this net.

**What it means.** Like E32's afterstate probe and E34's belief, this says msearch's gain is local. It comes from correcting single decisions where the net is unsure, with greedy rollouts to measure them. The net's own multi-step lines within a turn aren't where it is losing games against itself. Clairo's planning helped a network that had no rollout search; here, msearch already takes most of what planning could add. Keep `msearch:6:8:16:1:0.99`.

Not tried, and a larger change:
- modelling the opponent's reply (a minimum over its top responses, as Clairo does) instead of the net's argmax in one world;
- building plans across all W worlds instead of the first.

Both target the weakness that following exposed, but nothing here suggests the ceiling is worth it.

## Reproducing

- `cargo build --release` on this branch.
- [scripts/pilot.sh](scripts/pilot.sh) `PACK DECKS NET ACTOR` runs every match here, about 1.5 h on 5 workers, and prints the paired table with [scripts/pair.py](scripts/pair.py). The 20-pair pilot ran before the FOLLOW field existed; its plan arms are the `f` specs.
- `mlp_actor searchplay --net magiclp-7.bin --spec 6:8:16:1:0.99 --plan all:p:f:4:8:8 …` logs each search's plans (`plans`: length, log-probability, value, first action, the actions themselves).
