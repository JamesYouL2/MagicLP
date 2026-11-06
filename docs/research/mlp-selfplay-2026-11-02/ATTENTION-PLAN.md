# E6: attention over objects for the standalone MLP bot

**Original proposal.** The reviewed execution contract is
[`ATTENTION-REVIEW.md`](ATTENTION-REVIEW.md); its controls, scope and decision
rules supersede the proposed gates below.

2026-11-05. Research only. Nothing here is seated, and nothing goes under
`src-tauri/sim/src/policy/`. This plan follows [`DESIGN.md`](DESIGN.md) and
[`ppo-validation/RESULT.md`](ppo-validation/RESULT.md). Every comparison uses
their measurement protocol unchanged.

## Question

The shipped architecture embeds each object in isolation, pools by zone and
reads the source and target objects' own rows in the action head. Does letting
objects attend to each other before pooling raise the ceiling the policy
reaches against frozen Deep v18? The test runs at the compute E5 r4 already
pays per decision.

The question has two parts, and they are answered in order:

1. **Imitation.** At equal data, does an attention net fit Deep better than w4
   does? Does the gain land on the decisions where the clone is weakest, and
   does it carry into paired play?
2. **RL.** Does PPO from an attention net end higher than PPO from r4 at the
   same 5M-decision budget?

Only part 2 bears on beating Deep. Part 1 decides whether part 2 is worth its
cost.

## Where we are

| Net | Data | vs Deep v18 | vs quick | Forward per call |
|---|---|---:|---:|---:|
| E5 r4 (w4, imitation + DAgger) | about 600k games | 0.456 | 0.671 | 183 µs |
| PPO from r4, 5M decisions, seed 31 | | 0.514 / 0.518 | 0.704 / 0.711 | 183 µs |
| PPO from r4, 5M decisions, seed 47 | | 0.505 / 0.509 | 0.698 / 0.705 | 183 µs |

The PPO rows are curated10 blocks of four late snapshots, evaluation seeds
730000000 / 740000000. PPO beats r4 on every block. It beats Deep robustly on
seed 31 only: seed 47's curated10 intervals include 0.5.

The evidence on attention so far is torch-only, from one training seed on the
200k Deep corpus (the sweep):

| Net | Holdout ce | Change in ce | Holdout acc | vs Deep |
|---|---:|---:|---:|---:|
| base | 0.441 | | 0.864 | 0.401 |
| `attn1` (one block, width 32) | 0.416 | −0.025 vs base | 0.873 | not playable |
| `w2` | 0.387 | | 0.886 | 0.418 / 0.436 (two seeds) |
| `attn1w2` (one block, width 64) | 0.369 | −0.018 vs w2 | | not playable |
| `w4` | 0.358 | | 0.894 | 0.439 |

Two readings follow:

- **The attention gain shrinks as width grows** (−0.025 at base, −0.018 at
  w2), and `attn1w2` still sits behind w4 on holdout loss. Across the sweep,
  holdout ce and score move together at about −0.45 score per unit of ce
  (base to w4: −0.083 ce, +0.038 score). By that rule `attn1w2` would score
  about w4's level. That is a prediction, not a measurement, and `ep12`
  lowered ce without raising the score.
- **The clone is weakest where objects interact.** Of the base clone's
  holdout cross entropy, Cast is 27% (acc 0.78), Activate 16% (acc 0.63) and
  AddBlock 8% (acc 0.67). Which target to hit and which attacker to block are
  questions about one object relative to the others. A pooled board and a row
  embedded in isolation are poor at those. That is where attention should help
  if it helps at all.

## What the two reference systems say

**DeepStruggle** (`~/deepstruggle/research/`) is the measured negative and
the one closest to our setup:

- **P30 C1** (`log/P30_C1_tokens.md`): card and country tokens with two
  pre-norm transformer layers at width 128. They were ahead of every shallow
  run at 200M steps (56% against the paired control) and on 240M SWAs (57%).
  By 400M they were level on SWAs (51.2%, not significant) and behind on
  snapshots, at about 9× the compute per step. In their words: a faster start,
  not a higher level. C1 also gained the most from SWA (+77 Elo against +50 to
  +65), because its snapshots swing more.
- **A18** (P35 item 1, the grown read): token layers grown at identity onto a
  plateaued net were level in every window. Capacity grown onto a saturated
  policy only sharpened it.
- **The from-scratch transformer at scale** (A33, P35 item 1) was paused at
  180M and never finished. Attention to its own plateau is still an open bet
  there. No result says attention cannot win.
- **`--attn-readout`, a single query reading the tokens into the trunk, cost
  67 to 91 Elo.** A readout that ends in one fixed vector is still pooling.
  Keep the sum and max pools. Attention goes before them, not in place of
  them.
- **Pooling is the bottleneck** (`archive/E3_ladder/findings/architecture.md`):
  tokens held about 89% of the per-entity board detail and the trunk held 14%.
  The per-entity residual heads (+181 Elo) routed around it. Our action head
  already reads the source and target rows. Attention makes those rows aware
  of the board before the head reads them, which is the same fix applied one
  layer earlier.
- **Method:** pre-register the stop rule, compare at matched steps, rate SWAs
  of late snapshots, and run a matched-capacity control to separate "more
  parameters" from "attention" (P35 item 2).

**Jaxcalibur** (https://jaxcalibur.github.io/) is the positive case, with the
caveat that its code is not public:

- An 8.5M-parameter non-causal pre-RMSNorm transformer over about 60 tokens:
  the field, the actives, the candidate moves, both teams (unknown opponent
  slots masked), the last 16 events, and matchup tokens injected halfway up.
- **Actions are read from token positions.** Each move token emits its own
  logit or logits, and each team slot emits its switch logit. The action sees
  the whole board through attention, not through a pooled summary.
- Position-based mixture of experts: object positions use different MLP
  weights from move and event positions.
- About 100M self-play games on one H100 in a week. Smaller nets trained
  longer beat bigger nets trained shorter.
- Auxiliary heads: the opponent's hidden set and the opponent's next action.
  The author says the next-action head made the bot "substantially stronger".

Taken together: attention is worth testing here because our clone's errors
are relational, and our net already has the per-entity head that DeepStruggle
found decisive. But DeepStruggle's warning is direct: a gain can be early
learning speed rather than a higher plateau, and attention costs throughput.
The design below holds compute fixed, and it judges at the end of a fixed
budget.

## Arms

All arms keep the shipped encoder (`mlp-enc-v1`, about 31 objects and 4.9
offered actions per call), the sum and max pools, and the factorized action
head. They change one thing each. Costs are per call. MACs are counted from
the shapes. Time is bracketed by the throughput the w2 and w4 nets reached in
`net.rs` (7.9 and 16.8 GMAC/s on the remote box). Measure the Rust port before
trusting either bound.

| Arm | Change from w4 | Params | MACs | Est. forward |
|---|---|---:|---:|---|
| `w4` (E5 r4, control) | none | 1.76M | 3.1M | 183 µs (measured) |
| `w4s2` | w4, training seed 2 | 1.76M | 3.1M | 183 µs |
| **`a1`** | object width 128 → 64, plus one self-attention block (4 heads) after `obj2` | 1.23M | 2.9M | 170–365 µs |
| `a2` | `a1` with two blocks | 1.28M | 4.0M | 240–510 µs |
| `x1` | w4 plus per-action cross-attention: the action's query vector attends over the object rows, and the result is added to `z` through a zero-initialized projection | 1.86M | 4.5M | 265–565 µs |

- **`a1` is the main arm.** It costs about what w4 costs and has fewer
  parameters, so any win cannot come from capacity. Narrowing the object
  width is how it pays for the attention: object width is the costliest
  part of w4 (the 128-wide object MLP alone is about 1.0M MACs).
- **`a2`** asks whether depth in the attention helps when trunk depth did not
  (`d3` added nothing).
- **`x1` is the Jaxcalibur idea in our action head.** Jaxcalibur reads an
  action from its own token position, so the action attends to the board. A
  candidate token per offered action is the full version of that. `x1` is the
  cheap one: no change to the object path. Its zero-initialized projection
  also lets it be grown onto r4 at identity later, though DeepStruggle's A18
  says not to expect much from that.
  Its query is per action, so it is not DeepStruggle's single-query readout.
- **`w4s2` is required.** Seed-to-seed spread at w2 was 0.018 vs Deep, which
  is larger than most gaps this plan cares about. Without a second w4 seed,
  no arm can be called better than w4.

Left out on purpose, each a separate later experiment:

- **The opponent-next-action auxiliary head.** Its labels are free in
  DAgger and in PPO (the opponent seat's chosen action), and Jaxcalibur calls
  it a large gain. It changes the loss, not the architecture, so it gets its
  own arm on whichever net wins here.
- **History tokens.** `mlp-enc-v1` has no history. Adding the last k public
  events is an encoder change (a new encoding version and new shards). Probe
  the trunk for missing revealed-then-hidden information first, as DESIGN.md
  says.
- **Type-specific object MLPs** (Jaxcalibur's position MoE, keyed by our
  zone group). Try it only if `a1` wins.
- **Full transformer over objects and action tokens** at Jaxcalibur's scale.
  At our 70 µs-per-decision engine and CPU actors, a forward pass several
  times the engine cost cuts self-play games/s by the same factor. Revisit
  only with batched GPU inference, which the actor does not have.

## Stage A: imitation, torch only (remote GPU, about a day)

Train every arm on **E5 r4's exact corpus, holdout shard and recipe** (6
epochs, card features, delta decay 1.0, the DAgger shards plus e1 and e4
r1–r3). Then the only difference from r4 is the net. `w4` is r4 itself.
`w4s2` retrains it with `--seed 2`. One learner at a time: r5's NumPy
allocation failure came from host commit, not from bc.py.

Report per arm:

- Holdout ce and accuracy, overall and **per action kind** (Cast, Activate,
  AddBlock, PlayLand, Pass, Pick), with the same breakdown the sweep used for
  the base clone.
- Train–holdout gap.
- Learner wall time per epoch (attention pads to the longest decision in a
  batch, so it may be slower than its MAC count).

**Gate to stage B (decided now):** an attention arm advances if its holdout
ce beats w4's by more than the |w4 − w4s2| ce spread, **and** at least half
its ce gain over w4 comes from Cast, Activate and AddBlock combined. If no
arm passes, record the result and stop. Advance at most two arms. Prefer the
cheaper one at equal ce.

## Stage B: Rust port and imitation verdicts

Port only the arms that passed.

1. **`net.rs`.** Add LayerNorm, multi-head self-attention (`in_proj` as one
   3d × d matrix, `out_proj`) and the 2× feed-forward to `Net::forward`, using
   the existing 8-accumulator `dot`. For `x1`, add the per-action query, its
   softmax over the call's objects, and the zero-init projection. The weight
   file stays name-keyed. Lift `save_weights`'s refusal for attention nets.
   Keep loading default nets unchanged, and confirm it with the existing
   checks.
2. **Parity** (`check_actor.py`, HOB and FRA): value and logits within 1e-5
   of torch, stored log-prob equals log-softmax, blocks byte-identical at 1 vs
   3 workers, zero chosen-outside-set, forced-recorded or invalid. Add one
   decision with zero objects and one with the most objects seen, because the
   padding path is where torch and Rust can differ.
3. **Cost.** Forward µs per call and self-play games/s per core beside a w4
   run on the same box, so load affects both alike. Engine time swung 2.5×
   with load last time, so report the forward pass on its own.
4. **Verdicts.** The PPO-validation protocol: greedy, 1,000 paired deals per
   evaluation seed, curated10 (730000000 / 740000000) and the training32 pod
   (750000000 / 760000000), against frozen Deep v18 and quick v10, plus
   head-to-head against r4 on the same deals. Train a second seed of each
   advancing arm before any claim.

Stage B tells whether a lower ce becomes play. Its result is reported either
way. **It does not decide stage C on its own.** DeepStruggle's C1 shows that a
net can lead early and still end level. A stage B tie is no reason to skip
stage C if the arm is cheap enough to train.

**Gate to stage C:** the arm's paired score against r4 is not below 0.5 by
more than 2 SE on either pod, and its self-play games/s is at least 0.6× w4's.
At that floor, 5M decisions take at most 1.7× r4's PPO wall time.

## Stage C: PPO from the attention net (the real test)

Run the PPO comparison exactly as `remote/ppo_compare.py` ran it from r4, with
the stage B arm (its first-seed imitation net) as `--init` and anchor: eta
0.1, adaptive KL target 0.01, max lr 3e-4, 100 games per update, a 30% Deep
gauntlet, FRA static features, training seeds 31 and 47, **5M recorded
decisions each**, snapshots every 25 updates, and the last three earlier
snapshots plus the final one evaluated without selection.

Evaluate on both pods, both evaluation seeds:

- Attention-PPO against Deep v18, quick v10 and r4.
- **Attention-PPO against r4-PPO directly** (the matching training seed's
  final four snapshots, same deals). Never compare ratings from separate
  tournaments.
- The SWA of the four late snapshots, for both lines. DeepStruggle's C1
  gained more from averaging than its control did.

**Decision rule (decided now, before launch):**

- **Adopt** attention as the line's architecture if attention-PPO beats r4-PPO
  head to head with a lower 95% bound above 0.5 on both pods for both training
  seeds, **or** it clears Deep (lower bound above 0.5) on all eight
  pod × training seed × evaluation seed blocks where r4-PPO cleared only six.
- **Level** (head to head within 2 SE of 0.5 on one or more pods): keep w4.
  Record the wall-time cost. If wall time per 5M decisions was within 1.2× of
  r4-PPO's, one 15M-decision extension of both lines is justified, because
  DeepStruggle's lesson cuts both ways: a level read before the plateau settles
  nothing. Otherwise stop.
- **Behind:** stop. Record it as agreeing with P30 C1.

Report trained decisions, wall time and games/s beside every score. The
budget is decisions, but attention's cost per decision is the price of the
result.

## What this does not settle

- **Deep v19.** Main now seats `deep-format-v19`. All comparisons here stay on
  frozen v18 so they line up with r4 and the PPO results. A v19 panel can be
  added as description at stage C. It is not a gate.
- **Two formats.** Every pod here is FRA. The stage 3 gate in DESIGN.md needs
  two pods in the sense of two formats. That waits on the shared card
  vocabulary (RESULT.md, "Card vocabulary"), which is independent of this
  experiment and can be built alongside it.
- **The training32 pod was seen in training.** It measures another deck mix,
  not held-out generalization.

## Cost and order

| Stage | Where | Rough cost |
|---|---|---|
| A: five imitation trainings (`w4s2`, `a1`, `a2`, `x1`; `w4` is r4) | remote GPU, one learner at a time | 4 × 2.5–4 h (r5's w4 took about 2.7 h; attention padding may add more) |
| B: Rust port, parity, cost | local, `cargo clippy -p decklogic-sim --example mlp_actor` | about a day of work |
| B: verdicts, two arms × two seeds × two pods | remote | the same scale as the PPO validation |
| C: two 5M-decision PPO runs plus validation | remote | about the r4 PPO comparison's wall time × the measured slowdown |

Local builds follow `CLAUDE.local.md`: one package, `-j` at most 3, no
`--workspace` and no `sim-bench` profile. Training stays on the remote box.
Driver scripts go in `ml/mlp_selfplay/remote/` beside `ppo_compare.py`, with
pinned source hashes and resumable stages, and the launching ssh session stays
open.
