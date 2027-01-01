//! `msearch`: decision-time search around the net, for E29 (research only).
//!
//! At a decision where the net is unsure (its top probability is below `gate`), the
//! seat compares its `k` most probable actions by paired rollouts:
//!
//! * **Honest worlds.** The real game is first masked for the acting seat
//!   ([`SeatGame::mask_knowing`] under the seat's knowledge basis), so nothing below
//!   reads the truth. Each of `worlds` worlds is sampled from the masked position
//!   under the same basis; when the basis cannot fill the position, the masked
//!   world itself is used with both libraries reshuffled (pinned cards keep their
//!   places) and a fresh game RNG.
//! * **Paired.** Every candidate is played in every world, so a candidate's lead over
//!   the net's own pick is measured world by world.
//! * **Rollouts.** After the candidate, the net plays both seats greedily (as it does
//!   in evaluation) to the end of the game, or for `horizon` further choice decisions
//!   and then takes the net's value at that decision (from the acting seat's side).
//! * **Switch rule.** The seat plays the candidate with the largest mean paired lead
//!   over the net's argmax only if that lead is positive and at least `z` standard
//!   errors; otherwise it plays the argmax.
//!
//! * **Plans (E41).** With a plan spec (`plan.rs`), the candidates also include up
//!   to `plans` multi-step plans: lists of the seat's own actions over the rest of
//!   a chunk of the turn, found by a beam in the first world. In each rollout a
//!   plan's actions are played while they are offered (that turn), then the net
//!   takes over; the horizon counts from the plan's end. When the switch rule picks
//!   a plan, the seat plays its first action and (with `follow`) the plan's later
//!   actions without searching while they are offered on the same turn.
//!
//! Every searched decision can be logged (candidates, their probabilities, the
//! per-world values, the net's value right after each candidate in each world (`v1`)
//! and the pick) for expert-iteration training (`searchplay`).

use super::belief::{self, Belief};
use super::net::Forward;
use super::plan::{self, PlanSpec};
use super::{noise, Net, Rng, Shared};
use decklogic_sim::action::{Action, ActionSet, Decision, Outcome};
use decklogic_sim::hypothetical::{
    sample_world_with, BasisAccounting, HiddenWorld, KnowledgeBasis, Position, SeatGame,
};
use decklogic_sim::ids::Seat;
use decklogic_sim::run::game::Game;

/// A rollout longer than this many decisions is scored as a draw.
const ROLLOUT_CAP: u32 = 4000;

/// Where the search's worlds come from. Only `Honest` is fair play; the oracle
/// modes read the true hidden state and exist to measure what that information is
/// worth to the search (E30).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WorldMode {
    /// Sampled from the seat's masked position (the default).
    Honest,
    /// The true hands and other hidden cards, with both libraries reshuffled
    /// (pinned cards keep their places) and a fresh game RNG in each world.
    OracleHand,
    /// The true hidden state, library order and game RNG included: every world is
    /// the real future, so rollouts are exact replays of the actual game.
    OracleFull,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SearchSpec {
    pub k: usize,
    pub worlds: usize,
    /// Choice decisions to play after the candidate before taking the net's value;
    /// 0 plays to the end.
    pub horizon: u32,
    pub z: f64,
    /// Search only when the net's top probability is below this.
    pub gate: f64,
    pub mode: WorldMode,
    /// E34: with a belief, draw this many honest worlds per world searched and keep
    /// `worlds` of them by the belief's score (1: no belief, every draw is kept).
    pub proposals: usize,
    /// E41: multi-step plans among the candidates.
    pub plan: Option<PlanSpec>,
}

impl SearchSpec {
    /// `K:W:H:Z:G`, e.g. `4:16:0:2:0.9`.
    pub fn parse(text: &str) -> Result<SearchSpec, String> {
        let parts: Vec<&str> = text.split(':').collect();
        if parts.len() != 5 {
            return Err(format!("search spec {text}: want K:W:H:Z:G"));
        }
        let bad = |what: &str| format!("search spec {text}: bad {what}");
        let spec = SearchSpec {
            k: parts[0].parse().map_err(|_| bad("K"))?,
            worlds: parts[1].parse().map_err(|_| bad("W"))?,
            horizon: parts[2].parse().map_err(|_| bad("H"))?,
            z: parts[3].parse().map_err(|_| bad("Z"))?,
            gate: parts[4].parse().map_err(|_| bad("G"))?,
            mode: WorldMode::Honest,
            proposals: 1,
            plan: None,
        };
        if spec.k < 2 || spec.worlds < 2 {
            return Err(format!("search spec {text}: K and W must be at least 2"));
        }
        Ok(spec)
    }

    pub fn label(&self) -> String {
        let mode = match self.mode {
            WorldMode::Honest if self.proposals > 1 => format!("belief-{}:", self.proposals),
            WorldMode::Honest => String::new(),
            WorldMode::OracleHand => "oracle-hand:".into(),
            WorldMode::OracleFull => "oracle-full:".into(),
        };
        let plan = match &self.plan {
            Some(p) => format!("seq:{}:", p.label()),
            None => String::new(),
        };
        format!(
            "{mode}{plan}{}:{}:{}:{}:{}",
            self.k, self.worlds, self.horizon, self.z, self.gate
        )
    }
}

pub(super) struct SearchSeat<'a> {
    pub net: &'a Net,
    /// E34: scores honest worlds' opponent hands (`spec.proposals` draws per world).
    pub belief: Option<&'a Belief>,
    pub spec: SearchSpec,
    pub basis: Option<KnowledgeBasis>,
    pub seed: u64,
    /// Record every decision with more than one action (`searchplay`).
    pub record: bool,
    /// Unsearched decisions: argmax, or a sample at `temperature`.
    pub greedy: bool,
    pub temperature: f32,
    /// E33 teaching seat: the search runs (and is logged) where the gate lets it, but
    /// the seat plays as if it had not: its unsearched choice. Self-play stays on the
    /// net's own policy (PPO's), and the log carries the search's values as a target.
    pub teach: bool,
    /// E41: the rest of a plan the search picked, played while it is offered.
    pub follow: Option<Following>,
}

/// The rest of a picked plan.
pub(super) struct Following {
    actions: Vec<Action>,
    next: usize,
    turn: u32,
}

#[derive(Default, Clone, Copy, Debug, serde::Serialize)]
pub(super) struct SearchStats {
    /// Decisions with more than one action that reached the seat.
    pub decisions: u64,
    /// Decisions under the gate, where the search ran.
    pub searched: u64,
    /// Searched decisions where the search overrode the net's argmax.
    pub switched: u64,
    pub rollouts: u64,
    /// Rollout decisions (forced ones included).
    pub rollout_decisions: u64,
    /// Rollouts that ended in a terminal state (the rest stopped at the horizon).
    pub terminal: u64,
    /// Rollouts stopped by the length cap.
    pub capped: u64,
    /// Worlds drawn by the reshuffle fallback because the basis refused.
    pub fallback_worlds: u64,
    /// Searches abandoned (masking, capture, re-offer or apply refused); the net's
    /// argmax was played.
    pub refused: u64,
    /// Wall-clock nanoseconds inside the search.
    pub ns: u64,
    /// Of `ns`: net forward passes in rollouts.
    pub forward_ns: u64,
    /// Of `ns`: views and encoding in rollouts.
    pub encode_ns: u64,
    /// Of `ns`: the engine in rollouts (next decision and apply).
    pub engine_ns: u64,
    /// Of `ns`: drawing worlds and setting up each rollout's game.
    pub setup_ns: u64,
    /// Net forward passes in rollouts.
    pub forwards: u64,
    /// Batched forward calls in rollouts (each scores several positions).
    pub batches: u64,
    /// E41: searches that planned (the scope allowed it).
    pub planned: u64,
    /// Plans added to searches as candidates.
    pub plan_cands: u64,
    /// Searches whose pick was a plan.
    pub plan_picks: u64,
    /// Decisions played from a picked plan without searching.
    pub followed: u64,
    /// Picked plans dropped before their end (not offered, or the turn changed).
    pub dropped: u64,
    /// Rollouts whose plan stopped early (its next action not offered that turn).
    pub diverged: u64,
    /// Beam nodes expanded and the net calls the beam made.
    pub plan_nodes: u64,
    pub plan_forwards: u64,
    /// Of `ns`: the beam.
    pub plan_ns: u64,
}

impl SearchStats {
    pub fn add(&mut self, o: &SearchStats) {
        self.decisions += o.decisions;
        self.searched += o.searched;
        self.switched += o.switched;
        self.rollouts += o.rollouts;
        self.rollout_decisions += o.rollout_decisions;
        self.terminal += o.terminal;
        self.capped += o.capped;
        self.fallback_worlds += o.fallback_worlds;
        self.refused += o.refused;
        self.ns += o.ns;
        self.forward_ns += o.forward_ns;
        self.encode_ns += o.encode_ns;
        self.engine_ns += o.engine_ns;
        self.setup_ns += o.setup_ns;
        self.forwards += o.forwards;
        self.batches += o.batches;
        self.planned += o.planned;
        self.plan_cands += o.plan_cands;
        self.plan_picks += o.plan_picks;
        self.followed += o.followed;
        self.dropped += o.dropped;
        self.diverged += o.diverged;
        self.plan_nodes += o.plan_nodes;
        self.plan_forwards += o.plan_forwards;
        self.plan_ns += o.plan_ns;
    }
}

/// What the seat plays, and the record of the search if one ran.
pub(super) struct Pick {
    pub index: usize,
    pub searched: bool,
    /// The search's pick differs from the net's argmax (in a teaching seat, the search
    /// would have switched; the seat still plays `index`).
    pub switched: bool,
    /// The log-probability of `index` at the seat's temperature, when it was sampled.
    pub logp: Option<f32>,
    pub detail: Option<serde_json::Value>,
}

pub(super) fn softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let w: Vec<f64> = logits.iter().map(|l| f64::from(l - max).exp()).collect();
    let total: f64 = w.iter().sum();
    w.into_iter().map(|x| x / total).collect()
}

fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = i;
        }
    }
    best
}

fn mix(a: u64, b: u64) -> u64 {
    let mut rng = Rng(a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    rng.next()
}

/// One rollout in progress.
struct Roll<'g> {
    game: Game<'g>,
    choices: u32,
    steps: u32,
    result: Option<f64>,
    /// The net's value (acting seat's side) at the rollout's first choice: the
    /// candidate's afterstate value. The result itself if the game ends first.
    first: Option<f64>,
    /// The rest of the candidate's plan (empty for a single action), the next
    /// action's index in it, and the turn the plan is for.
    plan: Vec<Action>,
    pos: usize,
    turn: u32,
}

fn score(outcome: Outcome, acting: Seat) -> f64 {
    match outcome {
        Outcome::Win { seat } => f64::from(u8::from(seat == acting)),
        Outcome::Draw | Outcome::Capped { .. } => 0.5,
    }
}

/// The acting seat's result from each of `games` (already past the candidate's
/// first action; the rest of its plan alongside), the net greedy in both seats
/// once the plan is done, and the net's value at each rollout's first choice. The rollouts run in lockstep: each is played on alone
/// through forced decisions to its next choice, then every rollout waiting on the
/// net is scored in one batched forward pass. Each rollout's moves and result are
/// what it would get alone.
#[allow(clippy::too_many_arguments)]
fn rollouts<'g>(
    shared: &Shared<'_>,
    net: &Net,
    games: Vec<(Game<'g>, Vec<Action>)>,
    acting: Seat,
    horizon: u32,
    common: bool,
    stats: &mut SearchStats,
) -> Vec<(f64, f64)> {
    stats.rollouts += games.len() as u64;
    let mut rolls: Vec<Roll<'g>> = games
        .into_iter()
        .map(|(game, plan)| Roll {
            turn: game.turn(),
            game,
            choices: 0,
            steps: 0,
            result: None,
            first: None,
            plan,
            pos: 0,
        })
        .collect();
    loop {
        let mut waiting = Vec::new();
        let mut encs = Vec::new();
        let mut offers = Vec::new();
        for (i, r) in rolls.iter_mut().enumerate() {
            while r.result.is_none() {
                if r.steps >= ROLLOUT_CAP {
                    stats.capped += 1;
                    r.result = Some(0.5);
                    break;
                }
                r.steps += 1;
                stats.rollout_decisions += 1;
                let t0 = std::time::Instant::now();
                let decision = r.game.next_decision();
                stats.engine_ns += t0.elapsed().as_nanos() as u64;
                match decision {
                    Decision::Over(outcome) => {
                        stats.terminal += 1;
                        r.result = Some(score(outcome, acting));
                    }
                    Decision::Choose(actions) if actions.actions.len() == 1 => {
                        let t3 = std::time::Instant::now();
                        let applied = r.game.apply(actions.actions[0].clone());
                        stats.engine_ns += t3.elapsed().as_nanos() as u64;
                        if applied.is_err() {
                            stats.terminal += 1;
                            r.result = Some(0.5);
                        }
                    }
                    Decision::Choose(actions) => {
                        let horizon_reached = common && horizon > 0 && r.choices >= horizon;
                        if r.pos < r.plan.len() && actions.seat() == acting && !horizon_reached {
                            let offered = if r.game.turn() == r.turn {
                                actions.actions.iter().position(|a| *a == r.plan[r.pos])
                            } else {
                                None
                            };
                            if let Some(index) = offered {
                                r.pos += 1;
                                r.choices += u32::from(common);
                                let t3 = std::time::Instant::now();
                                let applied = r.game.apply(actions.actions[index].clone());
                                stats.engine_ns += t3.elapsed().as_nanos() as u64;
                                if applied.is_err() {
                                    stats.terminal += 1;
                                    r.result = Some(0.5);
                                }
                                continue;
                            }
                            stats.diverged += 1;
                            r.pos = r.plan.len();
                        }
                        if horizon_reached {
                            r.pos = r.plan.len();
                        }
                        let t1 = std::time::Instant::now();
                        let view = r.game.policy_value_view(actions.seat());
                        encs.push(super::encode::encode(shared.vocab, &view, &actions, &r.game.state().declared_blocks));
                        stats.encode_ns += t1.elapsed().as_nanos() as u64;
                        waiting.push(i);
                        offers.push(actions);
                        break;
                    }
                }
            }
        }
        if waiting.is_empty() {
            break;
        }
        let t2 = std::time::Instant::now();
        let outs = net.forward_batch(&encs);
        stats.forward_ns += t2.elapsed().as_nanos() as u64;
        stats.forwards += outs.len() as u64;
        stats.batches += 1;
        for ((i, out), actions) in waiting.into_iter().zip(outs).zip(offers) {
            let r = &mut rolls[i];
            let v = f64::from(out.value);
            let v = if actions.seat() == acting { v } else { 1.0 - v };
            if r.first.is_none() {
                r.first = Some(v);
            }
            // The horizon counts from the plan's end, or with `common` from the start.
            let live = r.pos < r.plan.len() && r.game.turn() == r.turn;
            if !live {
                r.pos = r.plan.len();
            }
            if common || !live {
                if horizon > 0 && r.choices >= horizon {
                    r.result = Some(v);
                    continue;
                }
                r.choices += 1;
            }
            let index = argmax(&softmax(&out.logits));
            let t3 = std::time::Instant::now();
            let applied = r.game.apply(actions.actions[index].clone());
            stats.engine_ns += t3.elapsed().as_nanos() as u64;
            if applied.is_err() {
                stats.terminal += 1;
                r.result = Some(0.5);
            }
        }
    }
    rolls
        .into_iter()
        .map(|r| {
            let result = r.result.unwrap_or(0.5);
            (result, r.first.unwrap_or(result))
        })
        .collect()
}

fn mean_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (mean, (var / n).sqrt())
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// One world for `position`: sampled under the basis when it can fill the
/// position, else the masked world reshuffled. `None` only when neither works.
pub(super) fn world_for(
    position: &Position,
    masked: &Game<'_>,
    seat: Seat,
    basis: Option<&KnowledgeBasis>,
    seed: u64,
    stats: &mut SearchStats,
) -> HiddenWorld {
    if let Some(basis) = basis {
        for accounting in [
            BasisAccounting::NonTokenNonCopyV1,
            BasisAccounting::NonTokenV1,
        ] {
            if let Ok(world) = sample_world_with(position, basis, accounting, seed) {
                return world;
            }
        }
    }
    stats.fallback_worlds += 1;
    let base = HiddenWorld::true_of(masked.state(), seat);
    noise::reshuffled(&base, position, &mut Rng(seed))
}

/// The seat's choice at `actions`, given the net's output there. `ordinal` is the
/// decision's index in the game (it seeds the worlds).
#[allow(clippy::too_many_arguments)]
pub(super) fn decide(
    shared: &Shared<'_>,
    s: &mut SearchSeat<'_>,
    game: &Game<'_>,
    actions: &ActionSet,
    out: &Forward,
    ordinal: u64,
    rng: &mut Rng,
    stats: &mut SearchStats,
) -> Pick {
    stats.decisions += 1;
    if let Some(mut f) = s.follow.take() {
        let offered = (game.turn() == f.turn)
            .then(|| actions.actions.iter().position(|a| *a == f.actions[f.next]))
            .flatten();
        match offered {
            Some(index) => {
                stats.followed += 1;
                f.next += 1;
                if f.next < f.actions.len() {
                    s.follow = Some(f);
                }
                return Pick {
                    index,
                    searched: false,
                    switched: false,
                    logp: None,
                    detail: None,
                };
            }
            None => stats.dropped += 1,
        }
    }
    let probs = softmax(&out.logits);
    let top = argmax(&probs);
    let unsearched = |rng: &mut Rng| {
        if s.greedy {
            (top, None)
        } else {
            let (index, logp) = super::choose(&out.logits, false, s.temperature, rng);
            (index, Some(logp))
        }
    };
    if probs[top] >= s.spec.gate {
        let (index, logp) = unsearched(rng);
        return Pick {
            index,
            searched: false,
            switched: false,
            logp,
            detail: None,
        };
    }
    let started = std::time::Instant::now();
    let result = search(shared, s, game, actions, out, &probs, top, ordinal, stats);
    stats.ns += started.elapsed().as_nanos() as u64;
    match result {
        Ok((pick, rest, detail)) => {
            stats.searched += 1;
            stats.switched += u64::from(pick != top);
            if let Some(rest) = rest {
                stats.plan_picks += 1;
                let follow = s.spec.plan.is_some_and(|p| p.follow);
                if follow && !s.teach && !rest.is_empty() {
                    s.follow = Some(Following {
                        actions: rest,
                        next: 0,
                        turn: game.turn(),
                    });
                }
            }
            let (index, logp) = if s.teach {
                unsearched(rng)
            } else {
                (pick, None)
            };
            Pick {
                index,
                searched: true,
                switched: pick != top,
                logp,
                detail: Some(detail),
            }
        }
        Err(_) => {
            stats.refused += 1;
            let (index, logp) = if s.teach {
                unsearched(rng)
            } else {
                (top, None)
            };
            Pick {
                index,
                searched: false,
                switched: false,
                logp,
                detail: None,
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn search(
    shared: &Shared<'_>,
    s: &SearchSeat<'_>,
    game: &Game<'_>,
    actions: &ActionSet,
    out: &Forward,
    probs: &[f64],
    top: usize,
    ordinal: u64,
    stats: &mut SearchStats,
) -> Result<(usize, Option<Vec<Action>>, serde_json::Value), String> {
    let seat = actions.seat();
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]).then(a.cmp(b)));
    let cand: Vec<usize> = order.into_iter().take(s.spec.k).collect();
    debug_assert_eq!(cand[0], top);
    // Honest: the seat's masked game. Oracle modes: the real game and its truth.
    let (masked, truth) = match s.spec.mode {
        WorldMode::Honest => (
            Some(SeatGame::mask_knowing(game, seat, s.basis.as_ref()).map_err(|e| e.to_string())?),
            None,
        ),
        WorldMode::OracleHand | WorldMode::OracleFull => {
            (None, Some(HiddenWorld::true_of(game.state(), seat)))
        }
    };
    let position = match &masked {
        Some(m) => Position::capture(m.state(), seat),
        None => Position::capture(game.state(), seat),
    }
    .map_err(|e| format!("{e:?}"))?;
    let decision_seed = mix(s.seed, ordinal);
    // Every candidate in every world, rolled out together; values[w][c] is the
    // acting seat's result for candidate c in world w.
    let mut games = Vec::with_capacity(s.spec.worlds * cand.len());
    let fallback_before = stats.fallback_worlds;
    let ts = std::time::Instant::now();
    let mut worlds = Vec::with_capacity(s.spec.worlds);
    let mut kept_scores = Vec::new();
    match (&masked, s.belief) {
        // E34: draw `proposals` honest worlds per world and keep `worlds` of them,
        // in proportion to exp(the belief's score of the opponent's hand).
        (Some(m), Some(b)) if s.spec.proposals > 1 => {
            let drawn: Vec<HiddenWorld> = (0..s.spec.worlds * s.spec.proposals)
                .map(|w| {
                    world_for(
                        &position,
                        m,
                        seat,
                        s.basis.as_ref(),
                        mix(decision_seed, w as u64),
                        stats,
                    )
                })
                .collect();
            let view = game.policy_value_view(seat);
            let enc = super::encode::encode(shared.vocab, &view, actions, &game.state().declared_blocks);
            let query = b.query(&s.net.trunk(&enc));
            let known = belief::identities(m.state());
            let scores: Vec<f64> = drawn
                .iter()
                .map(|w| b.score(&query, &belief::hand_of(w, &known, shared.vocab)))
                .collect();
            let keep = belief::select(
                &scores,
                s.spec.worlds,
                &mut Rng(mix(decision_seed, 0xBE11_EF00)),
            );
            kept_scores = keep.iter().map(|&i| round3(scores[i])).collect();
            let mut drawn: Vec<Option<HiddenWorld>> = drawn.into_iter().map(Some).collect();
            worlds.extend(keep.into_iter().filter_map(|i| drawn[i].take()));
        }
        _ => {
            for w in 0..s.spec.worlds {
                let world_seed = mix(decision_seed, w as u64);
                worlds.push(match (&masked, &truth, s.spec.mode) {
                    (Some(m), _, _) => {
                        world_for(&position, m, seat, s.basis.as_ref(), world_seed, stats)
                    }
                    (None, Some(t), WorldMode::OracleFull) => t.clone(),
                    (None, Some(t), _) => noise::reshuffled(t, &position, &mut Rng(world_seed)),
                    (None, None, _) => return Err("no world source".into()),
                });
            }
        }
    }
    stats.setup_ns += ts.elapsed().as_nanos() as u64;
    // E41: plans from a beam in the first world, after the single actions. Each
    // candidate is its first action's index and the rest of its plan.
    let mut cands: Vec<(usize, Vec<Action>)> = cand.iter().map(|&c| (c, Vec::new())).collect();
    let mut plans = Vec::new();
    if let Some(spec) = s.spec.plan.filter(|p| p.plans_at(actions)) {
        let tp = std::time::Instant::now();
        stats.planned += 1;
        let mut g = Game::at_position(shared.engine, &position, &worlds[0])
            .map_err(|e| format!("at_position: {e:?}"))?;
        match g.next_decision() {
            Decision::Choose(offer) if offer == *actions => {}
            _ => return Err("re-offer differs".into()),
        }
        let leaves = plan::beam(shared, s.net, &spec, s.spec.gate, &g, actions, out, stats);
        let n_leaves = leaves.len();
        for leaf in plan::pick(&spec, leaves) {
            if let Some(first) = actions.actions.iter().position(|a| *a == leaf.seq[0]) {
                plans.push(serde_json::json!({
                    "len": leaf.seq.len(),
                    "logp": round3(leaf.logp),
                    "v": round3(leaf.value),
                    "first": first,
                    "seq": leaf.seq.iter().map(|a| format!("{a:?}")).collect::<Vec<_>>(),
                }));
                cands.push((first, leaf.seq[1..].to_vec()));
            }
        }
        stats.plan_cands += plans.len() as u64;
        if !plans.is_empty() {
            plans.push(serde_json::json!({ "leaves": n_leaves }));
        }
        stats.plan_ns += tp.elapsed().as_nanos() as u64;
    }
    let ts = std::time::Instant::now();
    for world in &worlds {
        for (c, rest) in &cands {
            let mut g = Game::at_position(shared.engine, &position, world)
                .map_err(|e| format!("at_position: {e:?}"))?;
            match g.next_decision() {
                Decision::Choose(offer) if offer == *actions => {}
                _ => return Err("re-offer differs".into()),
            }
            g.apply(actions.actions[*c].clone())
                .map_err(|e| format!("apply: {e:?}"))?;
            games.push((g, rest.clone()));
        }
    }
    stats.setup_ns += ts.elapsed().as_nanos() as u64;
    let common = s.spec.plan.is_some_and(|p| p.common);
    let pairs = rollouts(shared, s.net, games, seat, s.spec.horizon, common, stats);
    let results: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let firsts: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    let values: Vec<&[f64]> = results.chunks_exact(cands.len()).collect();
    let after: Vec<&[f64]> = firsts.chunks_exact(cands.len()).collect();
    let mut leads = Vec::with_capacity(cands.len());
    let mut ses = Vec::with_capacity(cands.len());
    let mut means = Vec::with_capacity(cands.len());
    for c in 0..cands.len() {
        let col: Vec<f64> = values.iter().map(|row| row[c]).collect();
        means.push(mean_se(&col).0);
        let diffs: Vec<f64> = values.iter().map(|row| row[c] - row[0]).collect();
        let (lead, se) = mean_se(&diffs);
        leads.push(lead);
        ses.push(se);
    }
    let mut best = 0;
    for c in 1..cands.len() {
        if leads[c] > leads[best] {
            best = c;
        }
    }
    let switch = best != 0 && leads[best] > 0.0 && leads[best] >= s.spec.z * ses[best];
    let (pick, rest) = if switch {
        let (first, rest) = &cands[best];
        (*first, (best >= cand.len()).then(|| rest.clone()))
    } else {
        (top, None)
    };
    let detail = serde_json::json!({
        "seat": seat.index(),
        "n": probs.len(),
        "cand": cand,
        "probs": cand.iter().map(|c| round3(probs[*c])).collect::<Vec<_>>(),
        "means": means.iter().map(|x| round3(*x)).collect::<Vec<_>>(),
        "leads": leads.iter().map(|x| round3(*x)).collect::<Vec<_>>(),
        "se": ses.iter().map(|x| round3(*x)).collect::<Vec<_>>(),
        "v": values.iter().map(|row| row.iter().map(|x| round3(*x)).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "v1": after.iter().map(|row| row.iter().map(|x| round3(*x)).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "fallback": stats.fallback_worlds - fallback_before,
        "pick": pick,
        "top": top,
    });
    let mut detail = detail;
    if !plans.is_empty() {
        detail["plans"] = plans.into();
        detail["best"] = best.into();
    }
    if !kept_scores.is_empty() {
        detail["belief"] = kept_scores.into();
    }
    Ok((pick, rest, detail))
}
