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
//! Every searched decision can be logged (candidates, their probabilities, the
//! per-world values and the pick) for expert-iteration training (`searchplay`).

use super::net::Forward;
use super::{noise, Net, Rng, Shared};
use decklogic_sim::action::{ActionSet, Decision, Outcome};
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
        };
        if spec.k < 2 || spec.worlds < 2 {
            return Err(format!("search spec {text}: K and W must be at least 2"));
        }
        Ok(spec)
    }

    pub fn label(&self) -> String {
        let mode = match self.mode {
            WorldMode::Honest => "",
            WorldMode::OracleHand => "oracle-hand:",
            WorldMode::OracleFull => "oracle-full:",
        };
        format!(
            "{mode}{}:{}:{}:{}:{}",
            self.k, self.worlds, self.horizon, self.z, self.gate
        )
    }
}

pub(super) struct SearchSeat<'a> {
    pub net: &'a Net,
    pub spec: SearchSpec,
    pub basis: Option<KnowledgeBasis>,
    pub seed: u64,
    /// Record every decision with more than one action (`searchplay`).
    pub record: bool,
    /// Unsearched decisions: argmax, or a sample at `temperature`.
    pub greedy: bool,
    pub temperature: f32,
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
    }
}

/// What the seat plays, and the record of the search if one ran.
pub(super) struct Pick {
    pub index: usize,
    pub searched: bool,
    pub switched: bool,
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

/// The acting seat's result from `game` (already past the candidate), the net
/// greedy in both seats.
fn rollout(
    shared: &Shared<'_>,
    net: &Net,
    mut game: Game<'_>,
    acting: Seat,
    horizon: u32,
    stats: &mut SearchStats,
) -> f64 {
    stats.rollouts += 1;
    let mut choices = 0u32;
    let mut steps = 0u32;
    let outcome = loop {
        if steps >= ROLLOUT_CAP {
            stats.capped += 1;
            return 0.5;
        }
        steps += 1;
        stats.rollout_decisions += 1;
        match game.next_decision() {
            Decision::Over(outcome) => break outcome,
            Decision::Choose(actions) => {
                let index = if actions.actions.len() == 1 {
                    0
                } else {
                    let seat = actions.seat();
                    let view = game.policy_value_view(seat);
                    let enc = super::encode::encode(shared.vocab, &view, &actions);
                    let out = net.forward(&enc);
                    if horizon > 0 && choices >= horizon {
                        let v = f64::from(out.value);
                        return if seat == acting { v } else { 1.0 - v };
                    }
                    choices += 1;
                    let probs = softmax(&out.logits);
                    argmax(&probs)
                };
                if game.apply(actions.actions[index].clone()).is_err() {
                    break Outcome::Draw;
                }
            }
        }
    };
    stats.terminal += 1;
    match outcome {
        Outcome::Win { seat } => f64::from(u8::from(seat == acting)),
        Outcome::Draw | Outcome::Capped { .. } => 0.5,
    }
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
fn world_for(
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
    s: &SearchSeat<'_>,
    game: &Game<'_>,
    actions: &ActionSet,
    out: &Forward,
    ordinal: u64,
    rng: &mut Rng,
    stats: &mut SearchStats,
) -> Pick {
    stats.decisions += 1;
    let probs = softmax(&out.logits);
    let top = argmax(&probs);
    let unsearched = |rng: &mut Rng| {
        if s.greedy {
            top
        } else {
            super::choose(&out.logits, false, s.temperature, rng).0
        }
    };
    if probs[top] >= s.spec.gate {
        let index = unsearched(rng);
        return Pick {
            index,
            searched: false,
            switched: false,
            detail: None,
        };
    }
    let started = std::time::Instant::now();
    let result = search(shared, s, game, actions, &probs, top, ordinal, stats);
    stats.ns += started.elapsed().as_nanos() as u64;
    match result {
        Ok((index, detail)) => {
            stats.searched += 1;
            stats.switched += u64::from(index != top);
            Pick {
                index,
                searched: true,
                switched: index != top,
                detail: Some(detail),
            }
        }
        Err(_) => {
            stats.refused += 1;
            Pick {
                index: top,
                searched: false,
                switched: false,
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
    probs: &[f64],
    top: usize,
    ordinal: u64,
    stats: &mut SearchStats,
) -> Result<(usize, serde_json::Value), String> {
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
    // values[w][c]: the acting seat's result for candidate c in world w.
    let mut values = Vec::with_capacity(s.spec.worlds);
    let fallback_before = stats.fallback_worlds;
    for w in 0..s.spec.worlds {
        let world_seed = mix(decision_seed, w as u64);
        let world = match (&masked, &truth, s.spec.mode) {
            (Some(m), _, _) => world_for(&position, m, seat, s.basis.as_ref(), world_seed, stats),
            (None, Some(t), WorldMode::OracleFull) => t.clone(),
            (None, Some(t), _) => noise::reshuffled(t, &position, &mut Rng(world_seed)),
            (None, None, _) => return Err("no world source".into()),
        };
        let mut row = Vec::with_capacity(cand.len());
        for &c in &cand {
            let mut g = Game::at_position(shared.engine, &position, &world)
                .map_err(|e| format!("at_position: {e:?}"))?;
            match g.next_decision() {
                Decision::Choose(offer) if offer == *actions => {}
                _ => return Err("re-offer differs".into()),
            }
            g.apply(actions.actions[c].clone())
                .map_err(|e| format!("apply: {e:?}"))?;
            row.push(rollout(shared, s.net, g, seat, s.spec.horizon, stats));
        }
        values.push(row);
    }
    let mut leads = Vec::with_capacity(cand.len());
    let mut ses = Vec::with_capacity(cand.len());
    let mut means = Vec::with_capacity(cand.len());
    for c in 0..cand.len() {
        let col: Vec<f64> = values.iter().map(|row| row[c]).collect();
        means.push(mean_se(&col).0);
        let diffs: Vec<f64> = values.iter().map(|row| row[c] - row[0]).collect();
        let (lead, se) = mean_se(&diffs);
        leads.push(lead);
        ses.push(se);
    }
    let mut best = 0;
    for c in 1..cand.len() {
        if leads[c] > leads[best] {
            best = c;
        }
    }
    let pick = if best != 0 && leads[best] > 0.0 && leads[best] >= s.spec.z * ses[best] {
        cand[best]
    } else {
        top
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
        "fallback": stats.fallback_worlds - fallback_before,
        "pick": pick,
        "top": top,
    });
    Ok((pick, detail))
}
