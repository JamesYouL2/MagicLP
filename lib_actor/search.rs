//! `msearch` on the public library: `mlp_actor`'s decision-time search
//! (`search.rs` there) with its worlds drawn by the library.
//!
//! At a decision where the net is unsure (its top probability is below `gate`),
//! the seat compares its `k` most probable actions by paired rollouts, as the
//! typed search does:
//!
//! * **Worlds.** Each of `worlds` worlds is `Game::sample` of the real game:
//!   a game the acting seat cannot tell apart from it, the opponent's hand,
//!   both libraries and future shuffles drawn from what the seat knows (the
//!   seat's knowledge: the pod's card pool, or its own decklist only), seeded
//!   as the typed search seeds its worlds. Where the typed search's sampler
//!   cannot fill the position it falls back to a reshuffle (`fallback_worlds`);
//!   here a refused sample abandons the search (`refused`) and the net's
//!   argmax is played.
//! * **Paired.** Every candidate is played in a copy of every world.
//! * **Rollouts.** After the candidate, the net plays both seats greedily to the
//!   end of the game, or for `horizon` further choice decisions and then takes
//!   the net's value there (from the acting seat's side).
//! * **Switch rule.** The candidate with the largest mean paired lead over the
//!   net's argmax is played if that lead is positive and at least `z` standard
//!   errors; otherwise the argmax.
//!
//! On a library built from `mlp_actor`'s simulator the worlds are the typed
//! search's, so the two play the same games wherever the typed search needed no
//! fallback world. Plans (E41), beliefs (E34), oracle worlds
//! (E30) and teaching seats (E33) read simulator state and stay in `mlp_actor`.

use crate::encode::{Encoded, Vocab};
use crate::encode_json;
use crate::net::{Forward, Net};
use crate::shard::{choose, Rng};
use crate::Knowledge;
use decklogic_simlib_client::{Game, SampleSpec};
use serde_json::Value;
use std::time::Instant;

/// A rollout longer than this many decisions is scored as a draw.
const ROLLOUT_CAP: u32 = 4000;

#[derive(Clone, Copy, Debug)]
pub struct SearchSpec {
    pub k: usize,
    pub worlds: usize,
    /// Choice decisions to play after the candidate before taking the net's
    /// value; 0 plays to the end.
    pub horizon: u32,
    pub z: f64,
    /// Search only when the net's top probability is below this.
    pub gate: f64,
}

impl SearchSpec {
    /// `K:W:H:Z:G`, e.g. `4:32:16:1:0.95`.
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
        };
        if spec.k < 2 || spec.worlds < 2 {
            return Err(format!("search spec {text}: K and W must be at least 2"));
        }
        Ok(spec)
    }

    pub fn label(&self) -> String {
        format!(
            "{}:{}:{}:{}:{}",
            self.k, self.worlds, self.horizon, self.z, self.gate
        )
    }
}

pub struct SearchSeat<'a> {
    pub net: &'a Net,
    pub spec: SearchSpec,
    /// What the seat knows of the opponent's deck: how its worlds are drawn.
    pub knowledge: &'a Knowledge,
    pub seed: u64,
    /// Unsearched decisions: argmax, or a sample at `temperature`.
    pub greedy: bool,
    pub temperature: f32,
}

/// `mlp_actor`'s search counters, under the same names (the plan counters,
/// which this search never moves, included), so reports read alike.
#[derive(Default, Clone, Copy, Debug, serde::Serialize)]
pub struct SearchStats {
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
    /// Always 0 here: the library's sampler has no fallback.
    pub fallback_worlds: u64,
    /// Searches abandoned (a sample, copy, re-offer or apply refused); the
    /// net's argmax was played.
    pub refused: u64,
    /// Wall-clock nanoseconds inside the search.
    pub ns: u64,
    /// Of `ns`: net forward passes in rollouts.
    pub forward_ns: u64,
    /// Of `ns`: decisions' JSON and encoding in rollouts.
    pub encode_ns: u64,
    /// Of `ns`: the library in rollouts (who acts, apply).
    pub engine_ns: u64,
    /// Of `ns`: sampling worlds and copying them for each candidate.
    pub setup_ns: u64,
    /// Net forward passes in rollouts.
    pub forwards: u64,
    /// Batched forward calls in rollouts (each scores several positions).
    pub batches: u64,
    pub planned: u64,
    pub plan_cands: u64,
    pub plan_picks: u64,
    pub followed: u64,
    pub dropped: u64,
    pub diverged: u64,
    pub plan_nodes: u64,
    pub plan_forwards: u64,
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

/// What the seat plays: the offered action's index.
pub struct Pick {
    pub index: usize,
}

fn softmax(logits: &[f32]) -> Vec<f64> {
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

/// `mlp_actor`'s seed mixer, so a decision's world seeds are derived alike.
fn mix(a: u64, b: u64) -> u64 {
    let mut rng = Rng(a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    rng.next()
}

fn ns(since: Instant) -> u64 {
    since.elapsed().as_nanos() as u64
}

fn parse(game: &mut Game) -> Result<Value, String> {
    let text = game.decision_text().map_err(|e| e.to_string())?;
    serde_json::from_str(&text).map_err(|e| e.to_string())
}

fn id_of(entry: &Value) -> Result<u32, String> {
    entry["id"]
        .as_u64()
        .and_then(|id| u32::try_from(id).ok())
        .ok_or("an offered action with no id".into())
}

/// The acting seat's score of a finished game's message.
fn score(over: &Value, acting: u8) -> f64 {
    match over["result"].as_str() {
        Some("win") => f64::from(u8::from(over["winner"].as_u64() == Some(u64::from(acting)))),
        _ => 0.5,
    }
}

/// One rollout in progress.
struct Roll {
    game: Game,
    choices: u32,
    steps: u32,
    result: Option<f64>,
}

/// The acting seat's result from each of `games` (already past the candidate),
/// the net greedy in both seats. The rollouts run in lockstep: each is played
/// on alone through forced decisions to its next choice, then every rollout
/// waiting on the net is scored in one batched forward pass.
fn rollouts(
    vocab: &Vocab,
    net: &Net,
    games: Vec<Game>,
    acting: u8,
    horizon: u32,
    stats: &mut SearchStats,
) -> Result<Vec<f64>, String> {
    stats.rollouts += games.len() as u64;
    let mut rolls: Vec<Roll> = games
        .into_iter()
        .map(|game| Roll {
            game,
            choices: 0,
            steps: 0,
            result: None,
        })
        .collect();
    loop {
        let mut waiting = Vec::new();
        let mut encs: Vec<Encoded> = Vec::new();
        let mut offers: Vec<(u8, Vec<Value>)> = Vec::new();
        for (i, r) in rolls.iter_mut().enumerate() {
            while r.result.is_none() {
                if r.steps >= ROLLOUT_CAP {
                    stats.capped += 1;
                    r.result = Some(0.5);
                    break;
                }
                r.steps += 1;
                stats.rollout_decisions += 1;
                let t = Instant::now();
                let seat = r.game.seat();
                stats.engine_ns += ns(t);
                let t = Instant::now();
                let message = parse(&mut r.game)?;
                stats.encode_ns += ns(t);
                let Some(seat) = seat else {
                    stats.terminal += 1;
                    r.result = Some(score(&message, acting));
                    break;
                };
                let mut actions = match message["actions"].as_array() {
                    Some(a) if !a.is_empty() => a.clone(),
                    _ => return Err("a rollout decision with no actions".into()),
                };
                if actions.len() == 1 {
                    let t = Instant::now();
                    let applied = r.game.apply(id_of(&actions[0])?);
                    stats.engine_ns += ns(t);
                    if applied.is_err() {
                        stats.terminal += 1;
                        r.result = Some(0.5);
                    }
                    continue;
                }
                let t = Instant::now();
                encs.push(encode_json::encode(
                    vocab,
                    &message["observation"],
                    &message["question"],
                    &actions,
                ));
                stats.encode_ns += ns(t);
                waiting.push(i);
                offers.push((seat, std::mem::take(&mut actions)));
                break;
            }
        }
        if waiting.is_empty() {
            break;
        }
        let t = Instant::now();
        let outs = net.forward_batch(&encs);
        stats.forward_ns += ns(t);
        stats.forwards += outs.len() as u64;
        stats.batches += 1;
        for ((i, out), (seat, actions)) in waiting.into_iter().zip(outs).zip(offers) {
            let r = &mut rolls[i];
            if horizon > 0 && r.choices >= horizon {
                let v = f64::from(out.value);
                r.result = Some(if seat == acting { v } else { 1.0 - v });
                continue;
            }
            r.choices += 1;
            let index = argmax(&softmax(&out.logits));
            let t = Instant::now();
            let applied = r.game.apply(id_of(&actions[index])?);
            stats.engine_ns += ns(t);
            if applied.is_err() {
                stats.terminal += 1;
                r.result = Some(0.5);
            }
        }
    }
    Ok(rolls.into_iter().map(|r| r.result.unwrap_or(0.5)).collect())
}

fn mean_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (mean, (var / n).sqrt())
}

/// The seat's choice at the decision `message` of `game`, given the net's
/// output there. `ordinal` is the decision's index in the game (it seeds the
/// worlds).
#[allow(clippy::too_many_arguments)]
pub fn decide(
    vocab: &Vocab,
    s: &SearchSeat<'_>,
    game: &mut Game,
    message: &Value,
    out: &Forward,
    ordinal: u64,
    rng: &mut Rng,
    stats: &mut SearchStats,
) -> Pick {
    stats.decisions += 1;
    let probs = softmax(&out.logits);
    let top = argmax(&probs);
    if probs[top] >= s.spec.gate {
        let index = if s.greedy {
            top
        } else {
            choose(&out.logits, false, s.temperature, rng).0
        };
        return Pick { index };
    }
    let started = Instant::now();
    let result = search(vocab, s, game, message, &probs, top, ordinal, stats);
    stats.ns += ns(started);
    match result {
        Ok(pick) => {
            stats.searched += 1;
            stats.switched += u64::from(pick != top);
            Pick { index: pick }
        }
        Err(_) => {
            stats.refused += 1;
            Pick { index: top }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn search(
    vocab: &Vocab,
    s: &SearchSeat<'_>,
    game: &mut Game,
    message: &Value,
    probs: &[f64],
    top: usize,
    ordinal: u64,
    stats: &mut SearchStats,
) -> Result<usize, String> {
    let seat = message["question"]["seat"]
        .as_u64()
        .and_then(|s| u8::try_from(s).ok())
        .ok_or("a decision with no seat")?;
    let actions = message["actions"]
        .as_array()
        .ok_or("a decision with no actions")?;
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]).then(a.cmp(b)));
    let cand: Vec<usize> = order.into_iter().take(s.spec.k).collect();
    let decision_seed = mix(s.seed, ordinal);
    let ts = Instant::now();
    let mut games = Vec::with_capacity(s.spec.worlds * cand.len());
    for w in 0..s.spec.worlds {
        let mut spec = SampleSpec::new(mix(decision_seed, w as u64));
        if let Some(pool) = &s.knowledge.pool {
            spec = spec.pool(pool.clone());
        }
        let mut world = game.sample(&spec).map_err(|e| e.to_string())?;
        if parse(&mut world)?["actions"] != message["actions"] {
            return Err("re-offer differs".into());
        }
        for &c in &cand {
            let mut branch = world.try_clone().map_err(|e| e.to_string())?;
            branch
                .apply(id_of(&actions[c])?)
                .map_err(|e| e.to_string())?;
            games.push(branch);
        }
    }
    stats.setup_ns += ns(ts);
    let results = rollouts(vocab, s.net, games, seat, s.spec.horizon, stats)?;
    let values: Vec<&[f64]> = results.chunks_exact(cand.len()).collect();
    let mut leads = Vec::with_capacity(cand.len());
    let mut ses = Vec::with_capacity(cand.len());
    for c in 0..cand.len() {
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
    let switch = best != 0 && leads[best] > 0.0 && leads[best] >= s.spec.z * ses[best];
    Ok(if switch { cand[best] } else { top })
}
