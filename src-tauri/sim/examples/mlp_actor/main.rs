//! Stage 1 actor for the standalone MLP self-play bot
//! (`docs/research/mlp-selfplay-2026-11-02/DESIGN.md`).
//!
//! `selfplay` plays random deck pairs from a pod with the learner net in one
//! or both seats (the other seat, with probability `--gauntlet-p` per
//! partner, default `--gauntlet-frac` split evenly, one of the `--gauntlet`
//! fixed partners, `SPEC[@KNOWLEDGE]` or `mlp:<weights>` (a frozen net that plays
//! its top move, as in `eval`), block opponent `-2 - k`; else with probability `--pool-frac` a uniform pick from
//! `--pool` snapshots, opponent `k`) and streams every learner decision with more
//! than one offered action to `<out>.bin` (`mlp-enc-v3`, game blocks in
//! completion order; readers sort by game id). A decision with one offered
//! action is forced: it is applied unrecorded and counted, never trained on.
//!
//! `eval` plays the paired protocol of `run_h2h_internal` over every
//! unordered deck pair of a pod, `--pairs` seeds each, greedy: the same seed
//! twice with A in each seat, decks fixed to seats, alternated bot seeds.
//! Either side is `mlp:<weights>` or any `PlayerSpec`.
//!
//! `imitate` plays random deck pairs with one `PlayerSpec` teacher in both
//! seats and records every teacher decision with more than one offered action
//! in the same shard layout, for a behaviour-cloning warm start: `chosen` is
//! the teacher's pick; `logp`, `value` and the logits are placeholders
//! (uniform, 0.5, 0) since no net acted. With `--student NET` the net plays
//! instead, sampled at `--temp` (the teacher's pick with probability
//! `--beta`), and the teacher labels each of its decisions (DAgger): a seated
//! bot's answer depends only on the position, so labelling positions it
//! never reached on its own is sound.
//!
//! All three write `<out>.json`: counts, outcomes, the forced share and the tier 2
//! probes of the MLP seats. Research only: an example, outside the engine
//! stamp; it ships nothing.

mod belief;
mod encode;
mod encode_core;
mod encode_v2;
mod luck;
mod net;
mod noise;
mod plan;
mod search;

use decklogic_sim::action::{Action, ActionSet, Decision, Outcome, Question, Window};
use decklogic_sim::cards::pack::SimPack;
use decklogic_sim::ids::{GrpId, Seat};
use decklogic_sim::policy::Bot;
use decklogic_sim::run::game::{Engine, Game, GameSpec};
use decklogic_sim::run::head_to_head::{MatchKnowledge, PlayerSpec};
use decklogic_sim::state::GameConfig;
use decklogic_sim::view::{SeatView, StackKindView};
use decklogic_sim::DealModel;
use encode::{Encoded, Vocab, F_ARG, F_GLOBAL, F_OBJ, MAX_REFS};
use net::Net;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const BLOCK_MAGIC: u32 = 0x4D4C_5049; // mlp-enc-v3; v2 shards use 0x4D4C_5048, v1 0x4D4C_5047

#[derive(serde::Deserialize)]
struct NamedDeck {
    main: Vec<u32>,
}

/// A pod file: a bare list of decks, or a population file's `decks`.
#[derive(serde::Deserialize)]
#[serde(untagged)]
enum PodFile {
    List(Vec<NamedDeck>),
    Population { decks: Vec<NamedDeck> },
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .map(String::as_str)
}

fn number(args: &[String], name: &str, default: u64) -> Result<u64, String> {
    flag(args, name).map_or(Ok(default), |v| v.parse().map_err(|_| name.to_string()))
}

fn real(args: &[String], name: &str, default: f64) -> Result<f64, String> {
    flag(args, name).map_or(Ok(default), |v| v.parse().map_err(|_| name.to_string()))
}

/// splitmix64: the actor's only randomness, seeded per game.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Tier 2 probes over the decisions an MLP seat made with a choice.
#[derive(Default, Clone, Copy, serde::Serialize)]
struct Probes {
    /// Own turns on which a land drop was offered at a main phase with an
    /// empty stack / on which one was played.
    land_offered: u64,
    land_taken: u64,
    /// The open turn's land-drop record: (turn, played), counted at `close`.
    #[serde(skip)]
    land_turn: Option<(u32, bool)>,
    /// A priority answer while the top of the stack is the seat's own
    /// object, with something besides Pass offered / acted on (SIM-287).
    own_stack_offered: u64,
    own_stack_acted: u64,
    /// Own main phase, empty stack, a spell castable / passed anyway.
    castable_offered: u64,
    castable_passed: u64,
}

impl Probes {
    fn add(&mut self, other: &Probes) {
        self.land_offered += other.land_offered;
        self.land_taken += other.land_taken;
        self.own_stack_offered += other.own_stack_offered;
        self.own_stack_acted += other.own_stack_acted;
        self.castable_offered += other.castable_offered;
        self.castable_passed += other.castable_passed;
    }

    /// Count the open turn's land drop.
    fn close(&mut self) {
        if let Some((_, played)) = self.land_turn.take() {
            self.land_offered += 1;
            self.land_taken += u64::from(played);
        }
    }

    /// `view` is the seat's own view of this decision, the one the policy
    /// read; building a second one cost 4% of self-play.
    fn observe(&mut self, view: &SeatView, actions: &ActionSet, chosen: &Action) {
        let Question::Priority { window, seat } = &actions.question else {
            return;
        };
        let main = matches!(window, Window::PrecombatMain | Window::PostcombatMain)
            && view.active == *seat
            && view.stack.is_empty();
        let offered = |pred: fn(&Action) -> bool| actions.actions.iter().any(pred);
        if main && offered(|a| matches!(a, Action::PlayLand { .. })) {
            if self.land_turn.is_some_and(|(turn, _)| turn != view.turn) {
                self.close();
            }
            let played = matches!(chosen, Action::PlayLand { .. });
            let open = self.land_turn.get_or_insert((view.turn, false));
            open.1 |= played;
        }
        if main && offered(|a| matches!(a, Action::Cast { .. })) {
            self.castable_offered += 1;
            self.castable_passed += u64::from(matches!(chosen, Action::Pass));
        }
        let own_top = view.stack.last().is_some_and(|item| {
            item.controller == *seat && !matches!(item.kind, StackKindView::Triggered)
        });
        if own_top && offered(|a| !matches!(a, Action::Pass)) {
            self.own_stack_offered += 1;
            self.own_stack_acted += u64::from(!matches!(chosen, Action::Pass));
        }
    }
}

/// One game's recorded decisions, in the shard's packed layout.
#[derive(Default)]
struct Rows {
    n_dec: u32,
    n_obj: u32,
    n_act: u32,
    dec: Vec<u8>,
    obj: Vec<u8>,
    act: Vec<u8>,
}

impl Rows {
    fn push(
        &mut self,
        seat: Seat,
        enc: &Encoded,
        chosen: usize,
        logp: f32,
        value: f32,
        logits: &[f32],
    ) {
        self.n_dec += 1;
        self.n_obj += enc.n_obj() as u32;
        self.n_act += enc.n_act() as u32;
        self.dec.push(seat.index() as u8);
        self.dec.push(0);
        self.dec.extend((enc.n_obj() as u32).to_le_bytes());
        self.dec.extend((enc.n_act() as u32).to_le_bytes());
        self.dec.extend((chosen as u32).to_le_bytes());
        self.dec.extend(logp.to_le_bytes());
        self.dec.extend(value.to_le_bytes());
        for g in &enc.global {
            self.dec.extend(g.to_le_bytes());
        }
        for o in 0..enc.n_obj() {
            self.obj.extend(enc.obj_vocab[o].to_le_bytes());
            self.obj.push(enc.obj_group[o]);
            self.obj.extend(
                enc.obj_feat[o * F_OBJ..(o + 1) * F_OBJ]
                    .iter()
                    .map(|v| *v as u8),
            );
        }
        for (a, logit) in logits.iter().enumerate().take(enc.n_act()) {
            self.act.push(enc.act_kind[a]);
            self.act.extend(enc.act_card[a].to_le_bytes());
            for r in &enc.act_refs[a * MAX_REFS..(a + 1) * MAX_REFS] {
                self.act.extend(r.to_le_bytes());
            }
            self.act
                .extend_from_slice(&enc.act_role[a * MAX_REFS..(a + 1) * MAX_REFS]);
            for v in &enc.act_args[a * F_ARG..(a + 1) * F_ARG] {
                self.act.extend(v.to_le_bytes());
            }
            self.act.extend(logit.to_le_bytes());
        }
    }
}

struct MlpSeat<'a> {
    net: &'a Net,
    greedy: bool,
    temperature: f32,
    record: bool,
}

enum Seated<'a> {
    Mlp(MlpSeat<'a>),
    /// A bot seat; `true` records its choices (`imitate`).
    Other(Box<dyn Bot>, bool),
    /// `imitate --student`: the net acts (the teacher's own pick with
    /// probability `beta`) and the teacher labels every decision the net
    /// reaches with more than one offered action (DAgger).
    Dagger(MlpSeat<'a>, Box<dyn Bot>, f64),
    /// E29: the net with decision-time rollout search (`search.rs`).
    Search(search::SearchSeat<'a>),
}

/// Softmax sample (or argmax, lowest index on ties) and the chosen action's
/// log-probability under the distribution it was drawn from.
fn choose(logits: &[f32], greedy: bool, temperature: f32, rng: &mut Rng) -> (usize, f32) {
    let scaled: Vec<f64> = logits
        .iter()
        .map(|l| f64::from(*l) / f64::from(temperature))
        .collect();
    let max = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = scaled.iter().map(|l| (l - max).exp()).sum();
    let index = if greedy {
        scaled.iter().position(|l| *l == max).unwrap_or(0)
    } else {
        let mut u = rng.unit() * total;
        let mut pick = scaled.len() - 1;
        for (i, l) in scaled.iter().enumerate() {
            u -= (l - max).exp();
            if u < 0.0 {
                pick = i;
                break;
            }
        }
        pick
    };
    (index, (scaled[index] - max - total.ln()) as f32)
}

#[derive(Default)]
struct GameResult {
    rows: Rows,
    reward: [f32; 2],
    capped: bool,
    draw: bool,
    winner: Option<Seat>,
    /// The engine's turn number when the game ended.
    turns: u32,
    invalid: u64,
    internal: bool,
    forced: u64,
    chosen: [u64; 2],
    probes: [Probes; 2],
    decisions: u64,
    time: Timing,
    /// Search seats' counters, by seat.
    search: [search::SearchStats; 2],
    /// One line per searched decision (search seats with `record`), with `row`, the
    /// index of its recorded row in this game.
    search_log: Vec<serde_json::Value>,
    /// E34 `--hands` lines, with `row` as in `search_log`.
    hand_log: Vec<serde_json::Value>,
}

/// Wall-clock nanoseconds by stage, for the cost split; play never reads them.
#[derive(Default, Clone, Copy, serde::Serialize)]
struct Timing {
    total_ns: u64,
    engine_ns: u64,
    view_ns: u64,
    encode_ns: u64,
    forward_ns: u64,
    other_bot_ns: u64,
    net_calls: u64,
    objects: u64,
    actions: u64,
}

impl Timing {
    fn add(&mut self, o: &Timing) {
        self.total_ns += o.total_ns;
        self.engine_ns += o.engine_ns;
        self.view_ns += o.view_ns;
        self.encode_ns += o.encode_ns;
        self.forward_ns += o.forward_ns;
        self.other_bot_ns += o.other_bot_ns;
        self.net_calls += o.net_calls;
        self.objects += o.objects;
        self.actions += o.actions;
    }
}

fn ns(since: Instant) -> u64 {
    since.elapsed().as_nanos() as u64
}

struct Shared<'a> {
    engine: &'a Engine,
    vocab: &'a Vocab,
    config: GameConfig,
    /// E34 `selfplay --hands`: log hand samples at recorded net decisions.
    hands: Option<&'a HandLog>,
}

/// E34 `selfplay --hands N [--hands-frac F]`: at a share `frac` of recorded net
/// decisions, the opponent's true hand and `n` hands drawn by msearch's honest world
/// sampler under `knowledge`, as vocabulary ids, for training the belief.
struct HandLog {
    n: usize,
    frac: f64,
    knowledge: MatchKnowledge,
}

/// One `--hands` line for `seat`'s decision in `game`, or `None` when the
/// opponent's hand is empty or the seat's game cannot be masked.
fn hand_line(
    shared: &Shared<'_>,
    log: &HandLog,
    game: &Game<'_>,
    seat: Seat,
    decks: [&[GrpId]; 2],
    rng: &mut Rng,
) -> Option<serde_json::Value> {
    use decklogic_sim::hypothetical::{HiddenWorld, Position, SeatGame};
    let truth = HiddenWorld::true_of(game.state(), seat);
    if truth.opponent_hand.is_empty() {
        return None;
    }
    let true_hand = belief::hand_of(&truth, &belief::identities(game.state()), shared.vocab);
    let basis = log.knowledge.basis_for_seat(decks, seat);
    let masked = SeatGame::mask_knowing(game, seat, basis.as_ref()).ok()?;
    let position = Position::capture(masked.state(), seat).ok()?;
    let known = belief::identities(masked.state());
    let mut stats = search::SearchStats::default();
    let mut samples = Vec::with_capacity(log.n);
    let mut check = true;
    for k in 0..log.n {
        let world = search::world_for(
            &position,
            &masked,
            seat,
            basis.as_ref(),
            rng.next(),
            &mut stats,
        );
        let hand = belief::hand_of(&world, &known, shared.vocab);
        if k == 0 {
            // The hand as the sampled world plays it, read back from the game it builds.
            check = Game::at_position(shared.engine, &position, &world).is_ok_and(|g| {
                let ids = belief::identities(g.state());
                let mut real: Vec<i32> = g
                    .state()
                    .zone(decklogic_sim::ids::ZoneKind::Hand, seat.other())
                    .iter()
                    .map(|id| shared.vocab.belief_id(ids.get(id).map_or(0, |g| g.0)))
                    .collect();
                real.sort_unstable();
                real == hand
            });
        }
        samples.push(hand);
    }
    Some(serde_json::json!({
        "seat": seat.index(),
        "true": true_hand,
        "samples": samples,
        "fallback": stats.fallback_worlds,
        "check": check,
    }))
}

fn play(
    shared: &Shared<'_>,
    seats: &mut [Seated<'_>; 2],
    seed: u64,
    decks: [&[GrpId]; 2],
    on_play: Seat,
    rng: &mut Rng,
) -> Result<GameResult, String> {
    let started = Instant::now();
    let mut game = Game::with_lookup(
        shared.engine,
        GameSpec {
            outside_the_game: [Vec::new(), Vec::new()],
            seed,
            decks: [decks[0].to_vec(), decks[1].to_vec()],
            on_play,
            config: shared.config,
        },
    )
    .map_err(|e| e.to_string())?;
    let mut result = GameResult::default();
    result.time.engine_ns = ns(started);
    let outcome = loop {
        let t = Instant::now();
        let decision = game.next_decision();
        result.time.engine_ns += ns(t);
        match decision {
            Decision::Over(outcome) => break outcome,
            Decision::Choose(actions) => {
                let seat = actions.seat();
                result.decisions += 1;
                let action = match &mut seats[seat.index()] {
                    Seated::Other(bot, record) => {
                        let t = Instant::now();
                        let action = bot.act_seated(&game, &actions);
                        result.time.other_bot_ns += ns(t);
                        let index = actions.actions.iter().position(|a| *a == action);
                        if let (true, Some(index)) = (*record && actions.actions.len() > 1, index) {
                            let view = game.policy_value_view(seat);
                            let enc = encode::encode(shared.vocab, &view, &actions);
                            let n = enc.n_act();
                            let logp = -(n as f32).ln();
                            result
                                .rows
                                .push(seat, &enc, index, logp, 0.5, &vec![0.0; n]);
                            result.chosen[seat.index()] += 1;
                            result.probes[seat.index()].observe(&view.base, &actions, &action);
                        }
                        action
                    }
                    Seated::Mlp(_) | Seated::Dagger(..) | Seated::Search(_)
                        if actions.actions.len() == 1 =>
                    {
                        result.forced += 1;
                        actions.actions[0].clone()
                    }
                    Seated::Dagger(mlp, teacher, beta) => {
                        let t = Instant::now();
                        let label = teacher.act_seated(&game, &actions);
                        result.time.other_bot_ns += ns(t);
                        let view = game.policy_value_view(seat);
                        let enc = encode::encode(shared.vocab, &view, &actions);
                        let out = mlp.net.forward(&enc);
                        result.time.net_calls += 1;
                        let (index, _) = choose(&out.logits, mlp.greedy, mlp.temperature, rng);
                        let n = enc.n_act();
                        match actions.actions.iter().position(|a| *a == label) {
                            Some(label_index) => {
                                result.rows.push(
                                    seat,
                                    &enc,
                                    label_index,
                                    -(n as f32).ln(),
                                    0.5,
                                    &vec![0.0; n],
                                );
                                result.chosen[seat.index()] += 1;
                            }
                            None => result.invalid += 1,
                        }
                        let action = if rng.unit() < *beta {
                            label
                        } else {
                            actions.actions[index].clone()
                        };
                        result.probes[seat.index()].observe(&view.base, &actions, &action);
                        action
                    }
                    Seated::Search(s) => {
                        let view = game.policy_value_view(seat);
                        let enc = encode::encode(shared.vocab, &view, &actions);
                        let out = s.net.forward(&enc);
                        result.time.net_calls += 1;
                        let pick = search::decide(
                            shared,
                            s,
                            &game,
                            &actions,
                            &out,
                            result.decisions,
                            rng,
                            &mut result.search[seat.index()],
                        );
                        if s.record {
                            let probs = search::softmax(&out.logits);
                            let logp = pick
                                .logp
                                .unwrap_or_else(|| probs[pick.index].max(1e-30).ln() as f32);
                            // The spare byte after the seat: bit 0 searched, bit 1 switched.
                            let at = result.rows.dec.len() + 1;
                            result
                                .rows
                                .push(seat, &enc, pick.index, logp, out.value, &out.logits);
                            result.rows.dec[at] =
                                u8::from(pick.searched) | (u8::from(pick.switched) << 1);
                            if let Some(mut detail) = pick.detail {
                                detail["row"] = (result.rows.n_dec - 1).into();
                                detail["decision"] = result.decisions.into();
                                result.search_log.push(detail);
                            }
                        }
                        result.chosen[seat.index()] += 1;
                        let action = actions.actions[pick.index].clone();
                        result.probes[seat.index()].observe(&view.base, &actions, &action);
                        action
                    }
                    Seated::Mlp(mlp) => {
                        let v2 = mlp.net.encoder_version() == 2;
                        let t = Instant::now();
                        let mut view = game.policy_value_view(seat);
                        if v2 {
                            encode_v2::restore_v2_creature(&mut view, game.state(), shared.engine);
                        }
                        result.time.view_ns += ns(t);
                        let t = Instant::now();
                        let enc = if v2 {
                            encode_v2::encode(shared.vocab, &view, &actions)
                        } else {
                            encode::encode(shared.vocab, &view, &actions)
                        };
                        result.time.encode_ns += ns(t);
                        let t = Instant::now();
                        let out = mlp.net.forward(&enc);
                        result.time.forward_ns += ns(t);
                        result.time.net_calls += 1;
                        result.time.objects += enc.n_obj() as u64;
                        result.time.actions += enc.n_act() as u64;
                        let (index, logp) = choose(&out.logits, mlp.greedy, mlp.temperature, rng);
                        if mlp.record {
                            result
                                .rows
                                .push(seat, &enc, index, logp, out.value, &out.logits);
                            if let Some(log) = shared.hands {
                                // Its own stream, so the game is the same with or without it.
                                let mut hr = Rng(
                                    seed ^ result.decisions.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                                );
                                if hr.unit() < log.frac {
                                    if let Some(mut line) =
                                        hand_line(shared, log, &game, seat, decks, &mut hr)
                                    {
                                        line["row"] = (result.rows.n_dec - 1).into();
                                        line["decision"] = result.decisions.into();
                                        result.hand_log.push(line);
                                    }
                                }
                            }
                        }
                        result.chosen[seat.index()] += 1;
                        let action = actions.actions[index].clone();
                        result.probes[seat.index()].observe(&view.base, &actions, &action);
                        action
                    }
                };
                if !actions.actions.contains(&action) {
                    result.invalid += 1;
                }
                let t = Instant::now();
                let applied = game.apply(action);
                result.time.engine_ns += ns(t);
                if applied.is_err() {
                    result.invalid += 1;
                    break Outcome::Draw;
                }
            }
        }
    };
    for probes in &mut result.probes {
        probes.close();
    }
    result.internal = game.internal_error().is_some();
    result.turns = game.turn();
    result.time.total_ns = ns(started);
    match outcome {
        Outcome::Win { seat } => {
            result.winner = Some(seat);
            result.reward[seat.index()] = 1.0;
        }
        Outcome::Draw => {
            result.draw = true;
            result.reward = [0.5, 0.5];
        }
        Outcome::Capped { .. } => result.capped = true,
    }
    Ok(result)
}

fn load_pack(path: &str) -> Result<SimPack, String> {
    let raw = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let bytes = if raw.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::new();
        flate2::read::GzDecoder::new(raw.as_slice())
            .read_to_end(&mut out)
            .map_err(|e| e.to_string())?;
        out
    } else {
        raw
    };
    SimPack::load_json(&bytes).map_err(|e| e.to_string())
}

/// One or more comma-separated pod files, concatenated in order.
fn load_decks(paths: &str) -> Result<Vec<Vec<GrpId>>, String> {
    let mut decks = Vec::new();
    for path in paths.split(',') {
        let pod: PodFile =
            serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
                .map_err(|e| format!("{path}: {e}"))?;
        let (PodFile::List(pod) | PodFile::Population { decks: pod }) = pod;
        decks.extend(
            pod.iter()
                .map(|deck| deck.main.iter().copied().map(GrpId).collect::<Vec<_>>()),
        );
    }
    Ok(decks)
}

#[derive(Default, serde::Serialize)]
struct Totals {
    games: u64,
    decisions: u64,
    forced: u64,
    chosen: u64,
    recorded: u64,
    recorded_objects: u64,
    recorded_actions: u64,
    first_wins: u64,
    second_wins: u64,
    draws: u64,
    capped: u64,
    invalid: u64,
    internal: u64,
    errors: u64,
    probes: Probes,
    time: Timing,
    search: search::SearchStats,
}

impl Totals {
    fn add(&mut self, r: &GameResult, mlp: [bool; 2]) {
        self.games += 1;
        self.decisions += r.decisions;
        self.forced += r.forced;
        self.chosen += r.chosen[0] + r.chosen[1];
        self.recorded += u64::from(r.rows.n_dec);
        self.recorded_objects += u64::from(r.rows.n_obj);
        self.recorded_actions += u64::from(r.rows.n_act);
        match r.winner {
            Some(seat) if seat == Seat::FIRST => self.first_wins += 1,
            Some(_) => self.second_wins += 1,
            None => {}
        }
        self.draws += u64::from(r.draw);
        self.capped += u64::from(r.capped);
        self.invalid += r.invalid;
        self.internal += u64::from(r.internal);
        self.time.add(&r.time);
        for seat in Seat::both() {
            // Only a search seat fills its stats: a selfplay gauntlet partner's count too.
            self.search.add(&r.search[seat.index()]);
            if mlp[seat.index()] {
                self.probes.add(&r.probes[seat.index()]);
            }
        }
    }
}

fn encoder_json(vocab: &Vocab) -> serde_json::Value {
    serde_json::json!({
        "encoding": encode::ENCODING,
        "vocab": vocab.size,
        "f_obj": F_OBJ, "f_global": F_GLOBAL, "f_arg": F_ARG,
        "n_groups": encode::N_GROUPS, "n_kinds": encode::N_KINDS, "n_questions": encode::N_QUESTIONS, "max_refs": MAX_REFS,
        "obj_scale": encode::OBJ_SCALE.to_vec(),
        "global_scale": encode::GLOBAL_SCALE.to_vec(),
        "arg_scale": encode::ARG_SCALE.to_vec(),
    })
}

fn write_block(
    out: &Mutex<std::io::BufWriter<std::fs::File>>,
    id: u32,
    r: &GameResult,
    opponent: i16,
    mask: u8,
) -> Result<(), String> {
    let mut block = Vec::with_capacity(32 + r.rows.dec.len() + r.rows.obj.len() + r.rows.act.len());
    for v in [BLOCK_MAGIC, id, r.rows.n_dec, r.rows.n_obj, r.rows.n_act] {
        block.extend(v.to_le_bytes());
    }
    block.extend(r.reward[0].to_le_bytes());
    block.extend(r.reward[1].to_le_bytes());
    block.push(u8::from(r.capped));
    block.push(mask);
    block.extend(opponent.to_le_bytes());
    block.extend_from_slice(&r.rows.dec);
    block.extend_from_slice(&r.rows.obj);
    block.extend_from_slice(&r.rows.act);
    let mut file = out.lock().map_err(|_| "shard lock poisoned")?;
    file.write_all(&block).map_err(|e| e.to_string())
}

/// Runs `tasks` jobs on `workers` threads and returns how many failed. A failed job is
/// reported on stderr and skipped, so callers record the count in `Totals::errors`.
fn run_workers(workers: usize, tasks: u64, job: impl Fn(u64) -> Result<(), String> + Sync) -> u64 {
    let cursor = AtomicU64::new(0);
    let failed = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let t = cursor.fetch_add(1, Ordering::Relaxed);
                if t >= tasks {
                    break;
                }
                if let Err(e) = job(t) {
                    eprintln!("task {t}: {e}");
                    failed.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    failed.into_inner()
}

fn selfplay(
    args: &[String],
    shared: &Shared<'_>,
    decks: &[Vec<GrpId>],
) -> Result<serde_json::Value, String> {
    let required = |name: &str| flag(args, name).ok_or(format!("needs {name}"));
    let learner = Net::load(required("--net")?, shared.vocab.size)?;
    let pool: Vec<Net> = match flag(args, "--pool") {
        Some(list) if !list.is_empty() => list
            .split(',')
            .map(|path| Net::load(path, shared.vocab.size))
            .collect::<Result<_, _>>()?,
        _ => Vec::new(),
    };
    let pool_frac = real(args, "--pool-frac", 0.4)?;
    // `SPEC[@KNOWLEDGE]`, knowledge as `--knowledge` (default format-pool-v1), or
    // `mlp:<weights>`: a frozen net seated greedy, as `eval` seats it (knowledge unused).
    let gauntlet: Vec<(Side, MatchKnowledge)> = match flag(args, "--gauntlet") {
        Some(list) if !list.is_empty() => list
            .split(',')
            .map(|entry| {
                let (spec, known) = match entry.strip_prefix("mlp:") {
                    Some(_) => (entry, "format-pool-v1"),
                    None => entry.split_once('@').unwrap_or((entry, "format-pool-v1")),
                };
                Ok((
                    Side::parse(spec, shared.vocab)?,
                    knowledge_named(known, decks)?,
                ))
            })
            .collect::<Result<_, String>>()?,
        _ => Vec::new(),
    };
    let gauntlet_frac = real(args, "--gauntlet-frac", 0.3)?;
    let gauntlet_p: Vec<f64> = match flag(args, "--gauntlet-p") {
        Some(list) if !list.is_empty() => list
            .split(',')
            .map(|p| {
                p.parse::<f64>()
                    .map_err(|e| format!("--gauntlet-p {p}: {e}"))
            })
            .collect::<Result<_, _>>()?,
        _ => vec![gauntlet_frac / gauntlet.len().max(1) as f64; gauntlet.len()],
    };
    if gauntlet_p.len() != gauntlet.len() || gauntlet_p.iter().sum::<f64>() > 1.0 + 1e-9 {
        return Err("--gauntlet-p needs one probability per partner, summing to at most 1".into());
    }
    let temperature = real(args, "--temp", 1.0)? as f32;
    let games = number(args, "--games", 100)?;
    let base = number(args, "--seed", 1)?;
    let first_id = number(args, "--first-id", 0)?;
    let out = required("--out")?;
    let file = std::fs::File::create(format!("{out}.bin")).map_err(|e| e.to_string())?;
    let shard = Mutex::new(std::io::BufWriter::with_capacity(1 << 20, file));
    let totals = Mutex::new(Totals::default());
    // E33 `--teach K:W:H:Z:G`: each recorded learner seat is, with probability
    // `--teach-frac`, a teaching search seat: it plays as the learner does, and its
    // searches go to `<out>.search.jsonl` as targets. Without it nothing changes.
    let teach = match flag(args, "--teach") {
        Some(text) if !text.is_empty() => Some(search::SearchSpec::parse(text)?),
        _ => None,
    };
    let teach_frac = real(args, "--teach-frac", 1.0)?;
    let teach_knowledge = knowledge(args, decks)?;
    let hands = match number(args, "--hands", 0)? {
        0 => None,
        n => Some(HandLog {
            n: n as usize,
            frac: real(args, "--hands-frac", 1.0)?,
            knowledge: knowledge(args, decks)?,
        }),
    };
    let with_hands;
    let shared = match &hands {
        Some(log) => {
            with_hands = Shared {
                hands: Some(log),
                ..*shared
            };
            &with_hands
        }
        None => shared,
    };
    let hand_file = match hands {
        Some(_) => {
            let file =
                std::fs::File::create(format!("{out}.hands.jsonl")).map_err(|e| e.to_string())?;
            Some(Mutex::new(std::io::BufWriter::new(file)))
        }
        None => None,
    };
    let log = match teach {
        Some(_) => {
            let file =
                std::fs::File::create(format!("{out}.search.jsonl")).map_err(|e| e.to_string())?;
            Some(Mutex::new(std::io::BufWriter::new(file)))
        }
        None => None,
    };
    let n = decks.len() as u64;
    let errors = run_workers(number(args, "--workers", 3)? as usize, games, |t| {
        let id = first_id + t;
        let mut rng =
            Rng(base.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let i = rng.below(n);
        let j = (i + 1 + rng.below(n - 1)) % n;
        let on_play = if id.is_multiple_of(2) {
            Seat::FIRST
        } else {
            Seat::SECOND
        };
        let seed = rng.next();
        let learner_seat = |record| {
            Seated::Mlp(MlpSeat {
                net: &learner,
                greedy: false,
                temperature,
                record,
            })
        };
        let seated = [decks[i as usize].as_slice(), decks[j as usize].as_slice()];
        let mut seats = [learner_seat(true), learner_seat(true)];
        let mut opponent = -1i16;
        let mut mask = 3u8;
        let partner = if gauntlet.is_empty() {
            None
        } else {
            let u = rng.unit();
            let mut below = 0.0;
            gauntlet_p.iter().position(|p| {
                below += p;
                u < below
            })
        };
        if let Some(k) = partner {
            let s = rng.below(2) as usize;
            let seat = if s == 0 { Seat::FIRST } else { Seat::SECOND };
            let (side, known) = &gauntlet[k];
            let basis = known.basis_for_seat(seated, seat);
            seats[s] = side.seat(rng.next(), basis.as_ref())?;
            opponent = -2 - k as i16;
            mask = if s == 0 { 2 } else { 1 };
        } else if !pool.is_empty() && rng.unit() < pool_frac {
            let k = rng.below(pool.len() as u64) as usize;
            let s = rng.below(2) as usize;
            seats[s] = Seated::Mlp(MlpSeat {
                net: &pool[k],
                greedy: false,
                temperature,
                record: false,
            });
            opponent = k as i16;
            mask = if s == 0 { 2 } else { 1 };
        }
        if let Some(spec) = teach {
            for (s, seat) in [Seat::FIRST, Seat::SECOND].into_iter().enumerate() {
                if mask & (1 << s) != 0 && rng.unit() < teach_frac {
                    seats[s] = Seated::Search(search::SearchSeat {
                        net: &learner,
                        spec,
                        basis: teach_knowledge.basis_for_seat(seated, seat),
                        seed: rng.next(),
                        record: true,
                        greedy: false,
                        temperature,
                        teach: true,
                        belief: None,
                        follow: None,
                    });
                }
            }
        }
        let result = play(shared, &mut seats, seed, seated, on_play, &mut rng)?;
        write_block(&shard, id as u32, &result, opponent, mask)?;
        if let Some(log) = &log {
            let mut log = log.lock().map_err(|_| "log lock")?;
            for line in &result.search_log {
                let mut line = line.clone();
                line["game"] = id.into();
                writeln!(log, "{line}").map_err(|e| e.to_string())?;
            }
        }
        if let Some(file) = &hand_file {
            let mut file = file.lock().map_err(|_| "hands lock")?;
            for line in &result.hand_log {
                let mut line = line.clone();
                line["game"] = id.into();
                writeln!(file, "{line}").map_err(|e| e.to_string())?;
            }
        }
        totals
            .lock()
            .map_err(|_| "totals lock")?
            .add(&result, [mask & 1 != 0, mask & 2 != 0]);
        Ok(())
    });
    shard
        .into_inner()
        .map_err(|_| "shard lock poisoned")?
        .flush()
        .map_err(|e| e.to_string())?;
    if let Some(log) = log {
        log.into_inner()
            .map_err(|_| "log lock poisoned")?
            .flush()
            .map_err(|e| e.to_string())?;
    }
    if let Some(file) = hand_file {
        file.into_inner()
            .map_err(|_| "hands lock poisoned")?
            .flush()
            .map_err(|e| e.to_string())?;
    }
    let mut totals = totals.into_inner().map_err(|_| "totals lock")?;
    totals.errors = errors;
    Ok(
        serde_json::json!({ "mode": "selfplay", "hands": hands.as_ref().map(|h| h.n), "belief_size": shared.vocab.belief_size(), "hands_frac": hands.as_ref().map(|h| h.frac), "teach": teach.map(|t| t.label()), "teach_frac": teach_frac, "pool": pool.len(), "pool_frac": pool_frac, "gauntlet": flag(args, "--gauntlet").unwrap_or(""), "gauntlet_p": gauntlet_p, "temperature": temperature, "totals": totals }),
    )
}

/// `run_h2h_internal`'s per-pair helpers, which are crate-private.
fn pair_on_play(seed: u64) -> Seat {
    if seed % 2 == 1 {
        Seat::SECOND
    } else {
        Seat::FIRST
    }
}

fn pair_bot_seeds(seed: u64) -> (u64, u64) {
    let base = seed.wrapping_mul(0x9E37_79B9);
    if seed % 2 == 1 {
        (base ^ 0xB2, base ^ 0xA1)
    } else {
        (base ^ 0xA1, base ^ 0xB2)
    }
}

enum Side {
    Mlp(Box<Net>),
    /// `msearch:K:W:H:Z:G:<weights>`: the net with decision-time search
    /// (`msearch-hand:` / `msearch-full:` search oracle worlds instead).
    /// `msearch-belief:R:K:W:H:Z:G:<belief>:<weights>` (E34): honest worlds, `R`
    /// draws per world, kept by the belief's score of the opponent's hand.
    /// `mseq:SCOPE:RANK:FOLLOW:P:D:B:K:W:H:Z:G:<weights>` (E41): msearch with up to `P`
    /// multi-step plans among the candidates (`plan.rs`).
    Search(Box<Net>, search::SearchSpec, Option<Box<belief::Belief>>),
    Spec(PlayerSpec),
}

impl Side {
    fn parse(text: &str, vocabulary: &Vocab) -> Result<Side, String> {
        let (vocab, belief_size) = (vocabulary.size, vocabulary.belief_size());
        if let Some(path) = text.strip_prefix("mlp:") {
            return Ok(Side::Mlp(Box::new(Net::load(path, vocab)?)));
        }
        if let Some(rest) = text.strip_prefix("msearch-belief:") {
            let parts: Vec<&str> = rest.splitn(8, ':').collect();
            let want = || format!("{text}: want msearch-belief:R:K:W:H:Z:G:<belief>:<weights>");
            if parts.len() != 8 {
                return Err(want());
            }
            let mut spec = search::SearchSpec::parse(&parts[1..6].join(":"))?;
            spec.proposals = parts[0].parse().map_err(|_| want())?;
            if spec.proposals < 2 {
                return Err(format!("{text}: R must be at least 2"));
            }
            let net = Net::load(parts[7], vocab)?;
            let belief = belief::Belief::load(parts[6], belief_size, net.trunk_width())?;
            return Ok(Side::Search(Box::new(net), spec, Some(Box::new(belief))));
        }
        if let Some(rest) = text.strip_prefix("mseq:") {
            let parts: Vec<&str> = rest.splitn(12, ':').collect();
            if parts.len() != 12 {
                return Err(format!(
                    "{text}: want mseq:SCOPE:RANK:FOLLOW:P:D:B:K:W:H:Z:G:<weights>"
                ));
            }
            let mut spec = search::SearchSpec::parse(&parts[6..11].join(":"))?;
            spec.plan = Some(plan::PlanSpec::parse(&parts[..6])?);
            return Ok(Side::Search(
                Box::new(Net::load(parts[11], vocab)?),
                spec,
                None,
            ));
        }
        // msearch-hand / msearch-full: oracle worlds (E30, research only).
        for (prefix, mode) in [
            ("msearch:", search::WorldMode::Honest),
            ("msearch-hand:", search::WorldMode::OracleHand),
            ("msearch-full:", search::WorldMode::OracleFull),
        ] {
            if let Some(rest) = text.strip_prefix(prefix) {
                let parts: Vec<&str> = rest.splitn(6, ':').collect();
                if parts.len() != 6 {
                    return Err(format!("{text}: want {prefix}K:W:H:Z:G:<weights>"));
                }
                let mut spec = search::SearchSpec::parse(&parts[..5].join(":"))?;
                spec.mode = mode;
                return Ok(Side::Search(
                    Box::new(Net::load(parts[5], vocab)?),
                    spec,
                    None,
                ));
            }
        }
        Ok(Side::Spec(PlayerSpec::parse(text)?))
    }

    /// Whether the side is the net (its probes and search counters are reported).
    fn is_net(&self) -> bool {
        matches!(self, Side::Mlp(_) | Side::Search(..))
    }

    fn seat(
        &self,
        seed: u64,
        basis: Option<&decklogic_sim::hypothetical::world::KnowledgeBasis>,
    ) -> Result<Seated<'_>, String> {
        Ok(match self {
            Side::Mlp(net) => Seated::Mlp(MlpSeat {
                net,
                greedy: true,
                temperature: 1.0,
                record: false,
            }),
            Side::Search(net, spec, belief) => Seated::Search(search::SearchSeat {
                net,
                belief: belief.as_deref(),
                spec: *spec,
                basis: basis.cloned(),
                seed,
                record: false,
                greedy: true,
                temperature: 1.0,
                teach: false,
                follow: None,
            }),
            Side::Spec(spec) => Seated::Other(spec.build(seed, basis)?, false),
        })
    }
}

/// `--knowledge`: `format-pool-v1` (the pod's card pool, default) or
/// `blind-public-v1`.
fn knowledge(args: &[String], decks: &[Vec<GrpId>]) -> Result<MatchKnowledge, String> {
    knowledge_named(flag(args, "--knowledge").unwrap_or("format-pool-v1"), decks)
}

fn knowledge_named(name: &str, decks: &[Vec<GrpId>]) -> Result<MatchKnowledge, String> {
    match name {
        "format-pool-v1" => Ok(MatchKnowledge::FormatPoolV1 {
            opponent_pool: decks.iter().flatten().copied().collect(),
        }),
        "blind-public-v1" => Ok(MatchKnowledge::BlindPublicV1),
        other => Err(format!("unknown knowledge {other}")),
    }
}

fn imitate(
    args: &[String],
    shared: &Shared<'_>,
    decks: &[Vec<GrpId>],
) -> Result<serde_json::Value, String> {
    let required = |name: &str| flag(args, name).ok_or(format!("needs {name}"));
    let teacher = PlayerSpec::parse(required("--teacher")?)?;
    let student = flag(args, "--student")
        .map(|path| Net::load(path, shared.vocab.size))
        .transpose()?;
    let beta = real(args, "--beta", 0.0)?;
    let temperature = real(args, "--temp", 1.0)? as f32;
    let knowledge = knowledge(args, decks)?;
    let games = number(args, "--games", 100)?;
    let base = number(args, "--seed", 1)?;
    let first_id = number(args, "--first-id", 0)?;
    let out = required("--out")?;
    let file = std::fs::File::create(format!("{out}.bin")).map_err(|e| e.to_string())?;
    let shard = Mutex::new(std::io::BufWriter::with_capacity(1 << 20, file));
    let totals = Mutex::new(Totals::default());
    let n = decks.len() as u64;
    let errors = run_workers(number(args, "--workers", 3)? as usize, games, |t| {
        let id = first_id + t;
        let mut rng =
            Rng(base.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let i = rng.below(n);
        let j = (i + 1 + rng.below(n - 1)) % n;
        let on_play = if id.is_multiple_of(2) {
            Seat::FIRST
        } else {
            Seat::SECOND
        };
        let seed = rng.next();
        let seated = [decks[i as usize].as_slice(), decks[j as usize].as_slice()];
        let mut bot = |seat: Seat| -> Result<Seated<'_>, String> {
            let basis = knowledge.basis_for_seat(seated, seat);
            let teacher = teacher.build(rng.next(), basis.as_ref())?;
            Ok(match &student {
                Some(net) => Seated::Dagger(
                    MlpSeat {
                        net,
                        greedy: false,
                        temperature,
                        record: true,
                    },
                    teacher,
                    beta,
                ),
                None => Seated::Other(teacher, true),
            })
        };
        let mut seats = [bot(Seat::FIRST)?, bot(Seat::SECOND)?];
        let result = play(shared, &mut seats, seed, seated, on_play, &mut rng)?;
        write_block(&shard, id as u32, &result, -1, 3)?;
        totals
            .lock()
            .map_err(|_| "totals lock")?
            .add(&result, [true, true]);
        Ok(())
    });
    shard
        .into_inner()
        .map_err(|_| "shard lock poisoned")?
        .flush()
        .map_err(|e| e.to_string())?;
    let mut totals = totals.into_inner().map_err(|_| "totals lock")?;
    totals.errors = errors;
    Ok(
        serde_json::json!({ "mode": "imitate", "teacher": required("--teacher")?, "student": flag(args, "--student"), "beta": beta, "totals": totals }),
    )
}

/// `searchplay` (E29): games with the searching net in both seats, for expert
/// iteration. Deals as `imitate`. Every decision with more than one action is
/// recorded with the net's logits and value; `chosen` is the action played (the
/// search's pick where it ran) and the row's spare byte has bit 0 set when the
/// search ran and bit 1 when it overrode the net. `<out>.search.jsonl` has one line
/// per searched decision (`game`, `row`, candidates, per-world values, pick).
/// With `--plan`, its `v` rows also hold the plans' values, after the single
/// actions', and `plans` describes them.
fn searchplay(
    args: &[String],
    shared: &Shared<'_>,
    decks: &[Vec<GrpId>],
) -> Result<serde_json::Value, String> {
    let required = |name: &str| flag(args, name).ok_or(format!("needs {name}"));
    let net = Net::load(required("--net")?, shared.vocab.size)?;
    let mut spec = search::SearchSpec::parse(required("--spec")?)?;
    // E41 `--plan SCOPE:RANK:FOLLOW:P:D:B`: plans among the candidates (`plan.rs`).
    if let Some(text) = flag(args, "--plan").filter(|t| !t.is_empty()) {
        spec.plan = Some(plan::PlanSpec::parse(&text.split(':').collect::<Vec<_>>())?);
    }
    let temperature = real(args, "--temp", 0.0)? as f32;
    let knowledge = knowledge(args, decks)?;
    let games = number(args, "--games", 100)?;
    let base = number(args, "--seed", 1)?;
    let first_id = number(args, "--first-id", 0)?;
    let out = required("--out")?;
    let file = std::fs::File::create(format!("{out}.bin")).map_err(|e| e.to_string())?;
    let shard = Mutex::new(std::io::BufWriter::with_capacity(1 << 20, file));
    let log_file =
        std::fs::File::create(format!("{out}.search.jsonl")).map_err(|e| e.to_string())?;
    let log = Mutex::new(std::io::BufWriter::new(log_file));
    let totals = Mutex::new(Totals::default());
    let n = decks.len() as u64;
    let errors = run_workers(number(args, "--workers", 3)? as usize, games, |t| {
        let id = first_id + t;
        let mut rng =
            Rng(base.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let i = rng.below(n);
        let j = (i + 1 + rng.below(n - 1)) % n;
        let on_play = if id.is_multiple_of(2) {
            Seat::FIRST
        } else {
            Seat::SECOND
        };
        let seed = rng.next();
        let seated = [decks[i as usize].as_slice(), decks[j as usize].as_slice()];
        let mut seat_for = |seat: Seat| -> Seated<'_> {
            Seated::Search(search::SearchSeat {
                net: &net,
                spec,
                basis: knowledge.basis_for_seat(seated, seat),
                seed: rng.next(),
                record: true,
                greedy: temperature <= 0.0,
                temperature: temperature.max(1e-3),
                teach: false,
                belief: None,
                follow: None,
            })
        };
        let mut seats = [seat_for(Seat::FIRST), seat_for(Seat::SECOND)];
        let result = play(shared, &mut seats, seed, seated, on_play, &mut rng)?;
        write_block(&shard, id as u32, &result, -1, 3)?;
        {
            let mut log = log.lock().map_err(|_| "log lock")?;
            for line in &result.search_log {
                let mut line = line.clone();
                line["game"] = id.into();
                line["decks"] = serde_json::json!([i, j]);
                writeln!(log, "{line}").map_err(|e| e.to_string())?;
            }
        }
        totals
            .lock()
            .map_err(|_| "totals lock")?
            .add(&result, [true, true]);
        Ok(())
    });
    shard
        .into_inner()
        .map_err(|_| "shard lock poisoned")?
        .flush()
        .map_err(|e| e.to_string())?;
    log.into_inner()
        .map_err(|_| "log lock poisoned")?
        .flush()
        .map_err(|e| e.to_string())?;
    let mut totals = totals.into_inner().map_err(|_| "totals lock")?;
    totals.errors = errors;
    Ok(serde_json::json!({
        "mode": "searchplay", "net": required("--net")?, "spec": spec.label(),
        "temp": temperature, "games": games, "totals": totals,
    }))
}

fn eval(
    args: &[String],
    shared: &Shared<'_>,
    decks: &[Vec<GrpId>],
) -> Result<serde_json::Value, String> {
    let required = |name: &str| flag(args, name).ok_or(format!("needs {name}"));
    let a = Side::parse(required("--a")?, shared.vocab)?;
    let b = Side::parse(required("--b")?, shared.vocab)?;
    let knowledge = knowledge(args, decks)?;
    let per = number(args, "--pairs", 1)?;
    let base = number(args, "--seed", 1)?;
    let mut deck_pairs = Vec::new();
    for i in 0..decks.len() {
        for j in i + 1..decks.len() {
            deck_pairs.push((i, j));
        }
    }
    let total = deck_pairs.len() as u64 * per;
    // A limited run strides evenly over every pair instead of taking a prefix.
    let tasks = number(args, "--limit", total)?.min(total);
    let scores = Mutex::new(Vec::<(u64, f64, serde_json::Value)>::new());
    let totals = Mutex::new(Totals::default());
    let mlp = [a.is_net(), b.is_net()];
    let errors = run_workers(number(args, "--workers", 3)? as usize, tasks, |task| {
        let t = task * total / tasks;
        let (i, j) = deck_pairs[(t / per) as usize];
        let seated = [decks[i].as_slice(), decks[j].as_slice()];
        let seed = base.wrapping_add(t);
        let (a_seed, b_seed) = pair_bot_seeds(seed);
        let on_play = pair_on_play(seed);
        let mut score = 0.0;
        // A pair counts only when both games finish, so a failure cannot half-count it.
        let mut played = Vec::with_capacity(2);
        let mut a_scores = Vec::with_capacity(2);
        for a_seat in [Seat::FIRST, Seat::SECOND] {
            let a_basis = knowledge.basis_for_seat(seated, a_seat);
            let b_basis = knowledge.basis_for_seat(seated, a_seat.other());
            let first = a.seat(a_seed, a_basis.as_ref())?;
            let second = b.seat(b_seed, b_basis.as_ref())?;
            let mut seats = if a_seat == Seat::FIRST {
                [first, second]
            } else {
                [second, first]
            };
            let mut rng = Rng(seed);
            let result = play(shared, &mut seats, seed, seated, on_play, &mut rng)?;
            let a_score = match result.winner {
                Some(w) if w == a_seat => 1.0,
                Some(_) => 0.0,
                None => 0.5,
            };
            score += a_score;
            a_scores.push(a_score);
            let seat_is_mlp = if a_seat == Seat::FIRST {
                mlp
            } else {
                [mlp[1], mlp[0]]
            };
            // Probes describe side A only.
            let only_a = [
                seat_is_mlp[0] && a_seat == Seat::FIRST,
                seat_is_mlp[1] && a_seat == Seat::SECOND,
            ];
            played.push((result, only_a));
        }
        // Deck i sits in the first seat, so side A plays deck i in the first game
        // and deck j in the second.
        let games = serde_json::json!({
            "decks": [i, j],
            "a_score": a_scores,
            "turns": played.iter().map(|(r, _)| r.turns).collect::<Vec<_>>(),
            "capped": played.iter().map(|(r, _)| r.capped).collect::<Vec<_>>(),
        });
        let mut totals = totals.lock().map_err(|_| "totals lock")?;
        for (result, only_a) in &played {
            totals.add(result, *only_a);
        }
        drop(totals);
        scores
            .lock()
            .map_err(|_| "scores lock")?
            .push((t, score / 2.0, games));
        Ok(())
    });
    let mut scores = scores.into_inner().map_err(|_| "scores lock")?;
    scores.sort_by_key(|s| s.0);
    let n = scores.len() as f64;
    let mean = scores.iter().map(|s| s.1).sum::<f64>() / n;
    let var = scores.iter().map(|s| (s.1 - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    let mut totals = totals.into_inner().map_err(|_| "totals lock")?;
    totals.errors = errors;
    Ok(serde_json::json!({
        "mode": "eval",
        "a": required("--a")?, "b": required("--b")?,
        "pairs": scores.len(), "score": mean, "paired_se": (var / n).sqrt(),
        "pair_scores": scores.iter().map(|s| s.1).collect::<Vec<_>>(),
        "pair_games": scores.iter().map(|s| s.2.clone()).collect::<Vec<_>>(),
        "totals": totals,
    }))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).cloned().unwrap_or_default();
    let required = |name: &str| flag(&args, name).ok_or(format!("needs {name}"));
    let pack = load_pack(required("--pack")?)?;
    let vocab = encode::vocab_of(&pack);
    let engine = Engine::new(pack).map_err(|e| e.to_string())?;
    let decks = load_decks(required("--decks")?)?;
    let shared = Shared {
        engine: &engine,
        vocab: &vocab,
        config: GameConfig {
            deal_model: DealModel::parse("arena-like-bo1-three-candidate-land-distance-v1")?,
            ..GameConfig::default()
        },
        hands: None,
    };
    let start = std::time::Instant::now();
    let mut report = match mode.as_str() {
        "selfplay" => selfplay(&args, &shared, &decks)?,
        "eval" => eval(&args, &shared, &decks)?,
        "imitate" => imitate(&args, &shared, &decks)?,
        "searchplay" => searchplay(&args, &shared, &decks)?,
        "noise" => noise::noise(&args, &shared, &decks)?,
        "luck" => luck::luck(&args, &shared, &decks)?,
        "encoder" => serde_json::json!({ "mode": "encoder" }),
        _ => {
            return Err(
                "usage: mlp_actor selfplay|eval|imitate|searchplay|noise|luck|encoder --pack P --decks D ..."
                    .into(),
            )
        }
    };
    report["encoder"] = encoder_json(&vocab);
    report["pack_checksum"] = engine.pack_checksum.clone().into();
    // What this build plays on: the engine stamp and the player DeckLogic seats as Deep.
    report["engine"] = decklogic_sim::version::ENGINE_VERSION.into();
    report["deep"] = decklogic_sim::policy::levels::search_level("deep")
        .map(|level| level.player_version())
        .unwrap_or("unknown")
        .into();
    report["wall_s"] = start.elapsed().as_secs_f64().into();
    let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    match flag(&args, "--out") {
        Some(out) => std::fs::write(format!("{out}.json"), &text).map_err(|e| e.to_string())?,
        None => println!("{text}"),
    }
    Ok(())
}
