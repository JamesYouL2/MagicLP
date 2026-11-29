//! MagicLP adapter spike: magiclp-5 plays FRA Limited inside phase-rs.
//!
//! The net answers priority, declare-attackers and declare-blockers prompts;
//! every other prompt (targets, payment, mulligans, modes, ...) goes to
//! phase's own AI at the fallback difficulty.
//!
//! Usage: mlp-adapter <cards_dir> <decks.json> <vocab.json> <weights> <agentA> <agentB>
//!                    <pairs> <seed> [fallback=Medium] [game_timeout_s=300]
//!   agent: mlp | rnd | ai:<Difficulty> | random
//!     mlp    = magiclp net (greedy) on the three prompts, phase AI elsewhere
//!     rnd    = uniform random over the same rows, phase AI elsewhere (control)
//!     ai:X   = phase AI everywhere
//!     random = uniform random legal action everywhere
//! Each pair plays one seed twice with seats swapped (mirrored deals); the
//! score is agentA's share of games won.

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod consts;
mod encode;
mod net;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use encode::{Pending, Question, Row, Vocab};
use engine::ai_support::legal_actions;
use engine::database::{CardDatabase, ComboTable};
use engine::game::deck_loading::{load_and_hydrate_decks, resolve_deck_list, DeckList, PlayerDeckList};
use engine::game::turn_control::authorized_submitters;
use engine::types::actions::GameAction;
use engine::types::format::FormatConfig;
use engine::types::game_state::{GameState, WaitingFor};
use engine::types::player::PlayerId;
use engine::types::Zone;
use phase_ai::config::{create_config_for_players, AiDifficulty, Platform};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Deserialize;

#[derive(Deserialize)]
struct Deck {
    label: String,
    main: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Agent {
    Mlp,
    Rnd,
    Ai(AiDifficulty),
    Random,
}

fn parse_difficulty(s: &str) -> AiDifficulty {
    match s {
        "VeryEasy" => AiDifficulty::VeryEasy,
        "Easy" => AiDifficulty::Easy,
        "Medium" => AiDifficulty::Medium,
        "Hard" => AiDifficulty::Hard,
        "VeryHard" => AiDifficulty::VeryHard,
        _ => panic!("unknown difficulty {s}"),
    }
}

fn parse_agent(s: &str) -> Agent {
    match s {
        "mlp" => Agent::Mlp,
        "rnd" => Agent::Rnd,
        "random" => Agent::Random,
        _ => Agent::Ai(parse_difficulty(s.strip_prefix("ai:").unwrap_or_else(|| panic!("bad agent {s}")))),
    }
}

#[derive(Default)]
struct Stats {
    net_decisions: BTreeMap<&'static str, u64>,
    net_forced: u64,
    net_ns: u128,
    net_calls: u64,
    rejected: BTreeMap<&'static str, u64>,
    fallback_prompts: BTreeMap<String, u64>,
    kinds_chosen: BTreeMap<&'static str, u64>,
    unknown_vocab: BTreeMap<String, u64>,
    stuck: u64,
    timeouts: u64,
}

struct Ctx<'a> {
    net: &'a net::Net,
    vocab: &'a Vocab,
    rng: StdRng,
    st: Stats,
}

impl Ctx<'_> {
    /// Choose among `rows` for `me`; agent is Mlp or Rnd.
    fn pick(&mut self, agent: Agent, state: &GameState, me: PlayerId, q: Question, rows: &[Row], pending: &Pending, label: &'static str) -> usize {
        if rows.len() == 1 {
            self.st.net_forced += 1;
            return 0;
        }
        *self.st.net_decisions.entry(label).or_default() += 1;
        if agent == Agent::Rnd {
            return (self.rng.random::<u64>() as usize) % rows.len();
        }
        let t = Instant::now();
        let enc = encode::encode(self.vocab, state, me, q, rows, pending);
        let out = self.net.forward(&enc);
        self.st.net_ns += t.elapsed().as_nanos();
        self.st.net_calls += 1;
        let mut best = 0;
        for (i, l) in out.logits.iter().enumerate() {
            if *l > out.logits[best] {
                best = i;
            }
        }
        best
    }
}

fn row_label(r: &Row) -> &'static str {
    match r {
        Row::Pass => "pass",
        Row::PlayLand(_) => "play_land",
        Row::Cast(_) => "cast",
        Row::Activate(..) => "activate",
        Row::OtherActivate(_) => "other_activate",
        Row::AddAttacker(..) => "add_attacker",
        Row::DoneAttacking => "done_attacking",
        Row::AddBlock(..) => "add_block",
        Row::DoneBlocking => "done_blocking",
    }
}

/// Returns false if the net path could not act (caller falls back to the AI).
fn net_turn(ctx: &mut Ctx, agent: Agent, state: &mut GameState, me: PlayerId) -> bool {
    match &state.waiting_for {
        WaitingFor::Priority { .. } => {
            let acts = legal_actions(state);
            if acts.is_empty() {
                return false;
            }
            let rows: Vec<Row> = acts.iter().map(Row::of_priority).collect();
            let k = ctx.pick(agent, state, me, Question::Priority, &rows, &Pending::default(), "priority");
            *ctx.st.kinds_chosen.entry(row_label(&rows[k])).or_default() += 1;
            if engine::game::engine::apply(state, me, acts[k].clone()).is_err() {
                *ctx.st.rejected.entry("priority").or_default() += 1;
                return false;
            }
            true
        }
        WaitingFor::DeclareAttackers { valid_attacker_ids, valid_attack_targets, valid_attack_targets_by_attacker, .. } => {
            let ids = valid_attacker_ids.clone();
            let agg = valid_attack_targets.clone();
            let by = valid_attack_targets_by_attacker.clone();
            let mut pending = Pending::default();
            loop {
                let mut rows = Vec::new();
                for c in &ids {
                    if pending.attacks.iter().any(|(a, _)| a == c) {
                        continue;
                    }
                    let ts = match &by {
                        Some(m) => m.get(c).cloned().unwrap_or_default(),
                        None => agg.clone(),
                    };
                    for t in ts {
                        rows.push(Row::AddAttacker(*c, t));
                    }
                }
                if rows.is_empty() {
                    break;
                }
                rows.push(Row::DoneAttacking);
                let k = ctx.pick(agent, state, me, Question::DeclareAttackers, &rows, &pending, "attack");
                *ctx.st.kinds_chosen.entry(row_label(&rows[k])).or_default() += 1;
                match &rows[k] {
                    Row::AddAttacker(c, t) => pending.attacks.push((*c, t.clone())),
                    _ => break,
                }
            }
            let action = GameAction::DeclareAttackers { attacks: pending.attacks, bands: vec![] };
            if engine::game::engine::apply(state, me, action).is_err() {
                *ctx.st.rejected.entry("attack").or_default() += 1;
                return false;
            }
            true
        }
        WaitingFor::DeclareBlockers { valid_blocker_ids, valid_block_targets, .. } => {
            let ids = valid_blocker_ids.clone();
            let targets = valid_block_targets.clone();
            let mut pending = Pending::default();
            loop {
                let mut rows = Vec::new();
                for b in &ids {
                    if pending.blocks.iter().any(|(x, _)| x == b) {
                        continue;
                    }
                    let mut ats = targets.get(b).cloned().unwrap_or_default();
                    ats.sort_by_key(|o| o.0);
                    for a in ats {
                        rows.push(Row::AddBlock(*b, a));
                    }
                }
                if rows.is_empty() {
                    break;
                }
                rows.push(Row::DoneBlocking);
                let k = ctx.pick(agent, state, me, Question::DeclareBlockers, &rows, &pending, "block");
                *ctx.st.kinds_chosen.entry(row_label(&rows[k])).or_default() += 1;
                match &rows[k] {
                    Row::AddBlock(b, a) => pending.blocks.push((*b, *a)),
                    _ => break,
                }
            }
            let action = GameAction::DeclareBlockers { assignments: pending.blocks };
            if engine::game::engine::apply(state, me, action).is_err() {
                *ctx.st.rejected.entry("block").or_default() += 1;
                return false;
            }
            true
        }
        _ => false,
    }
}

fn random_turn(rng: &mut StdRng, state: &mut GameState, me: PlayerId) -> bool {
    let acts = legal_actions(state);
    let mut order: Vec<usize> = (0..acts.len()).collect();
    for k in (1..order.len()).rev() {
        let r = (rng.random::<u64>() as usize) % (k + 1);
        order.swap(k, r);
    }
    order.into_iter().any(|k| engine::game::engine::apply(state, me, acts[k].clone()).is_ok())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 9 {
        eprintln!("usage: mlp-adapter <cards_dir> <decks.json> <vocab.json> <weights> <agentA> <agentB> <pairs> <seed> [fallback] [timeout_s]");
        std::process::exit(2);
    }
    let cards = PathBuf::from(&args[1]);
    let decks: Vec<Deck> = serde_json::from_str(&std::fs::read_to_string(&args[2]).unwrap()).unwrap();
    let vocab = Vocab::load(&args[3]);
    let net = net::Net::load(&args[4], vocab.size).expect("weights");
    let agent_a = parse_agent(&args[5]);
    let agent_b = parse_agent(&args[6]);
    let pairs: u64 = args[7].parse().unwrap();
    let seed: u64 = args[8].parse().unwrap();
    let fallback = parse_difficulty(args.get(9).map(String::as_str).unwrap_or("Medium"));
    let timeout = Duration::from_secs(args.get(10).map(|s| s.parse().unwrap()).unwrap_or(300));

    let db = CardDatabase::from_export(&cards.join("card-data.json")).expect("card db");
    let combos = ComboTable::default();
    let basics = ["Plains", "Island", "Swamp", "Mountain", "Forest"];

    let mut ctx = Ctx { net: &net, vocab: &vocab, rng: StdRng::seed_from_u64(seed ^ 0xadab), st: Stats::default() };
    let mut deck_rng = StdRng::seed_from_u64(seed ^ 0x5eed);
    let (mut score_a, mut games) = (0.0f64, 0u64);
    let mut pair_scores: Vec<f64> = Vec::new();
    let wall = Instant::now();
    for k in 0..pairs {
        let game_seed = seed + k;
        let i = (deck_rng.random::<u64>() as usize) % decks.len();
        let mut j = (deck_rng.random::<u64>() as usize) % decks.len();
        if j == i {
            j = (j + 1) % decks.len();
        }
        let mut pair = 0.0;
        for swap in [false, true] {
            // seat 0 always plays deck i, seat 1 deck j; `swap` moves agent A to seat 1.
            let agents = if swap { [agent_b, agent_a] } else { [agent_a, agent_b] };
            let a_seat = PlayerId(u8::from(swap));
            let list = DeckList {
                player: PlayerDeckList { main_deck: decks[i].main.clone(), ..Default::default() },
                opponent: PlayerDeckList { main_deck: decks[j].main.clone(), ..Default::default() },
                ..Default::default()
            };
            let payload = resolve_deck_list(&db, &combos, &list);
            let mut state = GameState::new(FormatConfig::limited(), 2, game_seed);
            load_and_hydrate_decks(&mut state, &payload, Some(&db));
            engine::game::engine::start_game(&mut state);
            let configs: HashMap<PlayerId, _> = (0..2u8)
                .map(|s| {
                    let d = match agents[s as usize] {
                        Agent::Ai(d) => d,
                        _ => fallback,
                    };
                    (PlayerId(s), create_config_for_players(d, Platform::Native, 2).into_measurement(game_seed + 7919 * u64::from(s)))
                })
                .collect();
            let all: HashSet<PlayerId> = [PlayerId(0), PlayerId(1)].into_iter().collect();
            let session = phase_ai::session::AiSession::arc_from_game(&state);
            let mut ai_rng = StdRng::seed_from_u64(game_seed);
            let start = Instant::now();
            let mut outcome = "over";
            loop {
                if matches!(state.waiting_for, WaitingFor::GameOver { .. }) {
                    break;
                }
                if start.elapsed() > timeout {
                    ctx.st.timeouts += 1;
                    outcome = "timeout";
                    break;
                }
                if matches!(state.waiting_for, WaitingFor::PhysicalContest { .. }) {
                    if !phase_ai::contest::settle_headless_contest(&mut state, &all, &mut ai_rng) {
                        outcome = "stuck";
                        break;
                    }
                    continue;
                }
                let Some(&me) = authorized_submitters(&state).first() else {
                    outcome = "stuck";
                    break;
                };
                let agent = agents[me.0 as usize];
                let done = match agent {
                    Agent::Random => random_turn(&mut ctx.rng, &mut state, me),
                    Agent::Mlp | Agent::Rnd if net_turn(&mut ctx, agent, &mut state, me) => true,
                    _ => {
                        if matches!(agent, Agent::Mlp | Agent::Rnd) {
                            *ctx.st.fallback_prompts.entry(state.waiting_for.variant_name().to_string()).or_default() += 1;
                        }
                        let seats: HashSet<PlayerId> = [me].into_iter().collect();
                        !phase_ai::auto_play::run_ai_actions_bounded_headless(&mut state, &seats, &configs, &mut ai_rng, &session, 1).is_empty()
                    }
                };
                if !done && !matches!(state.waiting_for, WaitingFor::GameOver { .. }) {
                    outcome = "stuck";
                    break;
                }
            }
            if outcome == "stuck" {
                ctx.st.stuck += 1;
            }
            let winner = match &state.waiting_for {
                WaitingFor::GameOver { winner } => *winner,
                _ => None,
            };
            let s = match winner {
                Some(w) if w == a_seat => 1.0,
                Some(_) => 0.0,
                None => 0.5,
            };
            pair += s;
            score_a += s;
            games += 1;
            for o in state.objects.iter().map(|(_, o)| o) {
                if !o.face_down && o.zone != Zone::Library && !basics.contains(&o.name.as_str()) && vocab.of_name(&o.name, o.is_token) == 0 {
                    *ctx.st.unknown_vocab.entry(format!("{}{}", o.name, if o.is_token { " (token)" } else { "" })).or_default() += 1;
                }
            }
            println!(
                "{{\"pair\":{k},\"seed\":{game_seed},\"deck0\":{:?},\"deck1\":{:?},\"a_seat\":{},\"outcome\":\"{outcome}\",\"winner\":{},\"a_score\":{s},\"turns\":{},\"ms\":{}}}",
                decks[i].label, decks[j].label, a_seat.0, winner.map(|p| i64::from(p.0)).unwrap_or(-1), state.turn_number, start.elapsed().as_millis()
            );
        }
        pair_scores.push(pair / 2.0);
    }
    let n = pair_scores.len() as f64;
    let mean = pair_scores.iter().sum::<f64>() / n;
    let var = pair_scores.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    let st = &ctx.st;
    eprintln!(
        "=== A={} vs B={} fallback={fallback:?}: {games} games ({pairs} pairs) in {:.0}s | A score {:.3} ± {:.3} (paired se)",
        args[5], args[6], wall.elapsed().as_secs_f64(), score_a / games as f64, (var / n).sqrt()
    );
    eprintln!("stuck {} timeouts {}", st.stuck, st.timeouts);
    eprintln!("net decisions {:?} (+{} forced), net {:.3} ms/call over {} calls", st.net_decisions, st.net_forced, st.net_ns as f64 / 1e6 / st.net_calls.max(1) as f64, st.net_calls);
    eprintln!("rows chosen {:?}", st.kinds_chosen);
    eprintln!("rejected declarations/actions -> AI fallback {:?}", st.rejected);
    eprintln!("prompts answered by fallback AI for the net seat {:?}", st.fallback_prompts);
    eprintln!("objects with no MagicLP vocab entry {:?}", st.unknown_vocab);
}
