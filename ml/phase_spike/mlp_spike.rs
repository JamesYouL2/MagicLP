//! MagicLP spike: headless FRA Limited games in phase-rs.
//!
//! Usage: mlp-spike <cards_dir> <decks.json> <mode> <games> <seed> [max_actions]
//!   mode: random | ai:<VeryEasy|Easy|Medium|Hard|VeryHard> | mixed:<difficulty>
//!         (mixed = seat 0 random, seat 1 AI)
//! decks.json: [{"label":..., "main":[card names...]}, ...]
//! Prints one JSON line per game and a summary on stderr.

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use engine::ai_support::legal_actions;
use engine::database::{CardDatabase, ComboTable};
use engine::game::deck_loading::{load_and_hydrate_decks, resolve_deck_list, DeckList, PlayerDeckList};
use engine::game::turn_control::authorized_submitters;
use engine::types::format::FormatConfig;
use engine::types::game_state::{GameState, WaitingFor};
use engine::types::player::PlayerId;
use phase_ai::config::{create_config_for_players, AiDifficulty, Platform};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Deserialize;

#[derive(Deserialize)]
struct Deck {
    label: String,
    main: Vec<String>,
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

#[derive(Default)]
struct Stats {
    decisions: u64,       // decisions with >= 2 legal actions (what MagicLP records)
    forced: u64,          // decisions with exactly 1 legal action
    actions: u64,         // all applied actions
    legal_ns: u128,
    apply_ns: u128,
    ai_ns: u128,
    ai_actions: u64,
    apply_errors: u64,
    stuck: u64,
    capped: u64,
    timeouts: u64,
    games: u64,
    p0_wins: u64,
    p1_wins: u64,
    draws: u64,
    turns: u64,
    action_count_hist: BTreeMap<usize, u64>,
    prompt_kinds: BTreeMap<String, u64>,
    action_kinds: BTreeMap<String, u64>,
}

fn action_kind(a: &engine::types::actions::GameAction) -> String {
    let s = format!("{a:?}");
    s.split(|c: char| c == ' ' || c == '{' || c == '(').next().unwrap_or("").to_string()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!("usage: mlp-spike <cards_dir> <decks.json> <mode> <games> <seed> [max_actions] [game_timeout_s]");
        std::process::exit(2);
    }
    let cards = PathBuf::from(&args[1]);
    let decks: Vec<Deck> = serde_json::from_str(&std::fs::read_to_string(&args[2]).unwrap()).unwrap();
    let mode = args[3].clone();
    let games: u64 = args[4].parse().unwrap();
    let seed: u64 = args[5].parse().unwrap();
    let max_actions: u64 = args.get(6).map(|s| s.parse().unwrap()).unwrap_or(5000);
    let game_timeout = Duration::from_secs(args.get(7).map(|s| s.parse().unwrap()).unwrap_or(120));

    let t0 = Instant::now();
    let db = CardDatabase::from_export(&cards.join("card-data.json")).expect("card db");
    eprintln!("db loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let combos = ComboTable::default();

    // Which deck cards resolve?
    let mut missing: BTreeMap<String, u32> = BTreeMap::new();
    for d in &decks {
        for n in &d.main {
            if db.get_face_by_name(n).is_none() && db.get_by_name(n).is_none() {
                *missing.entry(n.clone()).or_default() += 1;
            }
        }
    }
    eprintln!("deck cards not found by name: {} distinct: {:?}", missing.len(), missing.keys().take(40).collect::<Vec<_>>());

    let (random_seats, ai_difficulty): (HashSet<PlayerId>, Option<AiDifficulty>) = if mode == "random" {
        ([PlayerId(0), PlayerId(1)].into_iter().collect(), None)
    } else if let Some(d) = mode.strip_prefix("ai:") {
        (HashSet::new(), Some(parse_difficulty(d)))
    } else if let Some(d) = mode.strip_prefix("mixed:") {
        ([PlayerId(0)].into_iter().collect(), Some(parse_difficulty(d)))
    } else {
        panic!("bad mode {mode}")
    };

    let mut st = Stats::default();
    let mut rng = StdRng::seed_from_u64(seed ^ 0x5eed);
    let wall = Instant::now();
    for g in 0..games {
        let game_seed = seed + g;
        let i = (rng.random::<u64>() as usize) % decks.len();
        let mut j = (rng.random::<u64>() as usize) % decks.len();
        if j == i {
            j = (j + 1) % decks.len();
        }
        let list = DeckList {
            booster_pack_pool: None,
            player: PlayerDeckList { main_deck: decks[i].main.clone(), ..Default::default() },
            opponent: PlayerDeckList { main_deck: decks[j].main.clone(), ..Default::default() },
            ..Default::default()
        };
        let payload = resolve_deck_list(&db, &combos, &list);
        let mut state = GameState::new(FormatConfig::limited(), 2, game_seed);
        load_and_hydrate_decks(&mut state, &payload, Some(&db));
        engine::game::engine::start_game(&mut state);

        let ai_seats: HashSet<PlayerId> = [PlayerId(0), PlayerId(1)]
            .into_iter()
            .filter(|p| !random_seats.contains(p))
            .collect();
        let ai_configs: HashMap<PlayerId, _> = match ai_difficulty {
            Some(d) => {
                let c = create_config_for_players(d, Platform::Native, 2).into_measurement(game_seed);
                ai_seats.iter().map(|p| (*p, c.clone())).collect()
            }
            None => HashMap::new(),
        };
        let all_seats: HashSet<PlayerId> = [PlayerId(0), PlayerId(1)].into_iter().collect();
        let session = phase_ai::session::AiSession::arc_from_game(&state);
        let mut ai_rng = StdRng::seed_from_u64(game_seed);
        let gstart = Instant::now();
        let mut n_actions = 0u64;
        let mut outcome = "over";
        loop {
            if matches!(state.waiting_for, WaitingFor::GameOver { .. }) {
                break;
            }
            if n_actions >= max_actions {
                st.capped += 1;
                outcome = "capped";
                break;
            }
            if gstart.elapsed() > game_timeout {
                st.timeouts += 1;
                outcome = "timeout";
                break;
            }
            if matches!(state.waiting_for, WaitingFor::PhysicalContest { .. }) {
                if !phase_ai::contest::settle_headless_contest(&mut state, &all_seats, &mut ai_rng) {
                    st.stuck += 1;
                    outcome = "stuck_contest";
                    break;
                }
                continue;
            }
            let submitters = authorized_submitters(&state);
            let Some(&actor) = submitters.first() else {
                st.stuck += 1;
                outcome = "no_actor";
                break;
            };
            *st.prompt_kinds.entry(state.waiting_for.variant_name().to_string()).or_default() += 1;
            if random_seats.contains(&actor) {
                let t = Instant::now();
                let acts = legal_actions(&state);
                st.legal_ns += t.elapsed().as_nanos();
                if acts.is_empty() {
                    st.stuck += 1;
                    outcome = "no_actions";
                    break;
                }
                *st.action_count_hist.entry(acts.len().min(64)).or_default() += 1;
                if acts.len() == 1 {
                    st.forced += 1;
                } else {
                    st.decisions += 1;
                }
                let mut order: Vec<usize> = (0..acts.len()).collect();
                // shuffle
                for k in (1..order.len()).rev() {
                    let r = (rng.random::<u64>() as usize) % (k + 1);
                    order.swap(k, r);
                }
                let mut applied = false;
                for &k in &order {
                    let a = acts[k].clone();
                    *st.action_kinds.entry(action_kind(&a)).or_default() += 1;
                    let t = Instant::now();
                    let r = engine::game::engine::apply(&mut state, actor, a);
                    st.apply_ns += t.elapsed().as_nanos();
                    match r {
                        Ok(_) => {
                            applied = true;
                            break;
                        }
                        Err(_) => st.apply_errors += 1,
                    }
                }
                if !applied {
                    st.stuck += 1;
                    outcome = "all_rejected";
                    break;
                }
                n_actions += 1;
                st.actions += 1;
            } else {
                let t = Instant::now();
                let res = phase_ai::auto_play::run_ai_actions_bounded_headless(
                    &mut state, &ai_seats, &ai_configs, &mut ai_rng, &session, 1,
                );
                st.ai_ns += t.elapsed().as_nanos();
                if res.is_empty() {
                    if matches!(state.waiting_for, WaitingFor::GameOver { .. }) {
                        break;
                    }
                    st.stuck += 1;
                    outcome = "ai_stuck";
                    break;
                }
                st.ai_actions += res.len() as u64;
                n_actions += res.len() as u64;
                st.actions += res.len() as u64;
            }
        }
        let winner = match &state.waiting_for {
            WaitingFor::GameOver { winner } => *winner,
            _ => None,
        };
        match winner {
            Some(PlayerId(0)) => st.p0_wins += 1,
            Some(_) => st.p1_wins += 1,
            None => st.draws += 1,
        }
        st.games += 1;
        st.turns += state.turn_number as u64;
        println!(
            "{{\"game\":{g},\"seed\":{game_seed},\"p0\":{:?},\"p1\":{:?},\"outcome\":\"{outcome}\",\"winner\":{},\"turns\":{},\"actions\":{n_actions},\"ms\":{},\"waiting\":{:?}}}",
            decks[i].label,
            decks[j].label,
            winner.map(|p| p.0 as i64).unwrap_or(-1),
            state.turn_number,
            gstart.elapsed().as_millis(),
            state.waiting_for.variant_name(),
        );
    }
    let secs = wall.elapsed().as_secs_f64();
    eprintln!("=== mode {mode}: {} games in {secs:.1}s ({:.2} games/s)", st.games, st.games as f64 / secs);
    eprintln!(
        "outcomes: p0 {} p1 {} none {} | capped {} timeouts {} stuck {} | avg turns {:.1}",
        st.p0_wins, st.p1_wins, st.draws, st.capped, st.timeouts, st.stuck,
        st.turns as f64 / st.games.max(1) as f64
    );
    eprintln!(
        "actions {} ({:.0}/s overall, {:.0}/game) | random-seat decisions {} (+{} forced), apply errors {}",
        st.actions, st.actions as f64 / secs, st.actions as f64 / st.games.max(1) as f64,
        st.decisions, st.forced, st.apply_errors
    );
    let rnd = (st.decisions + st.forced).max(1) as f64;
    eprintln!(
        "random seat: legal_actions {:.1} us/call, apply {:.1} us/call, => {:.0} decisions/s per core (engine only)",
        st.legal_ns as f64 / 1e3 / rnd,
        st.apply_ns as f64 / 1e3 / rnd,
        rnd / ((st.legal_ns + st.apply_ns) as f64 / 1e9).max(1e-9)
    );
    if st.ai_actions > 0 {
        eprintln!(
            "ai seat: {} actions, {:.2} ms/action",
            st.ai_actions,
            st.ai_ns as f64 / 1e6 / st.ai_actions as f64
        );
    }
    eprintln!("legal-action count histogram (random seat): {:?}", st.action_count_hist);
    eprintln!("prompt kinds: {:?}", st.prompt_kinds);
    eprintln!("action kinds tried: {:?}", st.action_kinds);
}
