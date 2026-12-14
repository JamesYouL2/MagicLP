//! `mlp_lib`: MagicLP on DeckLogic's public simulator library.
//!
//! The typed actor (`mlp_actor`, the repository root) links the simulator's
//! source. This one loads the prebuilt `decklogic_simlib` shared library of a
//! decklogic-botkit release and reads each decision as the bot protocol's JSON
//! (`encode_json.rs`), so it builds and runs with no access to DeckLogic.
//!
//!     mlp_lib info --lib LIBRARY
//!     mlp_lib eval --lib LIBRARY --pack P --decks D --a SIDE --b SIDE
//!             [--knowledge format-pool-v1] [--pairs 1] [--limit N] [--seed 1]
//!             [--workers 3] [--out NAME]
//!
//! A SIDE is `mlp:<weights>` (the net, greedy) or a player the library seats:
//! `random`, `beginner`, `quick`, `deep`, or an engine label such as
//! `deep-format-v26`. `eval` deals the games `mlp_actor eval` deals for the same
//! arguments (deck pairs, seeds, seat on the play, bot seeds) and writes a
//! report of the same shape, so on one engine the two routes play identical games.
//!
//! Only `mlp-enc-v3` weights are played: the v2 encoder (MagicLP-1 and -2)
//! reads simulator state that the protocol's JSON does not carry.

// The shared files also serve the typed actor, which uses more of them.
#[allow(dead_code)]
#[path = "../src-tauri/sim/examples/mlp_actor/encode_core.rs"]
mod encode_core;
/// What `net.rs` and `encode_json.rs` name `crate::encode`.
mod encode {
    pub use crate::encode_core::*;
}
#[path = "../src-tauri/sim/examples/mlp_actor/encode_json.rs"]
mod encode_json;
#[allow(dead_code)]
#[path = "../src-tauri/sim/examples/mlp_actor/net.rs"]
mod net;

use decklogic_simlib_client::{Bot, BotSpec, Engine, Game, GameSpec, Library};
use encode::{Vocab, F_ARG, F_GLOBAL, F_OBJ, MAX_REFS};
use net::Net;
use serde_json::Value;
use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// The deal model every MagicLP experiment plays (`mlp_actor`'s `GameConfig`).
const DEAL_MODEL: &str = "arena-like-bo1-three-candidate-land-distance-v1";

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

fn ns(since: Instant) -> u64 {
    since.elapsed().as_nanos() as u64
}

fn load_pack(path: &str) -> Result<Value, String> {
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
    serde_json::from_slice(&bytes).map_err(|e| format!("{path}: {e}"))
}

/// `encode::vocab_of` from the pack file's JSON: its cards' grp ids, its token
/// count and each basic land's printings.
fn vocab_of(pack: &Value) -> Result<Vocab, String> {
    let rows = |key: &str| {
        pack[key]
            .as_array()
            .ok_or(format!("the pack has no {key} list"))
    };
    let grp = |v: &Value| {
        v.as_u64()
            .and_then(|g| u32::try_from(g).ok())
            .ok_or("the pack has a grp id that is not a number".to_string())
    };
    let ids = rows("cards")?
        .iter()
        .map(|card| grp(&card["grp_id"]))
        .collect::<Result<Vec<u32>, String>>()?;
    let basics = rows("basic_lands")?
        .iter()
        .map(|land| {
            land["grp_ids"]
                .as_array()
                .ok_or("a basic land has no grp_ids".to_string())?
                .iter()
                .map(grp)
                .collect::<Result<Vec<u32>, String>>()
        })
        .collect::<Result<Vec<Vec<u32>>, String>>()?;
    Ok(Vocab::from_parts(&ids, rows("tokens")?.len(), &basics))
}

/// One or more comma-separated pod files, concatenated in order.
fn load_decks(paths: &str) -> Result<Vec<Vec<u32>>, String> {
    let mut decks = Vec::new();
    for path in paths.split(',') {
        let pod: PodFile =
            serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
                .map_err(|e| format!("{path}: {e}"))?;
        let (PodFile::List(pod) | PodFile::Population { decks: pod }) = pod;
        decks.extend(pod.into_iter().map(|deck| deck.main));
    }
    Ok(decks)
}

enum Side {
    Mlp(Box<Net>),
    /// A player the library seats, by its name there. `true`: it takes `--knowledge`;
    /// `false`: the library seats it with a knowledge profile of its own.
    Bot(String, bool),
}

impl Side {
    fn parse(text: &str, vocab: &Vocab) -> Result<Side, String> {
        let Some(path) = text.strip_prefix("mlp:") else {
            if text.contains(':') && text.starts_with('m') {
                return Err(format!("{text}: mlp_lib plays mlp:<weights> or a library player"));
            }
            return Ok(Side::Bot(text.to_string(), true));
        };
        let net = Net::load(path, vocab.size)?;
        if net.encoder_version() != 3 {
            return Err(format!(
                "{path}: encoder v{} weights; mlp_lib plays mlp-enc-v3 only",
                net.encoder_version()
            ));
        }
        Ok(Side::Mlp(Box::new(net)))
    }
}

/// What the library's players know about the opponent's deck.
struct Knowledge {
    name: String,
    /// `format-pool-v1`: every card of the pod, with repeats.
    pool: Option<Vec<u32>>,
}

impl Knowledge {
    fn parse(args: &[String], decks: &[Vec<u32>]) -> Result<Knowledge, String> {
        let name = flag(args, "--knowledge").unwrap_or("format-pool-v1");
        let pool = match name {
            "format-pool-v1" => Some(decks.iter().flatten().copied().collect()),
            "blind-public-v1" => None,
            other => return Err(format!("unknown knowledge {other}")),
        };
        Ok(Knowledge {
            name: name.to_string(),
            pool,
        })
    }
}

#[derive(Default, Clone, Copy, serde::Serialize)]
struct Timing {
    /// Starting games, asking who acts and applying answers.
    engine_ns: u64,
    /// The library writing a decision's JSON and this actor parsing it.
    json_ns: u64,
    encode_ns: u64,
    forward_ns: u64,
    other_bot_ns: u64,
    total_ns: u64,
    net_calls: u64,
}

#[derive(Default)]
struct GameResult {
    winner: Option<u8>,
    draw: bool,
    capped: bool,
    /// The turn of the last decision a net seat read. The library's end-of-game
    /// message carries no turn count, so a game between two library players has none.
    turn: Option<u64>,
    decisions: u64,
    /// Decisions a net seat answered with one offered action.
    forced: u64,
    chosen: u64,
    time: Timing,
}

#[derive(Default, serde::Serialize)]
struct Totals {
    games: u64,
    decisions: u64,
    forced: u64,
    chosen: u64,
    first_wins: u64,
    second_wins: u64,
    draws: u64,
    capped: u64,
    errors: u64,
    time: Timing,
}

impl Totals {
    fn add(&mut self, r: &GameResult) {
        self.games += 1;
        self.decisions += r.decisions;
        self.forced += r.forced;
        self.chosen += r.chosen;
        match r.winner {
            Some(0) => self.first_wins += 1,
            Some(_) => self.second_wins += 1,
            None => {}
        }
        self.draws += u64::from(r.draw);
        self.capped += u64::from(r.capped);
        let (t, u) = (&mut self.time, &r.time);
        t.engine_ns += u.engine_ns;
        t.json_ns += u.json_ns;
        t.encode_ns += u.encode_ns;
        t.forward_ns += u.forward_ns;
        t.other_bot_ns += u.other_bot_ns;
        t.total_ns += u.total_ns;
        t.net_calls += u.net_calls;
    }
}

fn bot_spec(name: &str, seat: u8, seed: u64, knowledge: &Knowledge, takes_knowledge: bool) -> BotSpec {
    let mut spec = BotSpec::new(name, seat, seed);
    if takes_knowledge {
        spec.knowledge = Some(knowledge.name.clone());
        spec.pool = knowledge.pool.clone();
    }
    spec
}

/// Seats a library player once to learn how the library will seat it: with
/// `--knowledge`, or (a ladder bot, which refuses one) with its own profile.
/// Returns the side to play and what the report says about it.
fn probe(side: Side, engine: &Engine, decks: &[Vec<u32>], knowledge: &Knowledge) -> Result<(Side, Value), String> {
    let Side::Bot(name, _) = side else {
        return Ok((side, serde_json::json!({ "player": "mlp" })));
    };
    let mut spec = GameSpec::new([decks[0].clone(), decks[1].clone()], 1);
    spec.deal_model = Some(DEAL_MODEL.to_string());
    spec.labels = false;
    let game = engine.game(&spec).map_err(|e| e.to_string())?;
    let mut refused = None;
    for takes_knowledge in [true, false] {
        match game.bot(&bot_spec(&name, 1, 1, knowledge, takes_knowledge)) {
            Ok(bot) => {
                let version = bot.version().map_err(|e| e.to_string())?;
                let knows = if takes_knowledge { knowledge.name.as_str() } else { "the library's own profile" };
                let about = serde_json::json!({ "player": version, "knowledge": knows });
                return Ok((Side::Bot(name, takes_knowledge), about));
            }
            Err(e) => refused = refused.or(Some(e.to_string())),
        }
    }
    Err(format!("{name}: {}", refused.unwrap_or_default()))
}

enum Seated<'a> {
    Mlp(&'a Net),
    Other(Bot),
}

/// The index of the largest logit, the lowest on ties (`mlp_actor`'s greedy `choose`).
fn greedy(logits: &[f32]) -> usize {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    logits.iter().position(|l| *l == max).unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
fn play(
    engine: &Engine,
    vocab: &Vocab,
    sides: [&Side; 2],
    bot_seeds: [u64; 2],
    knowledge: &Knowledge,
    seed: u64,
    decks: [&[u32]; 2],
    on_play: u8,
) -> Result<GameResult, String> {
    let started = Instant::now();
    let mut spec = GameSpec::new([decks[0].to_vec(), decks[1].to_vec()], seed);
    spec.on_play = on_play;
    spec.deal_model = Some(DEAL_MODEL.to_string());
    spec.labels = false;
    let mut game: Game = engine.game(&spec).map_err(|e| e.to_string())?;
    let mut seats = Vec::with_capacity(2);
    for seat in 0..2u8 {
        seats.push(match sides[usize::from(seat)] {
            Side::Mlp(net) => Seated::Mlp(net),
            Side::Bot(name, takes_knowledge) => {
                let spec = bot_spec(name, seat, bot_seeds[usize::from(seat)], knowledge, *takes_knowledge);
                Seated::Other(game.bot(&spec).map_err(|e| format!("{name}: {e}"))?)
            }
        });
    }
    let mut result = GameResult::default();
    result.time.engine_ns = ns(started);
    loop {
        let t = Instant::now();
        let seat = game.seat();
        result.time.engine_ns += ns(t);
        let Some(seat) = seat else { break };
        result.decisions += 1;
        let id = match &mut seats[usize::from(seat)] {
            Seated::Other(bot) => {
                let t = Instant::now();
                let id = bot.choose(&mut game).map_err(|e| e.to_string())?;
                result.time.other_bot_ns += ns(t);
                id
            }
            Seated::Mlp(net) => {
                let t = Instant::now();
                let text = game.decision_text().map_err(|e| e.to_string())?;
                let message: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
                result.time.json_ns += ns(t);
                result.turn = message["observation"]["turn"].as_u64().or(result.turn);
                let actions = message["actions"]
                    .as_array()
                    .filter(|a| !a.is_empty())
                    .ok_or("a decision with no actions")?;
                let index = if actions.len() == 1 {
                    result.forced += 1;
                    0
                } else {
                    let t = Instant::now();
                    let enc = encode_json::encode(
                        vocab,
                        &message["observation"],
                        &message["question"],
                        actions,
                    );
                    result.time.encode_ns += ns(t);
                    let t = Instant::now();
                    let out = net.forward(&enc);
                    result.time.forward_ns += ns(t);
                    result.time.net_calls += 1;
                    result.chosen += 1;
                    greedy(&out.logits)
                };
                actions[index]["id"]
                    .as_u64()
                    .and_then(|id| u32::try_from(id).ok())
                    .ok_or("an offered action with no id")?
            }
        };
        let t = Instant::now();
        game.apply(id).map_err(|e| e.to_string())?;
        result.time.engine_ns += ns(t);
    }
    let over: Value = serde_json::from_str(&game.decision_text().map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    match over["result"].as_str() {
        Some("win") => {
            result.winner = Some(
                over["winner"]
                    .as_u64()
                    .and_then(|w| u8::try_from(w).ok())
                    .ok_or("a win with no winner")?,
            );
        }
        Some("draw") => result.draw = true,
        Some("capped") => result.capped = true,
        other => return Err(format!("unknown game result {other:?}")),
    }
    result.time.total_ns = ns(started);
    Ok(result)
}

/// Runs `job(0..tasks)` on `workers` threads; a failed task is counted and reported.
fn run_workers(workers: usize, tasks: u64, job: impl Fn(u64) -> Result<(), String> + Sync) -> u64 {
    let next = AtomicU64::new(0);
    let errors = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers.max(1) {
            scope.spawn(|| loop {
                let task = next.fetch_add(1, Ordering::Relaxed);
                if task >= tasks {
                    break;
                }
                if let Err(error) = job(task) {
                    eprintln!("task {task}: {error}");
                    errors.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    errors.into_inner()
}

/// `mlp_actor`'s `pair_on_play`: the first seat is on the play for an even seed.
fn pair_on_play(seed: u64) -> u8 {
    (seed % 2) as u8
}

/// `mlp_actor`'s `pair_bot_seeds`.
fn pair_bot_seeds(seed: u64) -> (u64, u64) {
    let base = seed.wrapping_mul(0x9E37_79B9);
    if seed % 2 == 1 {
        (base ^ 0xB2, base ^ 0xA1)
    } else {
        (base ^ 0xA1, base ^ 0xB2)
    }
}

fn eval(args: &[String], engine: &Engine, vocab: &Vocab, decks: &[Vec<u32>]) -> Result<Value, String> {
    let required = |name: &str| flag(args, name).ok_or(format!("needs {name}"));
    if decks.len() < 2 {
        return Err("needs at least two decks".into());
    }
    let knowledge = Knowledge::parse(args, decks)?;
    let (a, a_about) = probe(Side::parse(required("--a")?, vocab)?, engine, decks, &knowledge)?;
    let (b, b_about) = probe(Side::parse(required("--b")?, vocab)?, engine, decks, &knowledge)?;
    let per = number(args, "--pairs", 1)?;
    let base = number(args, "--seed", 1)?;
    let mut deck_pairs = Vec::new();
    for i in 0..decks.len() {
        for j in i + 1..decks.len() {
            deck_pairs.push((i, j));
        }
    }
    let total = deck_pairs.len() as u64 * per;
    if total == 0 {
        return Err("needs at least one pair".into());
    }
    // A limited run strides evenly over every pair instead of taking a prefix.
    let tasks = number(args, "--limit", total)?.min(total);
    let scores = Mutex::new(Vec::<(u64, f64, Value)>::new());
    let totals = Mutex::new(Totals::default());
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
        for a_seat in 0..2u8 {
            let (sides, seeds) = if a_seat == 0 {
                ([&a, &b], [a_seed, b_seed])
            } else {
                ([&b, &a], [b_seed, a_seed])
            };
            let result = play(engine, vocab, sides, seeds, &knowledge, seed, seated, on_play)?;
            let a_score = match result.winner {
                Some(w) if w == a_seat => 1.0,
                Some(_) => 0.0,
                None => 0.5,
            };
            score += a_score;
            a_scores.push(a_score);
            played.push(result);
        }
        // Deck i sits in the first seat, so side A plays deck i in the first game
        // and deck j in the second.
        let games = serde_json::json!({
            "decks": [i, j],
            "a_score": a_scores,
            "last_net_turn": played.iter().map(|r| r.turn).collect::<Vec<_>>(),
            "capped": played.iter().map(|r| r.capped).collect::<Vec<_>>(),
        });
        let mut totals = totals.lock().map_err(|_| "totals lock")?;
        for result in &played {
            totals.add(result);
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
        "a": required("--a")?, "b": required("--b")?, "seated": { "a": a_about, "b": b_about },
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
    let usage = "usage: mlp_lib info --lib L | eval --lib L --pack P --decks D --a SIDE --b SIDE ...";
    if !matches!(mode.as_str(), "info" | "eval") {
        return Err(usage.into());
    }
    let library = Library::open(required("--lib")?).map_err(|e| e.to_string())?;
    let info = library.info().map_err(|e| e.to_string())?;
    let stamp = serde_json::json!({
        "library": info.library, "protocol": info.protocol, "engine": info.engine, "abi": info.abi,
    });
    let start = Instant::now();
    let mut report = if mode == "info" {
        serde_json::json!({ "mode": "info" })
    } else {
        let path = required("--pack")?;
        let pack = load_pack(path)?;
        let vocab = vocab_of(&pack)?;
        let engine = library.engine(path).map_err(|e| e.to_string())?;
        let decks = load_decks(required("--decks")?)?;
        let mut report = eval(&args, &engine, &vocab, &decks)?;
        report["encoder"] = serde_json::json!({
            "encoding": encode::ENCODING, "vocab": vocab.size,
            "obj": F_OBJ, "global": F_GLOBAL, "arg": F_ARG, "max_refs": MAX_REFS,
        });
        report["pack_checksum"] = pack["checksum"].clone();
        report
    };
    report["simlib"] = stamp;
    report["wall_s"] = start.elapsed().as_secs_f64().into();
    let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    match flag(&args, "--out") {
        Some(out) => std::fs::write(format!("{out}.json"), &text).map_err(|e| e.to_string())?,
        None => println!("{text}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_reads_cards_tokens_and_basics_from_the_pack_json() {
        let pack = serde_json::json!({
            "cards": [{"grp_id": 30}, {"grp_id": 10}, {"grp_id": 30}],
            "tokens": [{}, {}],
            "basic_lands": [{"grp_ids": [7, 8]}, {"grp_ids": [9]}],
        });
        let vocab = vocab_of(&pack).unwrap();
        // 0 is "none", then the cards by grp id, then the tokens by index.
        assert_eq!(vocab.size, 1 + 2 + 2);
        assert_eq!([vocab.card(10), vocab.card(30), vocab.card(7)], [1, 2, 0]);
        assert_eq!(vocab.object(0, Some(1)), 4);
        assert_eq!([vocab.belief_id(8), vocab.belief_id(9)], [5, 6]);
        assert!(vocab_of(&serde_json::json!({"cards": []})).is_err());
    }

    #[test]
    fn greedy_takes_the_first_of_equal_logits() {
        assert_eq!(greedy(&[0.5, 2.0, 2.0, -1.0]), 1);
        assert_eq!(greedy(&[f32::NEG_INFINITY]), 0);
    }

    #[test]
    fn pairs_alternate_the_seat_on_the_play_and_swap_the_bot_seeds() {
        assert_eq!([pair_on_play(10), pair_on_play(11)], [0, 1]);
        let (a, b) = pair_bot_seeds(10);
        assert_eq!((a ^ 0xA1, b ^ 0xB2), (10u64.wrapping_mul(0x9E37_79B9), 10u64.wrapping_mul(0x9E37_79B9)));
        let (a, b) = pair_bot_seeds(11);
        assert_eq!(a ^ 0xB2, b ^ 0xA1);
    }

    #[test]
    fn a_side_is_the_net_or_a_library_player() {
        let vocab = Vocab::from_parts(&[], 0, &[]);
        assert!(matches!(Side::parse("deep-format-v26", &vocab), Ok(Side::Bot(name, true)) if name == "deep-format-v26"));
        assert!(Side::parse("msearch:4:32:16:1:0.95:w.bin", &vocab).is_err());
        assert!(Side::parse("mlp:/no/such/weights.bin", &vocab).is_err());
    }

    /// With `DECKLOGIC_SIMLIB` set to a library and `DECKLOGIC_KIT_DEMO` to the kit's
    /// `sdk/sample/demo`, a whole match between two library players runs and is repeatable.
    #[test]
    fn a_match_on_the_kit_demo_pack_is_repeatable() {
        let (Ok(lib), Ok(demo)) = (std::env::var("DECKLOGIC_SIMLIB"), std::env::var("DECKLOGIC_KIT_DEMO")) else {
            return;
        };
        let library = Library::open(lib).unwrap();
        let pack = format!("{demo}/sim_DEMO.json");
        let engine = library.engine(&pack).unwrap();
        let vocab = vocab_of(&load_pack(&pack).unwrap()).unwrap();
        let decks = load_decks(&format!("{demo}/decks.json")).unwrap();
        let args: Vec<String> = "eval --a quick --b random --pairs 4 --seed 7 --workers 2"
            .split(' ')
            .map(String::from)
            .collect();
        let first = eval(&args, &engine, &vocab, &decks).unwrap();
        let again = eval(&args, &engine, &vocab, &decks).unwrap();
        assert_eq!(first["pairs"], 4);
        assert_eq!(first["totals"]["errors"], 0);
        assert_eq!(first["pair_games"], again["pair_games"]);
    }
}
