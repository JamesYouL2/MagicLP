//! `mlp_lib`: MagicLP on DeckLogic's public simulator library.
//!
//! The typed actor (`mlp_actor`, the repository root) links the simulator's
//! source. This one loads the prebuilt `decklogic_simlib` shared library of a
//! decklogic-botkit release and reads each decision as the bot protocol's JSON
//! (`encode_json.rs`), so it builds and runs with no access to DeckLogic.
//!
//!     mlp_lib info [--lib LIBRARY]
//!     mlp_lib encoder [--lib LIBRARY] --pack P --decks D [--out NAME]
//!     mlp_lib eval [--lib LIBRARY] --pack P --decks D --a SIDE --b SIDE
//!             [--knowledge format-pool-v1] [--pairs 1] [--limit N] [--seed 1]
//!             [--workers 3] [--out NAME]
//!     mlp_lib selfplay ... --net W [--pool W,..] [--pool-frac 0.4]
//!             [--gauntlet SIDE[@KNOWLEDGE],..] [--gauntlet-frac 0.3] [--gauntlet-p P,..]
//!             [--temp 1] [--games 100] [--seed 1] [--first-id 0] --out NAME
//!     mlp_lib imitate ... --teacher PLAYER [--student W] [--beta 0] [--temp 1]
//!             [--knowledge format-pool-v1] [--games 100] [--seed 1] [--first-id 0] --out NAME
//!
//! The library is `--lib`, or else `DECKLOGIC_SIMLIB`, so a trainer that runs
//! `mlp_actor` can run this actor instead with the same arguments.
//!
//! A SIDE is `mlp:<weights>` (the net, greedy), `msearch:K:W:H:Z:G:<weights>`
//! (the net with decision-time search, `search.rs`) or a player the library seats:
//! `random`, `beginner`, `quick`, `deep`, or an engine label such as
//! `deep-format-v26`. `eval` deals the games `mlp_actor eval` deals for the same
//! arguments (deck pairs, seeds, seat on the play, bot seeds) and writes a
//! report of the same shape, so on one engine the two routes play identical games.
//! `selfplay` and `imitate` likewise deal, seat and sample as `mlp_actor`'s
//! modes and write the same shard bytes (`shard.rs`). `mlp_actor`'s
//! `searchplay`, `noise` and `luck`, its other search sides, `--teach` and
//! `--hands` read the simulator's state and stay there.
//!
//! Only `mlp-enc-v3` weights are played: the v2 encoder (MagicLP-1 and -2) and
//! the block results and mana columns of v4 and v5 read simulator state that the
//! protocol's JSON does not carry. For the same reason `selfplay` and `imitate` are refused since v4:
//! their shards would hold zeros where v5 has those columns.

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
mod search;
#[path = "../src-tauri/sim/examples/mlp_actor/shard.rs"]
mod shard;

use decklogic_simlib_client::{Bot, BotSpec, Engine, Game, GameSpec, Library};
use encode::{Vocab, F_ARG, F_GLOBAL, F_OBJ, MAX_REFS};
use net::Net;
use serde_json::Value;
use shard::{choose, game_rng, write_block, Rng, Rows};
use std::io::{Read, Write};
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

fn real(args: &[String], name: &str, default: f64) -> Result<f64, String> {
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
    /// `msearch:K:W:H:Z:G:<weights>`: the net with decision-time search (`search.rs`).
    Search(Box<Net>, search::SearchSpec),
    /// A player the library seats, by its name there. `true`: it takes `--knowledge`;
    /// `false`: the library seats it with a knowledge profile of its own.
    Bot(String, bool),
}

impl Side {
    fn parse(text: &str, vocab: &Vocab) -> Result<Side, String> {
        if let Some(rest) = text.strip_prefix("msearch:") {
            let parts: Vec<&str> = rest.splitn(6, ':').collect();
            if parts.len() != 6 {
                return Err(format!("{text}: want msearch:K:W:H:Z:G:<weights>"));
            }
            let spec = search::SearchSpec::parse(&parts[..5].join(":"))?;
            let Side::Mlp(net) = Side::parse(&format!("mlp:{}", parts[5]), vocab)? else {
                unreachable!("mlp: parses to a net");
            };
            return Ok(Side::Search(net, spec));
        }
        let Some(path) = text.strip_prefix("mlp:") else {
            if text.contains(':') && text.starts_with('m') {
                return Err(format!(
                    "{text}: mlp_lib plays mlp:<weights>, msearch:K:W:H:Z:G:<weights> \
                     or a library player (the other search sides need mlp_actor)"
                ));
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
        Knowledge::named(flag(args, "--knowledge").unwrap_or("format-pool-v1"), decks)
    }

    fn named(name: &str, decks: &[Vec<u32>]) -> Result<Knowledge, String> {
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
    objects: u64,
    actions: u64,
}

impl Timing {
    fn add(&mut self, o: &Timing) {
        self.engine_ns += o.engine_ns;
        self.json_ns += o.json_ns;
        self.encode_ns += o.encode_ns;
        self.forward_ns += o.forward_ns;
        self.other_bot_ns += o.other_bot_ns;
        self.total_ns += o.total_ns;
        self.net_calls += o.net_calls;
        self.objects += o.objects;
        self.actions += o.actions;
    }
}

/// The action kind of an offered entry (`{"id","action":{..}}`) or a bare action.
fn kind_of(entry: &Value) -> &str {
    let action = &entry["action"];
    action["action"].as_str().or(action.as_str()).unwrap_or("")
}

/// `mlp_actor`'s tier 2 probes over the decisions a net seat made with a
/// choice, read from the decision's JSON instead of the simulator's types.
#[derive(Default, Clone, Copy, serde::Serialize)]
struct Probes {
    /// Own turns on which a land drop was offered at a main phase with an
    /// empty stack / on which one was played.
    land_offered: u64,
    land_taken: u64,
    /// The open turn's land-drop record: (turn, played), counted at `close`.
    #[serde(skip)]
    land_turn: Option<(u64, bool)>,
    /// A priority answer while the top of the stack is the seat's own spell
    /// or activated ability, with something besides Pass offered / acted on.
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

    /// `message` is the decision the seat answered and `chosen` the kind it played.
    fn observe(&mut self, message: &Value, actions: &[Value], chosen: &str) {
        let question = &message["question"];
        if question["kind"] != "priority" {
            return;
        }
        let seat = &question["seat"];
        let view = &message["observation"];
        let stack = view["stack"].as_array().map_or(&[][..], Vec::as_slice);
        let main = matches!(
            question["window"].as_str(),
            Some("precombat_main" | "postcombat_main")
        ) && view["active"] == *seat
            && stack.is_empty();
        let offered = |kind: &str| actions.iter().any(|a| kind_of(a) == kind);
        if main && offered("play_land") {
            let turn = view["turn"].as_u64().unwrap_or(0);
            if self.land_turn.is_some_and(|(open, _)| open != turn) {
                self.close();
            }
            let open = self.land_turn.get_or_insert((turn, false));
            open.1 |= chosen == "play_land";
        }
        if main && offered("cast") {
            self.castable_offered += 1;
            self.castable_passed += u64::from(chosen == "pass");
        }
        let own_top = stack
            .last()
            .is_some_and(|item| item["controller"] == *seat && item["kind"] != "Triggered");
        if own_top && actions.iter().any(|a| kind_of(a) != "pass") {
            self.own_stack_offered += 1;
            self.own_stack_acted += u64::from(chosen != "pass");
        }
    }
}

#[derive(Default)]
struct GameResult {
    rows: Rows,
    reward: [f32; 2],
    winner: Option<u8>,
    draw: bool,
    capped: bool,
    /// The turn of the last decision this actor read. The library's end-of-game
    /// message carries no turn count, so a game between two library players has none.
    turn: Option<u64>,
    decisions: u64,
    /// Decisions a net seat answered with one offered action.
    forced: u64,
    chosen: [u64; 2],
    invalid: u64,
    probes: [Probes; 2],
    search: [search::SearchStats; 2],
    time: Timing,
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
    /// The library ends a game it cannot continue as an error, counted in `errors`.
    internal: u64,
    errors: u64,
    probes: Probes,
    time: Timing,
    search: search::SearchStats,
}

impl Totals {
    /// `mlp[s]`: seat `s` is a net whose probes are reported.
    fn add(&mut self, r: &GameResult, mlp: [bool; 2]) {
        self.games += 1;
        self.decisions += r.decisions;
        self.forced += r.forced;
        self.chosen += r.chosen[0] + r.chosen[1];
        self.recorded += u64::from(r.rows.n_dec);
        self.recorded_objects += u64::from(r.rows.n_obj);
        self.recorded_actions += u64::from(r.rows.n_act);
        match r.winner {
            Some(0) => self.first_wins += 1,
            Some(_) => self.second_wins += 1,
            None => {}
        }
        self.draws += u64::from(r.draw);
        self.capped += u64::from(r.capped);
        self.invalid += r.invalid;
        self.time.add(&r.time);
        for (probes, counted) in r.probes.iter().zip(mlp) {
            if counted {
                self.probes.add(probes);
            }
        }
        // Only a search seat fills its counters: a selfplay gauntlet partner's count too.
        for stats in &r.search {
            self.search.add(stats);
        }
    }
}

fn bot_spec(
    name: &str,
    seat: u8,
    seed: u64,
    knowledge: &Knowledge,
    takes_knowledge: bool,
) -> BotSpec {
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
fn probe(
    side: Side,
    engine: &Engine,
    decks: &[Vec<u32>],
    knowledge: &Knowledge,
) -> Result<(Side, Value), String> {
    let name = match side {
        Side::Bot(name, _) => name,
        Side::Mlp(_) => return Ok((side, serde_json::json!({ "player": "mlp" }))),
        Side::Search(_, spec) => {
            let about = serde_json::json!({ "player": format!("msearch:{}", spec.label()) });
            return Ok((side, about));
        }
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
                let knows = if takes_knowledge {
                    knowledge.name.as_str()
                } else {
                    "the library's own profile"
                };
                let about = serde_json::json!({ "player": version, "knowledge": knows });
                return Ok((Side::Bot(name, takes_knowledge), about));
            }
            Err(e) => refused = refused.or(Some(e.to_string())),
        }
    }
    Err(format!("{name}: {}", refused.unwrap_or_default()))
}

#[derive(Clone, Copy)]
struct MlpSeat<'a> {
    net: &'a Net,
    greedy: bool,
    temperature: f32,
    record: bool,
}

/// A library player to seat: its name, whether it takes `knowledge`, and its seed.
#[derive(Clone, Copy)]
struct BotPlan<'a> {
    name: &'a str,
    takes_knowledge: bool,
    knowledge: &'a Knowledge,
    seed: u64,
}

impl BotPlan<'_> {
    fn seat(&self, game: &Game, seat: u8) -> Result<Bot, String> {
        let spec = bot_spec(
            self.name,
            seat,
            self.seed,
            self.knowledge,
            self.takes_knowledge,
        );
        game.bot(&spec).map_err(|e| format!("{}: {e}", self.name))
    }
}

/// What sits in a seat, before the game exists (a library player is seated in its game).
#[derive(Clone, Copy)]
enum Plan<'a> {
    Mlp(MlpSeat<'a>),
    /// `true` records its choices (`imitate`).
    Bot(BotPlan<'a>, bool),
    /// `imitate --student`: the net acts (the teacher's own pick with probability
    /// `beta`) and the teacher labels every decision the net reaches with more
    /// than one offered action (DAgger).
    Dagger(MlpSeat<'a>, BotPlan<'a>, f64),
    /// The net with decision-time search, its worlds drawn under `knowledge`.
    Search(&'a Net, search::SearchSpec, &'a Knowledge, u64),
}

impl<'a> Side {
    /// `mlp_actor`'s `Side::seat`: a net side plays greedy and unrecorded.
    fn plan(&'a self, seed: u64, knowledge: &'a Knowledge) -> Plan<'a> {
        match self {
            Side::Mlp(net) => Plan::Mlp(MlpSeat {
                net,
                greedy: true,
                temperature: 1.0,
                record: false,
            }),
            Side::Bot(name, takes_knowledge) => Plan::Bot(
                BotPlan {
                    name,
                    takes_knowledge: *takes_knowledge,
                    knowledge,
                    seed,
                },
                false,
            ),
            Side::Search(net, spec) => Plan::Search(net, *spec, knowledge, seed),
        }
    }

    /// Whether the side is the net (its probes and search counters are reported).
    fn is_net(&self) -> bool {
        matches!(self, Side::Mlp(_) | Side::Search(..))
    }
}

enum Seated<'a> {
    Mlp(MlpSeat<'a>),
    Other(Bot, bool),
    Dagger(MlpSeat<'a>, Bot, f64),
    Search(search::SearchSeat<'a>),
}

/// The decision's JSON and its offered actions.
fn decision(game: &mut Game, time: &mut Timing) -> Result<Value, String> {
    let t = Instant::now();
    let text = game.decision_text().map_err(|e| e.to_string())?;
    let message: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    time.json_ns += ns(t);
    if !message["actions"].as_array().is_some_and(|a| !a.is_empty()) {
        return Err("a decision with no actions".into());
    }
    Ok(message)
}

fn action_id(entry: &Value) -> Result<u32, String> {
    entry["id"]
        .as_u64()
        .and_then(|id| u32::try_from(id).ok())
        .ok_or("an offered action with no id".into())
}

fn encoded(vocab: &Vocab, message: &Value, time: &mut Timing) -> encode::Encoded {
    let t = Instant::now();
    let actions = message["actions"].as_array().map_or(&[][..], Vec::as_slice);
    let enc = encode_json::encode(
        vocab,
        &message["observation"],
        &message["question"],
        actions,
    );
    time.encode_ns += ns(t);
    enc
}

/// One game, as `mlp_actor`'s `play`: the same seats draw from `rng` in the same
/// order, so on one engine the two actors record the same rows.
#[allow(clippy::too_many_arguments)]
fn play(
    engine: &Engine,
    vocab: &Vocab,
    plans: [Plan<'_>; 2],
    seed: u64,
    decks: [&[u32]; 2],
    on_play: u8,
    rng: &mut Rng,
) -> Result<GameResult, String> {
    let started = Instant::now();
    let mut spec = GameSpec::new([decks[0].to_vec(), decks[1].to_vec()], seed);
    spec.on_play = on_play;
    spec.deal_model = Some(DEAL_MODEL.to_string());
    spec.labels = false;
    let mut game: Game = engine.game(&spec).map_err(|e| e.to_string())?;
    let mut seats = Vec::with_capacity(2);
    for (seat, plan) in (0..2u8).zip(plans) {
        seats.push(match plan {
            Plan::Mlp(mlp) => Seated::Mlp(mlp),
            Plan::Bot(bot, record) => Seated::Other(bot.seat(&game, seat)?, record),
            Plan::Dagger(mlp, teacher, beta) => {
                Seated::Dagger(mlp, teacher.seat(&game, seat)?, beta)
            }
            Plan::Search(net, spec, knowledge, seed) => Seated::Search(search::SearchSeat {
                net,
                spec,
                knowledge,
                seed,
                greedy: true,
                temperature: 1.0,
            }),
        });
    }
    let mut result = GameResult::default();
    result.time.engine_ns = ns(started);
    let mut failed = false;
    loop {
        let t = Instant::now();
        let seat = game.seat();
        result.time.engine_ns += ns(t);
        let Some(seat) = seat else { break };
        let s = usize::from(seat);
        result.decisions += 1;
        let time = &mut result.time;
        let id = match &mut seats[s] {
            Seated::Other(bot, record) => {
                let t = Instant::now();
                let id = bot.choose(&mut game).map_err(|e| e.to_string())?;
                time.other_bot_ns += ns(t);
                if *record {
                    let message = decision(&mut game, time)?;
                    let actions = message["actions"].as_array().map_or(&[][..], Vec::as_slice);
                    result.turn = message["observation"]["turn"].as_u64().or(result.turn);
                    let index = actions
                        .iter()
                        .position(|a| a["id"].as_u64() == Some(u64::from(id)));
                    if let (true, Some(index)) = (actions.len() > 1, index) {
                        let enc = encoded(vocab, &message, time);
                        let n = enc.n_act();
                        result
                            .rows
                            .push(seat, &enc, index, -(n as f32).ln(), 0.5, &vec![0.0; n]);
                        result.chosen[s] += 1;
                        result.probes[s].observe(&message, actions, kind_of(&actions[index]));
                    }
                }
                id
            }
            Seated::Mlp(mlp) => {
                let message = decision(&mut game, time)?;
                let actions = message["actions"].as_array().map_or(&[][..], Vec::as_slice);
                result.turn = message["observation"]["turn"].as_u64().or(result.turn);
                if actions.len() == 1 {
                    result.forced += 1;
                    action_id(&actions[0])?
                } else {
                    let enc = encoded(vocab, &message, time);
                    let t = Instant::now();
                    let out = mlp.net.forward(&enc);
                    time.forward_ns += ns(t);
                    time.net_calls += 1;
                    time.objects += enc.n_obj() as u64;
                    time.actions += enc.n_act() as u64;
                    let (index, logp) = choose(&out.logits, mlp.greedy, mlp.temperature, rng);
                    if mlp.record {
                        result
                            .rows
                            .push(seat, &enc, index, logp, out.value, &out.logits);
                    }
                    result.chosen[s] += 1;
                    result.probes[s].observe(&message, actions, kind_of(&actions[index]));
                    action_id(&actions[index])?
                }
            }
            Seated::Search(searcher) => {
                let message = decision(&mut game, time)?;
                let actions = message["actions"].as_array().map_or(&[][..], Vec::as_slice);
                result.turn = message["observation"]["turn"].as_u64().or(result.turn);
                if actions.len() == 1 {
                    result.forced += 1;
                    action_id(&actions[0])?
                } else {
                    let enc = encoded(vocab, &message, time);
                    let out = searcher.net.forward(&enc);
                    time.net_calls += 1;
                    let pick = search::decide(
                        vocab,
                        searcher,
                        &mut game,
                        &message,
                        &out,
                        result.decisions,
                        rng,
                        &mut result.search[s],
                    );
                    result.chosen[s] += 1;
                    result.probes[s].observe(&message, actions, kind_of(&actions[pick.index]));
                    action_id(&actions[pick.index])?
                }
            }
            Seated::Dagger(mlp, teacher, beta) => {
                let message = decision(&mut game, time)?;
                let actions = message["actions"].as_array().map_or(&[][..], Vec::as_slice);
                result.turn = message["observation"]["turn"].as_u64().or(result.turn);
                if actions.len() == 1 {
                    result.forced += 1;
                    action_id(&actions[0])?
                } else {
                    let t = Instant::now();
                    let label = teacher.choose(&mut game).map_err(|e| e.to_string())?;
                    time.other_bot_ns += ns(t);
                    let enc = encoded(vocab, &message, time);
                    let out = mlp.net.forward(&enc);
                    time.net_calls += 1;
                    let (index, _) = choose(&out.logits, mlp.greedy, mlp.temperature, rng);
                    let n = enc.n_act();
                    match actions
                        .iter()
                        .position(|a| a["id"].as_u64() == Some(u64::from(label)))
                    {
                        Some(label_index) => {
                            result.rows.push(
                                seat,
                                &enc,
                                label_index,
                                -(n as f32).ln(),
                                0.5,
                                &vec![0.0; n],
                            );
                            result.chosen[s] += 1;
                        }
                        None => result.invalid += 1,
                    }
                    let id = if rng.unit() < *beta {
                        label
                    } else {
                        action_id(&actions[index])?
                    };
                    let chosen = actions
                        .iter()
                        .find(|a| a["id"].as_u64() == Some(u64::from(id)))
                        .map_or("", kind_of);
                    result.probes[s].observe(&message, actions, chosen);
                    id
                }
            }
        };
        let t = Instant::now();
        let applied = game.apply(id);
        result.time.engine_ns += ns(t);
        if applied.is_err() {
            // `mlp_actor` scores a refused answer as a draw.
            result.invalid += 1;
            failed = true;
            break;
        }
    }
    for probes in &mut result.probes {
        probes.close();
    }
    if failed {
        result.draw = true;
        result.reward = [0.5, 0.5];
    } else {
        let over: Value = serde_json::from_str(&game.decision_text().map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        match over["result"].as_str() {
            Some("win") => {
                let winner = over["winner"]
                    .as_u64()
                    .and_then(|w| u8::try_from(w).ok())
                    .filter(|w| *w < 2)
                    .ok_or("a win with no winner")?;
                result.winner = Some(winner);
                result.reward[usize::from(winner)] = 1.0;
            }
            Some("draw") => {
                result.draw = true;
                result.reward = [0.5, 0.5];
            }
            Some("capped") => result.capped = true,
            other => return Err(format!("unknown game result {other:?}")),
        }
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

fn eval(
    args: &[String],
    engine: &Engine,
    vocab: &Vocab,
    decks: &[Vec<u32>],
) -> Result<Value, String> {
    let required = |name: &str| flag(args, name).ok_or(format!("needs {name}"));
    if decks.len() < 2 {
        return Err("needs at least two decks".into());
    }
    let knowledge = Knowledge::parse(args, decks)?;
    let (a, a_about) = probe(
        Side::parse(required("--a")?, vocab)?,
        engine,
        decks,
        &knowledge,
    )?;
    let (b, b_about) = probe(
        Side::parse(required("--b")?, vocab)?,
        engine,
        decks,
        &knowledge,
    )?;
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
    let a_net = a.is_net();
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
            let (first, second) = (a.plan(a_seed, &knowledge), b.plan(b_seed, &knowledge));
            let plans = if a_seat == 0 {
                [first, second]
            } else {
                [second, first]
            };
            // Both sides play greedy; the stream is `mlp_actor`'s, for the record.
            let mut rng = Rng(seed);
            let result = play(engine, vocab, plans, seed, seated, on_play, &mut rng)?;
            let a_score = match result.winner {
                Some(w) if w == a_seat => 1.0,
                Some(_) => 0.0,
                None => 0.5,
            };
            score += a_score;
            a_scores.push(a_score);
            // Probes describe side A only.
            let only_a = [a_net && a_seat == 0, a_net && a_seat == 1];
            played.push((result, only_a));
        }
        // Deck i sits in the first seat, so side A plays deck i in the first game
        // and deck j in the second.
        let games = serde_json::json!({
            "decks": [i, j],
            "a_score": a_scores,
            "last_net_turn": played.iter().map(|(r, _)| r.turn).collect::<Vec<_>>(),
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
        "a": required("--a")?, "b": required("--b")?, "seated": { "a": a_about, "b": b_about },
        "pairs": scores.len(), "score": mean, "paired_se": (var / n).sqrt(),
        "pair_scores": scores.iter().map(|s| s.1).collect::<Vec<_>>(),
        "pair_games": scores.iter().map(|s| s.2.clone()).collect::<Vec<_>>(),
        "totals": totals,
    }))
}

/// A self-play or imitation game's deal from its stream: the deck pair, the
/// seat on the play (by the game id's parity) and the engine seed.
fn deal(rng: &mut Rng, id: u64, n: u64) -> (usize, usize, u8, u64) {
    let i = rng.below(n);
    let j = (i + 1 + rng.below(n - 1)) % n;
    let on_play = u8::from(id % 2 == 1);
    (i as usize, j as usize, on_play, rng.next())
}

fn shard_file(out: &str) -> Result<Mutex<std::io::BufWriter<std::fs::File>>, String> {
    let file = std::fs::File::create(format!("{out}.bin")).map_err(|e| e.to_string())?;
    Ok(Mutex::new(std::io::BufWriter::with_capacity(1 << 20, file)))
}

fn finish(shard: Mutex<std::io::BufWriter<std::fs::File>>) -> Result<(), String> {
    shard
        .into_inner()
        .map_err(|_| "shard lock poisoned")?
        .flush()
        .map_err(|e| e.to_string())
}

/// `mlp_actor selfplay`: the learner (sampled at `--temp`) in both seats, or
/// against a pool net (`--pool`, share `--pool-frac`) or a gauntlet partner
/// (`--gauntlet`, each `SPEC[@KNOWLEDGE]` or `mlp:<weights>`, chances
/// `--gauntlet-p`, default `--gauntlet-frac` split evenly). Only the learner's
/// seats are recorded. Same deals, seats and shard bytes as the typed actor.
fn selfplay(
    args: &[String],
    engine: &Engine,
    vocab: &Vocab,
    decks: &[Vec<u32>],
) -> Result<Value, String> {
    let required = |name: &str| flag(args, name).ok_or(format!("needs {name}"));
    for refused in ["--teach", "--hands"] {
        if flag(args, refused).is_some() {
            return Err(format!("{refused} needs the typed actor (mlp_actor)"));
        }
    }
    if decks.len() < 2 {
        return Err("needs at least two decks".into());
    }
    let learner = Net::load(required("--net")?, vocab.size)?;
    let pool: Vec<Net> = match flag(args, "--pool") {
        Some(list) if !list.is_empty() => list
            .split(',')
            .map(|path| Net::load(path, vocab.size))
            .collect::<Result<_, _>>()?,
        _ => Vec::new(),
    };
    let pool_frac = real(args, "--pool-frac", 0.4)?;
    let mut gauntlet: Vec<(Side, Knowledge)> = Vec::new();
    if let Some(list) = flag(args, "--gauntlet").filter(|l| !l.is_empty()) {
        for entry in list.split(',') {
            let (spec, known) = match entry.strip_prefix("mlp:") {
                Some(_) => (entry, "format-pool-v1"),
                None => entry.split_once('@').unwrap_or((entry, "format-pool-v1")),
            };
            let knowledge = Knowledge::named(known, decks)?;
            let (side, _) = probe(Side::parse(spec, vocab)?, engine, decks, &knowledge)?;
            gauntlet.push((side, knowledge));
        }
    }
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
    let shard = shard_file(required("--out")?)?;
    let totals = Mutex::new(Totals::default());
    let n = decks.len() as u64;
    let errors = run_workers(number(args, "--workers", 3)? as usize, games, |t| {
        let id = first_id + t;
        let mut rng = game_rng(base, id);
        let (i, j, on_play, seed) = deal(&mut rng, id, n);
        let learner_seat = |record| {
            Plan::Mlp(MlpSeat {
                net: &learner,
                greedy: false,
                temperature,
                record,
            })
        };
        let seated = [decks[i].as_slice(), decks[j].as_slice()];
        let mut plans = [learner_seat(true), learner_seat(true)];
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
            let (side, knowledge) = &gauntlet[k];
            plans[s] = side.plan(rng.next(), knowledge);
            opponent = -2 - k as i16;
            mask = if s == 0 { 2 } else { 1 };
        } else if !pool.is_empty() && rng.unit() < pool_frac {
            let k = rng.below(pool.len() as u64) as usize;
            let s = rng.below(2) as usize;
            plans[s] = Plan::Mlp(MlpSeat {
                net: &pool[k],
                greedy: false,
                temperature,
                record: false,
            });
            opponent = k as i16;
            mask = if s == 0 { 2 } else { 1 };
        }
        let result = play(engine, vocab, plans, seed, seated, on_play, &mut rng)?;
        write_block(
            &shard,
            id as u32,
            &result.rows,
            result.reward,
            result.capped,
            opponent,
            mask,
        )?;
        totals
            .lock()
            .map_err(|_| "totals lock")?
            .add(&result, [mask & 1 != 0, mask & 2 != 0]);
        Ok(())
    });
    finish(shard)?;
    let mut totals = totals.into_inner().map_err(|_| "totals lock")?;
    totals.errors = errors;
    Ok(serde_json::json!({
        "mode": "selfplay", "hands": null, "teach": null,
        "pool": pool.len(), "pool_frac": pool_frac,
        "gauntlet": flag(args, "--gauntlet").unwrap_or(""), "gauntlet_p": gauntlet_p,
        "temperature": temperature, "totals": totals,
    }))
}

/// `mlp_actor imitate`: a library player (`--teacher`) in both seats, its
/// choices recorded; with `--student <weights>` the net plays (the teacher's
/// pick with probability `--beta`) and the teacher labels its decisions (DAgger).
fn imitate(
    args: &[String],
    engine: &Engine,
    vocab: &Vocab,
    decks: &[Vec<u32>],
) -> Result<Value, String> {
    let required = |name: &str| flag(args, name).ok_or(format!("needs {name}"));
    if decks.len() < 2 {
        return Err("needs at least two decks".into());
    }
    let knowledge = Knowledge::parse(args, decks)?;
    let teacher = match probe(
        Side::parse(required("--teacher")?, vocab)?,
        engine,
        decks,
        &knowledge,
    )?
    .0
    {
        Side::Bot(name, takes_knowledge) => (name, takes_knowledge),
        Side::Mlp(_) | Side::Search(..) => {
            return Err("--teacher is a library player, not a net".into())
        }
    };
    let student = flag(args, "--student")
        .map(|path| Net::load(path, vocab.size))
        .transpose()?;
    let beta = real(args, "--beta", 0.0)?;
    let temperature = real(args, "--temp", 1.0)? as f32;
    let games = number(args, "--games", 100)?;
    let base = number(args, "--seed", 1)?;
    let first_id = number(args, "--first-id", 0)?;
    let shard = shard_file(required("--out")?)?;
    let totals = Mutex::new(Totals::default());
    let n = decks.len() as u64;
    let errors = run_workers(number(args, "--workers", 3)? as usize, games, |t| {
        let id = first_id + t;
        let mut rng = game_rng(base, id);
        let (i, j, on_play, seed) = deal(&mut rng, id, n);
        let seated = [decks[i].as_slice(), decks[j].as_slice()];
        let mut plan = || {
            let bot = BotPlan {
                name: &teacher.0,
                takes_knowledge: teacher.1,
                knowledge: &knowledge,
                seed: rng.next(),
            };
            match &student {
                Some(net) => Plan::Dagger(
                    MlpSeat {
                        net,
                        greedy: false,
                        temperature,
                        record: true,
                    },
                    bot,
                    beta,
                ),
                None => Plan::Bot(bot, true),
            }
        };
        let plans = [plan(), plan()];
        let result = play(engine, vocab, plans, seed, seated, on_play, &mut rng)?;
        write_block(
            &shard,
            id as u32,
            &result.rows,
            result.reward,
            result.capped,
            -1,
            3,
        )?;
        totals
            .lock()
            .map_err(|_| "totals lock")?
            .add(&result, [true, true]);
        Ok(())
    });
    finish(shard)?;
    let mut totals = totals.into_inner().map_err(|_| "totals lock")?;
    totals.errors = errors;
    Ok(serde_json::json!({
        "mode": "imitate", "teacher": required("--teacher")?, "student": flag(args, "--student"),
        "beta": beta, "totals": totals,
    }))
}

/// `mlp_actor`'s encoder block, which trainers read to lay out the shards.
fn encoder_json(vocab: &Vocab) -> Value {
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

/// The library: `--lib`, or `DECKLOGIC_SIMLIB`, so a trainer that runs
/// `mlp_actor` can run this actor with the same arguments.
fn library(args: &[String]) -> Result<Library, String> {
    match flag(args, "--lib") {
        Some(path) => Library::open(path),
        None => Library::from_env(),
    }
    .map_err(|e| format!("{e} (give --lib or set DECKLOGIC_SIMLIB)"))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).cloned().unwrap_or_default();
    let required = |name: &str| flag(&args, name).ok_or(format!("needs {name}"));
    let usage =
        "usage: mlp_lib info|eval|selfplay|imitate|encoder [--lib L] --pack P --decks D ...";
    if !matches!(
        mode.as_str(),
        "info" | "eval" | "selfplay" | "imitate" | "encoder"
    ) {
        return Err(usage.into());
    }
    if matches!(mode.as_str(), "selfplay" | "imitate") {
        return Err("mlp_lib cannot record mlp-enc-v5 shards: the protocol's JSON does not show \
                    the blocks already picked or what a card's mana ability makes; use mlp_actor"
            .into());
    }
    let library = library(&args)?;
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
        let mut report = match mode.as_str() {
            "eval" => eval(&args, &engine, &vocab, &decks)?,
            "selfplay" => selfplay(&args, &engine, &vocab, &decks)?,
            "imitate" => imitate(&args, &engine, &vocab, &decks)?,
            _ => serde_json::json!({ "mode": "encoder" }),
        };
        report["encoder"] = encoder_json(&vocab);
        report["pack_checksum"] = pack["checksum"].clone();
        // What this run plays on, as `mlp_actor` stamps it: the engine and the
        // player the library seats as `deep`.
        report["engine"] = info.engine.clone().into();
        report["deep"] = match probe(
            Side::Bot("deep".into(), true),
            &engine,
            &decks,
            &Knowledge::named("format-pool-v1", &decks)?,
        ) {
            Ok((_, about)) => about["player"].clone(),
            Err(_) => "unknown".into(),
        };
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
        let greedy = |logits: &[f32]| choose(logits, true, 1.0, &mut Rng(1)).0;
        assert_eq!(greedy(&[0.5, 2.0, 2.0, -1.0]), 1);
        assert_eq!(greedy(&[f32::NEG_INFINITY]), 0);
    }

    #[test]
    fn pairs_alternate_the_seat_on_the_play_and_swap_the_bot_seeds() {
        assert_eq!([pair_on_play(10), pair_on_play(11)], [0, 1]);
        let (a, b) = pair_bot_seeds(10);
        assert_eq!(
            (a ^ 0xA1, b ^ 0xB2),
            (
                10u64.wrapping_mul(0x9E37_79B9),
                10u64.wrapping_mul(0x9E37_79B9)
            )
        );
        let (a, b) = pair_bot_seeds(11);
        assert_eq!(a ^ 0xB2, b ^ 0xA1);
    }

    #[test]
    fn a_side_is_the_net_or_a_library_player() {
        let vocab = Vocab::from_parts(&[], 0, &[]);
        assert!(
            matches!(Side::parse("deep-format-v26", &vocab), Ok(Side::Bot(name, true)) if name == "deep-format-v26")
        );
        assert!(Side::parse("mlp:/no/such/weights.bin", &vocab).is_err());
        // msearch reads its weights after its spec; the typed-only variants are refused.
        let refused = |text: &str| match Side::parse(text, &vocab) {
            Err(e) => e,
            Ok(_) => panic!("{text} parsed"),
        };
        assert!(refused("msearch:4:32:16:1:0.95:/no/such/weights.bin").contains("/no/such"));
        assert!(refused("msearch:1:32:16:1:0.95:w.bin").contains("at least 2"));
        assert!(refused("msearch:4:32:16:1:w.bin").contains("want msearch"));
        assert!(refused("msearch-hand:4:32:16:1:0.95:w.bin").contains("mlp_actor"));
    }

    #[test]
    fn a_search_spec_reads_k_w_h_z_g() {
        let spec = search::SearchSpec::parse("6:8:16:1:0.99").unwrap();
        assert_eq!((spec.k, spec.worlds, spec.horizon), (6, 8, 16));
        assert_eq!((spec.z, spec.gate), (1.0, 0.99));
        assert_eq!(spec.label(), "6:8:16:1:0.99");
        assert!(search::SearchSpec::parse("6:8:16:1").is_err());
        assert!(search::SearchSpec::parse("6:x:16:1:0.99").is_err());
    }

    /// With `DECKLOGIC_SIMLIB` set to a library and `DECKLOGIC_KIT_DEMO` to the kit's
    /// `sdk/sample/demo`, a whole match between two library players runs and is repeatable.
    #[test]
    fn a_match_on_the_kit_demo_pack_is_repeatable() {
        let (Ok(lib), Ok(demo)) = (
            std::env::var("DECKLOGIC_SIMLIB"),
            std::env::var("DECKLOGIC_KIT_DEMO"),
        ) else {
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

    #[test]
    fn probes_count_land_drops_per_turn_and_passes_with_a_castable_spell() {
        let message = |turn: u64, stack: Value| {
            serde_json::json!({
                "question": {"kind": "priority", "window": "precombat_main", "seat": 0},
                "observation": {"active": 0, "turn": turn, "stack": stack},
            })
        };
        let offered = |kinds: &[&str]| -> Vec<Value> {
            kinds
                .iter()
                .map(|k| serde_json::json!({"id": 0, "action": {"action": k}}))
                .collect()
        };
        let mut probes = Probes::default();
        let both = offered(&["pass", "play_land", "cast"]);
        probes.observe(&message(1, serde_json::json!([])), &both, "pass");
        probes.observe(&message(1, serde_json::json!([])), &both, "play_land");
        probes.observe(&message(3, serde_json::json!([])), &both, "cast");
        probes.close();
        assert_eq!((probes.land_offered, probes.land_taken), (2, 1));
        assert_eq!((probes.castable_offered, probes.castable_passed), (3, 1));
        let own = serde_json::json!([{"kind": "Spell", "controller": 0}]);
        let theirs = serde_json::json!([{"kind": "Triggered", "controller": 0}]);
        probes.observe(&message(3, own), &offered(&["pass", "activate"]), "pass");
        probes.observe(
            &message(3, theirs),
            &offered(&["pass", "activate"]),
            "activate",
        );
        assert_eq!((probes.own_stack_offered, probes.own_stack_acted), (1, 0));
    }
}
