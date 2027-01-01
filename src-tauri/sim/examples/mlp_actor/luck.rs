//! `luck`: how much of the self-play advantage is the luck of the draw, for the
//! luck-correction probe (2026-12-08). Research only.
//!
//! Plays self-play games as `noise` deals them (deck pair, game seed, who is on the
//! play), the net in both seats sampled at `--temp`, and records each seat's value at
//! its decisions with more than one action (the decisions PPO trains on). Before every
//! decision the game is snapshotted. When a card was drawn between that decision and
//! the next one, the draw is replayed under counterfactual library orders:
//!
//! * **Worlds.** The snapshot is captured for its acting seat ([`Position::capture`])
//!   with its true hidden world ([`HiddenWorld::true_of`]); only the drawing seat's
//!   library order changes, among cards no seat has seen (not pinned, revealed to
//!   nobody, not tokens). Materializing the true world reproduces the game exactly.
//! * **Exact.** With one card drawn by one seat, every distinct card among the
//!   unseen library cards is put on top in turn, weighted by its count. A top card
//!   someone has seen makes the draw no luck at all (`fixed`).
//! * **Sampled.** With more cards drawn, or both seats drawing, `--samples` worlds
//!   reshuffle the unseen cards of each drawing library.
//! * **Values.** In each world the decision's chosen action is applied and the net
//!   plays both seats greedily until each seat reaches a decision with more than one
//!   action (or the game ends); that seat's value there (its own view) is its value
//!   after the draw. The true world goes through the same procedure.
//!
//! A seat's luck is its value in the true world minus the weighted mean over the
//! worlds: zero in expectation over the unseen order, so it can be subtracted from
//! the advantage without bias. One `game` line per game: rewards, each seat's
//! `[decision index, value]` list, and its `luck` events.
//!
//! Writes `<out>.jsonl` and the usual `<out>.json` summary.

use super::{choose, encode, flag, number, real, run_workers, Net, Rng, Shared};
use decklogic_sim::action::{Action, Decision, Outcome};
use decklogic_sim::event::SimEvent;
use decklogic_sim::hypothetical::{HiddenWorld, Position};
use decklogic_sim::ids::{GrpId, InstanceId, Seat};
use decklogic_sim::run::game::{Game, GameSpec};
use decklogic_sim::state::GameSim;
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::Mutex;
use std::time::Instant;

/// A continuation longer than this many decisions gives up (the event is dropped).
const CAP: u32 = 400;

struct Snap {
    sim: GameSim,
    events: usize,
    index: u32,
    seat: Seat,
    action: Option<Action>,
}

fn reward_for(outcome: &Outcome, seat: Seat) -> f32 {
    match outcome {
        Outcome::Win { seat: w } => {
            if *w == seat {
                1.0
            } else {
                0.0
            }
        }
        Outcome::Draw | Outcome::Capped { .. } => 0.5,
    }
}

/// Each seat's value after `action` in this world: at its first later decision with
/// more than one action, the net playing both seats greedily; the outcome if the
/// game ends first. `None` past the cap. Also the decisions played.
fn values_after(
    shared: &Shared<'_>,
    net: &Net,
    mut game: Game<'_>,
    action: &Action,
) -> (Option<[f32; 2]>, u32) {
    if game.apply(action.clone()).is_err() {
        return (None, 0);
    }
    let mut got: [Option<f32>; 2] = [None, None];
    let mut steps = 0u32;
    let mut rng = Rng(1);
    while steps < CAP {
        match game.next_decision() {
            Decision::Over(outcome) => {
                for seat in Seat::both() {
                    got[seat.index()].get_or_insert(reward_for(&outcome, seat));
                }
                break;
            }
            Decision::Choose(actions) => {
                steps += 1;
                let next = if actions.actions.len() == 1 {
                    actions.actions[0].clone()
                } else {
                    let seat = actions.seat();
                    let view = game.policy_value_view(seat);
                    let enc = encode::encode(shared.vocab, &view, &actions, &game.state().declared_blocks);
                    let out = net.forward(&enc);
                    got[seat.index()].get_or_insert(out.value);
                    if got.iter().all(Option::is_some) {
                        break;
                    }
                    let (index, _) = choose(&out.logits, true, 1.0, &mut rng);
                    actions.actions[index].clone()
                };
                if game.apply(next).is_err() {
                    return (None, steps);
                }
            }
        }
    }
    match got {
        [Some(a), Some(b)] => (Some([a, b]), steps),
        _ => (None, steps),
    }
}

/// The luck event for the draws made between `snap` and the next decision.
fn luck_event(
    shared: &Shared<'_>,
    net: &Net,
    snap: &Snap,
    drew: [u32; 2],
    samples: usize,
    rng: &mut Rng,
) -> Result<serde_json::Value, String> {
    let started = Instant::now();
    let action = snap.action.as_ref().ok_or("snapshot without an action")?;
    let position =
        Position::capture(&snap.sim, snap.seat).map_err(|e| format!("capture: {e:?}"))?;
    let truth = HiddenWorld::true_of(&snap.sim, snap.seat);
    let unseen = |id: &InstanceId| {
        !position.pinned().contains(id)
            && snap
                .sim
                .get(*id)
                .is_ok_and(|o| o.revealed_to == [false, false] && !o.is_token)
    };
    let grp = |id: InstanceId| snap.sim.get(id).map(|o| o.grp_id).unwrap_or(GrpId(0));
    // (world, weight); the true world first.
    let mut worlds: Vec<(HiddenWorld, f64)> = Vec::new();
    let mut kind = "exact";
    let drawers: Vec<Seat> = Seat::both().into_iter().filter(|s| drew[s.index()] > 0).collect();
    if drawers.len() == 1 && drew[drawers[0].index()] == 1 {
        let s = drawers[0].index();
        let library = &truth.libraries[s];
        let Some(&top) = library.last() else {
            return Ok(serde_json::json!({ "g": snap.index, "drew": drew, "kind": "empty" }));
        };
        let free: Vec<usize> = (0..library.len()).filter(|i| unseen(&library[*i])).collect();
        if !unseen(&top) || free.len() < 2 {
            return Ok(serde_json::json!({ "g": snap.index, "drew": drew, "kind": "fixed" }));
        }
        let mut groups: BTreeMap<GrpId, (usize, usize)> = BTreeMap::new(); // grp -> (slot, count)
        for &i in &free {
            let entry = groups.entry(grp(library[i])).or_insert((i, 0));
            entry.1 += 1;
        }
        let top_slot = library.len() - 1;
        let top_grp = grp(top);
        worlds.push((truth.clone(), groups[&top_grp].1 as f64 / free.len() as f64));
        for (g, (slot, count)) in &groups {
            if *g == top_grp {
                continue;
            }
            let mut world = truth.clone();
            world.libraries[s].swap(*slot, top_slot);
            worlds.push((world, *count as f64 / free.len() as f64));
        }
    } else {
        kind = "sampled";
        worlds.push((truth.clone(), 0.0));
        for _ in 0..samples {
            let mut world = truth.clone();
            for s in &drawers {
                let library = &mut world.libraries[s.index()];
                let free: Vec<usize> = (0..library.len()).filter(|i| unseen(&library[*i])).collect();
                let mut cards: Vec<InstanceId> = free.iter().map(|i| library[*i]).collect();
                for i in (1..cards.len()).rev() {
                    let j = rng.below(i as u64 + 1) as usize;
                    cards.swap(i, j);
                }
                for (slot, card) in free.iter().zip(cards) {
                    library[*slot] = card;
                }
            }
            worlds.push((world, 1.0 / samples as f64));
        }
    }
    let mut real = [0f64; 2];
    let mut mean = [0f64; 2];
    let mut steps = 0u32;
    for (k, (world, weight)) in worlds.iter().enumerate() {
        let game = Game::at_position(shared.engine, &position, world)
            .map_err(|e| format!("at_position: {e:?}"))?;
        let (values, n) = values_after(shared, net, game, action);
        steps += n;
        let Some(v) = values else {
            return Ok(serde_json::json!({ "g": snap.index, "drew": drew, "kind": "capped" }));
        };
        for seat in 0..2 {
            if k == 0 {
                real[seat] = f64::from(v[seat]);
            }
            mean[seat] += weight * f64::from(v[seat]);
        }
    }
    Ok(serde_json::json!({
        "g": snap.index, "drew": drew, "kind": kind, "worlds": worlds.len(),
        "real": real, "mean": mean, "steps": steps,
        "ms": started.elapsed().as_millis() as u64,
    }))
}

pub(super) fn luck(
    args: &[String],
    shared: &Shared<'_>,
    decks: &[Vec<GrpId>],
) -> Result<serde_json::Value, String> {
    let required = |name: &str| flag(args, name).ok_or(format!("needs {name}"));
    let net = Net::load(required("--net")?, shared.vocab.size)?;
    let temperature = real(args, "--temp", 1.0)? as f32;
    let samples = number(args, "--samples", 16)?.max(2) as usize;
    let games = number(args, "--games", 100)?;
    let base = number(args, "--seed", 1)?;
    let first_id = number(args, "--first-id", 0)?;
    let out = required("--out")?;
    let file = std::fs::File::create(format!("{out}.jsonl")).map_err(|e| e.to_string())?;
    let lines = Mutex::new(std::io::BufWriter::new(file));
    let counts = Mutex::new(BTreeMap::<String, u64>::new());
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
        let mut policy = Rng(rng.next());
        let mut world_rng = Rng(rng.next());
        let mut game = Game::with_lookup(
            shared.engine,
            GameSpec {
                outside_the_game: [Vec::new(), Vec::new()],
                seed,
                decks: [decks[i as usize].clone(), decks[j as usize].clone()],
                on_play,
                config: shared.config,
            },
        )
        .map_err(|e| e.to_string())?;
        let mut values: [Vec<(u32, f32)>; 2] = [Vec::new(), Vec::new()];
        let mut events = Vec::new();
        let mut kinds = BTreeMap::<String, u64>::new();
        let mut pending: Option<Snap> = None;
        let mut index = 0u32;
        let mut check = |pending: &mut Option<Snap>, game: &Game<'_>| -> Result<(), String> {
            let Some(snap) = pending.take() else { return Ok(()) };
            let log = &game.state().events;
            if log.len() < snap.events {
                *kinds.entry("log_shrank".into()).or_default() += 1;
                return Ok(());
            }
            let mut drew = [0u32; 2];
            for event in &log[snap.events..] {
                if let SimEvent::Drew { seat, .. } = event {
                    drew[seat.index()] += 1;
                }
            }
            if drew == [0, 0] {
                return Ok(());
            }
            match luck_event(shared, &net, &snap, drew, samples, &mut world_rng) {
                Ok(line) => {
                    let kind = line["kind"].as_str().unwrap_or("?").to_string();
                    *kinds.entry(kind).or_default() += 1;
                    events.push(line);
                }
                Err(e) => {
                    eprintln!("game {id} decision {}: {e}", snap.index);
                    *kinds.entry("error".into()).or_default() += 1;
                }
            }
            Ok(())
        };
        let outcome = loop {
            match game.next_decision() {
                Decision::Over(outcome) => {
                    check(&mut pending, &game)?;
                    break outcome;
                }
                Decision::Choose(actions) => {
                    check(&mut pending, &game)?;
                    let seat = actions.seat();
                    let mut snap = Snap {
                        sim: game.state().clone(),
                        events: game.state().events.len(),
                        index,
                        seat,
                        action: None,
                    };
                    let action = if actions.actions.len() == 1 {
                        actions.actions[0].clone()
                    } else {
                        let view = game.policy_value_view(seat);
                        let enc = encode::encode(shared.vocab, &view, &actions, &game.state().declared_blocks);
                        let fwd = net.forward(&enc);
                        let (k, _) = choose(&fwd.logits, false, temperature, &mut policy);
                        values[seat.index()].push((index, fwd.value));
                        actions.actions[k].clone()
                    };
                    snap.action = Some(action.clone());
                    pending = Some(snap);
                    index += 1;
                    if game.apply(action).is_err() {
                        break Outcome::Draw;
                    }
                }
            }
        };
        let capped = matches!(outcome, Outcome::Capped { .. });
        {
            let mut c = counts.lock().map_err(|_| "counts")?;
            *c.entry("games".into()).or_default() += 1;
            *c.entry("capped_games".into()).or_default() += u64::from(capped);
            for (k, v) in kinds {
                *c.entry(k).or_default() += v;
            }
        }
        let line = serde_json::json!({
            "kind": "game", "game": id, "decks": [i, j], "on_play": on_play.index(),
            "reward": [reward_for(&outcome, Seat::FIRST), reward_for(&outcome, Seat::SECOND)],
            "capped": capped, "decisions": index, "values": values, "luck": events,
        });
        let mut f = lines.lock().map_err(|_| "lines lock")?;
        writeln!(f, "{line}").map_err(|e| e.to_string())
    });
    lines
        .into_inner()
        .map_err(|_| "lines lock")?
        .flush()
        .map_err(|e| e.to_string())?;
    Ok(serde_json::json!({
        "mode": "luck", "games": games, "counts": counts.into_inner().map_err(|_| "counts")?,
        "errors": errors, "samples": samples, "temperature": temperature,
    }))
}
