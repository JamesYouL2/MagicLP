//! `noise`: two measurements of how noisy the self-play signal is, for
//! `docs/research/noise-probe-2026-11-16`. Research only.
//!
//! **Same-deal replays.** Every game id draws a deal (deck pair, game seed, who is
//! on the play) exactly as `selfplay` does, then plays it `--replays` times with the
//! learner net in both seats, sampled, each replay with its own policy randomness.
//! The game seed fixes the shuffles, so replays share opening hands and the first
//! draws. One `replay` line per game: outcomes and each seat's value at its
//! recorded decisions.
//!
//! **Paired rollouts.** In replay 0, each decision with more than one offered action
//! is probed with probability `--probe-p`. From the true position (the opponent's
//! real hand), `--worlds` worlds reshuffle both libraries (cards revealed to the
//! acting seat keep their places) and reseed the game RNG. In every world, each of
//! up to `--max-cand` candidate actions (the most probable, and always the one
//! chosen) is applied and played out by the net in both seats, with one
//! continuation seed per world shared by every candidate. One `probe` line per
//! probed decision: outcomes `y[world][candidate]` for the acting seat, and the
//! acting seat's value after `--depths` further choice decisions (the outcome if
//! the game ended first), `v[world][candidate][depth]`.
//!
//! Writes `<out>.jsonl` and the usual `<out>.json` summary.

use super::{choose, encode, flag, number, real, run_workers, Net, Rng, Shared};
use decklogic_sim::action::{Action, Decision, Outcome};
use decklogic_sim::hypothetical::position::Position;
use decklogic_sim::hypothetical::world::HiddenWorld;
use decklogic_sim::ids::{GrpId, Seat};
use decklogic_sim::rng::ChaCha8;
use decklogic_sim::run::game::{Game, GameSpec};
use std::io::Write;
use std::sync::Mutex;
use std::time::Instant;

struct Params<'a> {
    net: &'a Net,
    temperature: f32,
    worlds: usize,
    max_cand: usize,
    depths: Vec<u32>,
}

fn reward_for(outcome: &Outcome, seat: Seat) -> (f32, bool) {
    match outcome {
        Outcome::Win { seat: w } => (if *w == seat { 1.0 } else { 0.0 }, false),
        Outcome::Draw => (0.5, false),
        Outcome::Capped { .. } => (0.5, true),
    }
}

/// One continuation from `game` (already past the candidate) to the end, the net in
/// both seats. Returns the acting seat's outcome, whether the game was capped, and
/// its value after each of `depths` further choice decisions.
fn finish(
    shared: &Shared<'_>,
    p: &Params<'_>,
    mut game: Game<'_>,
    acting: Seat,
    rng: &mut Rng,
) -> (f32, bool, Vec<f32>) {
    let mut values: Vec<Option<f32>> = vec![None; p.depths.len()];
    let mut choices = 0u32;
    let outcome = loop {
        match game.next_decision() {
            Decision::Over(outcome) => break outcome,
            Decision::Choose(actions) => {
                let action = if actions.actions.len() == 1 {
                    actions.actions[0].clone()
                } else {
                    let seat = actions.seat();
                    let view = game.policy_value_view(seat);
                    let enc = encode::encode(shared.vocab, &view, &actions, &game.state().declared_blocks);
                    let out = p.net.forward(&enc);
                    let own = if seat == acting {
                        out.value
                    } else {
                        1.0 - out.value
                    };
                    for (slot, depth) in values.iter_mut().zip(&p.depths) {
                        if slot.is_none() && choices >= *depth {
                            *slot = Some(own);
                        }
                    }
                    choices += 1;
                    let (index, _) = choose(&out.logits, false, p.temperature, rng);
                    actions.actions[index].clone()
                };
                if game.apply(action).is_err() {
                    break Outcome::Draw;
                }
            }
        }
    };
    let (y, capped) = reward_for(&outcome, acting);
    (
        y,
        capped,
        values.into_iter().map(|v| v.unwrap_or(y)).collect(),
    )
}

/// The true world with both libraries reshuffled (pinned cards keep their slots)
/// and a fresh game RNG.
pub(super) fn reshuffled(truth: &HiddenWorld, position: &Position, rng: &mut Rng) -> HiddenWorld {
    let mut world = truth.clone();
    for library in &mut world.libraries {
        let free: Vec<usize> = (0..library.len())
            .filter(|i| !position.pinned().contains(&library[*i]))
            .collect();
        let mut cards: Vec<_> = free.iter().map(|i| library[*i]).collect();
        for i in (1..cards.len()).rev() {
            let j = rng.below(i as u64 + 1) as usize;
            cards.swap(i, j);
        }
        for (slot, card) in free.iter().zip(cards) {
            library[*slot] = card;
        }
    }
    world.rng = ChaCha8::from_seed(rng.next());
    world
}

#[allow(clippy::too_many_arguments)]
fn probe(
    shared: &Shared<'_>,
    p: &Params<'_>,
    game: &Game<'_>,
    actions: &[Action],
    seat: Seat,
    logits: &[f32],
    chosen: usize,
    seed: u64,
) -> Result<serde_json::Value, String> {
    let started = Instant::now();
    let position = Position::capture(game.state(), seat).map_err(|e| format!("capture: {e:?}"))?;
    let truth = HiddenWorld::true_of(game.state(), seat);
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = logits
        .iter()
        .map(|l| f64::from((l - max) / p.temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let probs: Vec<f64> = weights.iter().map(|w| w / total).collect();
    let mut order: Vec<usize> = (0..actions.len()).collect();
    order.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]));
    let mut cand: Vec<usize> = order.into_iter().take(p.max_cand).collect();
    if !cand.contains(&chosen) {
        *cand.last_mut().ok_or("no candidates")? = chosen;
    }
    let mut rng = Rng(seed);
    let mut ys = Vec::with_capacity(p.worlds);
    let mut vs = Vec::with_capacity(p.worlds);
    let mut capped = 0u32;
    for _ in 0..p.worlds {
        let world = reshuffled(&truth, &position, &mut rng);
        let continuation = rng.next();
        let mut yrow = Vec::with_capacity(cand.len());
        let mut vrow = Vec::with_capacity(cand.len());
        for &c in &cand {
            let mut g = Game::at_position(shared.engine, &position, &world)
                .map_err(|e| format!("at_position: {e:?}"))?;
            if g.apply(actions[c].clone()).is_err() {
                return Err("candidate refused".into());
            }
            let (y, cap, v) = finish(shared, p, g, seat, &mut Rng(continuation));
            capped += u32::from(cap);
            yrow.push(y);
            vrow.push(v);
        }
        ys.push(yrow);
        vs.push(vrow);
    }
    Ok(serde_json::json!({
        "n": actions.len(),
        "chosen": chosen,
        "cand": cand,
        "probs": cand.iter().map(|c| probs[*c]).collect::<Vec<_>>(),
        "y": ys,
        "v": vs,
        "capped": capped,
        "ms": started.elapsed().as_millis() as u64,
    }))
}

pub(super) fn noise(
    args: &[String],
    shared: &Shared<'_>,
    decks: &[Vec<GrpId>],
) -> Result<serde_json::Value, String> {
    let required = |name: &str| flag(args, name).ok_or(format!("needs {name}"));
    let net = Net::load(required("--net")?, shared.vocab.size)?;
    let params = Params {
        net: &net,
        temperature: real(args, "--temp", 1.0)? as f32,
        worlds: number(args, "--worlds", 8)? as usize,
        max_cand: number(args, "--max-cand", 6)?.max(1) as usize,
        depths: flag(args, "--depths")
            .unwrap_or("4,8,16,32")
            .split(',')
            .map(|d| d.parse::<u32>().map_err(|e| format!("--depths {d}: {e}")))
            .collect::<Result<_, _>>()?,
    };
    let games = number(args, "--games", 100)?;
    let replays = number(args, "--replays", 2)?;
    let probe_p = real(args, "--probe-p", 0.0)?;
    let base = number(args, "--seed", 1)?;
    let first_id = number(args, "--first-id", 0)?;
    let out = required("--out")?;
    let file = std::fs::File::create(format!("{out}.jsonl")).map_err(|e| e.to_string())?;
    let lines = Mutex::new(std::io::BufWriter::new(file));
    let counts = Mutex::new([0u64; 4]); // replays, probes, probe refusals, capped replays
    let emit = |v: serde_json::Value| -> Result<(), String> {
        let mut f = lines.lock().map_err(|_| "lines lock")?;
        writeln!(f, "{v}").map_err(|e| e.to_string())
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
        for r in 0..replays {
            let mut policy = Rng(rng.next());
            let mut probe_rng = Rng(rng.next());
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
            let mut values: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
            let mut probes = Vec::new();
            let outcome = loop {
                match game.next_decision() {
                    Decision::Over(outcome) => break outcome,
                    Decision::Choose(actions) => {
                        let action = if actions.actions.len() == 1 {
                            actions.actions[0].clone()
                        } else {
                            let seat = actions.seat();
                            let view = game.policy_value_view(seat);
                            let enc = encode::encode(shared.vocab, &view, &actions, &game.state().declared_blocks);
                            let fwd = params.net.forward(&enc);
                            let (index, _) =
                                choose(&fwd.logits, false, params.temperature, &mut policy);
                            let ord = values[seat.index()].len();
                            values[seat.index()].push(fwd.value);
                            if r == 0 && probe_p > 0.0 && probe_rng.unit() < probe_p {
                                let s = probe_rng.next();
                                match probe(
                                    shared,
                                    &params,
                                    &game,
                                    &actions.actions,
                                    seat,
                                    &fwd.logits,
                                    index,
                                    s,
                                ) {
                                    Ok(mut line) => {
                                        line["kind"] = "probe".into();
                                        line["game"] = id.into();
                                        line["seat"] = seat.index().into();
                                        line["ord"] = ord.into();
                                        line["value"] = fwd.value.into();
                                        probes.push(line);
                                    }
                                    Err(e) => {
                                        eprintln!("game {id} probe: {e}");
                                        counts.lock().map_err(|_| "counts")?[2] += 1;
                                    }
                                }
                            }
                            actions.actions[index].clone()
                        };
                        if game.apply(action).is_err() {
                            break Outcome::Draw;
                        }
                    }
                }
            };
            let (y0, capped) = reward_for(&outcome, Seat::FIRST);
            let (y1, _) = reward_for(&outcome, Seat::SECOND);
            {
                let mut c = counts.lock().map_err(|_| "counts")?;
                c[0] += 1;
                c[1] += probes.len() as u64;
                c[3] += u64::from(capped);
            }
            emit(serde_json::json!({
                "kind": "replay", "game": id, "replay": r, "decks": [i, j],
                "on_play": on_play.index(), "reward": [y0, y1], "capped": capped,
                "values": values,
            }))?;
            for line in probes {
                emit(line)?;
            }
        }
        Ok(())
    });
    lines
        .into_inner()
        .map_err(|_| "lines lock")?
        .flush()
        .map_err(|e| e.to_string())?;
    let c = counts.into_inner().map_err(|_| "counts")?;
    Ok(serde_json::json!({
        "mode": "noise", "games": games, "replays": c[0], "probes": c[1],
        "probe_refusals": c[2], "capped_replays": c[3], "errors": errors,
        "worlds": params.worlds, "max_cand": params.max_cand, "depths": params.depths,
        "temperature": params.temperature, "probe_p": probe_p,
    }))
}
