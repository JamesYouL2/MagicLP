//! E41 sequence search: candidate plans for `msearch`, built by a beam over the
//! seat's own decisions (research only).
//!
//! A plan is a list of the seat's own actions over the rest of a *chunk* of the
//! turn, starting with the decision being searched. The chunk ends when the turn
//! changes, the game ends, the plan reaches `depth` own decisions, or (by scope) the
//! seat leaves combat declarations (`Combat`) or reaches one (`Main`).
//!
//! The beam runs in one honest world (the search's first). Forced decisions are
//! applied as they come; the opponent's choices are the net's argmax in that world.
//! At each own decision the beam keeps the net's argmax and, where the net is
//! unsure (top probability below the search's gate), every other action with
//! probability at least `PMIN`; then the `beam` most probable partial plans (by
//! summed log-probability) go on. A plan's actions are matched by identity in
//! other worlds and in the real game, so a plan works as a policy: play its next
//! action while it is offered, then the net.
//!
//! Plans whose only departures from the net's argmax are at the first decision are
//! the single-action candidates `msearch` already has, so they are dropped; the
//! search gets the `plans` best of the rest, by log-probability (`Prob`) or by the
//! net's value where the plan ends in the beam's world (`Value`).

use super::net::Forward;
use super::search::{softmax, SearchStats};
use super::{Net, Shared};
use decklogic_sim::action::{Action, ActionSet, Decision, Outcome};
use decklogic_sim::ids::Seat;
use decklogic_sim::run::game::Game;
use decklogic_sim::state::GameSim;

/// Alternatives below this probability are not branched on.
pub(super) const PMIN: f64 = 0.02;
/// Engine decisions one beam step may play before the chunk is called ended.
const STEP_CAP: u32 = 400;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PlanScope {
    /// Plan at every searched decision, to the end of the turn.
    All,
    /// Plan only at attack and block declarations; the chunk is the declaration.
    Combat,
    /// Plan only outside combat declarations; the chunk stops at one.
    Main,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PlanRank {
    Prob,
    Value,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PlanSpec {
    pub scope: PlanScope,
    pub rank: PlanRank,
    /// Play a picked plan's later actions without searching (`f`); with `r` the
    /// seat searches afresh at each decision and a plan only picks the current one.
    pub follow: bool,
    /// The rollout horizon counts from the searched decision for every candidate,
    /// a plan's own moves included (FOLLOW with a `c`: `fc`, `rc`); otherwise a
    /// plan's horizon counts from the plan's end.
    pub common: bool,
    /// Plans added to the search's single-action candidates.
    pub plans: usize,
    /// Own decisions in a plan, the first included.
    pub depth: usize,
    pub beam: usize,
}

impl PlanSpec {
    /// `SCOPE:RANK:FOLLOW:P:D:B`, e.g. `all:p:f:4:8:8`.
    pub fn parse(parts: &[&str]) -> Result<PlanSpec, String> {
        let text = parts.join(":");
        if parts.len() != 6 {
            return Err(format!("plan spec {text}: want SCOPE:RANK:FOLLOW:P:D:B"));
        }
        let bad = |what: &str| format!("plan spec {text}: bad {what}");
        let spec = PlanSpec {
            scope: match parts[0] {
                "all" => PlanScope::All,
                "combat" => PlanScope::Combat,
                "main" => PlanScope::Main,
                _ => return Err(bad("SCOPE (all, combat or main)")),
            },
            rank: match parts[1] {
                "p" => PlanRank::Prob,
                "v" => PlanRank::Value,
                _ => return Err(bad("RANK (p or v)")),
            },
            follow: match parts[2] {
                "f" | "fc" => true,
                "r" | "rc" => false,
                _ => return Err(bad("FOLLOW (f, r, fc or rc)")),
            },
            common: parts[2].ends_with('c'),
            plans: parts[3].parse().map_err(|_| bad("P"))?,
            depth: parts[4].parse().map_err(|_| bad("D"))?,
            beam: parts[5].parse().map_err(|_| bad("B"))?,
        };
        if spec.plans < 1 || spec.depth < 2 || spec.beam < 1 {
            return Err(format!("plan spec {text}: want P >= 1, D >= 2, B >= 1"));
        }
        Ok(spec)
    }

    pub fn label(&self) -> String {
        let scope = match self.scope {
            PlanScope::All => "all",
            PlanScope::Combat => "combat",
            PlanScope::Main => "main",
        };
        let rank = match self.rank {
            PlanRank::Prob => "p",
            PlanRank::Value => "v",
        };
        let follow = match (self.follow, self.common) {
            (true, false) => "f",
            (false, false) => "r",
            (true, true) => "fc",
            (false, true) => "rc",
        };
        format!(
            "{scope}:{rank}:{follow}:{}:{}:{}",
            self.plans, self.depth, self.beam
        )
    }

    /// Whether the search plans at a decision offering `actions`.
    pub fn plans_at(&self, actions: &ActionSet) -> bool {
        match self.scope {
            PlanScope::All => true,
            PlanScope::Combat => is_combat(actions),
            PlanScope::Main => !is_combat(actions),
        }
    }

    /// Whether a plan begun at a decision of this scope may go on at `actions`.
    fn continues_at(&self, actions: &ActionSet) -> bool {
        self.plans_at(actions)
    }
}

/// An attack or block declaration step.
pub(super) fn is_combat(actions: &ActionSet) -> bool {
    actions.actions.iter().any(|a| {
        matches!(
            a,
            Action::AddAttacker { .. }
                | Action::DoneAttacking
                | Action::ChooseAttackSubset { .. }
                | Action::AddBlock { .. }
                | Action::DoneBlocking
        )
    })
}

/// A finished plan from the beam.
#[derive(Clone, Debug)]
pub(super) struct Leaf {
    pub seq: Vec<Action>,
    pub logp: f64,
    /// The net's value (acting seat's side) where the plan ends in the beam's world;
    /// the result if the game ends.
    pub value: f64,
    /// Departs from the net's argmax after the first decision.
    pub later: bool,
}

/// A partial plan waiting at one of the seat's decisions.
struct Node {
    /// The game at the decision, its offer pending.
    sim: GameSim,
    offer: ActionSet,
    out: Forward,
    seq: Vec<Action>,
    logp: f64,
    later: bool,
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

fn score(outcome: Outcome, acting: Seat) -> f64 {
    match outcome {
        Outcome::Win { seat } => f64::from(u8::from(seat == acting)),
        Outcome::Draw | Outcome::Capped { .. } => 0.5,
    }
}

enum Next {
    /// The chunk ended; the net's value there (acting seat's side).
    End(f64),
    /// The seat's next decision in the chunk.
    Own(Box<GameSim>, ActionSet, Forward),
}

/// Plays `game` on from just after one of the plan's actions to the seat's next
/// decision in the chunk, or to the chunk's end.
fn advance(
    shared: &Shared<'_>,
    net: &Net,
    spec: &PlanSpec,
    mut game: Game<'_>,
    acting: Seat,
    turn: u32,
    stats: &mut SearchStats,
) -> Next {
    let value_at = |game: &Game<'_>, actions: &ActionSet, stats: &mut SearchStats| {
        let view = game.policy_value_view(actions.seat());
        let enc = super::encode::encode(shared.vocab, &view, actions, &game.state().declared_blocks);
        stats.plan_forwards += 1;
        net.forward(&enc)
    };
    for _ in 0..STEP_CAP {
        match game.next_decision() {
            Decision::Over(outcome) => return Next::End(score(outcome, acting)),
            Decision::Choose(actions) if actions.actions.len() == 1 => {
                if game.apply(actions.actions[0].clone()).is_err() {
                    return Next::End(0.5);
                }
            }
            Decision::Choose(actions) => {
                let out = value_at(&game, &actions, stats);
                let v = f64::from(out.value);
                let mine = actions.seat() == acting;
                let v = if mine { v } else { 1.0 - v };
                if game.turn() != turn || (mine && !spec.continues_at(&actions)) {
                    return Next::End(v);
                }
                if mine {
                    return Next::Own(Box::new(game.state().clone()), actions, out);
                }
                let index = argmax(&softmax(&out.logits));
                if game.apply(actions.actions[index].clone()).is_err() {
                    return Next::End(0.5);
                }
            }
        }
    }
    Next::End(0.5)
}

/// The beam's finished plans from the seat's decision `actions` in `game` (its
/// offer pending, as `Game::next_decision` left it), where the net's output is
/// `out`. Plans that depart from the net only at the first decision are kept too,
/// marked by `later`.
#[allow(clippy::too_many_arguments)]
pub(super) fn beam(
    shared: &Shared<'_>,
    net: &Net,
    spec: &PlanSpec,
    gate: f64,
    game: &Game<'_>,
    actions: &ActionSet,
    out: &Forward,
    stats: &mut SearchStats,
) -> Vec<Leaf> {
    let acting = actions.seat();
    let turn = game.turn();
    let mut frontier = vec![Node {
        sim: game.state().clone(),
        offer: actions.clone(),
        out: out.clone(),
        seq: Vec::new(),
        logp: 0.0,
        later: false,
    }];
    let mut leaves = Vec::new();
    for depth in 0..spec.depth {
        // Every child of the frontier, the most probable `beam` kept.
        let mut children = Vec::new();
        for (n, node) in frontier.iter().enumerate() {
            let probs = softmax(&node.out.logits);
            let top = argmax(&probs);
            for (i, p) in probs.iter().enumerate() {
                let branch = i == top || (probs[top] < gate && *p >= PMIN);
                if branch {
                    let later = node.later || (depth > 0 && i != top);
                    children.push((n, i, node.logp + p.max(1e-30).ln(), later));
                }
            }
        }
        children.sort_by(|a, b| b.2.total_cmp(&a.2));
        children.truncate(spec.beam);
        let mut next = Vec::with_capacity(children.len());
        for (n, i, logp, later) in children {
            let node = &frontier[n];
            let action = node.offer.actions[i].clone();
            let mut seq = node.seq.clone();
            seq.push(action.clone());
            stats.plan_nodes += 1;
            let mut g = Game::from_materialized_sim(shared.engine, node.sim.clone());
            if g.apply(action).is_err() {
                continue;
            }
            match advance(shared, net, spec, g, acting, turn, stats) {
                Next::End(value) => leaves.push(Leaf {
                    seq,
                    logp,
                    value,
                    later,
                }),
                Next::Own(sim, offer, out) => {
                    if depth + 1 == spec.depth {
                        let v = f64::from(out.value);
                        leaves.push(Leaf {
                            seq,
                            logp,
                            value: v,
                            later,
                        });
                    } else {
                        next.push(Node {
                            sim: *sim,
                            offer,
                            out,
                            seq,
                            logp,
                            later,
                        });
                    }
                }
            }
        }
        frontier = next;
        if frontier.is_empty() {
            break;
        }
    }
    leaves
}

/// The `spec.plans` best plans of `leaves` that depart from the net after the
/// first decision.
pub(super) fn pick(spec: &PlanSpec, mut leaves: Vec<Leaf>) -> Vec<Leaf> {
    leaves.retain(|l| l.later && l.seq.len() >= 2);
    match spec.rank {
        PlanRank::Prob => leaves.sort_by(|a, b| b.logp.total_cmp(&a.logp)),
        PlanRank::Value => leaves.sort_by(|a, b| b.value.total_cmp(&a.value)),
    }
    leaves.truncate(spec.plans);
    leaves
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plan_specs() {
        let spec = PlanSpec::parse(&["combat", "v", "r", "4", "6", "8"]).unwrap();
        assert_eq!(spec.scope, PlanScope::Combat);
        assert_eq!(spec.rank, PlanRank::Value);
        assert!(!spec.follow && !spec.common);
        let common = PlanSpec::parse(&["all", "p", "fc", "4", "6", "8"]).unwrap();
        assert!(common.follow && common.common);
        assert_eq!(common.label(), "all:p:fc:4:6:8");
        assert_eq!((spec.plans, spec.depth, spec.beam), (4, 6, 8));
        assert_eq!(spec.label(), "combat:v:r:4:6:8");
        assert!(PlanSpec::parse(&["turn", "p", "f", "4", "6", "8"]).is_err());
        assert!(PlanSpec::parse(&["all", "p", "x", "4", "6", "8"]).is_err());
        assert!(PlanSpec::parse(&["all", "p", "f", "4", "1", "8"]).is_err());
        assert!(PlanSpec::parse(&["all", "p", "f", "4", "6"]).is_err());
    }

    #[test]
    fn pick_drops_first_step_only_plans_and_ranks() {
        let leaf = |n: usize, logp: f64, value: f64, later: bool| Leaf {
            seq: vec![Action::DoneAttacking; n],
            logp,
            value,
            later,
        };
        let leaves = vec![
            leaf(3, -0.1, 0.2, false),
            leaf(3, -0.5, 0.9, true),
            leaf(2, -0.3, 0.4, true),
            leaf(1, -0.2, 0.99, true),
        ];
        let by_p = pick(
            &PlanSpec::parse(&["all", "p", "f", "2", "8", "8"]).unwrap(),
            leaves.clone(),
        );
        assert_eq!(by_p.iter().map(|l| l.logp).collect::<Vec<_>>(), [-0.3, -0.5]);
        let by_v = pick(
            &PlanSpec::parse(&["all", "v", "f", "1", "8", "8"]).unwrap(),
            leaves,
        );
        assert_eq!(by_v[0].value, 0.9);
    }
}
