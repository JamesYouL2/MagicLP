//! E34: a learned belief over the opponent's hand, for msearch's worlds.
//!
//! msearch's honest worlds draw the opponent's unseen cards from the format's card
//! pool with no regard to what the opponent has shown. The belief scores a sampled
//! hand against the acting seat's own observation, through the frozen net's trunk:
//!
//! * `q = L2 · relu(L1 · trunk + b1) + b2`, a query from the seat's observation;
//! * `score(hand) = Σ over the hand's cards c of (C[c] · q + bias[c])`.
//!
//! It is trained (`ml/mlp_selfplay/belief.py`) to pick the true hand out of hands
//! the same sampler drew at the same decision, so `score` estimates
//! log p(hand | observation) − log q(hand), up to a constant per decision: the
//! weight that turns the sampler's draws into draws from the belief. The search
//! draws `R` proposals per world and keeps `W` of them, the highest scores after
//! Gumbel noise (sampling without replacement in proportion to exp(score)).

use super::encode::Vocab;
use super::Rng;
use decklogic_sim::hypothetical::HiddenWorld;
use decklogic_sim::ids::{GrpId, InstanceId};
use decklogic_sim::state::GameSim;
use std::collections::HashMap;

pub struct Belief {
    d: usize,
    h: usize,
    e: usize,
    v: usize,
    l1: Vec<f32>,
    b1: Vec<f32>,
    l2: Vec<f32>,
    b2: Vec<f32>,
    cards: Vec<f32>,
    bias: Vec<f32>,
}

fn floats(bytes: &[u8], at: &mut usize, n: usize) -> Result<Vec<f32>, String> {
    let end = *at + 4 * n;
    let slice = bytes.get(*at..end).ok_or("belief file truncated")?;
    *at = end;
    Ok(slice
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn dense(w: &[f32], b: &[f32], x: &[f32]) -> Vec<f32> {
    let n_in = x.len();
    b.iter()
        .enumerate()
        .map(|(o, bias)| {
            bias + w[o * n_in..(o + 1) * n_in]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum::<f32>()
        })
        .collect()
}

impl Belief {
    /// `MLPB1`, then u32 d, h, e, v, then L1 [h×d], b1 [h], L2 [e×h], b2 [e],
    /// C [v×e], bias [v], all f32 little-endian, row-major as torch stores them.
    /// `vocab` is [`Vocab::belief_size`].
    pub fn load(path: &str, vocab: usize, trunk: usize) -> Result<Belief, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if !bytes.starts_with(b"MLPB1") {
            return Err(format!("{path}: not a belief file (MLPB1)"));
        }
        let mut at = 5;
        let mut dim = || -> Result<usize, String> {
            let slice = bytes.get(at..at + 4).ok_or("belief file truncated")?;
            at += 4;
            Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as usize)
        };
        let (d, h, e, v) = (dim()?, dim()?, dim()?, dim()?);
        if v != vocab || d != trunk {
            return Err(format!(
                "{path}: belief is for trunk {d} and vocabulary {v}; the net has {trunk} and {vocab}"
            ));
        }
        let belief = Belief {
            d,
            h,
            e,
            v,
            l1: floats(&bytes, &mut at, h * d)?,
            b1: floats(&bytes, &mut at, h)?,
            l2: floats(&bytes, &mut at, e * h)?,
            b2: floats(&bytes, &mut at, e)?,
            cards: floats(&bytes, &mut at, v * e)?,
            bias: floats(&bytes, &mut at, v)?,
        };
        if at != bytes.len() {
            return Err(format!("{path}: {} trailing bytes", bytes.len() - at));
        }
        Ok(belief)
    }

    /// The query for one observation, from the net's trunk output there.
    pub fn query(&self, trunk: &[f32]) -> Vec<f32> {
        debug_assert_eq!(trunk.len(), self.d);
        let mut hidden = dense(&self.l1, &self.b1, trunk);
        for x in &mut hidden {
            *x = x.max(0.0);
        }
        debug_assert_eq!(hidden.len(), self.h);
        dense(&self.l2, &self.b2, &hidden)
    }

    /// A hand's score under `query` (vocabulary ids; repeats count again).
    pub fn score(&self, query: &[f32], hand: &[i32]) -> f64 {
        hand.iter()
            .map(|&c| {
                let c = usize::try_from(c).unwrap_or(0).min(self.v - 1);
                let row = &self.cards[c * self.e..(c + 1) * self.e];
                f64::from(self.bias[c] + row.iter().zip(query).map(|(a, b)| a * b).sum::<f32>())
            })
            .sum()
    }
}

/// Every object's identity in `state`, by instance.
pub fn identities(state: &GameSim) -> HashMap<InstanceId, GrpId> {
    state.objects.iter().map(|o| (o.id, o.grp_id)).collect()
}

/// The belief ids ([`Vocab::belief_id`]) of `world`'s opponent hand: an instance's sampled identity
/// where the world overrides it, else its identity in the game the world was drawn
/// for (`known`, from [`identities`]). Sorted.
pub fn hand_of(world: &HiddenWorld, known: &HashMap<InstanceId, GrpId>, vocab: &Vocab) -> Vec<i32> {
    let mut hand: Vec<i32> = world
        .opponent_hand
        .iter()
        .map(|id| {
            let grp = world
                .identity_overrides
                .get(id)
                .or_else(|| known.get(id))
                .map_or(0, |g| g.0);
            vocab.belief_id(grp)
        })
        .collect();
    hand.sort_unstable();
    hand
}

/// `k` of `scores`' indices, drawn without replacement in proportion to
/// exp(score) (the Gumbel top-k trick), in index order.
pub fn select(scores: &[f64], k: usize, rng: &mut Rng) -> Vec<usize> {
    let mut keyed: Vec<(f64, usize)> = scores
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let u = rng.unit().clamp(1e-12, 1.0 - 1e-12);
            (s - (-u.ln()).ln(), i)
        })
        .collect();
    keyed.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut out: Vec<usize> = keyed.into_iter().take(k).map(|(_, i)| i).collect();
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_prefers_high_scores_and_never_repeats() {
        let scores = [0.0, 5.0, 0.0, 5.0, -5.0, 0.0];
        let mut counts = [0u32; 6];
        let mut rng = Rng(7);
        for _ in 0..2000 {
            let picked = select(&scores, 2, &mut rng);
            assert_eq!(picked.len(), 2);
            assert!(picked[0] < picked[1]);
            for i in picked {
                counts[i] += 1;
            }
        }
        assert!(counts[1] > 1500 && counts[3] > 1500, "{counts:?}");
        assert!(counts[4] < 20, "{counts:?}");
    }

    #[test]
    fn flat_scores_select_uniformly() {
        let mut counts = [0u32; 4];
        let mut rng = Rng(11);
        for _ in 0..4000 {
            for i in select(&[1.0; 4], 1, &mut rng) {
                counts[i] += 1;
            }
        }
        assert!(counts.iter().all(|c| (850..1150).contains(c)), "{counts:?}");
    }
}
