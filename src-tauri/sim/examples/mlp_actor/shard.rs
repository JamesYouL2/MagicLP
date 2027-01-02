//! What both actors write and how they sample: the per-game randomness, the
//! softmax pick, and the shard's packed rows and blocks. The typed actor
//! (`main.rs`) and the public-library actor (`lib_actor/`) include this file,
//! so a shard from either is the same bytes for the same games.

use crate::encode::{Encoded, F_ARG, F_OBJ, MAX_REFS};
use std::io::Write;
use std::sync::Mutex;

pub const BLOCK_MAGIC: u32 = 0x4D4C_504B; // mlp-enc-v5; v4 shards use 0x4D4C_504A, v3 shards use 0x4D4C_5049, v2 shards use 0x4D4C_5048, v1 0x4D4C_5047

/// splitmix64: the actor's only randomness, seeded per game.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A self-play or imitation game's randomness: the deal, the seats and every
/// sampled pick come from this stream, in that order.
pub fn game_rng(base: u64, id: u64) -> Rng {
    Rng(base.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// Softmax sample (or argmax, lowest index on ties) and the chosen action's
/// log-probability under the distribution it was drawn from.
pub fn choose(logits: &[f32], greedy: bool, temperature: f32, rng: &mut Rng) -> (usize, f32) {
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

/// One game's recorded decisions, in the shard's packed layout.
#[derive(Default)]
pub struct Rows {
    pub n_dec: u32,
    pub n_obj: u32,
    pub n_act: u32,
    pub dec: Vec<u8>,
    pub obj: Vec<u8>,
    pub act: Vec<u8>,
}

impl Rows {
    /// `seat` is the seat's index (0 or 1).
    pub fn push(
        &mut self,
        seat: u8,
        enc: &Encoded,
        chosen: usize,
        logp: f32,
        value: f32,
        logits: &[f32],
    ) {
        self.n_dec += 1;
        self.n_obj += enc.n_obj() as u32;
        self.n_act += enc.n_act() as u32;
        self.dec.push(seat);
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

/// One game's block: the header (magic, game id, row counts, both seats'
/// rewards, capped, the recorded-seat mask, the opponent code) and its rows.
pub fn write_block(
    out: &Mutex<std::io::BufWriter<std::fs::File>>,
    id: u32,
    rows: &Rows,
    reward: [f32; 2],
    capped: bool,
    opponent: i16,
    mask: u8,
) -> Result<(), String> {
    let mut block = Vec::with_capacity(32 + rows.dec.len() + rows.obj.len() + rows.act.len());
    for v in [BLOCK_MAGIC, id, rows.n_dec, rows.n_obj, rows.n_act] {
        block.extend(v.to_le_bytes());
    }
    block.extend(reward[0].to_le_bytes());
    block.extend(reward[1].to_le_bytes());
    block.push(u8::from(capped));
    block.push(mask);
    block.extend(opponent.to_le_bytes());
    block.extend_from_slice(&rows.dec);
    block.extend_from_slice(&rows.obj);
    block.extend_from_slice(&rows.act);
    let mut file = out.lock().map_err(|_| "shard lock poisoned")?;
    file.write_all(&block).map_err(|e| e.to_string())
}
