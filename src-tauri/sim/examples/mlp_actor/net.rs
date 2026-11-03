//! The `mlp-enc-v1` network, forward only. Weights come from the Python
//! learner as an `MLPW1` file: magic, tensor count, then per tensor its name,
//! shape and little-endian f32 data, named as in the torch `state_dict`
//! (`Linear` weights are `[out, in]`).
//!
//! Per object: `[emb(card) 16, feat*scale 72] -> 32 -> 32`, ReLU. Per group:
//! sum then max over its objects (an empty group pools to zeros). Trunk:
//! `[pools 8*64, global*scale 66] -> 128 -> 128`. Value: `128 -> 64 -> 1`,
//! sigmoid. Action: `ReLU(a_h(h) + a_kind[kind] + sum a_src(source rows) +
//! sum a_tgt(target rows) + a_args(args*scale) + a_card(emb(card)))`, then
//! `a_out`, one logit per offered action.

use crate::encode::{
    Encoded, ARG_SCALE, F_ARG, F_GLOBAL, F_OBJ, GLOBAL_SCALE, MAX_REFS, N_GROUPS, N_KINDS,
    OBJ_SCALE, ROLE_SOURCE,
};
use std::collections::HashMap;

pub const EMB: usize = 16;
pub const OBJ: usize = 32;
pub const TRUNK: usize = 128;
pub const HEAD: usize = 64;
const POOL: usize = N_GROUPS * 2 * OBJ;

struct Linear {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    n_in: usize,
    n_out: usize,
}

impl Linear {
    /// `out += W x (+ b)`.
    fn add(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.n_in);
        for (o, row) in out.iter_mut().zip(self.w.chunks_exact(self.n_in)) {
            *o += dot(row, x);
        }
        if let Some(b) = &self.b {
            for (o, b) in out.iter_mut().zip(b) {
                *o += b;
            }
        }
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; self.n_out];
        self.add(x, &mut out);
        out
    }
}

/// Eight independent accumulators, so the sum vectorizes instead of waiting
/// on one add chain (fixed order, so still deterministic).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a8, a_tail) = a.as_chunks::<8>();
    let (b8, b_tail) = b.as_chunks::<8>();
    let mut acc = [0.0f32; 8];
    for (x, y) in a8.iter().zip(b8) {
        #[allow(clippy::needless_range_loop)]
        // the indexed form vectorizes; a zipped one ran 1.7x slower
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut tail = 0.0f32;
    for (x, y) in a_tail.iter().zip(b_tail) {
        tail += x * y;
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

fn relu(x: &mut [f32]) {
    for v in x {
        *v = v.max(0.0);
    }
}

pub struct Net {
    vocab: usize,
    emb: Vec<f32>,
    obj1: Linear,
    obj2: Linear,
    tr1: Linear,
    tr2: Linear,
    v1: Linear,
    v2: Linear,
    a_h: Linear,
    a_kind: Vec<f32>,
    a_src: Linear,
    a_tgt: Linear,
    a_args: Linear,
    a_card: Linear,
    a_out: Linear,
}

pub struct Forward {
    pub value: f32,
    pub logits: Vec<f32>,
}

fn read_u32(bytes: &[u8], at: &mut usize) -> Result<u32, String> {
    let slice = bytes.get(*at..*at + 4).ok_or("weights file truncated")?;
    *at += 4;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

impl Net {
    pub fn load(path: &str, vocab: usize) -> Result<Net, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if !bytes.starts_with(b"MLPW1") {
            return Err(format!("{path}: not an MLPW1 file"));
        }
        let mut at = 5;
        let count = read_u32(&bytes, &mut at)?;
        let mut tensors: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        for _ in 0..count {
            let len = read_u32(&bytes, &mut at)? as usize;
            let name = std::str::from_utf8(bytes.get(at..at + len).ok_or("truncated name")?)
                .map_err(|e| e.to_string())?
                .to_string();
            at += len;
            let ndim = read_u32(&bytes, &mut at)? as usize;
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(read_u32(&bytes, &mut at)? as usize);
            }
            let n: usize = shape.iter().product();
            let data = bytes
                .get(at..at + 4 * n)
                .ok_or_else(|| format!("{name}: truncated data"))?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            at += 4 * n;
            tensors.insert(name, (shape, data));
        }
        let mut take = |name: &str, shape: &[usize]| -> Result<Vec<f32>, String> {
            let (got, data) = tensors
                .remove(name)
                .ok_or_else(|| format!("weights lack {name}"))?;
            if got != shape {
                return Err(format!("{name}: shape {got:?}, expected {shape:?}"));
            }
            Ok(data)
        };
        let mut linear = |name: &str, n_out: usize, n_in: usize, bias: bool| {
            Ok::<Linear, String>(Linear {
                w: take(&format!("{name}.weight"), &[n_out, n_in])?,
                b: if bias {
                    Some(take(&format!("{name}.bias"), &[n_out])?)
                } else {
                    None
                },
                n_in,
                n_out,
            })
        };
        let net = Net {
            vocab,
            obj1: linear("obj1", OBJ, EMB + F_OBJ, true)?,
            obj2: linear("obj2", OBJ, OBJ, true)?,
            tr1: linear("tr1", TRUNK, POOL + F_GLOBAL, true)?,
            tr2: linear("tr2", TRUNK, TRUNK, true)?,
            v1: linear("v1", HEAD, TRUNK, true)?,
            v2: linear("v2", 1, HEAD, true)?,
            a_h: linear("a_h", HEAD, TRUNK, true)?,
            a_src: linear("a_src", HEAD, OBJ, false)?,
            a_tgt: linear("a_tgt", HEAD, OBJ, false)?,
            a_args: linear("a_args", HEAD, F_ARG, false)?,
            a_card: linear("a_card", HEAD, EMB, false)?,
            a_out: linear("a_out", 1, HEAD, true)?,
            emb: take("emb.weight", &[vocab, EMB])?,
            a_kind: take("a_kind.weight", &[N_KINDS, HEAD])?,
        };
        if let Some(extra) = tensors.keys().next() {
            return Err(format!("weights carry unknown tensor {extra}"));
        }
        Ok(net)
    }

    fn embedding(&self, index: i32) -> &[f32] {
        let i = usize::try_from(index).unwrap_or(0).min(self.vocab - 1);
        &self.emb[i * EMB..(i + 1) * EMB]
    }

    pub fn forward(&self, enc: &Encoded) -> Forward {
        let n_obj = enc.n_obj();
        let mut objects = vec![0.0f32; n_obj * OBJ];
        let mut pool = vec![0.0f32; POOL];
        let mut x = [0.0f32; EMB + F_OBJ];
        for o in 0..n_obj {
            x[..EMB].copy_from_slice(self.embedding(enc.obj_vocab[o]));
            for (c, scale) in OBJ_SCALE.iter().enumerate() {
                x[EMB + c] = f32::from(enc.obj_feat[o * F_OBJ + c]) * scale;
            }
            let mut h1 = self.obj1.apply(&x);
            relu(&mut h1);
            let row = &mut objects[o * OBJ..(o + 1) * OBJ];
            self.obj2.add(&h1, row);
            relu(row);
            let g = usize::from(enc.obj_group[o]) * 2 * OBJ;
            for (k, v) in row.iter().enumerate() {
                pool[g + k] += v;
                pool[g + OBJ + k] = pool[g + OBJ + k].max(*v);
            }
        }
        let mut trunk_in = pool;
        trunk_in.extend(
            enc.global
                .iter()
                .zip(GLOBAL_SCALE)
                .map(|(v, s)| f32::from(*v) * s),
        );
        let mut h = self.tr1.apply(&trunk_in);
        relu(&mut h);
        let mut h = self.tr2.apply(&h);
        relu(&mut h);
        let mut v = self.v1.apply(&h);
        relu(&mut v);
        let value = 1.0 / (1.0 + (-self.v2.apply(&v)[0]).exp());

        let base = self.a_h.apply(&h);
        let mut logits = Vec::with_capacity(enc.n_act());
        let mut args = [0.0f32; F_ARG];
        for a in 0..enc.n_act() {
            let mut z = base.clone();
            let kind = usize::from(enc.act_kind[a]).min(N_KINDS - 1);
            for (z, k) in z
                .iter_mut()
                .zip(&self.a_kind[kind * HEAD..(kind + 1) * HEAD])
            {
                *z += k;
            }
            for slot in 0..MAX_REFS {
                let r = enc.act_refs[a * MAX_REFS + slot];
                if r < 0 {
                    continue;
                }
                let row = &objects[r as usize * OBJ..(r as usize + 1) * OBJ];
                if enc.act_role[a * MAX_REFS + slot] == ROLE_SOURCE {
                    self.a_src.add(row, &mut z);
                } else {
                    self.a_tgt.add(row, &mut z);
                }
            }
            for (c, scale) in ARG_SCALE.iter().enumerate() {
                args[c] = f32::from(enc.act_args[a * F_ARG + c]) * scale;
            }
            self.a_args.add(&args, &mut z);
            if enc.act_card[a] != 0 {
                self.a_card.add(self.embedding(enc.act_card[a]), &mut z);
            }
            relu(&mut z);
            logits.push(self.a_out.apply(&z)[0]);
        }
        Forward { value, logits }
    }
}
