//! The `mlp-enc-v2` network, forward only. Weights come from the Python
//! learner as an `MLPW1` file: magic, tensor count, then per tensor its name,
//! shape and little-endian f32 data, named as in the torch `state_dict`
//! (`Linear` weights are `[out, in]`).
//!
//! Per object: `[emb(card) EMB, feat*scale 72] -> OBJ -> OBJ`, ReLU. Per
//! group: sum then max over its objects (an empty group pools to zeros).
//! Trunk: `[pools 8*2*OBJ, global*scale 66] -> TRUNK -> TRUNK`, then any
//! further `trN` layers (`TRUNK -> TRUNK`), all ReLU. Value: `TRUNK -> HEAD ->
//! 1`, sigmoid. Action: `ReLU(a_h(h) + a_kind[kind] + sum a_src(source rows) +
//! sum a_tgt(target rows) + a_args(args*scale) + a_card(emb(card)))`, then
//! `a_out`, one logit per offered action. The widths come from the weight
//! shapes (the default net is EMB 16, OBJ 32, TRUNK 128, HEAD 64, two trunk
//! layers).
//! `MLPW2` inserts block/head counts before the tensor count. Its pre-norm
//! object self-attention and 2x ReLU feed-forward residual blocks run after
//! `obj2`, before both pooling and the per-action source/target readout.

use crate::encode::{
    Encoded, ARG_SCALE, F_ARG, F_GLOBAL, F_OBJ, GLOBAL_SCALE, MAX_REFS, N_GROUPS, N_KINDS,
    OBJ_SCALE, ROLE_SOURCE,
};
use std::collections::HashMap;

#[cfg(test)]
#[path = "net_tests.rs"]
mod tests;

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

type Tensors = HashMap<String, (Vec<usize>, Vec<f32>)>;

fn tensor(tensors: &mut Tensors, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
    let (got, data) = tensors
        .remove(name)
        .ok_or_else(|| format!("weights lack {name}"))?;
    if got != shape {
        return Err(format!("{name}: shape {got:?}, expected {shape:?}"));
    }
    Ok(data)
}

struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mean = x.iter().sum::<f32>() / x.len() as f32;
        let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / x.len() as f32;
        let inverse = (variance + 1e-5).sqrt().recip();
        x.iter()
            .zip(&self.weight)
            .zip(&self.bias)
            .map(|((v, w), b)| (v - mean) * inverse * w + b)
            .collect()
    }
}

struct AttentionBlock {
    ln1: LayerNorm,
    qkv: Linear,
    projection: Linear,
    ln2: LayerNorm,
    ff1: Linear,
    ff2: Linear,
    heads: usize,
}

impl AttentionBlock {
    fn load(
        tensors: &mut Tensors,
        index: usize,
        width: usize,
        heads: usize,
    ) -> Result<Self, String> {
        let prefix = format!("blocks.{index}");
        let mut take =
            |name: &str, shape: &[usize]| tensor(tensors, &format!("{prefix}.{name}"), shape);
        let ln1 = LayerNorm {
            weight: take("ln1.weight", &[width])?,
            bias: take("ln1.bias", &[width])?,
        };
        let ln2 = LayerNorm {
            weight: take("ln2.weight", &[width])?,
            bias: take("ln2.bias", &[width])?,
        };
        let qkv = Linear {
            w: take("att.in_proj_weight", &[3 * width, width])?,
            b: Some(take("att.in_proj_bias", &[3 * width])?),
            n_in: width,
            n_out: 3 * width,
        };
        let mut linear = |name: &str, n_out: usize, n_in: usize| {
            Ok::<_, String>(Linear {
                w: take(&format!("{name}.weight"), &[n_out, n_in])?,
                b: Some(take(&format!("{name}.bias"), &[n_out])?),
                n_in,
                n_out,
            })
        };
        Ok(Self {
            ln1,
            qkv,
            projection: linear("att.out_proj", width, width)?,
            ln2,
            ff1: linear("ff1", 2 * width, width)?,
            ff2: linear("ff2", width, 2 * width)?,
            heads,
        })
    }

    fn apply(&self, objects: &mut [f32], width: usize) {
        let count = objects.len() / width;
        if count == 0 {
            return;
        }
        let qkv: Vec<_> = objects
            .chunks_exact(width)
            .map(|row| self.qkv.apply(&self.ln1.apply(row)))
            .collect();
        let head_width = width / self.heads;
        let scale = (head_width as f32).sqrt().recip();
        let mut scores = vec![0.0f32; count];
        let mut context = vec![0.0f32; width];
        // A single decision has no padding and reads only encoded visible rows.
        // Compute every Q/K/V from the unchanged block input before residuals.
        for (i, row) in objects.chunks_exact_mut(width).enumerate() {
            context.fill(0.0);
            for head in 0..self.heads {
                let start = head * head_width;
                let end = start + head_width;
                let query = &qkv[i][start..end];
                for (score, key) in scores.iter_mut().zip(&qkv) {
                    *score = dot(query, &key[width + start..width + end]) * scale;
                }
                let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut total = 0.0;
                for score in &mut scores {
                    *score = (*score - peak).exp();
                    total += *score;
                }
                for (score, value) in scores.iter().zip(&qkv) {
                    let probability = score / total;
                    for (out, v) in context[start..end]
                        .iter_mut()
                        .zip(&value[2 * width + start..2 * width + end])
                    {
                        *out += probability * v;
                    }
                }
            }
            self.projection.add(&context, row);
            let mut hidden = self.ff1.apply(&self.ln2.apply(row));
            relu(&mut hidden);
            self.ff2.add(&hidden, row);
        }
    }
}

pub struct Net {
    vocab: usize,
    emb_width: usize,
    obj_width: usize,
    head_width: usize,
    emb: Vec<f32>,
    obj1: Linear,
    obj2: Linear,
    attention: Vec<AttentionBlock>,
    tr1: Linear,
    /// `tr2`, then `tr3`, ... as the file carries them.
    trunk: Vec<Linear>,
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
        if !bytes.starts_with(b"MLPW3") {
            return Err("weights lack mlp-enc-v2 identity; legacy MLPW1/2 weights are unqualified for this encoder".into());
        }
        Self::from_bytes(&bytes, vocab)
    }

    fn from_bytes(bytes: &[u8], vocab: usize) -> Result<Net, String> {
        if !bytes.starts_with(b"MLPW1")
            && !bytes.starts_with(b"MLPW2")
            && !bytes.starts_with(b"MLPW3")
        {
            return Err("not an MLPW1/MLPW2/MLPW3 file".into());
        }
        let mut at = 5;
        let (blocks, heads) = if bytes.starts_with(b"MLPW3") {
            if read_u32(bytes, &mut at)? != 2 {
                return Err("weights encoder identity mismatch (expected mlp-enc-v2)".into());
            }
            let blocks = read_u32(bytes, &mut at)? as usize;
            let heads = read_u32(bytes, &mut at)? as usize;
            if (blocks == 0) != (heads == 0) {
                return Err("attention block/head count mismatch".into());
            }
            (blocks, heads)
        } else if bytes.starts_with(b"MLPW2") {
            let blocks = read_u32(bytes, &mut at)? as usize;
            let heads = read_u32(bytes, &mut at)? as usize;
            if blocks == 0 || heads == 0 {
                return Err("attention block/head counts must be positive".into());
            }
            (blocks, heads)
        } else {
            (0, 0)
        };
        let count = read_u32(bytes, &mut at)?;
        let mut tensors: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        for _ in 0..count {
            let len = read_u32(bytes, &mut at)? as usize;
            let name = std::str::from_utf8(bytes.get(at..at + len).ok_or("truncated name")?)
                .map_err(|e| e.to_string())?
                .to_string();
            at += len;
            let ndim = read_u32(bytes, &mut at)? as usize;
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(read_u32(bytes, &mut at)? as usize);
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
            if tensors.insert(name.clone(), (shape, data)).is_some() {
                return Err(format!("duplicate tensor {name}"));
            }
        }
        if at != bytes.len() {
            return Err("trailing weights data".into());
        }
        let width = |name: &str, axis: usize| {
            tensors
                .get(name)
                .and_then(|(shape, _)| shape.get(axis).copied())
                .ok_or_else(|| format!("weights lack {name}"))
        };
        let (emb, obj, trunk, head) = (
            width("emb.weight", 1)?,
            width("obj1.weight", 0)?,
            width("tr1.weight", 0)?,
            width("v1.weight", 0)?,
        );
        let depth = 2
            + (3..)
                .take_while(|k| tensors.contains_key(&format!("tr{k}.weight")))
                .count();
        if blocks > tensors.len() / 12 || (blocks > 0 && (obj == 0 || obj % heads != 0)) {
            return Err("invalid attention block/head counts for object width".into());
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
        let mut net = Net {
            vocab,
            emb_width: emb,
            obj_width: obj,
            head_width: head,
            obj1: linear("obj1", obj, emb + F_OBJ, true)?,
            obj2: linear("obj2", obj, obj, true)?,
            attention: Vec::new(),
            tr1: linear("tr1", trunk, N_GROUPS * 2 * obj + F_GLOBAL, true)?,
            trunk: (2..=depth)
                .map(|k| linear(&format!("tr{k}"), trunk, trunk, true))
                .collect::<Result<_, _>>()?,
            v1: linear("v1", head, trunk, true)?,
            v2: linear("v2", 1, head, true)?,
            a_h: linear("a_h", head, trunk, true)?,
            a_src: linear("a_src", head, obj, false)?,
            a_tgt: linear("a_tgt", head, obj, false)?,
            a_args: linear("a_args", head, F_ARG, false)?,
            a_card: linear("a_card", head, emb, false)?,
            a_out: linear("a_out", 1, head, true)?,
            emb: take("emb.weight", &[vocab, emb])?,
            a_kind: take("a_kind.weight", &[N_KINDS, head])?,
        };
        net.attention = (0..blocks)
            .map(|i| AttentionBlock::load(&mut tensors, i, obj, heads))
            .collect::<Result<_, _>>()?;
        if let Some(extra) = tensors.keys().next() {
            return Err(format!("weights carry unknown tensor {extra}"));
        }
        Ok(net)
    }

    fn embedding(&self, index: i32) -> &[f32] {
        let i = usize::try_from(index).unwrap_or(0).min(self.vocab - 1);
        &self.emb[i * self.emb_width..(i + 1) * self.emb_width]
    }

    pub fn forward(&self, enc: &Encoded) -> Forward {
        let (emb, obj, head) = (self.emb_width, self.obj_width, self.head_width);
        let n_obj = enc.n_obj();
        let mut objects = vec![0.0f32; n_obj * obj];
        let mut pool = vec![0.0f32; N_GROUPS * 2 * obj];
        let mut x = vec![0.0f32; emb + F_OBJ];
        for o in 0..n_obj {
            x[..emb].copy_from_slice(self.embedding(enc.obj_vocab[o]));
            for (c, scale) in OBJ_SCALE.iter().enumerate() {
                x[emb + c] = f32::from(enc.obj_feat[o * F_OBJ + c]) * scale;
            }
            let mut h1 = self.obj1.apply(&x);
            relu(&mut h1);
            let row = &mut objects[o * obj..(o + 1) * obj];
            self.obj2.add(&h1, row);
            relu(row);
        }
        for block in &self.attention {
            block.apply(&mut objects, obj);
        }
        for (o, row) in objects.chunks_exact(obj).enumerate() {
            let g = usize::from(enc.obj_group[o]) * 2 * obj;
            for (k, v) in row.iter().enumerate() {
                pool[g + k] += v;
                pool[g + obj + k] = pool[g + obj + k].max(*v);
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
        for layer in &self.trunk {
            h = layer.apply(&h);
            relu(&mut h);
        }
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
                .zip(&self.a_kind[kind * head..(kind + 1) * head])
            {
                *z += k;
            }
            for slot in 0..MAX_REFS {
                let r = enc.act_refs[a * MAX_REFS + slot];
                if r < 0 {
                    continue;
                }
                let row = &objects[r as usize * obj..(r as usize + 1) * obj];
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
