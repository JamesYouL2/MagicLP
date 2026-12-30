//! The `mlp-enc-v3` network, forward only. Weights come from the Python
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
use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

/// Object columns of `mlp-enc-v2` (the example's `encode_v2::OBJ_COLS_V2`); kept here
/// because the library seat includes this file without the example's `encode_v2`.
const OBJ_COLS_V2: usize = 72;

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
        matvec_add(&self.w, self.n_in, x, out);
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

    /// [`Linear::apply`] on `n` inputs laid end to end, outputs likewise.
    fn apply_batch(&self, xs: &[f32], n: usize) -> Vec<f32> {
        debug_assert_eq!(xs.len(), n * self.n_in);
        let mut out = vec![0.0; n * self.n_out];
        if n == 1 {
            matvec_add(&self.w, self.n_in, xs, &mut out);
        } else {
            matmat_add(&self.w, self.n_in, xs, &mut out);
        }
        if let Some(b) = &self.b {
            for item in out.chunks_exact_mut(self.n_out) {
                for (o, b) in item.iter_mut().zip(b) {
                    *o += b;
                }
            }
        }
        out
    }
}

/// `out[i] += dot(row i of w, x)`, each output exactly [`dot`] (see [`avx2`]).
fn matvec_add(w: &[f32], n_in: usize, x: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected at run time.
        unsafe { avx2::matvec_add(w, n_in, x, out) };
        return;
    }
    matvec_add_plain(w, n_in, x, out);
}

/// [`matvec_add`] for inputs laid end to end: `outs[b][i] += dot(row i, xs[b])`.
/// Rows are the outer loop, so each row of `w` is read from memory once per batch.
fn matmat_add(w: &[f32], n_in: usize, xs: &[f32], outs: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected at run time.
        unsafe { avx2::matmat_add(w, n_in, xs, outs) };
        return;
    }
    matmat_add_plain(w, n_in, xs, outs);
}

fn matvec_add_plain(w: &[f32], n_in: usize, x: &[f32], out: &mut [f32]) {
    for (o, row) in out.iter_mut().zip(w.chunks_exact(n_in)) {
        *o += dot(row, x);
    }
}

fn matmat_add_plain(w: &[f32], n_in: usize, xs: &[f32], outs: &mut [f32]) {
    let n_out = w.len() / n_in;
    for (i, row) in w.chunks_exact(n_in).enumerate() {
        for (x, out) in xs.chunks_exact(n_in).zip(outs.chunks_exact_mut(n_out)) {
            out[i] += dot(row, x);
        }
    }
}

/// AVX2 kernels that compute exactly what [`dot`] computes: lane `i` of one 256-bit
/// accumulator is `dot`'s `acc[i]`, each step a separate multiply then add (never
/// fused), and the lanes, then the tail, are summed in `dot`'s order. They are
/// faster because four dot products run side by side (one row against four inputs,
/// or four rows against one input), so the adds of one don't wait on another's.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn finish(acc: __m256, a: &[f32], b: &[f32], from: usize) -> f32 {
        let mut l = [0.0f32; 8];
        _mm256_storeu_ps(l.as_mut_ptr(), acc);
        let mut tail = 0.0f32;
        for (x, y) in a[from..].iter().zip(&b[from..]) {
            tail += x * y;
        }
        ((l[0] + l[4]) + (l[1] + l[5])) + ((l[2] + l[6]) + (l[3] + l[7])) + tail
    }

    /// `dot(a, b[k])` for k in 0..4. Callers pass slices of one length.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn dot4(a: &[f32], b: [&[f32]; 4]) -> [f32; 4] {
        let n = a.len();
        debug_assert!(b.iter().all(|v| v.len() == n));
        let end = n - n % 8;
        let pa = a.as_ptr();
        let [p0, p1, p2, p3] = b.map(<[f32]>::as_ptr);
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let mut i = 0;
        while i < end {
            let x = _mm256_loadu_ps(pa.add(i));
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(x, _mm256_loadu_ps(p0.add(i))));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(x, _mm256_loadu_ps(p1.add(i))));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(x, _mm256_loadu_ps(p2.add(i))));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(x, _mm256_loadu_ps(p3.add(i))));
            i += 8;
        }
        [
            finish(a0, a, b[0], end),
            finish(a1, a, b[1], end),
            finish(a2, a, b[2], end),
            finish(a3, a, b[3], end),
        ]
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn dot1(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        debug_assert_eq!(b.len(), n);
        let end = n - n % 8;
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i < end {
            let p = _mm256_mul_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)));
            acc = _mm256_add_ps(acc, p);
            i += 8;
        }
        finish(acc, a, b, end)
    }

    /// Eight rows at a time against the 8-lane steps of `x` that are not all zero. A step of
    /// zeros adds nothing to an accumulator (which is never -0.0), so skipping it changes no
    /// bit for finite weights; the first trunk layer's input is mostly empty groups.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn matvec_add(w: &[f32], n_in: usize, x: &[f32], out: &mut [f32]) {
        const ROWS: usize = 8;
        let n_out = out.len();
        assert!(x.len() == n_in && w.len() >= n_out * n_in);
        let end = n_in - n_in % 8;
        let steps: Vec<usize> =
            (0..end).step_by(8).filter(|&i| x[i..i + 8].iter().any(|v| *v != 0.0)).collect();
        let px = x.as_ptr();
        let mut i = 0;
        while i + ROWS <= n_out {
            let pw = w.as_ptr().add(i * n_in);
            let mut acc = [_mm256_setzero_ps(); ROWS];
            for &s in &steps {
                let v = _mm256_loadu_ps(px.add(s));
                for (k, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_add_ps(*a, _mm256_mul_ps(v, _mm256_loadu_ps(pw.add(k * n_in + s))));
                }
            }
            for (k, a) in acc.into_iter().enumerate() {
                out[i + k] += finish(a, x, &w[(i + k) * n_in..(i + k + 1) * n_in], end);
            }
            i += ROWS;
        }
        for i in i..n_out {
            out[i] += dot1(&w[i * n_in..(i + 1) * n_in], x);
        }
    }

    /// Rows of `w` per tile: a tile (16 rows of 2114 floats is 135 KB) stays in
    /// cache while every group of four inputs passes over it.
    const TILE: usize = 16;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn matmat_add(w: &[f32], n_in: usize, xs: &[f32], outs: &mut [f32]) {
        let n_out = w.len() / n_in;
        let n = xs.len() / n_in;
        let x = |b: usize| &xs[b * n_in..(b + 1) * n_in];
        let row = |i: usize| &w[i * n_in..(i + 1) * n_in];
        let mut r0 = 0;
        while r0 < n_out {
            let r1 = (r0 + TILE).min(n_out);
            let mut b = 0;
            while b + 4 <= n {
                let group = [x(b), x(b + 1), x(b + 2), x(b + 3)];
                for i in r0..r1 {
                    let d = dot4(row(i), group);
                    for k in 0..4 {
                        outs[(b + k) * n_out + i] += d[k];
                    }
                }
                b += 4;
            }
            for b in b..n {
                for i in r0..r1 {
                    outs[b * n_out + i] += dot1(row(i), x(b));
                }
            }
            r0 = r1;
        }
    }
}

/// Eight independent accumulators, so the sum vectorizes instead of waiting
/// on one add chain (fixed order, so still deterministic).
#[inline(always)]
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

/// Rows [`Net::object_rows`] has already computed, one table per net. Most objects a
/// decision shows were there, unchanged, at the last one.
#[derive(Default)]
struct RowCache {
    /// (card, features) -> its row in `rows`.
    index: HashMap<ObjectKey, usize, BuildHasherDefault<ObjectHasher>>,
    rows: Vec<f32>,
}

type ObjectKey = (i32, [i8; F_OBJ]);

/// Eight bytes a step, multiply and fold: the default hash costs more than it saves here.
#[derive(Default)]
struct ObjectHasher(u64);

impl Hasher for ObjectHasher {
    fn write(&mut self, bytes: &[u8]) {
        let (words, tail) = bytes.as_chunks::<8>();
        for word in words {
            self.write_u64(u64::from_le_bytes(*word));
        }
        let mut last = [0u8; 8];
        last[..tail.len()].copy_from_slice(tail);
        self.write_u64(u64::from_le_bytes(last));
    }

    fn write_u64(&mut self, word: u64) {
        let m = u128::from(self.0 ^ word ^ 0x9E37_79B9_7F4A_7C15) * 0xD6E8_FEB8_6659_FD93;
        self.0 = (m as u64) ^ ((m >> 64) as u64);
    }

    fn write_i32(&mut self, value: i32) {
        self.write_u64(u64::from(value as u32));
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// Rows one thread keeps for one net (8 MB at 128 wide), and nets it keeps rows for; past
/// either, it starts over.
const CACHED_ROWS: usize = 1 << 14;
const CACHED_NETS: usize = 4;

thread_local! {
    static OBJECT_ROWS: RefCell<HashMap<u64, RowCache>> = RefCell::default();
}

static NET_IDS: AtomicU64 = AtomicU64::new(0);

pub struct Net {
    /// Distinct for every loaded net: whose rows a thread's cache holds.
    id: u64,
    vocab: usize,
    /// 3 for `mlp-enc-v3` weights, 2 for pre-SIM-312 weights read through `encode_v2`.
    encoder_version: u32,
    /// Object columns the first layer reads: `F_OBJ` (v3) or `encode_v2::OBJ_COLS_V2`.
    obj_cols: usize,
    /// Object groups the trunk pools: `N_GROUPS`, or one more for the opponent's hand.
    groups: usize,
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
    /// `a_card` applied to every card's embedding, row per vocabulary entry: what
    /// `a_card.add(emb(card), z)` adds, computed once at load.
    card_table: Vec<f32>,
}

#[derive(Clone)]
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
        let net = Self::load_any(path, vocab)?;
        if net.sees_opponent_hand() {
            return Err(format!("{path}: this net is shown the opponent's hand (E62), which only selfplay and mlp: seats do"));
        }
        Ok(net)
    }

    /// [`Net::load`], and also E62's nets that are shown the opponent's hand. The caller
    /// must give those nets that hand (`encode::add_opponent_hand`).
    pub fn load_any(path: &str, vocab: usize) -> Result<Net, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if !bytes.starts_with(b"MLPW3") {
            return Err("weights lack mlp-enc-v3 identity; legacy MLPW1/2 weights are unqualified for this encoder".into());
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
        let mut encoder_version = 3;
        let (blocks, heads) = if bytes.starts_with(b"MLPW3") {
            encoder_version = read_u32(bytes, &mut at)?;
            if encoder_version != 3 && encoder_version != 2 {
                return Err(
                    "weights encoder identity mismatch (expected mlp-enc-v3 or mlp-enc-v2)".into(),
                );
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
        let seeing = (N_GROUPS + 1) * 2 * obj + F_GLOBAL;
        let groups = N_GROUPS + usize::from(encoder_version == 3 && width("tr1.weight", 1)? == seeing);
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
        let obj_cols = if encoder_version == 2 {
            OBJ_COLS_V2
        } else {
            F_OBJ
        };
        let mut net = Net {
            id: NET_IDS.fetch_add(1, Ordering::Relaxed),
            vocab,
            encoder_version,
            obj_cols,
            groups,
            emb_width: emb,
            obj_width: obj,
            head_width: head,
            obj1: linear("obj1", obj, emb + obj_cols, true)?,
            obj2: linear("obj2", obj, obj, true)?,
            attention: Vec::new(),
            tr1: linear("tr1", trunk, groups * 2 * obj + F_GLOBAL, true)?,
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
            card_table: Vec::new(),
        };
        net.card_table = (0..vocab)
            .flat_map(|v| {
                // -0.0 is the exact additive identity (0.0 + -0.0 would be +0.0).
                let mut row = vec![-0.0f32; head];
                net.a_card.add(net.embedding(v as i32), &mut row);
                row
            })
            .collect();
        net.attention = (0..blocks)
            .map(|i| AttentionBlock::load(&mut tensors, i, obj, heads))
            .collect::<Result<_, _>>()?;
        if let Some(extra) = tensors.keys().next() {
            return Err(format!("weights carry unknown tensor {extra}"));
        }
        Ok(net)
    }

    pub fn encoder_version(&self) -> u32 {
        self.encoder_version
    }

    /// Whether the net is shown the opponent's hand (E62, research only).
    pub fn sees_opponent_hand(&self) -> bool {
        self.groups > N_GROUPS
    }

    fn embedding(&self, index: i32) -> &[f32] {
        let i = usize::try_from(index).unwrap_or(0).min(self.vocab - 1);
        &self.emb[i * self.emb_width..(i + 1) * self.emb_width]
    }

    pub fn forward(&self, enc: &Encoded) -> Forward {
        self.forward_batch(std::slice::from_ref(enc))
            .pop()
            .expect("one position in, one out")
    }

    /// [`Net::forward`] for several positions at once, bit-identical to calling it on
    /// each. The trunk and value layers run as one matrix product per layer, so their
    /// weights are read once per batch rather than once per position.
    pub fn forward_batch(&self, encs: &[Encoded]) -> Vec<Forward> {
        let n = encs.len();
        let objects: Vec<Vec<f32>> = encs.iter().map(|e| self.objects(e)).collect();
        let mut x = Vec::with_capacity(n * self.tr1.n_in);
        for (enc, objs) in encs.iter().zip(&objects) {
            self.trunk_input(enc, objs, &mut x);
        }
        let mut h = self.tr1.apply_batch(&x, n);
        relu(&mut h);
        for layer in &self.trunk {
            h = layer.apply_batch(&h, n);
            relu(&mut h);
        }
        let mut v = self.v1.apply_batch(&h, n);
        relu(&mut v);
        let v = self.v2.apply_batch(&v, n);
        let base = self.a_h.apply_batch(&h, n);
        let head = self.head_width;
        encs.iter()
            .zip(&objects)
            .enumerate()
            .map(|(i, (enc, objs))| Forward {
                value: 1.0 / (1.0 + (-v[i]).exp()),
                logits: self.action_logits(enc, objs, &base[i * head..(i + 1) * head]),
            })
            .collect()
    }

    /// The trunk output's width.
    pub fn trunk_width(&self) -> usize {
        self.trunk.last().unwrap_or(&self.tr1).n_out
    }

    /// The trunk's output for one position: what the value and action heads read
    /// (E34's belief reads it too).
    pub fn trunk(&self, enc: &Encoded) -> Vec<f32> {
        let objects = self.objects(enc);
        let mut x = Vec::with_capacity(self.tr1.n_in);
        self.trunk_input(enc, &objects, &mut x);
        let mut h = self.tr1.apply_batch(&x, 1);
        relu(&mut h);
        for layer in &self.trunk {
            h = layer.apply_batch(&h, 1);
            relu(&mut h);
        }
        h
    }

    /// Each object's row after the object MLP (and any attention blocks).
    fn objects(&self, enc: &Encoded) -> Vec<f32> {
        let mut objects = OBJECT_ROWS.with_borrow_mut(|nets| {
            if nets.len() >= CACHED_NETS && !nets.contains_key(&self.id) {
                nets.clear();
            }
            self.cached_rows(enc, nets.entry(self.id).or_default())
        });
        for block in &self.attention {
            block.apply(&mut objects, self.obj_width);
        }
        objects
    }

    /// [`Net::object_rows`] for every object, computing only the rows `cache` lacks. A row
    /// depends on its own object alone, so where it was computed changes no bit of it.
    fn cached_rows(&self, enc: &Encoded, cache: &mut RowCache) -> Vec<f32> {
        let obj = self.obj_width;
        if cache.index.len() + enc.n_obj() > CACHED_ROWS {
            *cache = RowCache::default();
        }
        let known = cache.index.len();
        let mut missing = Vec::new();
        let places: Vec<usize> = (enc.obj_vocab.iter().zip(enc.obj_feat.as_chunks::<F_OBJ>().0))
            .map(|(card, feat)| {
                let next = known + missing.len();
                *cache.index.entry((*card, *feat)).or_insert_with(|| {
                    missing.push((*card, *feat));
                    next
                })
            })
            .collect();
        if !missing.is_empty() {
            cache.rows.extend(self.object_rows(&missing));
        }
        let mut out = Vec::with_capacity(places.len() * obj);
        for at in places {
            out.extend_from_slice(&cache.rows[at * obj..(at + 1) * obj]);
        }
        out
    }

    /// The object MLP's row for each object.
    fn object_rows(&self, objects: &[ObjectKey]) -> Vec<f32> {
        let emb = self.emb_width;
        let cols = emb + self.obj_cols;
        let mut x = vec![0.0f32; objects.len() * cols];
        for ((card, feat), x) in objects.iter().zip(x.chunks_exact_mut(cols)) {
            x[..emb].copy_from_slice(self.embedding(*card));
            for ((x, f), scale) in x[emb..].iter_mut().zip(feat).zip(OBJ_SCALE) {
                *x = f32::from(*f) * scale;
            }
        }
        let mut h1 = self.obj1.apply_batch(&x, objects.len());
        relu(&mut h1);
        let mut rows = self.obj2.apply_batch(&h1, objects.len());
        relu(&mut rows);
        rows
    }

    /// Appends the trunk's input (group pools, then scaled globals) to `out`.
    fn trunk_input(&self, enc: &Encoded, objects: &[f32], out: &mut Vec<f32>) {
        let obj = self.obj_width;
        let mut pool = vec![0.0f32; self.groups * 2 * obj];
        for (o, row) in objects.chunks_exact(obj).enumerate() {
            let g = usize::from(enc.obj_group[o]) * 2 * obj;
            for (k, v) in row.iter().enumerate() {
                pool[g + k] += v;
                pool[g + obj + k] = pool[g + obj + k].max(*v);
            }
        }
        out.extend_from_slice(&pool);
        out.extend(
            enc.global
                .iter()
                .zip(GLOBAL_SCALE)
                .map(|(v, s)| f32::from(*v) * s),
        );
    }

    fn action_logits(&self, enc: &Encoded, objects: &[f32], base: &[f32]) -> Vec<f32> {
        let (obj, head) = (self.obj_width, self.head_width);
        let mut logits = Vec::with_capacity(enc.n_act());
        let mut args = [0.0f32; F_ARG];
        for a in 0..enc.n_act() {
            let mut z = base.to_vec();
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
                let card = usize::try_from(enc.act_card[a]).unwrap_or(0).min(self.vocab - 1);
                for (z, c) in z.iter_mut().zip(&self.card_table[card * head..(card + 1) * head]) {
                    *z += c;
                }
            }
            relu(&mut z);
            logits.push(self.a_out.apply(&z)[0]);
        }
        logits
    }
}
