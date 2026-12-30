use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn fixture() -> serde_json::Value {
    serde_json::from_str(include_str!("attention_fixture.json")).unwrap()
}

fn weights(fixture: &serde_json::Value) -> Vec<u8> {
    fixture["weights_hex"]
        .as_str()
        .unwrap()
        .as_bytes()
        .chunks_exact(2)
        .map(|s| u8::from_str_radix(std::str::from_utf8(s).unwrap(), 16).unwrap())
        .collect()
}

fn load(bytes: &[u8], vocab: usize) -> Result<Net, String> {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "mlp-attention-{}-{}.bin",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, bytes).unwrap();
    // Historical tensor fixture is a numerical diagnostic, never a qualified model.
    let result = Net::from_bytes(bytes, vocab);
    std::fs::remove_file(path).unwrap();
    result
}

fn integers(value: &serde_json::Value) -> Vec<i32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as i32)
        .collect()
}

#[test]
fn attention_matches_torch_on_empty_singleton_and_large_decisions() {
    let fixture = fixture();
    let net = load(
        &weights(&fixture),
        fixture["vocab"].as_u64().unwrap() as usize,
    )
    .unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let t = &case["inputs"];
        let enc = Encoded {
            obj_vocab: integers(&t["obj_vocab"]),
            obj_group: integers(&t["obj_group"]).iter().map(|v| *v as u8).collect(),
            obj_feat: integers(&t["obj_feat"]).iter().map(|v| *v as i8).collect(),
            global: integers(&t["glob"]).iter().map(|v| *v as i16).collect(),
            act_kind: integers(&t["act_kind"]).iter().map(|v| *v as u8).collect(),
            act_card: integers(&t["act_card"]),
            act_refs: integers(&t["act_refs"]),
            act_role: integers(&t["act_role"]).iter().map(|v| *v as u8).collect(),
            act_args: integers(&t["act_args"]).iter().map(|v| *v as i16).collect(),
        };
        let actual = net.forward(&enc);
        assert!((actual.value - case["value"].as_f64().unwrap() as f32).abs() < 1e-5);
        for (actual, expected) in actual.logits.iter().zip(case["logits"].as_array().unwrap()) {
            assert!(
                (actual - expected.as_f64().unwrap() as f32).abs() < 1e-5,
                "{} objects: {actual} != {expected}",
                enc.n_obj()
            );
        }
    }
}

#[test]
fn attention_metadata_is_required_and_validated() {
    let fixture = fixture();
    let original = weights(&fixture);
    let vocab = fixture["vocab"].as_u64().unwrap() as usize;
    for heads in [0u32, 3] {
        let mut invalid = original.clone();
        invalid[9..13].copy_from_slice(&heads.to_le_bytes());
        assert!(load(&invalid, vocab).err().unwrap().contains("count"));
    }
    let mut old_header = b"MLPW1".to_vec();
    old_header.extend_from_slice(&original[13..]);
    assert!(load(&old_header, vocab)
        .err()
        .unwrap()
        .contains("unknown tensor"));
    assert!(load(&original[..original.len() - 1], vocab).is_err());
    let mut trailing = original;
    trailing.push(0);
    assert!(load(&trailing, vocab).err().unwrap().contains("trailing"));
}

#[test]
fn counter_replacement_weights_require_current_encoder_identity() {
    let fixture = fixture();
    let old = weights(&fixture);
    let vocab = fixture["vocab"].as_u64().unwrap() as usize;
    let path = std::env::temp_dir().join(format!("mlp-encoder-{}.bin", std::process::id()));
    std::fs::write(&path, &old).unwrap();
    assert!(Net::load(path.to_str().unwrap(), vocab)
        .err()
        .unwrap()
        .contains("unqualified"));
    let mut current = b"MLPW3".to_vec();
    current.extend_from_slice(&3u32.to_le_bytes());
    current.extend_from_slice(&old[5..]);
    std::fs::write(&path, &current).unwrap();
    assert!(Net::load(path.to_str().unwrap(), vocab).is_ok());
    // A v2 header loads only a v2-width (72-column) first layer: on v3-width
    // tensors it must refuse, never reshape (`encode_v2`, policy::mlp_seat tests).
    current[5..9].copy_from_slice(&2u32.to_le_bytes());
    std::fs::write(&path, &current).unwrap();
    assert!(Net::load(path.to_str().unwrap(), vocab)
        .err()
        .unwrap()
        .contains("obj1.weight: shape"));
    // Any other identity is refused outright.
    current[5..9].copy_from_slice(&4u32.to_le_bytes());
    std::fs::write(&path, &current).unwrap();
    assert!(Net::load(path.to_str().unwrap(), vocab)
        .err()
        .unwrap()
        .contains("identity mismatch"));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn matvec_dispatch_is_bit_identical() {
    // Odd widths exercise the 8-lane tail; values span signs and magnitudes.
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0
    };
    for (n_out, n_in) in [(5, 3), (17, 31), (128, 140), (512, 2114), (3, 8)] {
        let w: Vec<f32> = (0..n_out * n_in).map(|_| next()).collect();
        let x: Vec<f32> = (0..n_in).map(|_| next()).collect();
        let mut fast = vec![0.25f32; n_out];
        let mut plain = fast.clone();
        matvec_add(&w, n_in, &x, &mut fast);
        matvec_add_plain(&w, n_in, &x, &mut plain);
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&fast), bits(&plain), "{n_out}x{n_in}");
        // Against the one-row-at-a-time definition.
        let reference: Vec<f32> = w.chunks_exact(n_in).map(|row| 0.25 + dot(row, &x)).collect();
        assert_eq!(bits(&fast), bits(&reference), "{n_out}x{n_in} vs dot");
        // Stretches of zeros (of both signs) are skipped; the sums stay the same.
        let sparse: Vec<f32> =
            x.iter().enumerate().map(|(i, v)| if i / 20 % 3 == 0 { *v } else { [0.0, -0.0][i % 2] }).collect();
        let (mut fast, mut plain) = (vec![0.0f32; n_out], vec![0.0f32; n_out]);
        matvec_add(&w, n_in, &sparse, &mut fast);
        matvec_add_plain(&w, n_in, &sparse, &mut plain);
        assert_eq!(bits(&fast), bits(&plain), "{n_out}x{n_in} sparse");
        // A batch of 7 inputs (one block of four and three left over) matches each alone.
        let xs: Vec<f32> = (0..7 * n_in).map(|_| next()).collect();
        let mut batch = vec![0.0f32; 7 * n_out];
        matmat_add(&w, n_in, &xs, &mut batch);
        for (b, x) in xs.chunks_exact(n_in).enumerate() {
            let alone: Vec<f32> = w.chunks_exact(n_in).map(|row| dot(row, x)).collect();
            assert_eq!(bits(&batch[b * n_out..(b + 1) * n_out]), bits(&alone), "{n_out}x{n_in} item {b}");
        }
    }
}

#[test]
fn cached_object_rows_are_the_computed_ones() {
    let fixture = fixture();
    let vocab = fixture["vocab"].as_u64().unwrap() as usize;
    let net = load(&weights(&fixture), vocab).unwrap();
    let key = |k: usize| -> ObjectKey {
        ((k % vocab) as i32, std::array::from_fn(|c| ((k * 31 + c * 7) % 11) as i8 - 5))
    };
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    let mut cache = RowCache::default();
    // Repeats inside one decision, repeats across decisions, an empty one, and new objects.
    for seen in [vec![0, 1, 0, 2], vec![], vec![2, 3, 3, 0, 40], vec![1], vec![41, 40, 1]] {
        let keys: Vec<ObjectKey> = seen.into_iter().map(key).collect();
        let enc = Encoded {
            obj_vocab: keys.iter().map(|k| k.0).collect(),
            obj_feat: keys.iter().flat_map(|k| k.1).collect(),
            ..Default::default()
        };
        assert_eq!(bits(&net.cached_rows(&enc, &mut cache)), bits(&net.object_rows(&keys)));
    }
    assert_eq!(cache.index.len(), 6);
}

/// E62: a net given one more group, with zero weights, computes what it did before whatever
/// is in that group; with other weights it reads the group. Only `load_any` takes such a net.
#[test]
fn the_opponents_hand_is_a_group_that_starts_unread() {
    let fixture = fixture();
    let (bytes, vocab) = (weights(&fixture), fixture["vocab"].as_u64().unwrap() as usize);
    // Without the fixture's attention, which mixes every object into every other one.
    let bare = || Net { attention: Vec::new(), ..load(&bytes, vocab).unwrap() };
    let plain = bare();
    let widened = |value: f32| {
        let mut net = bare();
        let (obj, old) = (net.obj_width, net.tr1.n_in);
        let at = N_GROUPS * 2 * obj;
        net.tr1.w = (net.tr1.w.chunks_exact(old))
            .flat_map(|row| [&row[..at], &vec![value; 2 * obj], &row[at..]].concat())
            .collect();
        net.tr1.n_in = old + 2 * obj;
        net.groups = N_GROUPS + 1;
        net
    };
    let mut enc = Encoded {
        obj_vocab: vec![1, 2],
        obj_group: vec![0, 2],
        obj_feat: vec![1; 2 * F_OBJ],
        global: vec![1; F_GLOBAL],
        act_kind: vec![0],
        act_card: vec![0],
        act_refs: vec![-1; MAX_REFS],
        act_role: vec![0; MAX_REFS],
        act_args: vec![0; F_ARG],
    };
    let before = plain.forward(&enc);
    let (zero, one) = (widened(0.0), widened(1.0));
    let same = |a: &Forward, b: &Forward| a.value == b.value && a.logits == b.logits;
    assert!(same(&before, &zero.forward(&enc)) && same(&before, &one.forward(&enc)));
    // Cards of several shapes: the fixture's small net maps some of them to a row of zeros.
    for card in 0..8i8 {
        enc.obj_vocab.push(i32::from(card) % vocab as i32);
        enc.obj_group.push(N_GROUPS as u8);
        enc.obj_feat.extend((0..F_OBJ as i8).map(|c| (card * 5 + c * 7) % 11 - 5));
    }
    assert!(one.objects(&enc)[2 * one.obj_width..].iter().any(|v| *v > 0.0));
    assert!(same(&before, &zero.forward(&enc)), "zero weights must not read the hand");
    assert!(one.trunk(&enc) != zero.trunk(&enc), "weights of one must read the hand");
    assert!(!plain.sees_opponent_hand() && zero.sees_opponent_hand());
}

/// `cargo test --release bench_matmul -- --ignored --nocapture`: per-position cost of
/// the first trunk layer of MagicLP-6 (512 x 2114), alone and batched.
#[test]
#[ignore]
fn bench_matmul() {
    let (n_out, n_in) = (512, 2114);
    let w: Vec<f32> = (0..n_out * n_in).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
    for n in [1usize, 4, 32, 128] {
        let xs: Vec<f32> = (0..n * n_in).map(|i| ((i * 104729) % 997) as f32 / 997.0).collect();
        let mut out = vec![0.0f32; n * n_out];
        let reps = 2000 / n;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            if n == 1 {
                matvec_add(&w, n_in, &xs, &mut out);
            } else {
                matmat_add(&w, n_in, &xs, &mut out);
            }
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / (reps * n) as f64;
        eprintln!("batch {n:4}: {us:7.1} us/position  ({:.1} GMAC/s)", (n_out * n_in) as f64 / us / 1e3);
    }
}
