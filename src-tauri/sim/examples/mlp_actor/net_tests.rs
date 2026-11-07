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
    // A v2 export has the wrong object width; it must refuse, never reshape.
    current[5..9].copy_from_slice(&2u32.to_le_bytes());
    std::fs::write(&path, &current).unwrap();
    assert!(Net::load(path.to_str().unwrap(), vocab)
        .err()
        .unwrap()
        .contains("identity mismatch"));
    std::fs::remove_file(path).unwrap();
}
