"""Carry an `mlp-enc-v2` weight file to `mlp-enc-v3` by zero-padding the new object columns.

    python widen.py --out OUT.bin IN.bin

v3 appends four object features to v2's 72 (charge, promotion, peace and indestructible
counters) and changes nothing else in the layout. The object features are the last inputs
of `obj1`, so four zero columns at the end of `obj1.weight` give a v3 net that computes,
from v3 inputs, exactly what the v2 net computed from the first 72: it ignores the new
counters. The header's encoder version moves from 2 to 3.

The actor refuses v2 weights by design, and this is the one deliberate exception (decided
2026-11-13, for E15): without it MagicLP cannot play on any engine after sim-engine-v211.
It does not make old results comparable. v3's engine also reports a corrected `is_creature`
(SIM-312), so the same weights can see different inputs than they trained on. The receipt
`OUT.bin.json` records the source file and this fact; treat a widened net as a new net
that needs its own baseline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct

import numpy as np

import average

V2_OBJ, V3_OBJ = 72, 76
LAYER = "obj1.weight"


def widen(header: bytes, tensors: list[tuple[str, np.ndarray]]) -> tuple[bytes, list[tuple[str, np.ndarray]]]:
    """The v3 header and tensors of a v2 file; refuses anything that is not v2 with 72 object features."""
    if header[:5] != b"MLPW3" or struct.unpack_from("<I", header, 5)[0] != 2:
        raise ValueError("not an mlp-enc-v2 weight file")
    shapes = {name: array.shape for name, array in tensors}
    if LAYER not in shapes or "emb.weight" not in shapes:
        raise ValueError("no object layer to widen")
    emb = shapes["emb.weight"][1]
    if shapes[LAYER][1] != emb + V2_OBJ:
        raise ValueError(f"{LAYER} reads {shapes[LAYER][1] - emb} object features, expected {V2_OBJ}")
    pad = np.zeros((shapes[LAYER][0], V3_OBJ - V2_OBJ), dtype="<f4")
    out = [(name, np.concatenate([array, pad], axis=1) if name == LAYER else array) for name, array in tensors]
    return header[:5] + struct.pack("<I", 3) + header[9:], out


def widen_v5(header: bytes, tensors: list[tuple[str, np.ndarray]], new: dict[str, int]) -> tuple[bytes, list[tuple[str, np.ndarray]]]:
    """The v5 header and tensors of a v3 or v4 file: `new` zero columns at the end of each layer named, so it plays as it did."""
    if header[:5] != b"MLPW3" or struct.unpack_from("<I", header, 5)[0] not in (3, 4):
        raise ValueError("not an mlp-enc-v3 or v4 weight file")
    pad = lambda a, n: np.concatenate([a, np.zeros((len(a), n), dtype="<f4")], axis=1)  # noqa: E731
    return header[:5] + struct.pack("<I", 5) + header[9:], [(n, pad(a, new[n]) if n in new else a) for n, a in tensors]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    header, tensors = widen(*average.read_weights(args.source))
    average.write_weights(args.out, header, tensors)
    receipt = {"widened_from": {"path": str(args.source), "sha256": average.sha256(args.source), "encoding": "mlp-enc-v2"},
               "encoding": "mlp-enc-v3", "zero_columns": [LAYER, V2_OBJ, V3_OBJ],
               "note": "same weights, new inputs ignored; not comparable with results on sim-engine-v211",
               "output_sha256": average.sha256(args.out)}
    Path(args.out + ".json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
