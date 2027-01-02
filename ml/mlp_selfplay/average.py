"""Uniform weight averaging of exported nets: SWA over one run's snapshots, or a soup.

DeepStruggle's measured use (research/findings/training/training_length_and_evaluation.md
in that repo): the uniform average of a run's last snapshots (SWA) played +50 to +110 Elo
over single snapshots early in training and still won 53.8% against the raw snapshot at
a plateau; a soup (the average of the SWAs of branches from one trained state) added
+20 to +45 more. Part of the SWA gain is optimizer noise, so it is also a less noisy way
to read a recipe than one snapshot.

Average only nets that share a lineage: snapshots of one run, or branches that started
from one checkpoint. Independent seeds (two runs from separate initializations, or two
imitation trainings) are not in one basin, and their average is not a soup; this tool
cannot check lineage, so the caller must.

Works on the `MLPW1` / `MLPW2` / `MLPW3` files `net.save_weights` writes, with numpy only (no
torch), so it runs where the snapshots are. Every input must have the same magic,
encoder identity, attention header, tensor names, order and shapes. Legacy files
remain legacy: an average never upgrades their encoder identity. The mean is taken in float64 and
written as float32 in the input's tensor order. A JSON receipt beside the output records
the inputs, their SHA-256 and the output's.

    python average.py --out swa.bin pool/snap-000600.bin pool/snap-000625.bin ...
    python average.py --out soup.bin branch-a/swa.bin branch-b/swa.bin
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

MAGICS = (b"MLPW1", b"MLPW2", b"MLPW3")


def read_weights(path: str | Path) -> tuple[bytes, list[tuple[str, np.ndarray]]]:
    """(header, [(name, float32 array)]) of a weight file; the header is the magic plus,
    for `MLPW2`, its block/head counts, or for `MLPW3`, its encoder version and
    block/head counts, kept byte for byte. Shape equality cannot cross encoders."""
    data = Path(path).read_bytes()
    magic = data[:5]
    if magic not in MAGICS:
        raise ValueError(f"{path}: not a weight file (magic {magic!r})")
    pos = 5
    header_end = pos + {b"MLPW1": 0, b"MLPW2": 8, b"MLPW3": 12}[magic]
    if len(data) < header_end:
        raise ValueError(f"{path}: truncated weight header")
    if magic == b"MLPW3" and struct.unpack_from("<I", data, pos)[0] not in (2, 3, 4, 5):
        raise ValueError(f"{path}: unsupported weight encoder identity")
    header = data[:header_end]
    pos = header_end

    def take(fmt: str):
        nonlocal pos
        size = struct.calcsize(fmt)
        if pos + size > len(data):
            raise ValueError(f"{path}: truncated")
        out = struct.unpack_from(fmt, data, pos)
        pos += size
        return out

    (count,) = take("<I")
    tensors = []
    for _ in range(count):
        (length,) = take("<I")
        name = bytes(take(f"<{length}s")[0]).decode()
        (ndim,) = take("<I")
        shape = take(f"<{ndim}I") if ndim else ()
        n = int(np.prod(shape, dtype=np.int64)) if ndim else 1
        if pos + 4 * n > len(data):
            raise ValueError(f"{path}: truncated in {name}")
        array = np.frombuffer(data, dtype="<f4", count=n, offset=pos).reshape(shape).copy()
        pos += 4 * n
        tensors.append((name, array))
    if pos != len(data):
        raise ValueError(f"{path}: {len(data) - pos} trailing bytes")
    return header, tensors


def write_weights(path: str | Path, header: bytes, tensors: list[tuple[str, np.ndarray]]) -> None:
    out = bytearray(header)
    out += struct.pack("<I", len(tensors))
    for name, array in tensors:
        encoded = name.encode()
        out += struct.pack("<I", len(encoded)) + encoded
        out += struct.pack("<I", array.ndim) + struct.pack(f"<{array.ndim}I", *array.shape)
        out += np.ascontiguousarray(array, dtype="<f4").tobytes()
    Path(path).write_bytes(bytes(out))


def average(paths: list[str | Path]) -> tuple[bytes, list[tuple[str, np.ndarray]]]:
    """The uniform mean of the nets at `paths`, which must agree in layout exactly."""
    if not paths:
        raise ValueError("nothing to average")
    header, first = read_weights(paths[0])
    layout = [(name, a.shape) for name, a in first]
    total = [a.astype(np.float64) for _, a in first]
    for path in paths[1:]:
        other_header, other = read_weights(path)
        if other_header != header:
            raise ValueError(f"{path}: header {other_header!r} differs from {header!r}")
        if [(name, a.shape) for name, a in other] != layout:
            raise ValueError(f"{path}: tensor names, order or shapes differ from {paths[0]}")
        for k, (_, a) in enumerate(other):
            total[k] += a
    mean = [(name, (t / len(paths)).astype(np.float32)) for (name, _), t in zip(layout, total)]
    for name, a in mean:
        if not np.isfinite(a).all():
            raise ValueError(f"the average of {name} is not finite")
    return header, mean


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, help="the averaged weight file; its receipt is OUT.json")
    parser.add_argument("inputs", nargs="+", help="weight files of one lineage (see the module docstring)")
    args = parser.parse_args()
    if len(set(map(str, args.inputs))) != len(args.inputs):
        raise SystemExit("an input is listed twice; a weighted average is not what this tool makes")
    header, mean = average(args.inputs)
    write_weights(args.out, header, mean)
    receipt = {"version": "mlp-average-v1", "method": "uniform mean, float64 accumulate, float32 out",
               "inputs": [{"path": str(p), "sha256": sha256(p)} for p in args.inputs],
               "output": {"path": args.out, "sha256": sha256(args.out)}}
    Path(args.out + ".json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"averaged {len(args.inputs)} nets into {args.out} ({receipt['output']['sha256'][:12]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
