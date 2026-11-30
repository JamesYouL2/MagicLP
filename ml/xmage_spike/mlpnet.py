"""MagicLP's network in numpy: loads an MLPW3 file and runs one decision.

Mirrors `ml/mlp_selfplay/net.py` (`MlpNet.forward`) for a single decision with
no attention blocks, so the pilot needs numpy and nothing else.
"""
from __future__ import annotations

import struct

import numpy as np

F_OBJ, F_GLOBAL, F_ARG, N_GROUPS, MAX_REFS = 76, 66, 20, 8, 6
T, F = 1.0 / 3.0, 0.2

OBJ_SCALE = np.ones(F_OBJ, np.float32)
for i, s in {8: F, 9: F, 10: F, 12: F, 15: T, 16: T, 18: F, 24: F, 65: T, 70: F, 72: F, 73: T, 74: T, 75: T}.items():
    OBJ_SCALE[i] = s

GLOBAL_SCALE = np.ones(F_GLOBAL, np.float32)
GLOBAL_SCALE[0] = 0.1
for i, s in enumerate([0.05, 1.0 / 7.0, 1.0 / 40.0, 0.05, T, 0.1, F]):
    GLOBAL_SCALE[16 + i] = s
    GLOBAL_SCALE[23 + i] = s
GLOBAL_SCALE[62], GLOBAL_SCALE[63], GLOBAL_SCALE[64], GLOBAL_SCALE[65] = T, 1.0 / 16.0, F, 0.1

ARG_SCALE = np.ones(F_ARG, np.float32)
for i, s in {2: T, 4: 0.25, 5: F, 7: F, 13: F, 14: F, 15: 0.25, 17: T, 19: 0.125}.items():
    ARG_SCALE[i] = s


def load(path: str) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        data = f.read()
    if data[:5] != b"MLPW3":
        raise ValueError(f"{path}: not an MLPW3 file")
    enc_version, n_blocks, _heads = struct.unpack_from("<III", data, 5)
    if enc_version != 3 or n_blocks != 0:
        raise ValueError(f"{path}: encoder v{enc_version} with {n_blocks} attention blocks is not supported")
    pos = 17
    (count,) = struct.unpack_from("<I", data, pos)
    pos += 4
    out = {}
    for _ in range(count):
        (n,) = struct.unpack_from("<I", data, pos)
        pos += 4
        name = data[pos:pos + n].decode()
        pos += n
        (ndim,) = struct.unpack_from("<I", data, pos)
        pos += 4
        dims = struct.unpack_from(f"<{ndim}I", data, pos)
        pos += 4 * ndim
        size = int(np.prod(dims)) if dims else 1
        out[name] = np.frombuffer(data, "<f4", size, pos).reshape(dims).astype(np.float32)
        pos += 4 * size
    return out


def _lin(w: dict, name: str, x: np.ndarray) -> np.ndarray:
    y = x @ w[name + ".weight"].T
    b = w.get(name + ".bias")
    return y if b is None else y + b


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


class Net:
    def __init__(self, path: str):
        self.w = load(path)
        self.extra = sorted((k[:-7] for k in self.w if k.startswith("tr") and k.endswith(".weight")
                             and k[2:-7].isdigit() and int(k[2:-7]) >= 3), key=lambda s: int(s[2:]))

    def forward(self, enc: dict) -> tuple[float, np.ndarray]:
        """Value and one logit per action row for one encoded decision.

        `enc` has obj_vocab [N], obj_group [N], obj_feat [N, F_OBJ], glob [F_GLOBAL],
        act_kind [A], act_card [A], act_refs [A, MAX_REFS] (-1 none), act_role [A, MAX_REFS],
        act_args [A, F_ARG].
        """
        w = self.w
        obj_vocab = np.asarray(enc["obj_vocab"], np.int64)
        n = len(obj_vocab)
        width = w["obj2.weight"].shape[0]
        if n:
            x = np.concatenate([w["emb.weight"][obj_vocab], np.asarray(enc["obj_feat"], np.float32) * OBJ_SCALE], 1)
            h_obj = _relu(_lin(w, "obj2", _relu(_lin(w, "obj1", x))))
        else:
            h_obj = np.zeros((0, width), np.float32)
        group = np.asarray(enc["obj_group"], np.int64)
        pools = np.zeros((N_GROUPS, 2, width), np.float32)
        for g in range(N_GROUPS):
            rows = h_obj[group == g]
            if len(rows):
                pools[g, 0] = rows.sum(0)
                pools[g, 1] = np.maximum(rows.max(0), 0.0)  # include_self over a zero init
        h = np.concatenate([pools.reshape(-1), np.asarray(enc["glob"], np.float32) * GLOBAL_SCALE])
        h = _relu(_lin(w, "tr2", _relu(_lin(w, "tr1", h))))
        for name in self.extra:
            h = _relu(_lin(w, name, h))
        value = float(1.0 / (1.0 + np.exp(-_lin(w, "v2", _relu(_lin(w, "v1", h)))[0])))

        refs = np.asarray(enc["act_refs"], np.int64).reshape(-1, MAX_REFS)
        role = np.asarray(enc["act_role"], np.int64).reshape(-1, MAX_REFS)
        present = refs >= 0
        rows = h_obj[np.clip(refs, 0, None)] if n else np.zeros((*refs.shape, width), np.float32)
        src = (rows * ((role == 0) & present)[..., None]).sum(1)
        tgt = (rows * ((role != 0) & present)[..., None]).sum(1)
        kind = np.asarray(enc["act_kind"], np.int64)
        z = _lin(w, "a_h", h)[None, :] + w["a_kind.weight"][kind]
        z = z + _lin(w, "a_src", src) + _lin(w, "a_tgt", tgt)
        z = z + _lin(w, "a_args", np.asarray(enc["act_args"], np.float32).reshape(-1, F_ARG) * ARG_SCALE)
        card = np.asarray(enc["act_card"], np.int64)
        z = z + _lin(w, "a_card", w["emb.weight"][card]) * (card != 0)[:, None]
        logits = _lin(w, "a_out", _relu(z))[:, 0]
        return value, logits
