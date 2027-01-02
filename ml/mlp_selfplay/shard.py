"""Read explicitly identified `mlp-enc-v1`, `mlp-enc-v2` and `mlp-enc-v3` shards written by the `mlp_actor` example.

A shard is a stream of game blocks: a 32-byte header, then the game's
decision rows, object rows and action rows (layouts below). Blocks arrive in
completion order; `read` sorts them by game id so a batch does not depend on
thread timing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAGIC = 0x4D4C5047
MAGIC_V2 = 0x4D4C5048
MAGIC_V3 = 0x4D4C5049
MAGIC_V5 = 0x4D4C504B  # mlp-enc-v5: mana by colour among the globals and the action arguments
MAGIC_V4 = 0x4D4C504A  # mlp-enc-v4: block results among the action arguments

HEADER = np.dtype(
    [
        ("magic", "<u4"),
        ("game", "<u4"),
        ("ndec", "<u4"),
        ("nobj", "<u4"),
        ("nact", "<u4"),
        ("reward", "<f4", (2,)),
        ("capped", "u1"),
        ("mask", "u1"),
        ("opponent", "<i2"),
    ]
)


def dtypes(enc: dict) -> tuple[np.dtype, np.dtype, np.dtype]:
    refs = enc["max_refs"]
    dec = np.dtype(
        [
            ("seat", "u1"),
            ("pad", "u1"),
            ("nobj", "<u4"),
            ("nact", "<u4"),
            ("chosen", "<u4"),
            ("logp", "<f4"),
            ("value", "<f4"),
            ("glob", "<i2", (enc["f_global"],)),
        ]
    )
    obj = np.dtype([("vocab", "<i4"), ("group", "u1"), ("feat", "i1", (enc["f_obj"],))])
    act = np.dtype(
        [
            ("kind", "u1"),
            ("card", "<i4"),
            ("refs", "<i4", (refs,)),
            ("role", "u1", (refs,)),
            ("args", "<i2", (enc["f_arg"],)),
            ("logit", "<f4"),
        ]
    )
    return dec, obj, act


@dataclass
class Batch:
    """Every recorded decision of a shard, flattened. `game`, `obj_dec` and
    `act_dec` index back into the game and decision arrays."""

    games: np.ndarray  # HEADER rows
    game: np.ndarray  # [D] game row of each decision
    dec: np.ndarray  # [D] dec rows
    obj: np.ndarray  # [O] obj rows
    act: np.ndarray  # [A] act rows
    obj_dec: np.ndarray  # [O]
    act_dec: np.ndarray  # [A]
    obj_offset: np.ndarray  # [D] first object row of each decision

    @property
    def refs_global(self) -> np.ndarray:
        """Action refs as global object rows (-1 kept)."""
        refs = self.act["refs"].astype(np.int64)
        offset = self.obj_offset[self.act_dec][:, None]
        return np.where(refs >= 0, refs + offset, -1)


def blocks(data: bytes, enc: dict):
    """Yield (header, dec, obj, act) for each game block."""
    encoding = enc.get("encoding", "mlp-enc-v1")
    if encoding not in ("mlp-enc-v1", "mlp-enc-v2", "mlp-enc-v3", "mlp-enc-v4", "mlp-enc-v5"):
        raise ValueError("unsupported shard encoder identity")
    expected_magic = {"mlp-enc-v5": MAGIC_V5, "mlp-enc-v4": MAGIC_V4, "mlp-enc-v3": MAGIC_V3,
                      "mlp-enc-v2": MAGIC_V2}.get(encoding, MAGIC)
    dec_t, obj_t, act_t = dtypes(enc)
    at = 0
    while at < len(data):
        head = np.frombuffer(data, HEADER, 1, at)[0]
        if head["magic"] != expected_magic:
            raise ValueError(f"bad block magic at byte {at}")
        at += HEADER.itemsize
        parts = []
        for dtype, count in ((dec_t, head["ndec"]), (obj_t, head["nobj"]), (act_t, head["nact"])):
            parts.append(np.frombuffer(data, dtype, int(count), at))
            at += dtype.itemsize * int(count)
        yield (head, *parts)


def read(paths: list[str], enc: dict) -> Batch:
    found = []
    for path in paths:
        with open(path, "rb") as handle:
            found.extend(blocks(handle.read(), enc))
    found.sort(key=lambda block: int(block[0]["game"]))
    games = np.array([b[0] for b in found], dtype=HEADER)
    dec_t, obj_t, act_t = dtypes(enc)
    dec = np.concatenate([b[1] for b in found]) if found else np.zeros(0, dec_t)
    obj = np.concatenate([b[2] for b in found]) if found else np.zeros(0, obj_t)
    act = np.concatenate([b[3] for b in found]) if found else np.zeros(0, act_t)
    game = np.repeat(np.arange(len(found)), games["ndec"].astype(np.int64))
    obj_dec = np.repeat(np.arange(len(dec)), dec["nobj"].astype(np.int64))
    act_dec = np.repeat(np.arange(len(dec)), dec["nact"].astype(np.int64))
    obj_offset = np.concatenate([[0], np.cumsum(dec["nobj"].astype(np.int64))[:-1]]).astype(np.int64)
    return Batch(games, game, dec, obj, act, obj_dec, act_dec, obj_offset[: len(dec)])


def subset(batch: Batch, dec_idx: np.ndarray) -> Batch:
    """The decisions `dec_idx` (sorted) with their objects and actions."""
    position = np.full(len(batch.dec), -1, dtype=np.int64)
    position[dec_idx] = np.arange(len(dec_idx))
    obj_new = position[batch.obj_dec]
    act_new = position[batch.act_dec]
    obj_keep, act_keep = obj_new >= 0, act_new >= 0
    dec = batch.dec[dec_idx]
    nobj = dec["nobj"].astype(np.int64)
    offset = np.concatenate([[0], np.cumsum(nobj)[:-1]]).astype(np.int64)[: len(dec)]
    return Batch(
        batch.games,
        batch.game[dec_idx],
        dec,
        batch.obj[obj_keep],
        batch.act[act_keep],
        obj_new[obj_keep],
        act_new[act_keep],
        offset,
    )
