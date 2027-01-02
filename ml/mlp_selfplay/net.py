"""The explicitly versioned flat policy/value network in torch.

Mirrors `src-tauri/sim/examples/mlp_actor/net.rs` tensor for tensor: the
`state_dict` names are the weight file's names, and `save_weights` writes the
`MLPW3` file the current Rust actor loads. Its encoder identity is checked before tensors. Inputs are the shard's raw integers times
the encoder's fixed column scales.

The layer widths are arguments (`sizes()` gives the defaults) and the actor
reads them from the weight shapes; `depth` trunk layers past the first two are
`tr3`, `tr4`, .... `attn` adds that many pre-norm self-attention blocks over a
decision's object rows after `obj2`, so pooling and the action head see each
object in the context of the others. Current v2 exports bind encoder version and
block/head counts in MLPW3. Explicit legacy/numerical fixtures retain MLPW1/2
encoding and are rejected by the current actor.
"""

from __future__ import annotations

import struct

import numpy as np
import torch
from torch import nn

from shard import Batch

EMB, OBJ, TRUNK, HEAD = 16, 32, 128, 64


def sizes(**changes) -> dict:
    """The default architecture with `changes` applied (the keys `MlpNet` takes)."""
    out = {"emb": EMB, "obj": OBJ, "trunk": TRUNK, "head": HEAD, "depth": 2, "attn": 0, "heads": 4}
    unknown = set(changes) - set(out)
    if unknown:
        raise ValueError(f"unknown size keys {sorted(unknown)}")
    return {**out, **changes}


class Block(nn.Module):
    """Pre-norm self-attention and a 2x feed-forward, both residual."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.att = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(width)
        self.ff1 = nn.Linear(width, 2 * width)
        self.ff2 = nn.Linear(2 * width, width)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        y = self.ln1(x)
        x = x + self.att(y, y, y, key_padding_mask=pad, need_weights=False)[0]
        return x + self.ff2(torch.relu(self.ff1(self.ln2(x))))


class MlpNet(nn.Module):
    def __init__(self, enc: dict, emb: int = EMB, obj: int = OBJ, trunk: int = TRUNK, head: int = HEAD,
                 depth: int = 2, attn: int = 0, heads: int = 4):
        super().__init__()
        if depth < 2:
            raise ValueError("depth is at least 2")
        self.enc = enc
        self.sizes = {"emb": emb, "obj": obj, "trunk": trunk, "head": head, "depth": depth, "attn": attn, "heads": heads}
        self.n_groups = enc["n_groups"]
        self.obj_width = obj
        self.emb = nn.Embedding(enc["vocab"], emb)
        self.obj1 = nn.Linear(emb + enc["f_obj"], obj)
        self.obj2 = nn.Linear(obj, obj)
        self.tr1 = nn.Linear(self.n_groups * 2 * obj + enc["f_global"], trunk)
        self.tr2 = nn.Linear(trunk, trunk)
        self.v1 = nn.Linear(trunk, head)
        self.v2 = nn.Linear(head, 1)
        self.a_h = nn.Linear(trunk, head)
        self.a_kind = nn.Embedding(enc["n_kinds"], head)
        self.a_src = nn.Linear(obj, head, bias=False)
        self.a_tgt = nn.Linear(obj, head, bias=False)
        self.a_args = nn.Linear(enc["f_arg"], head, bias=False)
        self.a_card = nn.Linear(emb, head, bias=False)
        self.a_out = nn.Linear(head, 1)
        with torch.no_grad():
            # Start near the uniform policy and an even value.
            self.a_out.weight.mul_(0.01)
            self.a_out.bias.zero_()
            self.v2.weight.mul_(0.01)
            self.v2.bias.zero_()
            self.a_kind.weight.mul_(0.1)
        for name in ("obj_scale", "global_scale", "arg_scale"):
            self.register_buffer(name, torch.tensor(enc[name], dtype=torch.float32), persistent=False)
        # Created after the default layers so a default net draws the same initial weights.
        self.extra = [f"tr{k}" for k in range(3, depth + 1)]
        for name in self.extra:
            setattr(self, name, nn.Linear(trunk, trunk))
        self.blocks = nn.ModuleList(Block(obj, heads) for _ in range(attn))

    def attend(self, h_obj: torch.Tensor, obj_dec: torch.Tensor, n_dec: int) -> torch.Tensor:
        """Run the attention blocks over each decision's objects (padded to the longest decision)."""
        count = torch.bincount(obj_dec, minlength=n_dec)
        first = torch.cumsum(count, 0) - count
        pos = torch.arange(len(obj_dec), device=obj_dec.device) - first[obj_dec]
        width = max(int(count.max()) if n_dec else 1, 1)
        x = h_obj.new_zeros(n_dec, width, h_obj.shape[1])
        x[obj_dec, pos] = h_obj
        pad = torch.ones(n_dec, width, dtype=torch.bool, device=h_obj.device)
        pad[obj_dec, pos] = False
        pad[:, 0] &= count > 0  # a decision with no objects attends to one zero row, never read back
        for block in self.blocks:
            x = block(x, pad)
        return x[obj_dec, pos]

    def forward(self, t: dict, trunk: bool = False):
        """Value per decision [D] and logit per offered action [A]; with `trunk`, also the
        trunk output [D, TRUNK] that training-only auxiliary heads (`aux_heads.py`) read."""
        n_dec = t["glob"].shape[0]
        # Each distinct object row is encoded once (`distinct_objects`) and `obj_row` says which one an object is.
        x = torch.cat([self.emb(t["obj_vocab"]), t["obj_feat"] * self.obj_scale], dim=1)
        coded, row = torch.relu(self.obj2(torch.relu(self.obj1(x)))), t.get("obj_row")
        h_obj = coded if row is None else coded.index_select(0, row)
        if len(self.blocks):
            h_obj = self.attend(h_obj, t["obj_dec"], n_dec)
            coded, row = h_obj, None
        width = self.obj_width
        slot = t["obj_dec"] * self.n_groups + t["obj_group"]
        size = n_dec * self.n_groups
        index = slot[:, None].expand(-1, width)
        pool_sum = h_obj.new_zeros(size, width).index_add(0, slot, h_obj)
        pool_max = h_obj.new_zeros(size, width).scatter_reduce(0, index, h_obj, "amax", include_self=True)
        pools = torch.stack([pool_sum, pool_max], dim=1).reshape(n_dec, self.n_groups * 2 * width)
        h = torch.cat([pools, t["glob"] * self.global_scale], dim=1)
        h = torch.relu(self.tr2(torch.relu(self.tr1(h))))
        for name in self.extra:
            h = torch.relu(getattr(self, name)(h))
        value = torch.sigmoid(self.v2(torch.relu(self.v1(h)))).squeeze(1)

        refs, is_source = t["act_refs"], t["act_role"] == 0  # [A, R] global object rows, -1 none
        z = self.a_h(h).index_select(0, t["act_dec"]) + self.a_kind(t["act_kind"])
        for layer, role in ((self.a_src, is_source), (self.a_tgt, ~is_source)):  # most slots are empty: visit the rest
            act, slot = torch.nonzero((refs >= 0) & role, as_tuple=True)
            named = refs[act, slot]
            named = coded.index_select(0, named if row is None else row[named])
            z = z + layer(named.new_zeros(len(refs), width).index_add(0, act, named))
        z = z + self.a_args(t["act_args"] * self.arg_scale)
        card = t["act_card"]
        z = z + self.a_card(self.emb(card)) * (card != 0).unsqueeze(1)
        logits = self.a_out(torch.relu(z)).squeeze(1)
        return (value, logits, h) if trunk else (value, logits)


class CardEmbedding(torch.nn.Module):
    """A card's embedding as a linear map of its static features plus a per-card delta."""

    def __init__(self, table: np.ndarray, width: int):
        super().__init__()
        self.register_buffer("table", torch.as_tensor(table, dtype=torch.float32))
        self.proj = torch.nn.Linear(table.shape[1], width, bias=False)
        self.delta = torch.nn.Embedding(table.shape[0], width)
        with torch.no_grad():
            self.delta.weight.zero_()

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.proj(self.table[idx]) + self.delta(idx)


def plain(net: MlpNet) -> MlpNet:
    """The same function as a plain `MlpNet`: card features folded into the embedding table."""
    if not isinstance(net.emb, CardEmbedding):
        return net
    out = MlpNet(net.enc, **net.sizes)
    state = {k: v for k, v in net.state_dict().items() if not k.startswith("emb.")}
    with torch.no_grad():
        state["emb.weight"] = net.emb(torch.arange(net.emb.table.shape[0], device=net.emb.table.device))
    out.load_state_dict(state)
    return out


def split(net: MlpNet, table: np.ndarray) -> MlpNet:
    """`net` with its plain embedding table refit as `CardEmbedding` (the inverse of `plain`):
    the projection is the least-squares fit of the table from the card features and each
    delta is that card's residual, so the function is unchanged."""
    if isinstance(net.emb, CardEmbedding):
        return net
    weight = net.emb.weight.detach().cpu().double().numpy()
    proj = np.linalg.lstsq(table.astype(np.float64), weight, rcond=None)[0]
    emb = CardEmbedding(table, weight.shape[1])
    with torch.no_grad():
        emb.proj.weight.copy_(torch.as_tensor(proj.T, dtype=torch.float32))
        emb.delta.weight.copy_(torch.as_tensor(weight - table @ proj, dtype=torch.float32))
    net.emb = emb.to(net.emb.weight.device)
    return net


def distinct_objects(obj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The first row of each distinct (vocab, feat) in `obj`, and which of them each row is. The same card in the
    same state recurs in decision after decision: about 4% of a six-set update's object rows are distinct."""
    if not len(obj):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    width = 4 + obj.dtype["feat"].shape[0]
    raw = np.zeros((len(obj), (width + 7) // 8 * 8), np.uint8)
    raw[:, :4] = np.ascontiguousarray(obj["vocab"]).view(np.uint8).reshape(-1, 4)
    raw[:, 4:width] = obj["feat"].view(np.uint8)
    words = raw.view(np.uint64)
    mix = np.random.default_rng(0).integers(1, 2**64, words.shape[1], dtype=np.uint64) | np.uint64(1)
    _, first, row = np.unique((words * mix).sum(1, dtype=np.uint64), return_index=True, return_inverse=True)
    if not np.array_equal(words[first[row]], words):  # two different rows share a hash: compare whole rows
        _, first, row = np.unique(words, axis=0, return_index=True, return_inverse=True)
    return first.astype(np.int64), row.reshape(-1).astype(np.int64)


def part_tensors(t: dict, sizes: dict, idx: torch.Tensor) -> dict:
    """The inputs of decisions `idx` (sorted) out of `t`, a whole batch's `tensors`: what `tensors(subset(...))`
    returns, cut from tensors already built. `sizes` is `row_ranges` of the batch."""
    def rows(first: torch.Tensor, count: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = count[idx]
        start = torch.cumsum(n, 0) - n
        dec = torch.repeat_interleave(torch.arange(len(idx), device=idx.device), n)
        return dec, torch.arange(len(dec), device=idx.device) + (first[idx] - start)[dec], start

    obj_dec, obj, obj_start = rows(sizes["obj_first"], sizes["nobj"])
    act_dec, act, _ = rows(sizes["act_first"], sizes["nact"])
    used, row = torch.unique(t["obj_row"].index_select(0, obj), return_inverse=True)
    refs = t["act_refs"].index_select(0, act)
    shift = (obj_start - sizes["obj_first"][idx])[act_dec].unsqueeze(1)
    out = {"glob": t["glob"].index_select(0, idx), "obj_dec": obj_dec, "act_dec": act_dec, "obj_row": row,
           "act_refs": torch.where(refs >= 0, refs + shift, -1), "obj_group": t["obj_group"].index_select(0, obj)}
    out.update({k: t[k].index_select(0, used) for k in ("obj_vocab", "obj_feat")})
    out.update({k: t[k].index_select(0, act) for k in ("act_kind", "act_card", "act_role", "act_args")})
    return out


def row_ranges(batch: Batch, device: str = "cpu") -> dict:
    """Where each decision's object and action rows start, and how many it has."""
    out = {}
    for name in ("nobj", "nact"):
        count = torch.as_tensor(batch.dec[name].astype(np.int64), device=device)
        out[name], out[f"{name[1:]}_first"] = count, torch.cumsum(count, 0) - count
    return out


def tensors(batch: Batch, device: str = "cpu") -> dict:
    """The torch inputs of a shard batch."""
    first, row = distinct_objects(batch.obj)
    f = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)  # noqa: E731
    i = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int64, device=device)  # noqa: E731
    return {
        "glob": f(batch.dec["glob"]),
        "obj_row": i(row),
        "obj_vocab": i(batch.obj["vocab"][first]),
        "obj_group": i(batch.obj["group"]),
        "obj_feat": f(batch.obj["feat"][first]),
        "obj_dec": i(batch.obj_dec),
        "act_dec": i(batch.act_dec),
        "act_kind": i(batch.act["kind"]),
        "act_card": i(batch.act["card"]),
        "act_refs": i(batch.refs_global),
        "act_role": i(batch.act["role"]),
        "act_args": f(batch.act["args"]),
    }


def save_weights(net: MlpNet, path: str) -> None:
    state = net.state_dict()
    with open(path, "wb") as out:
        if net.enc.get("encoding") in ("mlp-enc-v2", "mlp-enc-v3", "mlp-enc-v4", "mlp-enc-v5"):
            out.write(b"MLPW3")
            encoder_version = int(net.enc["encoding"][-1])
            out.write(struct.pack("<III", encoder_version, len(net.blocks), net.sizes["heads"] if len(net.blocks) else 0))
        elif net.enc.get("encoding") not in (None, "mlp-enc-v1"):
            raise ValueError("unsupported weight encoder identity")
        elif len(net.blocks):
            out.write(b"MLPW2")
            out.write(struct.pack("<II", len(net.blocks), net.sizes["heads"]))
        else:
            out.write(b"MLPW1")
        out.write(struct.pack("<I", len(state)))
        for name, value in state.items():
            data = value.detach().to(torch.float32).cpu().contiguous().numpy()
            encoded = name.encode()
            out.write(struct.pack("<I", len(encoded)))
            out.write(encoded)
            out.write(struct.pack("<I", data.ndim))
            out.write(struct.pack(f"<{data.ndim}I", *data.shape))
            out.write(data.astype("<f4").tobytes())
