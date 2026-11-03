"""The `mlp-enc-v1` policy/value network in torch.

Mirrors `src-tauri/sim/examples/mlp_actor/net.rs` tensor for tensor: the
`state_dict` names are the weight file's names, and `save_weights` writes the
`MLPW1` file the Rust actor loads. Inputs are the shard's raw integers times
the encoder's fixed column scales.
"""

from __future__ import annotations

import struct

import numpy as np
import torch
from torch import nn

from shard import Batch

EMB, OBJ, TRUNK, HEAD = 16, 32, 128, 64


class MlpNet(nn.Module):
    def __init__(self, enc: dict):
        super().__init__()
        self.enc = enc
        self.n_groups = enc["n_groups"]
        self.emb = nn.Embedding(enc["vocab"], EMB)
        self.obj1 = nn.Linear(EMB + enc["f_obj"], OBJ)
        self.obj2 = nn.Linear(OBJ, OBJ)
        self.tr1 = nn.Linear(self.n_groups * 2 * OBJ + enc["f_global"], TRUNK)
        self.tr2 = nn.Linear(TRUNK, TRUNK)
        self.v1 = nn.Linear(TRUNK, HEAD)
        self.v2 = nn.Linear(HEAD, 1)
        self.a_h = nn.Linear(TRUNK, HEAD)
        self.a_kind = nn.Embedding(enc["n_kinds"], HEAD)
        self.a_src = nn.Linear(OBJ, HEAD, bias=False)
        self.a_tgt = nn.Linear(OBJ, HEAD, bias=False)
        self.a_args = nn.Linear(enc["f_arg"], HEAD, bias=False)
        self.a_card = nn.Linear(EMB, HEAD, bias=False)
        self.a_out = nn.Linear(HEAD, 1)
        with torch.no_grad():
            # Start near the uniform policy and an even value.
            self.a_out.weight.mul_(0.01)
            self.a_out.bias.zero_()
            self.v2.weight.mul_(0.01)
            self.v2.bias.zero_()
            self.a_kind.weight.mul_(0.1)
        for name in ("obj_scale", "global_scale", "arg_scale"):
            self.register_buffer(name, torch.tensor(enc[name], dtype=torch.float32), persistent=False)

    def forward(self, t: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Value per decision [D] and logit per offered action [A]."""
        n_dec = t["glob"].shape[0]
        x = torch.cat([self.emb(t["obj_vocab"]), t["obj_feat"] * self.obj_scale], dim=1)
        h_obj = torch.relu(self.obj2(torch.relu(self.obj1(x))))
        slot = t["obj_dec"] * self.n_groups + t["obj_group"]
        size = n_dec * self.n_groups
        index = slot[:, None].expand(-1, OBJ)
        pool_sum = h_obj.new_zeros(size, OBJ).index_add(0, slot, h_obj)
        pool_max = h_obj.new_zeros(size, OBJ).scatter_reduce(0, index, h_obj, "amax", include_self=True)
        pools = torch.stack([pool_sum, pool_max], dim=1).reshape(n_dec, self.n_groups * 2 * OBJ)
        h = torch.cat([pools, t["glob"] * self.global_scale], dim=1)
        h = torch.relu(self.tr2(torch.relu(self.tr1(h))))
        value = torch.sigmoid(self.v2(torch.relu(self.v1(h)))).squeeze(1)

        refs = t["act_refs"]  # [A, R] global object rows, -1 none
        present = (refs >= 0).unsqueeze(2)
        rows = h_obj[refs.clamp(min=0)]  # [A, R, OBJ]
        source = (t["act_role"] == 0).unsqueeze(2) & present
        target = (t["act_role"] != 0).unsqueeze(2) & present
        z = self.a_h(h)[t["act_dec"]] + self.a_kind(t["act_kind"])
        z = z + self.a_src((rows * source).sum(1)) + self.a_tgt((rows * target).sum(1))
        z = z + self.a_args(t["act_args"] * self.arg_scale)
        card = t["act_card"]
        z = z + self.a_card(self.emb(card)) * (card != 0).unsqueeze(1)
        logits = self.a_out(torch.relu(z)).squeeze(1)
        return value, logits


def tensors(batch: Batch, device: str = "cpu") -> dict:
    """The torch inputs of a shard batch."""
    f = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)  # noqa: E731
    i = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int64, device=device)  # noqa: E731
    return {
        "glob": f(batch.dec["glob"]),
        "obj_vocab": i(batch.obj["vocab"]),
        "obj_group": i(batch.obj["group"]),
        "obj_feat": f(batch.obj["feat"]),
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
