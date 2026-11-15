"""Grow a trained `MlpNet` into a larger one that computes the same function.

    state = grow(old_state, enc, old_sizes, new_sizes, seed)

Every layer of the larger net starts from torch's usual random initialisation. Then, for
each tensor:

- the block that maps old inputs to old units is the old tensor;
- the block that maps *new* inputs to old units is zero, so an old unit never reads a new one.

Old units therefore keep their values, and the outputs (value and logits) are old units, so
the grown net plays exactly as the old one did. The new units have random incoming weights
and are read by nothing yet; the zeroed weights receive gradients from the first update on.

A trunk layer added by a larger `depth` is the identity on the old units with zero bias.
Its input is a ReLU output, which is never negative, so the layer passes it through
unchanged.

Sizes can only grow. `emb`, `obj`, `trunk`, `head` and `depth` are supported; attention
blocks are not. Two runs can be averaged afterwards only if they start from the same grown
state, so grow once and give every seed that file.
"""
from __future__ import annotations

import torch

from net import MlpNet

GROWABLE = ("emb", "obj", "trunk", "head", "depth")


def _inputs(name: str, enc: dict, old: dict, new: dict) -> torch.Tensor | None:
    """For a tensor with an input axis, each old input column's place in the new tensor;
    None when the tensor has no input axis."""
    span = lambda count: torch.arange(count)  # noqa: E731
    groups = enc["n_groups"]
    if name == "obj1.weight":
        return torch.cat([span(old["emb"]), new["emb"] + span(enc["f_obj"])])
    if name in ("obj2.weight", "a_src.weight", "a_tgt.weight"):
        return span(old["obj"])
    if name == "tr1.weight":
        # Pools are laid out group by group, sum then max, `obj` columns each; the globals follow.
        pools = [g * 2 * new["obj"] + k * new["obj"] + span(old["obj"]) for g in range(groups) for k in range(2)]
        return torch.cat([*pools, groups * 2 * new["obj"] + span(enc["f_global"])])
    if name in ("v1.weight", "a_h.weight") or (name.startswith("tr") and name.endswith(".weight")):
        return span(old["trunk"])
    if name in ("v2.weight", "a_out.weight"):
        return span(old["head"])
    if name == "a_args.weight":
        return span(enc["f_arg"])
    if name == "a_card.weight":
        return span(old["emb"])
    return None


def grow(state: dict, enc: dict, old: dict, new: dict, seed: int) -> dict:
    """The larger net's `state_dict`; `state` is the old net's, `old`/`new` are `MlpNet` sizes."""
    if old.get("attn") or new.get("attn"):
        raise ValueError("attention blocks cannot be grown")
    for key in GROWABLE:
        if new[key] < old[key]:
            raise ValueError(f"{key} shrinks from {old[key]} to {new[key]}")
    torch.manual_seed(seed)
    fresh = MlpNet(enc, **new).state_dict()
    out = {}
    for name, value in fresh.items():
        value = value.clone()
        layer = name.split(".")[0]
        added_depth = layer.startswith("tr") and int(layer[2:]) > old["depth"]
        if added_depth:
            width = old["trunk"]
            if name.endswith(".weight"):
                value[:width] = 0.0
                value[:width, :width] = torch.eye(width)
            else:
                value[:width] = 0.0
            out[name] = value
            continue
        before = torch.as_tensor(state[name], dtype=value.dtype)
        rows = before.shape[0]
        columns = _inputs(name, enc, old, new)
        if columns is None:
            # A bias, or an embedding table whose columns are units: keep the old leading block.
            value[tuple(slice(0, n) for n in before.shape)] = before
        else:
            if before.shape[1] != len(columns):
                raise ValueError(f"{name}: {before.shape[1]} input columns, expected {len(columns)}")
            value[:rows] = 0.0
            value[:rows, columns] = before
        out[name] = value
    missing = set(state) - set(out)
    if missing:
        raise ValueError(f"the old net has tensors the new one lacks: {sorted(missing)}")
    return out
