"""Encoder identity is independent of tensor shape."""
import torch

CURRENT_ENCODING = "mlp-enc-v4"
V3_ARGS = 20  # v4 appends its block results to these action arguments


def require_checkpoint(checkpoint, encoder):
    if checkpoint.get("encoder") != encoder:
        raise ValueError("checkpoint encoder identity mismatch; old or unbound weights are unqualified")
    return checkpoint


def widen_start(checkpoint, encoder, columns=None):
    """A v3 checkpoint as a v4 one. v4's appended action arguments get `columns` (head x new, default zeros, with which
    it plays exactly as it did) in the net and its reference, and zeros in the optimizer's averages. Anything else goes
    through `require_checkpoint` unchanged. Only for starting a run: a resumed run must match its encoder exactly."""
    old = checkpoint.get("encoder") or {}
    n = old.get("f_arg", 0)
    moved = {"encoding", "f_arg", "arg_scale"}
    if (old.get("encoding") != "mlp-enc-v3" or encoder.get("encoding") != "mlp-enc-v4"
            or encoder["arg_scale"][:n] != old["arg_scale"]
            or {k: v for k, v in old.items() if k not in moved} != {k: v for k, v in encoder.items() if k not in moved}):
        return require_checkpoint(checkpoint, encoder)
    shape = checkpoint["net"]["a_args.weight"].shape
    zeros = torch.zeros(shape[0], encoder["f_arg"] - n)
    columns = zeros if columns is None else torch.as_tensor(columns, dtype=torch.float32)
    if columns.shape != zeros.shape:
        raise ValueError(f"the new columns are {tuple(columns.shape)}, not {tuple(zeros.shape)}")
    wider = lambda state, new: {**state, "a_args.weight": torch.cat([state["a_args.weight"], new], dim=1)}  # noqa: E731
    out = {**checkpoint, "encoder": encoder, "net": wider(checkpoint["net"], columns)}
    if checkpoint.get("ref"):
        out["ref"] = wider(checkpoint["ref"], columns)
    if "opt" in checkpoint:
        state = checkpoint["opt"]["state"]
        mine = [k for k, v in state.items() if v["exp_avg"].shape == shape]
        if len(mine) != 1:
            raise ValueError(f"{len(mine)} parameters have the shape of a_args.weight")
        wide = {k: torch.cat([v, zeros], dim=1) if torch.is_tensor(v) and v.shape == shape else v for k, v in state[mine[0]].items()}
        out["opt"] = {**checkpoint["opt"], "state": {**state, mine[0]: wide}}
    return out


def hide_blocks(batch):
    """Zero v4's block results in a shard, for a control that trains without them."""
    batch.act["args"][:, V3_ARGS:] = 0
    return batch
