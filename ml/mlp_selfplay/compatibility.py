"""Encoder identity is independent of tensor shape."""
import torch

CURRENT_ENCODING = "mlp-enc-v4"

def require_checkpoint(checkpoint, encoder):
    if checkpoint.get("encoder") != encoder:
        raise ValueError("checkpoint encoder identity mismatch; old or unbound weights are unqualified")
    return checkpoint


def widen_start(checkpoint, encoder):
    """A v3 checkpoint as a v4 starting net: zero columns for v4's appended action arguments,
    so it plays exactly as it did. Anything else goes through `require_checkpoint` unchanged.
    Only for starting a run: a resumed run must match its encoder exactly."""
    old = checkpoint.get("encoder") or {}
    n = old.get("f_arg", 0)
    moved = {"encoding", "f_arg", "arg_scale"}
    if (old.get("encoding") != "mlp-enc-v3" or encoder.get("encoding") != "mlp-enc-v4"
            or encoder["arg_scale"][:n] != old["arg_scale"]
            or {k: v for k, v in old.items() if k not in moved} != {k: v for k, v in encoder.items() if k not in moved}):
        return require_checkpoint(checkpoint, encoder)
    weight = checkpoint["net"]["a_args.weight"]
    pad = weight.new_zeros(weight.shape[0], encoder["f_arg"] - n)
    return {**checkpoint, "encoder": encoder,
            "net": {**checkpoint["net"], "a_args.weight": torch.cat([weight, pad], dim=1)}}
