"""Encoder identity is independent of tensor shape."""
import torch

CURRENT_ENCODING = "mlp-enc-v5"
V3_ARGS, V4_ARGS, V3_GLOBALS = 20, 31, 66  # v4 appends its block results to v3's action arguments; v5 its mana columns to both
# What a run can hide, for a control that trains without it: the columns of the action arguments and of the globals.
HIDE = {"blocks": (slice(V3_ARGS, V4_ARGS), slice(0, 0)), "mana": (slice(V4_ARGS, None), slice(V3_GLOBALS, None))}
# The layers that read them, each as its last inputs.
GROWS = {"a_args.weight": ("f_arg", "arg_scale"), "tr1.weight": ("f_global", "global_scale")}


def require_checkpoint(checkpoint, encoder):
    if checkpoint.get("encoder") != encoder:
        raise ValueError("checkpoint encoder identity mismatch; old or unbound weights are unqualified")
    return checkpoint


def widen_start(checkpoint, encoder, columns=None):
    """A v3 or v4 checkpoint as a v5 one. The appended action arguments and globals get `columns` ({layer: out x new}, default
    zeros, with which it plays exactly as it did) in the net and its reference, and zeros in the optimizer's averages. Anything
    else goes through `require_checkpoint` unchanged. Only for starting a run: a resumed run must match its encoder exactly."""
    old = checkpoint.get("encoder") or {}
    moved = {"encoding", *(k for pair in GROWS.values() for k in pair)}
    if (old.get("encoding") not in ("mlp-enc-v3", "mlp-enc-v4") or encoder.get("encoding") != "mlp-enc-v5"
            or any(encoder[s][:old[n]] != old[s] for n, s in GROWS.values())
            or {k: v for k, v in old.items() if k not in moved} != {k: v for k, v in encoder.items() if k not in moved}):
        return require_checkpoint(checkpoint, encoder)
    if columns is not None and set(columns) != set(GROWS):
        raise ValueError(f"the new columns are for {sorted(columns)}, not {sorted(GROWS)}")
    out = {**checkpoint, "encoder": encoder, "net": {**checkpoint["net"]}}
    if checkpoint.get("ref"):
        out["ref"] = {**checkpoint["ref"]}
    for layer, (n, _) in GROWS.items():
        shape = checkpoint["net"][layer].shape
        zeros = torch.zeros(shape[0], encoder[n] - old[n])
        new = zeros if columns is None else torch.as_tensor(columns[layer], dtype=torch.float32)
        if new.shape != zeros.shape:
            raise ValueError(f"{layer}: the new columns are {tuple(new.shape)}, not {tuple(zeros.shape)}")
        for state in (out["net"], out.get("ref")):
            if state:
                state[layer] = torch.cat([state[layer], new], dim=1)
        if "opt" in out:
            state = out["opt"]["state"]
            mine = [k for k, v in state.items() if v["exp_avg"].shape == shape]
            if len(mine) != 1:
                raise ValueError(f"{len(mine)} parameters have the shape of {layer}")
            wide = {k: torch.cat([v, zeros], dim=1) if torch.is_tensor(v) and v.shape == shape else v for k, v in state[mine[0]].items()}
            out["opt"] = {**out["opt"], "state": {**state, mine[0]: wide}}
    return out


def hide(batch, what):
    """Zero the inputs named in `what` (see `HIDE`) in a shard."""
    for name in what:
        args, globals_ = HIDE[name]
        batch.act["args"][:, args] = 0
        batch.dec["glob"][:, globals_] = 0
    return batch


def hide_weights(net, what):
    """Zero the weights that read them. Zero inputs give them no gradient, so they stay zero and the actor plays without them."""
    with torch.no_grad():
        for name in what:
            args, globals_ = HIDE[name]
            net.a_args.weight[:, args] = 0
            first = net.tr1.weight.shape[1] - net.enc["f_global"]
            net.tr1.weight[:, first:][:, globals_] = 0
