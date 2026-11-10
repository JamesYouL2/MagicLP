"""Encoder identity is independent of tensor shape."""
CURRENT_ENCODING = "mlp-enc-v3"

def require_checkpoint(checkpoint, encoder):
    if checkpoint.get("encoder") != encoder:
        raise ValueError("checkpoint encoder identity mismatch; old or unbound weights are unqualified")
    return checkpoint
