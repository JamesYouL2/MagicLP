"""Generate the small Torch golden fixture consumed by the Rust actor tests.

No games or training: random weights, visible-object inputs, and expected
values/logits. Includes empty, singleton, mixed-zone and 97-object decisions.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import torch

from net import MlpNet, save_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", required=True)
    parser.add_argument("--pack", required=True)
    parser.add_argument("--decks", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    enc = json.loads(subprocess.check_output([
        args.actor, "encoder", "--pack", args.pack, "--decks", args.decks], text=True))["encoder"]
    # A numerical diagnostic, never a qualified model: the MLPW2 header carries no
    # encoder identity. Dimensions and scales still come from the current actor.
    enc.pop("encoding")
    torch.manual_seed(123)
    net = MlpNet(enc, emb=4, obj=8, trunk=8, head=4, attn=2, heads=4).eval()
    with torch.no_grad():
        net.a_out.weight.mul_(100)
        net.v2.weight.mul_(100)
        net.a_kind.weight.mul_(10)
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "weights.bin"
        save_weights(net, str(path))
        weights = path.read_bytes().hex()
    cases = []
    for count in (0, 1, 7, 97):
        refs = torch.randint(0, max(count, 1), (3, enc["max_refs"]))
        refs[:, -1] = -1
        if count == 0:
            refs.fill_(-1)
        t = {"obj_vocab": torch.randint(0, enc["vocab"], (count,)),
             "obj_group": torch.arange(count) % enc["n_groups"],
             "obj_feat": torch.randint(-3, 4, (count, enc["f_obj"])).float(),
             "obj_dec": torch.zeros(count, dtype=torch.long),
             "glob": torch.randint(-3, 4, (1, enc["f_global"])).float(),
             "act_dec": torch.zeros(3, dtype=torch.long),
             "act_kind": torch.tensor([0, 7, 46]),
             "act_card": torch.tensor([0, 1, 2]), "act_refs": refs,
             "act_role": torch.arange(enc["max_refs"]).repeat(3, 1) % 2,
             "act_args": torch.randint(-3, 4, (3, enc["f_arg"])).float()}
        with torch.no_grad():
            value, logits = net(t)
        cases.append({"inputs": {k: v.flatten().tolist() for k, v in t.items()},
                      "value": value.item(), "logits": logits.tolist()})
    Path(args.out).write_text(json.dumps({"torch": torch.__version__, "vocab": enc["vocab"],
        "weights_hex": weights, "cases": cases}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
