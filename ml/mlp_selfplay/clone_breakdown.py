"""Where a clone of a teacher misses: held-out accuracy by the teacher's action kind and question, and aliasing.

An action is *aliased* when another action offered at the same decision has the same encoding (kind, card,
references, roles and arguments): the net scores both identically and cannot tell them apart. The actor plays the
first of equal scores, so a teacher pick aliased with an earlier action is never played. Accuracy here is the
actor's: its greedy move equals the teacher's pick.

    python clone_breakdown.py --net bc.pt --shard DIR/data/imit-039 [--label FRA] [--out breakdown.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compatibility import require_checkpoint  # noqa: E402
from net import MlpNet, tensors  # noqa: E402
from shard import read, subset  # noqa: E402

# encode.rs action kinds (46 is Pass and every action the frozen actor has no slot for).
KINDS = {0: "ActivateManaGrant", 1: "ChooseUntap", 2: "EntryAttackDefender", 3: "Keep", 4: "Mulligan",
         5: "PutOnBottom", 6: "PlayLand", 7: "Cast", 8: "Activate", 9: "ActivateGranted", 10: "ActivatePayingLife",
         11: "TriggerTargets", 12: "AddAttacker", 13: "DoneAttacking", 14: "ChooseAttackSubset", 15: "AddBlock",
         16: "DoneBlocking", 17: "Pick", 18: "RemoveCounter", 19: "ChooseCounterKind", 20: "AssignTop",
         21: "PutOnLibrary", 22: "DeclineTake", 23: "DeclineOptional", 28: "PayOptionalCost", 29: "PayWard",
         30: "StoredChoice", 31: "OddOrEven", 32: "Replacement", 33: "ChooseNumber", 34: "ChooseCardName",
         35: "BrowseCardNames", 36: "PickFromOutside", 37: "PlayLandFromOutside", 38: "ChooseColor",
         39: "Proliferate", 40: "DoneSelecting", 41: "SearchAndFail", 42: "ChoosePile", 43: "TakeLifeLoss",
         44: "PayLife", 45: "AssignCombatDamage", 46: "Pass/unslotted"}
QUESTIONS = {0: "Untap", 1: "EntryAttackDefender", 2: "Mulligan", 3: "Bottom", 4: "Priority", 5: "DeclareAttackers",
             6: "AttackTax", 7: "DeclareBlockers", 8: "Pick", 9: "Damage", 10: "AssignTop", 11: "LibraryPlacement",
             12: "ChoosePile", 13: "BeholdElf", 14: "BeholdJace", 15: "Trigger", 16: "StoredChoice",
             17: "PickPerType", 18: "CastCopies", 19: "CastWithinBudget", 20: "RemoveCounters",
             21: "CounterKind/Replacement", 22: "RevealOutside", 23: "ChooseRevealedOutside"}


def played(net: MlpNet, part) -> np.ndarray:
    """Whether the actor's move (the first highest-scoring action, as `choose` plays greedily) is the teacher's."""
    out = []
    for idx in np.array_split(np.arange(len(part.dec)), max(1, -(-len(part.dec) // 4096))):
        p = subset(part, idx)
        with torch.no_grad():
            _, logits = net(tensors(p, "cpu"))
        logits = logits.numpy()
        at = 0
        for d in range(len(p.dec)):
            k = int(p.dec["nact"][d])
            out.append(int(np.argmax(logits[at:at + k])) == int(p.dec["chosen"][d]))
            at += k
    return np.array(out)


def aliasing(part) -> tuple[np.ndarray, np.ndarray]:
    """Per decision: copies of the chosen action's encoding among the offered actions, and whether any offered
    encoding repeats at all."""
    offsets = np.concatenate([[0], np.cumsum(part.dec["nact"].astype(np.int64))])
    act = part.act
    copies, repeats = np.ones(len(part.dec), dtype=np.int64), np.zeros(len(part.dec), dtype=bool)
    for d in range(len(part.dec)):
        lo, hi = offsets[d], offsets[d + 1]
        if hi - lo < 2:
            continue
        rows = act[lo:hi]
        keys = [(int(r["kind"]), int(r["card"]), r["refs"].tobytes(), r["role"].tobytes(), r["args"].tobytes())
                for r in rows]
        counts = defaultdict(int)
        for k in keys:
            counts[k] += 1
        copies[d] = counts[keys[int(part.dec["chosen"][d])]]
        repeats[d] = max(counts.values()) > 1
    return copies, repeats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", required=True, help="bc.pt checkpoint")
    parser.add_argument("--shard", required=True, help="held-out shard path without extension")
    parser.add_argument("--label", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    with open(args.shard + ".json") as handle:
        enc = json.load(handle)["encoder"]
    part = read([args.shard + ".bin"], enc)
    ck = require_checkpoint(torch.load(args.net, map_location="cpu"), enc)
    net = MlpNet(enc, **ck.get("sizes", {}))
    net.load_state_dict(ck["net"])
    net.eval()
    hit = played(net, part)
    offsets = np.concatenate([[0], np.cumsum(part.dec["nact"].astype(np.int64))[:-1]])
    kind = part.act["kind"][offsets + part.dec["chosen"].astype(np.int64)]
    question = np.argmax(part.dec["glob"][:, 30:54], axis=1)
    copies, repeats = aliasing(part)
    n = len(part.dec)

    def table(keys, names):
        out = []
        for k in np.unique(keys):
            m = keys == k
            out.append({"name": names.get(int(k), str(int(k))), "share": round(float(m.mean()), 4),
                        "acc": round(float(hit[m].mean()), 4), "miss_share": round(float((~hit.astype(bool) & m).sum())
                                                                                   / max(1, (~hit.astype(bool)).sum()), 4)})
        return sorted(out, key=lambda r: -r["miss_share"])

    report = {
        "label": args.label, "decisions": n, "acc": round(float(hit.mean()), 4),
        "aliased_choice_share": round(float((copies > 1).mean()), 4),
        "aliased_choice_acc": round(float(hit[copies > 1].mean()), 4) if (copies > 1).any() else None,
        "any_repeat_share": round(float(repeats.mean()), 4),
        "aliased_kinds": {KINDS.get(int(k), str(int(k))): int(((copies > 1) & (kind == k)).sum())
                          for k in np.unique(kind[copies > 1])},
        "by_kind": table(kind, KINDS), "by_question": table(question, QUESTIONS),
    }
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
