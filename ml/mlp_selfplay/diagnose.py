"""Where a behaviour-cloned net misses: train against holdout, by decision kind.

Scores a `bc.pt` on the run's holdout shard and on a sample of its training
shards of the same size. A large train-holdout gap is overfitting (more data
or regularization helps); a small one with low accuracy is underfitting (a
bigger or different net helps). Per kind of the teacher's chosen action it
reports the decisions' share, accuracy, the uniform-guess accuracy and its
share of the total cross-entropy, so the misses can be put on combat, targets
or casting; per offered-action count it reports the same.

    python diagnose.py --pt WORK/bc.pt --data DATA [--holdout imit-399] [--train-shards 399] [--out diag.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from compatibility import require_checkpoint
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from learn import segment_log_softmax  # noqa: E402
from net import MlpNet, tensors  # noqa: E402
from shard import read, subset  # noqa: E402

# encode.rs action kinds, by index.
KINDS = ("ActivateManaGrant ChooseUntap ChooseEntryAttackDefender Keep Mulligan PutOnBottom PlayLand Cast "
         "Activate ActivateGranted ActivatePayingLife ChooseTriggerTargets AddAttacker DoneAttacking "
         "ChooseAttackSubset AddBlock DoneBlocking Pick RemoveCounter ChooseCounterKind AssignTop PutOnLibrary "
         "DeclineTake DeclineOptional BeholdElfFromHand BeholdElfPermanent BeholdJaceFromHand BeholdJacePermanent "
         "PayOptionalCost PayWard ChooseStoredChoice ChooseOddOrEven ChooseEntryReplacement ChooseNumber "
         "ChooseCardName BrowseCardNames PickCardFromOutside PlayLandFromOutside ChooseColor SelectForProliferate "
         "DoneSelecting SearchAndFail ChoosePile TakeLifeLoss PayLife AssignCombatDamage Pass").split()
NACT = ((2, 2), (3, 4), (5, 8), (9, 16), (17, 10**9))


def per_decision(net: MlpNet, part, minibatch: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Each decision's cross-entropy and whether the chosen action had the top logit."""
    ce, hit = [], []
    for idx in np.array_split(np.arange(len(part.dec)), max(1, -(-len(part.dec) // minibatch))):
        chunk = subset(part, idx)
        dev = next(net.parameters()).device
        t = tensors(chunk, dev)
        _, logits = net(t)
        seg = t["act_dec"]
        logp = segment_log_softmax(logits, seg, len(chunk.dec))
        offsets = np.concatenate([[0], np.cumsum(chunk.dec["nact"].astype(np.int64))[:-1]])
        chosen = torch.as_tensor(offsets + chunk.dec["chosen"].astype(np.int64), device=dev)
        peak = torch.full((len(chunk.dec),), -torch.inf, device=dev).scatter_reduce(0, seg, logits, "amax")
        ce.append((-logp[chosen]).cpu().numpy())
        hit.append((logits[chosen] >= peak[: len(chunk.dec)]).cpu().numpy())
    return np.concatenate(ce), np.concatenate(hit)


def chosen_kind(part) -> np.ndarray:
    offsets = np.concatenate([[0], np.cumsum(part.dec["nact"].astype(np.int64))[:-1]])
    return part.act["kind"][offsets + part.dec["chosen"].astype(np.int64)].astype(np.int64)


def table(mask_by_name: dict, ce: np.ndarray, hit: np.ndarray, nact: np.ndarray) -> list[dict]:
    total = ce.sum()
    rows = []
    for name, mask in mask_by_name.items():
        if mask.any():
            rows.append({"name": name, "n": int(mask.sum()), "share": float(mask.mean()), "acc": float(hit[mask].mean()),
                         "uniform": float(np.mean(1.0 / nact[mask])), "ce": float(ce[mask].mean()),
                         "ce_share": float(ce[mask].sum() / total)})
    return sorted(rows, key=lambda r: -r["ce_share"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt", required=True, help="bc.pt from bc.py")
    parser.add_argument("--data", required=True, help="the run's shard directory")
    parser.add_argument("--holdout", default="", help="holdout shard name (default: the last)")
    parser.add_argument("--train-shards", type=int, default=0, help="training shards are the first N (0: all but the holdout)")
    parser.add_argument("--extra-data", default="", help="comma-separated earlier training directories, as in bc.py")
    parser.add_argument("--sample", type=int, default=4, help="training shards sampled")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    names = sorted(f[:-5] for f in os.listdir(args.data) if f.startswith("imit-") and f.endswith(".json"))
    held = args.holdout or names[-1]
    train = [n for n in names if n != held]
    if args.train_shards:
        train = train[: args.train_shards]
    train = [os.path.join(args.data, name + ".bin") for name in train]
    for directory in filter(None, args.extra_data.split(",")):
        train += [os.path.join(directory, name) for name in sorted(os.listdir(directory))
                  if name.startswith("imit-") and name.endswith(".bin")]
    with open(os.path.join(args.data, held + ".json")) as handle:
        enc = json.load(handle)["encoder"]
    ckpt = require_checkpoint(torch.load(args.pt, map_location="cpu"), enc)
    net = MlpNet(enc, **ckpt.get("sizes", {}))
    net.load_state_dict(ckpt["net"])
    net.to(args.device).eval()

    holdout = read([os.path.join(args.data, held + ".bin")], enc)
    picked = np.random.default_rng(7).choice(len(train), min(args.sample, len(train)), replace=False)
    probe = read([train[i] for i in sorted(picked)], enc)
    probe = subset(probe, np.arange(min(len(probe.dec), len(holdout.dec))))

    report = {"pt": args.pt, "sizes": ckpt.get("sizes", {}), "holdout": held}
    with torch.no_grad():
        for label, part in (("train", probe), ("holdout", holdout)):
            ce, hit = per_decision(net, part)
            nact = part.dec["nact"].astype(np.int64)
            kind = chosen_kind(part)
            report[label] = {
                "n": len(ce), "ce": float(ce.mean()), "acc": float(hit.mean()), "uniform": float(np.mean(1.0 / nact)),
                "by_kind": table({KINDS[k] if k < len(KINDS) else str(k): kind == k for k in np.unique(kind)}, ce, hit, nact),
                "by_nact": table({f"{lo}-{hi}" if hi < 10**9 else f"{lo}+": (nact >= lo) & (nact <= hi) for lo, hi in NACT},
                                 ce, hit, nact),
            }
    print(f"{args.pt}  sizes {report['sizes'] or 'default'}")
    for label in ("train", "holdout"):
        r = report[label]
        print(f"  {label:8s} n {r['n']}  ce {r['ce']:.4f}  acc {r['acc']:.4f}  (uniform {r['uniform']:.3f})")
    print(f"  gap      ce {report['holdout']['ce'] - report['train']['ce']:+.4f}  "
          f"acc {report['holdout']['acc'] - report['train']['acc']:+.4f}")
    for key in ("by_kind", "by_nact"):
        print(f"  holdout {key}: name n share acc uniform ce ce_share")
        for r in report["holdout"][key][:14]:
            print(f"    {r['name']:26s} {r['n']:7d} {r['share']:.3f} {r['acc']:.3f} {r['uniform']:.3f} "
                  f"{r['ce']:.3f} {r['ce_share']:.3f}")
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
