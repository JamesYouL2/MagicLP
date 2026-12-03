"""proposals.py HANDS.jsonl [BASICS]: how close the sampler's proposals come to the true hand.

For each logged decision (mlp_actor selfplay --hands), the share of the true hand's cards
(multiset) that one proposal holds, and that the best of all logged proposals holds: the
most any reweighting of these proposals could recover. Again for nonbasic cards only
(belief ids below BASICS, the net's vocabulary size, 307 for magiclp-6).
"""
import json
import sys
from collections import Counter


def overlap(true, hand):
    return sum((Counter(true) & Counter(hand)).values()) / len(true) if true else None


def main(path, basics=307):
    rows = {"all": ([], []), "nonbasic": ([], [])}
    reached = []
    for line in open(path):
        r = json.loads(line)
        for kind, keep in (("all", lambda c: True), ("nonbasic", lambda c: c < basics)):
            true = [c for c in r["true"] if keep(c)]
            if not true:
                continue
            ov = [overlap(true, [c for c in h if keep(c)]) for h in r["samples"]]
            rows[kind][0].append(ov[0])
            rows[kind][1].append(max(ov))
            if kind == "nonbasic":
                reached.append(max(ov) > 0)
    mean = lambda x: sum(x) / len(x)  # noqa: E731
    for kind, (one, best) in rows.items():
        print(f"{kind}: {len(one)} decisions; one proposal {mean(one):.3f}, best of {len(r['samples'])} {mean(best):.3f}")
    print(f"some proposal holds a true nonbasic card: {mean(reached):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:]))
