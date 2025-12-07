from __future__ import annotations

from collections import defaultdict
from typing import Dict, List


def accuracy(golds: List[str], preds: List[str]) -> float:
    if not golds:
        return 0.0
    correct = sum(1 for g, p in zip(golds, preds) if g == p)
    return correct / len(golds)


def banded_accuracy(records: List[dict]) -> Dict[str, object]:
    buckets = defaultdict(list)
    for rec in records:
        diff = rec.get("difficulty", "unknown")
        buckets[diff].append(rec)

    per_band = {
        diff: accuracy(
            [r.get("gold", "") for r in items],
            [r.get("pred", "") for r in items],
        )
        for diff, items in buckets.items()
        if items
    }
    overall = accuracy(
        [r.get("gold", "") for r in records],
        [r.get("pred", "") for r in records],
    )
    counts = {diff: len(items) for diff, items in buckets.items()}
    return {"overall": overall, "by_difficulty": per_band, "counts": counts}
