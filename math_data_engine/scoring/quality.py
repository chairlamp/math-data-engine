from __future__ import annotations

from math_data_engine.types import Sample


def score_quality(sample: Sample) -> float:
    score = 0.55 + 0.1 * len(sample.cot_steps)
    if sample.verification_passed:
        score += 0.1
    return round(min(score, 1.0), 3)
