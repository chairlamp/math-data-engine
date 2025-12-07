from __future__ import annotations

from math_data_engine.types import Sample


def tag_difficulty(sample: Sample) -> str:
    steps = len(sample.cot_steps)
    if steps <= 2:
        return "easy"
    if steps == 3:
        return "medium"
    return "hard"
