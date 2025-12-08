from __future__ import annotations

from math_data_engine.types import Sample


def _count_operation(sample: Sample | dict, op: str) -> int:
    steps = getattr(sample, "cot_steps", None)
    if steps is None and isinstance(sample, dict):
        steps = sample.get("cot_steps")
    count = 0
    for step in steps or []:
        if op in step:
            count += 1
    return count


def tag_difficulty(sample: Sample | dict, params: object | None = None) -> str:
    """Heuristic difficulty tag using step count and presence of harder ops."""
    steps = getattr(sample, "cot_steps", None)
    if steps is None and isinstance(sample, dict):
        steps = sample.get("cot_steps") or []

    easy_max = 2
    medium_max = 3
    include_division_boost = True
    if params is not None:
        easy_max = getattr(params, "easy_max_steps", easy_max)
        medium_max = getattr(params, "medium_max_steps", medium_max)
        include_division_boost = getattr(params, "include_division_boost", include_division_boost)

    step_len = len(steps or [])
    if step_len <= easy_max:
        level = "easy"
    elif step_len <= medium_max:
        level = "medium"
    else:
        level = "hard"

    if include_division_boost and _count_operation(sample, "/") > 0 and level == "easy":
        level = "medium"
    return level
