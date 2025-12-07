from __future__ import annotations

import re
from typing import Optional

from math_data_engine.filters.syntax import parse_numeric_answer
from math_data_engine.types import Sample

STEP_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)\s*$")


def _compute(lhs: float, op: str, rhs: float) -> Optional[float]:
    if op == "+":
        return lhs + rhs
    if op == "-":
        return lhs - rhs
    if op == "*":
        return lhs * rhs
    if op == "/":
        if rhs == 0:
            return None
        return lhs / rhs
    return None


def check_consistency(sample: Sample, tolerance: float = 1e-6) -> bool:
    final_numeric = parse_numeric_answer(sample.solution_final)
    if final_numeric is None:
        return False

    previous_result: Optional[float] = None
    for step in sample.cot_steps:
        match = STEP_RE.match(step)
        if not match:
            return False
        lhs, op, rhs, result = match.groups()
        lhs_val, rhs_val, res_val = float(lhs), float(rhs), float(result)
        if previous_result is not None and abs(lhs_val - previous_result) > tolerance:
            return False
        computed = _compute(lhs_val, op, rhs_val)
        if computed is None or abs(computed - res_val) > tolerance:
            return False
        previous_result = res_val

    if previous_result is None:
        return False
    return abs(previous_result - final_numeric) <= tolerance
