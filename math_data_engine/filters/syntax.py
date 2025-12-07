from __future__ import annotations

import re
from typing import Any, Optional

from pydantic import ValidationError

from math_data_engine.types import Sample, new_id

NUMERIC_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def parse_numeric_answer(value: str) -> Optional[float]:
    if value is None:
        return None
    value = str(value).strip()
    if not value or not NUMERIC_RE.match(value):
        return None
    try:
        return float(value)
    except Exception:
        return None


def validate_schema(raw: Any) -> Optional[Sample]:
    try:
        data = dict(raw)
    except Exception:
        return None
    if "id" not in data or not data.get("id"):
        data["id"] = new_id()
    try:
        sample = Sample.parse_obj(data)
    except ValidationError:
        return None
    if parse_numeric_answer(sample.solution_final) is None:
        return None
    return sample
