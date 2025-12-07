from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation


NUMERIC_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def normalize_numeric(text: str) -> str:
    """Canonicalize numeric answers by stripping formatting and trailing zeros."""
    if text is None:
        return ""
    cleaned = str(text).strip()
    cleaned = cleaned.replace(",", "")
    cleaned = cleaned.replace("$", "")
    cleaned = cleaned.replace("€", "")
    cleaned = cleaned.replace("£", "")
    if cleaned.startswith("+"):
        cleaned = cleaned[1:]

    match = NUMERIC_RE.search(cleaned)
    candidate = match.group(0) if match else cleaned
    try:
        value = Decimal(candidate)
    except (InvalidOperation, ValueError):
        return candidate.strip()

    normalized = value.normalize()
    # Avoid scientific notation for integers/regular decimals
    if normalized == normalized.to_integral():
        return str(normalized.quantize(Decimal(1)))
    return format(normalized, "f").rstrip("0").rstrip(".")
