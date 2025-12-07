from __future__ import annotations

from typing import Optional

from math_data_engine.generator.llm_client import LLMClient
from math_data_engine.types import Sample


def verify_with_llm(sample: Sample, client: Optional[LLMClient] = None) -> bool:
    """Stub hook for an external verifier. Always returns True for the MVP."""
    _ = sample, client
    return True
