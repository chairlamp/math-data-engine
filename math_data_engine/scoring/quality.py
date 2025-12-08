from __future__ import annotations

from typing import Optional, Tuple

from math_data_engine.generator.llm_client import LLMClient
from math_data_engine.types import Sample


def _heuristic_quality(sample: Sample | dict) -> float:
    steps = getattr(sample, "cot_steps", None)
    if steps is None and isinstance(sample, dict):
        steps = sample.get("cot_steps") or []
    verification_flags = []
    if isinstance(sample, Sample):
        verification_flags.append(getattr(sample, "verification_passed", False))
    elif isinstance(sample, dict):
        verification_flags.extend(
            [
                sample.get("verification_passed"),
                sample.get("verification_passed_consistency"),
                sample.get("verification_passed_llm"),
            ]
        )
    score = 0.45 + 0.08 * len(steps or [])
    bonus = 0.05 * sum(1 for flag in verification_flags if flag)
    return min(1.0, score + bonus)


def _llm_quality(sample: dict, client: Optional[LLMClient]) -> Tuple[Optional[float], Optional[str]]:
    if client is None:
        return None, None
    prompt = (
        "Rate the clarity and usefulness of this math word problem from 1-5 and explain briefly.\n\n"
        f"Problem: {sample.get('problem', '')}\n"
        f"Solution: {sample.get('solution_final', '')}\n"
        "Respond with JSON like {\"score\": 4, \"reason\": \"...\"}"
    )
    try:
        result = client.generate_json(prompt, schema_hint={"score": 0, "reason": ""})
    except Exception:
        return None, None
    score_val = result.get("score")
    reason = result.get("reason")
    try:
        score_num = float(score_val)
    except Exception:
        return None, reason
    normalized = max(0.0, min(1.0, score_num / 5.0))
    return normalized, reason


def score_quality(sample: Sample, client: Optional[LLMClient] = None) -> float:
    """Backward-compatible quality scoring."""
    base = _heuristic_quality(sample)
    if client is None:
        return round(base, 3)
    llm_score, _ = _llm_quality(sample.dict(), client)
    if llm_score is None:
        return round(base, 3)
    return round(0.7 * base + 0.3 * llm_score, 3)


def compute_quality(sample: dict, client: Optional[LLMClient], heuristic_weight: float, llm_weight: float) -> float:
    base = _heuristic_quality(sample)
    if client is None:
        return round(base, 3)
    llm_score, reason = _llm_quality(sample, client)
    if reason:
        sample["quality_reason"] = reason
    if llm_score is None:
        return round(base, 3)
    combined = heuristic_weight * base + llm_weight * llm_score
    return round(max(0.0, min(1.0, combined)), 3)
