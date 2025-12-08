from __future__ import annotations

from typing import Optional, Tuple

from math_data_engine.generator.llm_client import LLMClient
from math_data_engine.types import Sample


def verify_with_llm(sample: Sample | dict, client: Optional[LLMClient] = None) -> Tuple[Optional[bool], Optional[str]]:
    """LLM verifier that returns a boolean verdict and short explanation."""
    if client is None:
        return None, None

    problem = getattr(sample, "problem", None)
    if problem is None and isinstance(sample, dict):
        problem = sample.get("problem", "")
    cot_steps = getattr(sample, "cot_steps", None)
    if cot_steps is None and isinstance(sample, dict):
        cot_steps = sample.get("cot_steps") or []
    solution = getattr(sample, "solution_final", None)
    if solution is None and isinstance(sample, dict):
        solution = sample.get("solution_final", "")

    prompt = (
        "Given a math word problem, a chain-of-thought, and a final numeric answer, "
        "judge if the final answer is correct. Respond with JSON: "
        '{"correct": true/false, "reason": "short explanation"}.\n\n'
        f"Problem: {problem}\n"
        f"Chain-of-thought: {cot_steps}\n"
        f"Final answer: {solution}"
    )
    try:
        verdict = client.generate_json(prompt, schema_hint={"correct": True, "reason": ""})
    except Exception:
        return None, None
    correct = verdict.get("correct")
    reason = verdict.get("reason")
    if isinstance(correct, str):
        correct_lower = correct.lower()
        if "yes" in correct_lower or "true" in correct_lower:
            correct = True
        elif "no" in correct_lower or "false" in correct_lower:
            correct = False
    if not isinstance(correct, bool):
        return None, reason
    return correct, reason
