from __future__ import annotations

from typing import List, TYPE_CHECKING

from math_data_engine.generator.llm_client import HFLocalClient, LLMClient, OpenAIClient
from math_data_engine.scoring.difficulty import tag_difficulty
from math_data_engine.scoring.quality import compute_quality

if TYPE_CHECKING:
    from math_data_engine.pipeline import ScoringParams


def _build_llm_client(params: "ScoringParams") -> LLMClient:
    backend = params.llm_backend or "openai"
    common_kwargs = dict(
        model=params.llm_model,
        temperature=params.llm_temperature,
        max_tokens=params.llm_max_tokens,
        top_p=params.llm_top_p,
        system_prompt=params.system_prompt,
    )
    if backend == "openai":
        return OpenAIClient(**common_kwargs, **params.llm_client_kwargs)
    if backend == "hf-local":
        return HFLocalClient(**common_kwargs, device=params.llm_device, **params.llm_client_kwargs)
    raise ValueError(f"Unsupported LLM backend for scoring: {backend}")


def run_scoring(records: List[dict], params: "ScoringParams") -> List[dict]:
    client: LLMClient | None = None
    if params.use_llm_quality:
        client = _build_llm_client(params)

    scored: List[dict] = []
    for record in records:
        if params.override_difficulty or not record.get("difficulty"):
            record["difficulty"] = tag_difficulty(record, params=params)
            record["difficulty_source"] = "heuristic"

        quality = compute_quality(
            record,
            client=client,
            heuristic_weight=params.heuristic_weight,
            llm_weight=params.llm_weight,
        )
        quality = max(params.quality_floor, min(params.quality_cap, quality))
        record["quality_score"] = quality
        record["quality_source"] = "llm+heuristic" if client else "heuristic"
        scored.append(record)
    return scored
