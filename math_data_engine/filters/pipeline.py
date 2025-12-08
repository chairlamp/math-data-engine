from __future__ import annotations

from pathlib import Path
from typing import List, TYPE_CHECKING

from math_data_engine.export import read_jsonl
from math_data_engine.filters.consistency import check_consistency
from math_data_engine.filters.dedup import deduplicate, drop_against_corpus
from math_data_engine.filters.syntax import validate_schema
from math_data_engine.filters.verifier import verify_with_llm
from math_data_engine.generator.llm_client import HFLocalClient, LLMClient, OpenAIClient
from math_data_engine.types import sample_to_dict

if TYPE_CHECKING:
    from math_data_engine.pipeline import FilterParams


def _load_eval_corpus(paths: List[Path]) -> List[str]:
    problems: List[str] = []
    for path in paths:
        for record in read_jsonl(path):
            problems.append(str(record.get("problem", "")))
    return problems


def _build_llm_client(params: "FilterParams") -> LLMClient:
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
    raise ValueError(f"Unsupported LLM backend for verifier: {backend}")


def run_filters(records: List[dict], params: "FilterParams") -> List[dict]:
    """Configurable multi-stage filter pipeline."""
    eval_paths = [Path(p) for p in params.leakage_eval_paths]
    eval_corpus = _load_eval_corpus(eval_paths) if eval_paths else []
    if params.dedup_against_problems:
        eval_corpus.extend(params.dedup_against_problems)
    client: LLMClient | None = None
    if params.enable_llm_verifier:
        client = _build_llm_client(params)

    validated: List[dict] = []
    for record in records:
        sample = validate_schema(record)
        if sample is None:
            continue
        row = sample_to_dict(sample)
        keep = True
        row["verification_passed_syntax"] = True

        if params.enable_consistency:
            consistent = check_consistency(sample)
            row["verification_passed_consistency"] = consistent
            if params.require_consistency and not consistent:
                keep = False
        else:
            row["verification_passed_consistency"] = True

        problem_text = row.get("problem", "")
        if params.min_problem_chars and len(problem_text) < params.min_problem_chars:
            keep = False
            row["filtered_reason"] = "too_short"
        if params.max_problem_chars and len(problem_text) > params.max_problem_chars:
            keep = False
            row["filtered_reason"] = "too_long"

        steps = len(row.get("cot_steps") or [])
        row["step_count"] = steps
        if params.min_steps and steps < params.min_steps:
            keep = False
            row["filtered_reason"] = "too_few_steps"

        if params.enable_llm_verifier and client is not None:
            verdict, explanation = verify_with_llm(row, client=client)
            row["verification_passed_llm"] = verdict
            if explanation:
                row["verification_explanation"] = explanation
            if params.require_llm_verification and verdict is not True:
                keep = False
        else:
            row["verification_passed_llm"] = None

        row["verification_passed"] = bool(row.get("verification_passed_consistency", False))
        if params.enable_llm_verifier and row.get("verification_passed_llm") is not None:
            row["verification_passed"] = row["verification_passed"] and bool(row["verification_passed_llm"])

        if keep:
            validated.append(row)

    deduped = deduplicate(validated, threshold=params.dedup_threshold)
    if eval_corpus:
        deduped = drop_against_corpus(deduped, corpus_problems=eval_corpus, threshold=params.dedup_against_threshold)
    return deduped
