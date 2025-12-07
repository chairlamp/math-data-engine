from __future__ import annotations

from typing import Iterable, List

from math_data_engine.filters.consistency import check_consistency
from math_data_engine.filters.dedup import deduplicate, drop_against_corpus
from math_data_engine.filters.syntax import validate_schema
from math_data_engine.filters.verifier import verify_with_llm
from math_data_engine.scoring.difficulty import tag_difficulty
from math_data_engine.scoring.quality import score_quality
from math_data_engine.types import Sample


def run_filters(
    records: Iterable[dict],
    dedup_threshold: float = 0.92,
    dedup_against: Iterable[str] | None = None,
    dedup_against_threshold: float = 0.95,
) -> List[Sample]:
    validated: List[Sample] = []
    for record in records:
        sample = validate_schema(record)
        if sample is None:
            continue
        if not check_consistency(sample):
            continue
        sample.verification_passed = verify_with_llm(sample)
        validated.append(sample)

    deduped = deduplicate(validated, threshold=dedup_threshold)
    if dedup_against:
        deduped = drop_against_corpus(
            deduped, corpus_problems=dedup_against, threshold=dedup_against_threshold
        )
    for sample in deduped:
        sample.difficulty = tag_difficulty(sample)
        sample.quality_score = score_quality(sample)
    return deduped
