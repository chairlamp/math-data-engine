from __future__ import annotations

from typing import Iterable, List

from rapidfuzz import fuzz

from math_data_engine.types import Sample


def _is_duplicate(problem: str, seen: Iterable[str], threshold: float) -> bool:
    for existing in seen:
        score = fuzz.token_set_ratio(problem, existing) / 100.0
        if score >= threshold:
            return True
    return False


def deduplicate(samples: List[Sample], threshold: float = 0.92) -> List[Sample]:
    kept: List[Sample] = []
    seen_texts: List[str] = []
    for sample in samples:
        if _is_duplicate(sample.problem, seen_texts, threshold):
            continue
        kept.append(sample)
        seen_texts.append(sample.problem)
    return kept


def drop_against_corpus(samples: List[Sample], corpus_problems: Iterable[str], threshold: float) -> List[Sample]:
    """Remove samples that are too similar to any problem in the provided corpus."""
    corpus_cache = list(corpus_problems)
    kept: List[Sample] = []
    for sample in samples:
        if _is_duplicate(sample.problem, corpus_cache, threshold):
            continue
        kept.append(sample)
    return kept
