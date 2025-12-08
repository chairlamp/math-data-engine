from __future__ import annotations

from typing import Iterable, List, Union

from rapidfuzz import fuzz

from math_data_engine.types import Sample

Record = Union[Sample, dict]


def _get_problem(sample: Record) -> str:
    if isinstance(sample, Sample):
        return sample.problem
    return str(sample.get("problem", ""))


def _is_duplicate(problem: str, seen: Iterable[str], threshold: float) -> bool:
    for existing in seen:
        score = fuzz.token_set_ratio(problem, existing) / 100.0
        if score >= threshold:
            return True
    return False


def deduplicate(samples: List[Record], threshold: float = 0.92) -> List[Record]:
    kept: List[Record] = []
    seen_texts: List[str] = []
    for sample in samples:
        problem = _get_problem(sample)
        if _is_duplicate(problem, seen_texts, threshold):
            continue
        kept.append(sample)
        seen_texts.append(problem)
    return kept


def drop_against_corpus(samples: List[Record], corpus_problems: Iterable[str], threshold: float) -> List[Record]:
    """Remove samples that are too similar to any problem in the provided corpus."""
    corpus_cache = list(corpus_problems)
    kept: List[Record] = []
    for sample in samples:
        if _is_duplicate(_get_problem(sample), corpus_cache, threshold):
            continue
        kept.append(sample)
    return kept
