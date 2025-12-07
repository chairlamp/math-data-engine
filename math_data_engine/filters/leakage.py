from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

from rapidfuzz import fuzz


def _operation_signature(record: dict) -> str:
    ops: List[str] = []
    for step in record.get("cot_steps", []) or []:
        for ch in step:
            if ch in "+-*/":
                ops.append(ch)
                break
    return ",".join(ops)


def _best_fuzzy_match(problem: str, corpus: List[Tuple[str, str]]) -> Tuple[float, str]:
    """Return the best fuzzy score and associated id."""
    best_score, best_id = 0.0, ""
    for sample_id, text in corpus:
        score = fuzz.token_set_ratio(problem, text) / 100.0
        if score > best_score:
            best_score, best_id = score, sample_id
    return best_score, best_id


def check_against_corpus(
    train: List[dict], evals: List[List[dict]], thresholds: Dict[str, List[float]]
) -> dict:
    fuzzy_thresholds = thresholds.get("fuzzy", [0.9, 0.95])
    train_corpus: List[Tuple[str, str]] = [
        (str(record.get("id", idx)), str(record.get("problem", ""))) for idx, record in enumerate(train)
    ]
    train_signatures: Dict[str, List[str]] = {}
    for record in train:
        sig = _operation_signature(record)
        if not sig:
            continue
        train_signatures.setdefault(sig, []).append(str(record.get("id")))

    exact_matches: List[dict] = []
    fuzzy_matches: Dict[str, List[dict]] = {str(th): [] for th in fuzzy_thresholds}
    signature_overlaps: List[dict] = []

    for eval_set_index, eval_records in enumerate(evals):
        for idx, record in enumerate(eval_records):
            eval_id = str(record.get("id", f"eval-{eval_set_index}-{idx}"))
            problem = str(record.get("problem", ""))
            if not problem:
                continue

            for train_id, train_problem in train_corpus:
                if problem == train_problem:
                    exact_matches.append(
                        {"eval_set": eval_set_index, "eval_id": eval_id, "train_id": train_id}
                    )
                    break

            score, best_id = _best_fuzzy_match(problem, train_corpus)
            for threshold in fuzzy_thresholds:
                if score >= threshold:
                    fuzzy_matches[str(threshold)].append(
                        {
                            "eval_set": eval_set_index,
                            "eval_id": eval_id,
                            "train_id": best_id,
                            "score": round(score, 3),
                        }
                    )

            sig = _operation_signature(record)
            if sig and sig in train_signatures:
                signature_overlaps.append(
                    {
                        "eval_set": eval_set_index,
                        "eval_id": eval_id,
                        "signature": sig,
                        "train_ids": train_signatures[sig],
                    }
                )

    report = {
        "train_size": len(train),
        "eval_sizes": [len(e) for e in evals],
        "exact_problem_matches": {"count": len(exact_matches), "examples": exact_matches},
        "fuzzy_matches": {
            str(th): {"count": len(records), "examples": records}
            for th, records in fuzzy_matches.items()
        },
        "operation_signature_overlaps": {
            "count": len(signature_overlaps),
            "examples": signature_overlaps,
        },
    }
    return report
