from __future__ import annotations

from collections import Counter
from statistics import mean
from typing import Dict, Iterable, List


def _extract_operations(cot_steps: Iterable[str]) -> List[str]:
    ops: List[str] = []
    for step in cot_steps or []:
        for ch in step:
            if ch in "+-*/":
                ops.append(ch)
                break
    return ops


def compute_stats(records: List[dict]) -> Dict[str, object]:
    total = len(records)
    difficulties = Counter()
    operations = Counter()
    step_counts: List[int] = []
    problems = []
    template_ids = Counter()

    for record in records:
        problems.append(record.get("problem", ""))
        diff = record.get("difficulty", "unknown")
        difficulties[diff] += 1
        cot_steps = record.get("cot_steps") or []
        step_counts.append(len(cot_steps))
        operations.update(_extract_operations(cot_steps))
        template_id = record.get("template_id")
        if template_id:
            template_ids[template_id] += 1

    avg_steps = mean(step_counts) if step_counts else 0.0
    min_steps = min(step_counts) if step_counts else 0
    max_steps = max(step_counts) if step_counts else 0

    distinct_problem_count = len(set(problems))

    stats = {
        "total_samples": total,
        "difficulty_distribution": dict(difficulties),
        "operation_distribution": dict(operations),
        "avg_steps": avg_steps,
        "step_counts": {"min": min_steps, "max": max_steps, "avg": avg_steps},
        "distinct_problems": distinct_problem_count,
        "template_diversity": {
            "unique": len(template_ids),
            "top_templates": template_ids.most_common(5),
        },
    }
    return stats
