from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml

from math_data_engine.generator import templates
from math_data_engine.types import Sample, new_id


def load_config(config_path: Path) -> Dict[str, Any]:
    with Path(config_path).open("r") as fp:
        return yaml.safe_load(fp) or {}


def _pick_operand_for_division(current: int, low: int, high: int) -> int:
    factors = [
        v for v in range(max(1, low), max(low, high) + 1) if v != 0 and current % v == 0
    ]
    if not factors:
        return max(1, low)
    return random.choice(factors)


def _apply_operation(current: float, op: str, operand: float) -> float:
    if op == "+":
        return current + operand
    if op == "-":
        return current - operand
    if op == "*":
        return current * operand
    if op == "/":
        return current / operand
    raise ValueError(f"Unsupported operation: {op}")


def _format_number(value: float, decimal_places: int) -> str:
    rounded = round(value, decimal_places) if decimal_places > 0 else round(value)
    if decimal_places == 0 or float(rounded).is_integer():
        return str(int(round(rounded)))
    return f"{rounded:.{decimal_places}f}".rstrip("0").rstrip(".")


def _sample_value(
    range_pair: Sequence[float], allow_decimals: bool, decimal_places: int
) -> float:
    low, high = float(range_pair[0]), float(range_pair[1])
    if allow_decimals and decimal_places > 0:
        raw = random.uniform(low, high)
        return round(raw, decimal_places)
    return float(random.randint(int(low), int(high)))


def _describe_step(
    name: str,
    item: str,
    op: str,
    operand: float,
    verb_map: Dict[str, Tuple[str, ...]],
    decimal_places: int,
) -> str:
    operand_fmt = _format_number(operand, decimal_places)
    if op == "+":
        verb = random.choice(verb_map.get("+", templates.PLUS_VERBS))
        return f"{name} {verb} {operand_fmt} more {item}."
    if op == "-":
        verb = random.choice(verb_map.get("-", templates.MINUS_VERBS))
        return f"{name} {verb} {item} by {operand_fmt}."
    if op == "*":
        verb = random.choice(verb_map.get("*", templates.TIMES_VERBS))
        return f"{name} {verb} {operand_fmt} identical sets, multiplying the total."
    verb = random.choice(verb_map.get("/", templates.DIVIDE_VERBS))
    return f"{name} {verb} {operand_fmt} groups."


def _select_pool(cfg: Dict[str, Any], key: str, default: Tuple[str, ...]) -> Tuple[str, ...]:
    values = cfg.get(key)
    if isinstance(values, (list, tuple)) and values:
        return tuple(str(v) for v in values)
    return default


def _get_template_id(cfg: Dict[str, Any]) -> str:
    template_ids = cfg.get("template_ids")
    if isinstance(template_ids, (list, tuple)) and template_ids:
        return random.choice(list(template_ids))
    return "templater:v1"


def _build_verb_map(cfg: Dict[str, Any]) -> Dict[str, Tuple[str, ...]]:
    return {
        "+": _select_pool(cfg, "plus_verbs", templates.PLUS_VERBS),
        "-": _select_pool(cfg, "minus_verbs", templates.MINUS_VERBS),
        "*": _select_pool(cfg, "times_verbs", templates.TIMES_VERBS),
        "/": _select_pool(cfg, "divide_verbs", templates.DIVIDE_VERBS),
    }


def _sample_operations(cfg: Dict[str, Any]) -> List[str]:
    ops = cfg.get("operations")
    if isinstance(ops, (list, tuple)) and ops:
        return list(ops)
    return ["+", "-"]


def _generate_single(
    config: Dict[str, Any],
    step_count: int,
    start_range: Sequence[float],
    step_range: Sequence[float],
) -> Sample:
    allow_decimals = bool(config.get("allow_decimals", False))
    decimal_places = max(0, int(config.get("decimal_places", 0)))
    allow_negative = bool(config.get("allow_negative", False))
    enforce_integer_division = bool(config.get("enforce_integer_division", not allow_decimals))

    name_pool = _select_pool(config, "names", templates.DEFAULT_NAMES)
    item_pool = _select_pool(config, "items", templates.DEFAULT_ITEMS)
    setting_pool = _select_pool(config, "settings", templates.DEFAULT_SETTINGS)
    verb_map = _build_verb_map(config)

    name, item, setting = templates.choose_context(
        names=name_pool, items=item_pool, settings=setting_pool
    )
    template_id = _get_template_id(config)
    start_value = _sample_value(start_range, allow_decimals, decimal_places)
    operations = _sample_operations(config)
    cot_steps: List[str] = []
    step_descriptions: List[str] = []
    current = start_value

    for _ in range(step_count):
        op = random.choice(operations)
        operand = _sample_value(step_range, allow_decimals, decimal_places)
        if op == "/" and enforce_integer_division and not allow_decimals:
            operand = float(
                _pick_operand_for_division(int(current), int(step_range[0]), int(step_range[1]))
            )
        if op == "-" and not allow_negative and current - operand < 0:
            operand = min(current, operand)
        new_total = _apply_operation(current, op, operand)
        if allow_decimals and decimal_places > 0:
            new_total = round(new_total, decimal_places)
        cot_steps.append(
            f"{_format_number(current, decimal_places)} {op} {_format_number(operand, decimal_places)} = {_format_number(new_total, decimal_places)}"
        )
        step_descriptions.append(
            _describe_step(name, item, op, operand, verb_map, decimal_places)
        )
        current = new_total

    start_value_fmt = _format_number(start_value, decimal_places)
    problem_text = templates.render_problem_text(
        name=name,
        item=item,
        setting=setting,
        start_value=start_value_fmt,
        step_descriptions=step_descriptions,
    )

    difficulty = config.get("difficulty", "easy")
    source_tag = config.get("source_tag", "templater")
    step_bonus = min(1.0, 0.7 + 0.05 * step_count)
    return Sample(
        id=new_id(),
        problem=problem_text,
        solution_final=_format_number(current, decimal_places),
        cot_steps=cot_steps,
        difficulty=difficulty,
        source_tag=source_tag,
        quality_score=round(step_bonus, 3),
        verification_passed=True,
        template_id=template_id,
    )


def generate_from_config(config_path: Path) -> List[Sample]:
    cfg = load_config(config_path)
    backend = cfg.get("backend", "templater")
    if backend != "templater":
        raise ValueError(f"Backend '{backend}' not supported in the MVP")

    num_samples = int(cfg.get("num_samples", 10))
    min_steps = int(cfg.get("min_steps", 2))
    max_steps = int(cfg.get("max_steps", 4))
    start_range = cfg.get("start_range", [6, 24])
    step_range = cfg.get("step_range", [2, 9])
    seed = cfg.get("seed")
    if seed is not None:
        random.seed(seed)

    samples: List[Sample] = []
    for _ in range(num_samples):
        steps = random.randint(min_steps, max_steps)
        sample = _generate_single(cfg, steps, start_range, step_range)
        samples.append(sample)
    return samples
