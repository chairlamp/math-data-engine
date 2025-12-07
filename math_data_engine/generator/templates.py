from __future__ import annotations

import random
from typing import List, Sequence, Tuple

DEFAULT_NAMES: Tuple[str, ...] = (
    "Alex",
    "Jordan",
    "Sam",
    "Taylor",
    "Jamie",
    "Riley",
    "Avery",
    "Morgan",
)

DEFAULT_ITEMS: Tuple[str, ...] = (
    "apples",
    "books",
    "coins",
    "stickers",
    "beads",
    "tickets",
    "pencils",
    "shells",
)

DEFAULT_SETTINGS: Tuple[str, ...] = (
    "during a school fair",
    "at the market",
    "in a classroom project",
    "while saving for a trip",
    "during a weekend game",
    "while helping a friend",
)

PLUS_VERBS: Tuple[str, ...] = (
    "picks up",
    "finds",
    "receives",
    "buys",
    "collects",
)

MINUS_VERBS: Tuple[str, ...] = (
    "gives away",
    "loses",
    "spends",
    "shares",
    "donates",
)

TIMES_VERBS: Tuple[str, ...] = (
    "packs",
    "groups into",
    "makes",
    "fills",
    "creates",
)

DIVIDE_VERBS: Tuple[str, ...] = (
    "splits",
    "shares into",
    "divides into",
    "spreads across",
    "separates into",
)


def choose_context(
    names: Tuple[str, ...] = DEFAULT_NAMES,
    items: Tuple[str, ...] = DEFAULT_ITEMS,
    settings: Tuple[str, ...] = DEFAULT_SETTINGS,
) -> Tuple[str, str, str]:
    name = random.choice(names)
    item = random.choice(items)
    setting = random.choice(settings)
    return name, item, setting


def render_problem_text(
    name: str,
    item: str,
    setting: str,
    start_value: int,
    step_descriptions: Sequence[str],
) -> str:
    intro = f"{name} has {start_value} {item} {setting}."
    actions = " ".join(step_descriptions)
    return f"{intro} {actions} How many {item} does {name} have now?"
