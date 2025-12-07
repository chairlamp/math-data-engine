from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Union

import orjson


def write_jsonl(path: Union[str, Path], records: Iterable[dict]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as fp:
        for record in records:
            fp.write(orjson.dumps(record))
            fp.write(b"\n")


def read_jsonl(path: Union[str, Path]) -> List[dict]:
    source = Path(path)
    rows: List[dict] = []
    if not source.exists():
        return rows
    with source.open("rb") as fp:
        for line in fp:
            if not line.strip():
                continue
            rows.append(orjson.loads(line))
    return rows
