from __future__ import annotations

from collections import Counter
from datetime import date
from pathlib import Path
from typing import Iterable, Optional, Union

from math_data_engine.export.manifest import DatasetManifest

from math_data_engine.types import Sample


def render_dataset_card(samples: Iterable[Sample], stats: Optional[dict] = None) -> str:
    samples_list = list(samples)
    total = len(samples_list)
    difficulty_counts = Counter(sample.difficulty for sample in samples_list)
    avg_quality = 0.0
    if total:
        avg_quality = sum(sample.quality_score for sample in samples_list) / total

    lines = [
        "# Math Data Engine Dataset Card",
        "",
        f"- Date: {date.today().isoformat()}",
        f"- Total samples: {total}",
        f"- Average quality score: {avg_quality:.3f}",
        "- Difficulty distribution:",
    ]
    for level, count in sorted(difficulty_counts.items()):
        lines.append(f"  - {level}: {count}")

    if stats:
        lines.extend(
            [
                "",
                "## Snapshot Statistics",
                f"- Distinct problems: {stats.get('distinct_problems', 'n/a')}",
                f"- Average steps: {stats.get('avg_steps', 'n/a')}",
                "- Operation distribution:",
            ]
        )
        for op, count in sorted((stats.get("operation_distribution") or {}).items()):
            lines.append(f"  - {op}: {count}")
        lines.append(
            f"- Templates tracked: {(stats.get('template_diversity') or {}).get('unique', 0)}"
        )

    lines.append("")
    lines.append("Generated via `mathde make-dataset`.")
    return "\n".join(lines)


def write_dataset_card(path: Union[str, Path], samples: Iterable[Sample], stats: Optional[dict] = None) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_dataset_card(list(samples), stats=stats))


def render_dataset_card_from_stats(stats: dict) -> str:
    lines = [
        "# Math Data Engine Dataset Card",
        "",
        f"- Date: {date.today().isoformat()}",
        f"- Total samples: {stats.get('total_samples', 'n/a')}",
        f"- Distinct problems: {stats.get('distinct_problems', 'n/a')}",
        f"- Average steps: {stats.get('avg_steps', 'n/a')}",
        "- Difficulty distribution:",
    ]
    for level, count in sorted((stats.get("difficulty_distribution") or {}).items()):
        lines.append(f"  - {level}: {count}")
    lines.append("- Operation distribution:")
    for op, count in sorted((stats.get("operation_distribution") or {}).items()):
        lines.append(f"  - {op}: {count}")
    lines.append(
        f"- Templates tracked: {(stats.get('template_diversity') or {}).get('unique', 0)}"
    )
    lines.append("")
    lines.append("Generated via `mathde make-dataset`.")
    return "\n".join(lines)


def write_dataset_card_from_stats(path: Union[str, Path], stats: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_dataset_card_from_stats(stats))


def write_card_with_stats(path: Union[str, Path], stats: dict, manifest: DatasetManifest) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Math Data Engine Dataset Card",
        "",
        f"- Dataset id: {manifest.dataset_id}",
        f"- Version: {manifest.version}",
        f"- Date: {date.today().isoformat()}",
        f"- Total samples: {manifest.n_samples}",
        f"- Distinct problems: {stats.get('distinct_problems', 'n/a')}",
        f"- Average steps: {stats.get('avg_steps', 'n/a')}",
        "- Difficulty distribution:",
    ]
    for level, count in sorted((stats.get("difficulty_distribution") or {}).items()):
        lines.append(f"  - {level}: {count}")
    lines.append("- Operation distribution:")
    for op, count in sorted((stats.get("operation_distribution") or {}).items()):
        lines.append(f"  - {op}: {count}")
    lines.append(
        f"- Templates tracked: {(stats.get('template_diversity') or {}).get('unique', 0)}"
    )
    lines.append(f"- Source campaigns: {', '.join(manifest.source_campaigns) if manifest.source_campaigns else 'n/a'}")
    lines.append(f"- Config hash: {manifest.config_hash or 'n/a'}")
    lines.append("")
    lines.append("Generated via `mathde run-pipeline`.")
    target.write_text("\n".join(lines))
