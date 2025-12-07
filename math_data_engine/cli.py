from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console

from math_data_engine import __version__
from math_data_engine.export import compute_stats, read_jsonl, write_jsonl
from math_data_engine.export.dataset_card import write_dataset_card
from math_data_engine.filters import run_filters
from math_data_engine.filters.leakage import check_against_corpus
from math_data_engine.filters.syntax import validate_schema
from math_data_engine.generator import generate_from_config
from math_data_engine.types import sample_to_dict

console = Console()
app = typer.Typer(add_completion=False, help="Math Data Engine CLI.")


@app.command()
def hello() -> None:
    """Print a simple greeting."""
    console.print(f"mathde v{__version__} ready.")


@app.command()
def gen(
    config: Path = typer.Option(..., "--config", "-c", exists=True, help="YAML config for generation."),
    out: Path = typer.Option(..., "--out", "-o", help="Output JSONL file."),
) -> None:
    samples = generate_from_config(config)
    write_jsonl(out, [sample_to_dict(sample) for sample in samples])
    console.print(f"Wrote {len(samples)} samples to {out}")


@app.command()
def filter(
    inp: Path = typer.Option(..., "--inp", "-i", exists=True, help="Input JSONL file."),
    out: Path = typer.Option(..., "--out", "-o", help="Output JSONL file."),
    dedup_threshold: float = typer.Option(0.92, help="Token-set similarity threshold for deduplication."),
    dedup_against: List[Path] = typer.Option(
        [],
        "--dedup-against",
        "-da",
        exists=True,
        help="Drop items that are similar to these eval JSONL files.",
    ),
    dedup_against_threshold: float = typer.Option(
        0.95, help="Similarity threshold for dropping against eval corpora."
    ),
) -> None:
    raw_records = read_jsonl(inp)
    eval_problems: List[str] = []
    if dedup_against:
        for path in dedup_against:
            eval_problems.extend([r.get("problem", "") for r in read_jsonl(path)])

    filtered = run_filters(
        raw_records,
        dedup_threshold=dedup_threshold,
        dedup_against=eval_problems,
        dedup_against_threshold=dedup_against_threshold,
    )
    write_jsonl(out, [sample_to_dict(sample) for sample in filtered])
    console.print(f"Filtered {len(filtered)} of {len(raw_records)} records into {out}")


@app.command("make-dataset")
def make_dataset(
    campaigns: List[Path] = typer.Option(
        ..., "--campaigns", "-c", exists=True, help="Cleaned campaign JSONL files."
    ),
    out: Path = typer.Option(..., "--out", "-o", help="Merged dataset JSONL file."),
    source_tag: Optional[str] = typer.Option(None, "--source-tag", help="Override source_tag for all samples."),
    write_card: bool = typer.Option(True, help="Write a dataset card alongside the dataset."),
) -> None:
    merged = []
    for path in campaigns:
        for record in read_jsonl(path):
            sample = validate_schema(record)
            if sample is None:
                continue
            if source_tag:
                sample.source_tag = source_tag
            merged.append(sample)

    merged_dicts = [sample_to_dict(sample) for sample in merged]
    write_jsonl(out, merged_dicts)
    console.print(f"Merged {len(merged)} samples into {out}")

    if write_card:
        card_path = out.with_suffix(".md")
        stats = compute_stats(merged_dicts)
        write_dataset_card(card_path, merged, stats=stats)
        console.print(f"Dataset card written to {card_path}")


@app.command("stats")
def stats_cmd(
    inp: Path = typer.Option(..., "--in", "-i", exists=True, help="Dataset JSONL to profile."),
    out: Path = typer.Option(Path("outputs/stats.json"), "--out", "-o", help="Where to write the stats JSON."),
) -> None:
    records = read_jsonl(inp)
    stats = compute_stats(records)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2))
    console.print(f"Stats written to {out}")


@app.command("leak-check")
def leak_check(
    train: List[Path] = typer.Option(
        ..., "--train", "-t", exists=True, help="One or more training JSONL files."
    ),
    eval_paths: List[Path] = typer.Option(
        ..., "--eval", "-e", exists=True, help="One or more eval JSONL files to compare against."
    ),
    out: Path = typer.Option(
        Path("outputs/leakage/report.json"), "--out", "-o", help="Leakage report JSON."
    ),
    fuzzy_thresholds: List[float] = typer.Option(
        [0.9, 0.95], "--fuzzy", help="Fuzzy thresholds for similarity (0-1)."
    ),
) -> None:
    train_records = []
    for path in train:
        train_records.extend(read_jsonl(path))
    eval_sets = [read_jsonl(path) for path in eval_paths]
    report = check_against_corpus(
        train=train_records,
        evals=eval_sets,
        thresholds={"fuzzy": list(fuzzy_thresholds)},
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    console.print(f"Leakage report written to {out}")


@app.command("eval")
def eval_cmd(
    model: str = typer.Option(..., "--model", "-m", help="Model name or checkpoint."),
    dataset: str = typer.Option("gsm8k_like", "--dataset", "-d", help="Dataset alias."),
    config: Path = typer.Option(Path("configs/eval_gsm8k.yaml"), "--config", "-c", help="Evaluation config."),
    out: Path = typer.Option(Path("outputs/eval/baseline.json"), "--out", "-o", help="Where to write the eval report."),
) -> None:
    from math_data_engine.eval.evaluate_gsm8k import evaluate

    results = evaluate(model=model, dataset_config=config, dataset=dataset, output_path=out)  # type: ignore[arg-type]
    console.print(f"Eval finished. Report at {out}")


@app.command("train")
def train_cmd(
    model: str = typer.Option(..., "--model", "-m", help="Base model name."),
    data: Path = typer.Option(..., "--data", "-d", exists=True, help="Training data JSONL."),
    out: Path = typer.Option(Path("outputs/lora"), "--out", "-o", help="Output checkpoint directory."),
    config: Path = typer.Option(Path("configs/train_lora.yaml"), "--config", "-c", help="Training config path."),
) -> None:
    from math_data_engine.eval.train_lora import train

    results = train(model=model, data_path=data, output_dir=out, config=config)  # type: ignore[arg-type]
    console.print(f"Train stub finished: {results}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
