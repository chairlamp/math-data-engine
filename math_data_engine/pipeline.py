from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from math_data_engine.export import (
    compute_stats,
    create_manifest,
    write_card_with_stats,
    write_jsonl,
    write_manifest,
)
from math_data_engine.filters.pipeline import run_filters as run_filters_pipeline
from math_data_engine.generator import run_generation as run_generation_backend
from math_data_engine.scoring.pipeline import run_scoring as run_scoring_pipeline
from math_data_engine.eval.evaluate_gsm8k import evaluate as eval_gsm8k
from math_data_engine.eval.train_lora import train_lora


@dataclass
class GenerationParams:
    """Configuration for generation backends."""

    backend: str = "templater"
    num_samples: int = 10
    min_steps: int = 2
    max_steps: int = 4
    start_range: List[float] = field(default_factory=lambda: [6, 24])
    step_range: List[float] = field(default_factory=lambda: [2, 9])
    allow_decimals: bool = False
    decimal_places: int = 0
    allow_negative: bool = False
    enforce_integer_division: bool = True
    operations: Optional[List[str]] = None
    template_ids: Optional[List[str]] = None
    names: Optional[List[str]] = None
    items: Optional[List[str]] = None
    settings: Optional[List[str]] = None
    source_tag: str = "templater"
    difficulty: str = "easy"
    seed: Optional[int] = None
    context_category: str = "generic"
    prompt_template: Optional[str] = None
    llm_backend: str = "openai"
    llm_model: str = "gpt-3.5-turbo"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 256
    llm_top_p: float = 1.0
    llm_device: Optional[str] = None
    llm_client_kwargs: Dict[str, Any] = field(default_factory=dict)
    system_prompt: Optional[str] = None
    plus_verbs: Optional[List[str]] = None
    minus_verbs: Optional[List[str]] = None
    times_verbs: Optional[List[str]] = None
    divide_verbs: Optional[List[str]] = None


@dataclass
class FilterParams:
    """Configurable filter pipeline options."""

    enable_consistency: bool = True
    require_consistency: bool = True
    enable_llm_verifier: bool = False
    require_llm_verification: bool = False
    dedup_threshold: float = 0.92
    dedup_against_threshold: float = 0.95
    dedup_against_problems: List[str] = field(default_factory=list)
    leakage_eval_paths: List[str] = field(default_factory=list)
    min_problem_chars: int = 0
    max_problem_chars: int = 0
    min_steps: int = 0
    llm_backend: str = "openai"
    llm_model: str = "gpt-3.5-turbo"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 128
    llm_top_p: float = 1.0
    llm_device: Optional[str] = None
    llm_client_kwargs: Dict[str, Any] = field(default_factory=dict)
    system_prompt: Optional[str] = None


@dataclass
class ScoringParams:
    """Difficulty and quality scoring configuration."""

    easy_max_steps: int = 2
    medium_max_steps: int = 3
    include_division_boost: bool = True
    override_difficulty: bool = False
    use_llm_quality: bool = False
    heuristic_weight: float = 0.7
    llm_weight: float = 0.3
    quality_floor: float = 0.0
    quality_cap: float = 1.0
    llm_backend: str = "openai"
    llm_model: str = "gpt-3.5-turbo"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 64
    llm_top_p: float = 1.0
    llm_device: Optional[str] = None
    llm_client_kwargs: Dict[str, Any] = field(default_factory=dict)
    system_prompt: Optional[str] = None
    system_prompt: Optional[str] = None


@dataclass
class ExportParams:
    """Where to write dataset artifacts."""

    dataset_id: str = "mathde"
    version: str = "v1"
    out_path: Path = Path("data/processed/math-data-engine-v1.jsonl")
    stats_path: Path = Path("outputs/stats.json")
    manifest_path: Optional[Path] = None
    card_path: Optional[Path] = None
    source_campaigns: List[str] = field(default_factory=list)
    config_hash: Optional[str] = None
    write_card: bool = True
    write_manifest: bool = True


@dataclass
class EvalParams:
    """Evaluation configuration for baseline or finetuned runs."""

    mode: str = "baseline"  # baseline | finetuned
    model: str = ""
    dataset: str = "gsm8k_like"
    eval_config: Path = Path("configs/eval_gsm8k.yaml")
    eval_output: Path = Path("outputs/eval/baseline.json")
    train_path: Optional[Path] = None
    lora_out: Path = Path("outputs/lora")
    train_epochs: int = 1
    learning_rate: float = 5e-4
    per_device_train_batch_size: int = 2
    max_train_samples: Optional[int] = None
    train_include_cot: bool = False
    train_max_length: int = 256


def _hash_config(raw: dict) -> str:
    serialized = json.dumps(raw, sort_keys=True).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _coerce_path(val: Any) -> Path:
    if isinstance(val, Path):
        return val
    return Path(val)


class DataEnginePipeline:
    """Composable pipeline for generation -> filter -> scoring -> export -> eval."""

    def __init__(
        self,
        generation: GenerationParams,
        filters: FilterParams,
        scoring: ScoringParams,
        export: ExportParams,
        eval_params: Optional[EvalParams] = None,
        config_hash: Optional[str] = None,
    ) -> None:
        self.generation_params = generation
        self.filter_params = filters
        self.scoring_params = scoring
        self.export_params = export
        self.eval_params = eval_params
        self.config_hash = config_hash

    @classmethod
    def from_yaml(cls, config_path: Path) -> "DataEnginePipeline":
        cfg = yaml.safe_load(Path(config_path).read_text()) or {}

        gen_cfg = cfg.get("generation", {}) or {}
        filt_cfg = cfg.get("filter", {}) or {}
        scoring_cfg = cfg.get("scoring", {}) or {}
        export_cfg = cfg.get("export", {}) or {}
        eval_cfg = cfg.get("eval", {}) or {}

        generation = GenerationParams(**gen_cfg)
        filters = FilterParams(**filt_cfg)
        scoring = ScoringParams(**scoring_cfg)

        if "out_path" in export_cfg:
            export_cfg["out_path"] = _coerce_path(export_cfg["out_path"])
        if "stats_path" in export_cfg:
            export_cfg["stats_path"] = _coerce_path(export_cfg["stats_path"])
        if export_cfg.get("manifest_path"):
            export_cfg["manifest_path"] = _coerce_path(export_cfg["manifest_path"])
        if export_cfg.get("card_path"):
            export_cfg["card_path"] = _coerce_path(export_cfg["card_path"])
        export = ExportParams(**export_cfg)

        eval_params = None
        if eval_cfg:
            if eval_cfg.get("eval_config"):
                eval_cfg["eval_config"] = _coerce_path(eval_cfg["eval_config"])
            if eval_cfg.get("eval_output"):
                eval_cfg["eval_output"] = _coerce_path(eval_cfg["eval_output"])
            if eval_cfg.get("train_path"):
                eval_cfg["train_path"] = _coerce_path(eval_cfg["train_path"])
            if eval_cfg.get("lora_out"):
                eval_cfg["lora_out"] = _coerce_path(eval_cfg["lora_out"])
            eval_params = EvalParams(**eval_cfg)

        return cls(
            generation=generation,
            filters=filters,
            scoring=scoring,
            export=export,
            eval_params=eval_params,
            config_hash=_hash_config(cfg),
        )

    def run_generation(self) -> List[dict]:
        return run_generation_backend(self.generation_params)

    def run_filter(self, records: List[dict]) -> List[dict]:
        return run_filters_pipeline(records, self.filter_params)

    def run_scoring(self, records: List[dict]) -> List[dict]:
        return run_scoring_pipeline(records, self.scoring_params)

    def run_export(self, records: List[dict]) -> Dict[str, Any]:
        out_path = self.export_params.out_path
        stats_path = self.export_params.stats_path or out_path.with_suffix(".stats.json")
        manifest_path = self.export_params.manifest_path or out_path.with_suffix(".manifest.json")
        card_path = self.export_params.card_path or out_path.with_suffix(".md")

        write_jsonl(out_path, records)
        stats = compute_stats(records)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats, indent=2))

        manifest = create_manifest(records, self.export_params)
        manifest.config_hash = self.config_hash or self.export_params.config_hash
        manifest.stats_path = str(stats_path)

        if self.export_params.write_manifest:
            write_manifest(manifest_path, manifest)
        if self.export_params.write_card:
            write_card_with_stats(card_path, stats=stats, manifest=manifest)
        return {"stats": stats, "manifest_path": str(manifest_path), "card_path": str(card_path)}

    def run_eval(self) -> Dict[str, Any]:
        if self.eval_params is None:
            return {}
        params = self.eval_params
        if params.mode == "baseline":
            return eval_gsm8k(
                model=params.model,
                dataset=params.dataset,
                dataset_config=params.eval_config,
                output_path=params.eval_output,
            )

        if params.mode == "finetuned":
            train_path = params.train_path or self.export_params.out_path
            ckpt = train_lora(
                model_name=params.model,
                train_path=train_path,
                out_dir=params.lora_out,
                params=params,
            )
            return eval_gsm8k(
                model=ckpt,
                dataset=params.dataset,
                dataset_config=params.eval_config,
                output_path=params.eval_output,
            )
        raise ValueError(f"Unsupported eval mode: {params.mode}")
