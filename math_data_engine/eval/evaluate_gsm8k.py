from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from math_data_engine.eval.metrics import accuracy, banded_accuracy
from math_data_engine.eval.normalize import normalize_numeric
from math_data_engine.export.to_jsonl import read_jsonl

NUMERIC_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _load_config(path: Path) -> Dict[str, Any]:
    with Path(path).open("r") as fp:
        return yaml.safe_load(fp) or {}


def _build_prompt(problem: str, prompt_style: str) -> str:
    if prompt_style == "cot":
        return f"{problem}\nLet's reason step by step.\nAnswer:"
    return f"{problem}\nAnswer:"


def _extract_numeric_text(text: str) -> str:
    cleaned = text.replace(",", "")
    matches = NUMERIC_RE.findall(cleaned)
    if matches:
        return matches[-1]
    return cleaned.strip()


def _load_model(model_name: str):
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "transformers (and torch) are required for evaluation; install with `pip install -e .[train]`"
        ) from exc

    adapter_path: Optional[Path] = None
    base_model_name = model_name
    model_path = Path(model_name)
    if model_path.exists() and model_path.is_dir():
        base_file = model_path / "base_model.txt"
        if base_file.exists():
            base_model_name = base_file.read_text().strip()
            adapter_path = model_path

    tokenizer_name = adapter_path if adapter_path else base_model_name
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModelForCausalLM.from_pretrained(base_model_name)
    if adapter_path:
        try:
            from peft import PeftModel  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "peft is required to load LoRA adapters; install with `pip install -e .[train]`"
            ) from exc
        model = PeftModel.from_pretrained(model, adapter_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer, device, torch


def evaluate(model: str, dataset_config: Path, **kwargs: Any) -> Dict[str, Any]:
    """Evaluate a model on a GSM8K-like dataset."""
    cfg = _load_config(dataset_config)
    dataset_path = Path(cfg.get("dataset_path", "data/eval/gsm8k_like.jsonl"))
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Eval dataset not found at {dataset_path}. Provide a GSM8K-like JSONL with fields: id, problem, answer, difficulty."
        )

    eval_records = read_jsonl(dataset_path)
    if not eval_records:
        raise ValueError(f"No records found in {dataset_path}")

    subset_size = cfg.get("sample_size") or cfg.get("subset_size")
    seed = cfg.get("seed", 123)
    prompt_style = cfg.get("prompt_style", "direct")
    max_new_tokens = int(cfg.get("max_new_tokens", 64))
    temperature = float(cfg.get("temperature", 0.0))
    top_p = float(cfg.get("top_p", 1.0))
    output_path = kwargs.get("output_path")
    dataset_alias = kwargs.get("dataset", "gsm8k_like")

    if subset_size:
        rng = random.Random(seed)
        rng.shuffle(eval_records)
        eval_records = eval_records[: int(subset_size)]

    model_obj, tokenizer, device, torch = _load_model(model)

    predictions = []
    golds = []
    banded_records = []

    for record in eval_records:
        problem = record.get("problem", "")
        gold_answer = normalize_numeric(record.get("answer", ""))
        prompt = _build_prompt(problem, prompt_style)

        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():  # type: ignore[name-defined]
            outputs = model_obj.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = outputs[0][inputs.input_ids.shape[1] :]
        pred_text = tokenizer.decode(generated, skip_special_tokens=True)
        pred_numeric = normalize_numeric(_extract_numeric_text(pred_text))

        predictions.append(pred_numeric)
        golds.append(gold_answer)
        banded_records.append(
            {
                "difficulty": record.get("difficulty", "unknown"),
                "gold": gold_answer,
                "pred": pred_numeric,
                "id": record.get("id"),
            }
        )

    overall_acc = accuracy(golds, predictions)
    banded = banded_accuracy(banded_records)

    report = {
        "model": model,
        "dataset": dataset_alias,
        "config": {
            "dataset_path": str(dataset_path),
            "prompt_style": prompt_style,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "sample_size": subset_size or len(eval_records),
        },
        "metrics": {
            "accuracy": overall_acc,
            "banded_accuracy": banded,
        },
    }

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(report, indent=2))
    return report
