from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from math_data_engine.export.to_jsonl import read_jsonl


@dataclass
class _TrainConfig:
    model_name: str
    train_path: Path
    out_dir: Path
    epochs: int = 1
    learning_rate: float = 5e-4
    per_device_train_batch_size: int = 2
    max_train_samples: Optional[int] = None
    include_cot: bool = False
    max_length: int = 256


def _build_dataset(records: List[dict], tokenizer: Any, include_cot: bool, max_length: int):
    from torch.utils.data import Dataset  # type: ignore

    class _MathDataset(Dataset):  # type: ignore
        def __init__(self, rows: List[dict]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> Dict[str, Any]:
            record = self.rows[idx]
            problem = record.get("problem", "")
            final_answer = record.get("solution_final", "")
            cot = record.get("cot_steps") or []
            cot_text = "\n".join(cot) if include_cot else ""
            text = f"{problem}\n{cot_text}\nAnswer: {final_answer}"
            tokenized = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = tokenized["input_ids"][0]
            attention_mask = tokenized["attention_mask"][0]
            return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": input_ids}

    return _MathDataset(records)


def train_lora(
    model_name: str,
    train_path: Path,
    out_dir: Path,
    params: Any,
) -> str:
    """Train a small LoRA adapter and return the checkpoint path."""
    try:
        import torch  # type: ignore
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "transformers, peft, and torch are required for training; install with `pip install -e .[train]`"
        ) from exc

    cfg = _TrainConfig(
        model_name=model_name,
        train_path=train_path,
        out_dir=out_dir,
        epochs=getattr(params, "train_epochs", 1),
        learning_rate=getattr(params, "learning_rate", 5e-4),
        per_device_train_batch_size=getattr(params, "per_device_train_batch_size", 2),
        max_train_samples=getattr(params, "max_train_samples", None),
        include_cot=getattr(params, "train_include_cot", False),
        max_length=getattr(params, "train_max_length", 256),
    )

    records = read_jsonl(cfg.train_path)
    if not records:
        raise ValueError(f"No training records found at {cfg.train_path}")
    if cfg.max_train_samples:
        records = records[: cfg.max_train_samples]

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = _build_dataset(records, tokenizer, cfg.include_cot, cfg.max_length)

    base_model = AutoModelForCausalLM.from_pretrained(cfg.model_name)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
    )
    model = get_peft_model(base_model, lora_config)

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    training_args = TrainingArguments(
        output_dir=str(cfg.out_dir),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        learning_rate=cfg.learning_rate,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
    )
    trainer.train()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(cfg.out_dir)
    tokenizer.save_pretrained(cfg.out_dir)
    (cfg.out_dir / "base_model.txt").write_text(cfg.model_name)
    (cfg.out_dir / "train_config.json").write_text(
        json.dumps(dataclasses.asdict(cfg), indent=2)
    )
    return str(cfg.out_dir)
