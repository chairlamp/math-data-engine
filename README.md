# Math Data Engine
Lightweight pipeline for generating, cleaning, and packaging arithmetic word-problem data without requiring an external LLM for the MVP.

## Quickstart (end-to-end)
1) `python -m venv .venv && source .venv/bin/activate`
2) `pip install -e .[openai,train]`  (or `pip install -e .`)
3) `mathde hello`
4) `mathde gen --config configs/gen_easy.yaml --out data/raw/easy.jsonl`
5) `mathde filter --inp data/raw/easy.jsonl --out data/processed/easy_clean.jsonl`
6) `mathde make-dataset --campaigns data/processed/easy_clean.jsonl --out data/processed/math-data-engine-v1.jsonl`
7) `mathde stats --in data/processed/math-data-engine-v1.jsonl --out outputs/stats.json`
8) `mathde leak-check --train data/processed/math-data-engine-v1.jsonl --eval data/eval/gsm8k_like.jsonl --out outputs/leakage/report.json` (requires eval set)
9) `mathde eval --model <hf_model_name> --dataset gsm8k_like --config configs/eval_gsm8k.yaml --out outputs/eval/baseline.json` (requires HF model + eval data)
10) Open `notebooks/00_report_template.ipynb` to compare baseline vs finetuned results later.

## Layout
- `configs/` generation/training YAMLs (templater by default)
- `math_data_engine/` Typer CLI, generator, filters, scoring, export, eval stubs
- `data/` raw + processed outputs (sample file kept; rest ignored)
- `notebooks/00_report_template.ipynb` reporting scaffold

## Notes
- Domain v1: easy/medium/hard arithmetic word problems (2–5 steps, +/−/×/÷) with optional decimals and template IDs for diversity tracking.
- Filtering validates schema, checks arithmetic consistency, deduplicates (including against eval corpora), and tags difficulty/quality.
- Stats + dataset card summarize difficulty, operations, steps, and template diversity; leakage checker guards against train/eval overlap.
