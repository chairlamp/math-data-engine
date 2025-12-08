from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


def _parse_json_content(content: str) -> Dict[str, Any]:
    """Best-effort JSON parser that pulls the first JSON object from a string."""
    try:
        return json.loads(content)
    except Exception:
        pass
    start = content.find("{")
    end = content.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(content[start : end + 1])
        except Exception:
            return {}
    return {}


class LLMClient:
    """Interface for LLM-backed generation or verification."""

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        top_p: float = 1.0,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.system_prompt = system_prompt
        self.kwargs = kwargs

    def generate_json(self, prompt: str, schema_hint: Optional[dict] = None, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError("LLMClient.generate_json must be implemented by subclasses")

    def generate_batch(self, prompts: List[str], **kwargs: Any) -> List[Dict[str, Any]]:
        return [self.generate_json(prompt, **kwargs) for prompt in prompts]


class OpenAIClient(LLMClient):
    """OpenAI chat completion client returning structured JSON."""

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.0,
        max_tokens: int = 256,
        top_p: float = 1.0,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            system_prompt=system_prompt,
            **kwargs,
        )
        try:
            import openai  # type: ignore
        except Exception:
            openai = None
        self._openai = openai

    def _client(self):
        if self._openai is None:
            raise RuntimeError("openai package not installed; cannot call OpenAI backend")
        return self._openai.OpenAI(**self.kwargs)

    def generate_json(self, prompt: str, schema_hint: Optional[dict] = None, **kwargs: Any) -> Dict[str, Any]:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )
        client = self._client()
        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", self.temperature),
            top_p=kwargs.get("top_p", self.top_p),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
        )
        content = response.choices[0].message.content or ""  # type: ignore[attr-defined]
        parsed = _parse_json_content(content)
        if not parsed and schema_hint:
            parsed = {k: None for k in schema_hint.keys()}
        return parsed


class HFLocalClient(LLMClient):
    """Lightweight Hugging Face text-generation client for local models."""

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 256,
        top_p: float = 1.0,
        system_prompt: Optional[str] = None,
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            system_prompt=system_prompt,
            **kwargs,
        )
        self.device = device
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "transformers is required for HFLocalClient; install with `pip install -e .[train]`"
            ) from exc
        import torch  # type: ignore

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model)
        self._model = AutoModelForCausalLM.from_pretrained(model)
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self._device)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

    def generate_json(self, prompt: str, schema_hint: Optional[dict] = None, **kwargs: Any) -> Dict[str, Any]:
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)
        with self._torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=kwargs.get("max_tokens", self.max_tokens),
                do_sample=kwargs.get("temperature", self.temperature) > 0.0,
                temperature=kwargs.get("temperature", self.temperature),
                top_p=kwargs.get("top_p", self.top_p),
                pad_token_id=self._tokenizer.eos_token_id,
            )
        generated = outputs[0][inputs.input_ids.shape[1] :]
        text = self._tokenizer.decode(generated, skip_special_tokens=True)
        parsed = _parse_json_content(text)
        if not parsed and schema_hint:
            parsed = {k: None for k in schema_hint.keys()}
        return parsed
