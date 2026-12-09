"""Уніфікований OpenAI-сумісний клієнт LLM, хешування промптів та статистика затримок."""

from __future__ import annotations

import hashlib
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

DEFAULT_LLM_BASE_URL = "http://localhost:11434/v1"
DEFAULT_LLM_MODEL = "gemma4:12b"
DEFAULT_LLM_API_KEY = "ollama"
DEFAULT_REASONING_EFFORT = "none"


@dataclass(frozen=True)
class LLMResponse:
    """Результат одного виклику LLM із даними про токени та затримку."""

    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float


def load_env_defaults(project_root: Path) -> None:
    """Підвантажує змінні з .env у os.environ, не перезаписуючи вже задані."""
    dotenv_path = project_root / ".env"
    if not dotenv_path.exists():
        return
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def load_prompt(prompt_path: Path) -> tuple[str, str]:
    """Читає шаблон промпту з файлу та повертає (текст, SHA-256 хеш)."""
    raw_bytes = prompt_path.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    return raw_bytes.decode("utf-8"), sha256_hex


class LLMClient:
    """Обгортка над OpenAI SDK для локальної Ollama / vLLM або зовнішнього API."""

    def __init__(
        self,
        project_root: Path,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        load_env_defaults(project_root)
        self.base_url = base_url or os.environ.get("LLM_BASE_URL", DEFAULT_LLM_BASE_URL)
        self.model = model or os.environ.get("LLM_MODEL", DEFAULT_LLM_MODEL)
        self.api_key = api_key or os.environ.get("LLM_API_KEY", DEFAULT_LLM_API_KEY)
        if reasoning_effort is None:
            self.reasoning_effort = os.environ.get("LLM_REASONING_EFFORT", DEFAULT_REASONING_EFFORT)
        else:
            self.reasoning_effort = reasoning_effort

        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def warmup(self) -> float:
        """Прогріває завантаження ваг моделі в пам'ять іншим коротким промптом.
        Дозволяє відокремити разове завантаження ваг із диска від першого
        «холодного» (некешованого в prefix cache) виклику цільового промпту.
        """
        resp = self.complete(
            user_prompt="Reply with OK.",
            temperature=0.0,
            max_tokens=4,
        )
        return resp.latency_ms

    def complete(
        self,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 16,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """Виконує запит до /v1/chat/completions та повертає токени і затримку."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort

        t0 = time.perf_counter()
        completion = self._client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        content = (completion.choices[0].message.content or "").strip()
        usage = completion.usage
        prompt_tokens = int(usage.prompt_tokens) if usage and usage.prompt_tokens else 0
        completion_tokens = int(usage.completion_tokens) if usage and usage.completion_tokens else 0
        total_tokens = (
            int(usage.total_tokens)
            if usage and usage.total_tokens
            else prompt_tokens + completion_tokens
        )
        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
        )


def parse_category(raw_output: str, valid_categories: list[str]) -> tuple[str, bool]:
    """Витягує валідну назву категорії з відповіді LLM.
    Повертає (категорія_або_INVALID, чи_знайдено_валідний_збіг).
    """
    cleaned = raw_output.strip().upper()
    if not cleaned:
        return "INVALID", False

    first_line = cleaned.splitlines()[0].strip(" `*\"'.:,;-")
    valid_set = set(valid_categories)
    if first_line in valid_set:
        return first_line, True

    # Спроба знайти точну назву категорії всередині тексту (від найдовших до коротших)
    for cat in sorted(valid_categories, key=len, reverse=True):
        pattern = rf"(?<![A-Z0-9]){re.escape(cat)}(?![A-Z0-9])"
        if re.search(pattern, cleaned):
            return cat, True

    return "INVALID", False


def summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:
    """Обчислює p50, p95, середню затримку та сумарний час у секундах."""
    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "latency_mean_ms": round(float(arr.mean()), 2),
        "latency_cold_ms": round(float(arr[0]), 2),
        "compute_time_total_s": round(float(arr.sum() / 1000.0), 3),
    }
