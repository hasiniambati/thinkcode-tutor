"""Gemini access via the ``google-genai`` SDK, plus validated structured output.

``GeminiBackend`` owns transport concerns (API key, retries with backoff,
model fallback). ``StructuredLLM`` turns raw JSON text into validated schema
objects and retries once when the model returns malformed or invalid JSON.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Mapping, Optional, Protocol, TypeVar

from .schemas import SchemaError, parse_json_object

logger = logging.getLogger("thinkcode.llm")

DEFAULT_MODEL = "models/gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODEL = "models/gemini-2.5-flash-lite"
RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}

T = TypeVar("T")


class LLMError(Exception):
    """Any failure to obtain a usable model reply (callers fall back offline)."""


class LLMBackend(Protocol):
    available: bool

    def generate_text(self, system: str, prompt: str, temperature: float = 0.4) -> str: ...


class GeminiBackend:
    """Calls Gemini with ``GEMINI_API_KEY`` and returns raw JSON text."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        max_retries: int = 3,
        timeout_s: float = 45.0,
    ) -> None:
        self.api_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        primary = (model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL).strip()
        fallback = (
            fallback_model
            if fallback_model is not None
            else os.environ.get("GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL)
        ).strip()
        self.models = [primary] + ([fallback] if fallback and fallback != primary else [])
        self.max_retries = max(1, max_retries)
        self.timeout_s = timeout_s
        self.init_error: Optional[str] = None
        self._client: Any = None
        self._types: Any = None
        if not self.api_key:
            self.init_error = "GEMINI_API_KEY is not set"
            return
        try:
            from google import genai  # imported lazily so the app runs without the SDK
            from google.genai import types

            self._types = types
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
            )
        except Exception as exc:  # SDK missing or misconfigured
            self.init_error = f"Gemini SDK unavailable: {type(exc).__name__}: {exc}"
            self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None

    @property
    def model_name(self) -> str:
        return self.models[0]

    @staticmethod
    def _retryable(exc: Exception) -> bool:
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if isinstance(code, int):
            return code in RETRYABLE_CODES
        name = type(exc).__name__.lower()
        return any(token in name for token in ("timeout", "connect", "unavailable", "ratelimit"))

    def generate_text(self, system: str, prompt: str, temperature: float = 0.4) -> str:
        if not self.available:
            raise LLMError(self.init_error or "Gemini is not configured")
        last_error: Optional[Exception] = None
        for model in self.models:
            for attempt in range(self.max_retries):
                try:
                    response = self._client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=self._types.GenerateContentConfig(
                            system_instruction=system,
                            temperature=temperature,
                            response_mime_type="application/json",
                            max_output_tokens=2048,
                        ),
                    )
                    text = getattr(response, "text", None)
                    if not text or not text.strip():
                        raise LLMError("the model returned an empty reply (possibly blocked)")
                    return text
                except LLMError as exc:
                    last_error = exc
                    break  # an empty/blocked reply will not improve by retrying the same model
                except Exception as exc:
                    last_error = exc
                    logger.warning("Gemini call failed (%s, attempt %d): %s", model, attempt + 1, exc)
                    if self._retryable(exc) and attempt < self.max_retries - 1:
                        time.sleep(min(2 ** attempt, 8))
                        continue
                    break  # non-retryable or out of attempts: try the next model
        raise LLMError(f"Gemini request failed: {type(last_error).__name__}: {last_error}")


class StructuredLLM:
    """Parses and validates model output; one repair attempt on bad structure."""

    def __init__(self, backend: LLMBackend) -> None:
        self.backend = backend

    @property
    def available(self) -> bool:
        return bool(getattr(self.backend, "available", False))

    @property
    def model_name(self) -> str:
        return getattr(self.backend, "model_name", "custom")

    @property
    def init_error(self) -> Optional[str]:
        return getattr(self.backend, "init_error", None)

    def ask(
        self,
        parser: Callable[[Mapping[str, Any]], T],
        system: str,
        prompt: str,
        *,
        temperature: float = 0.4,
        repair_attempts: int = 1,
    ) -> T:
        feedback: Optional[str] = None
        for _ in range(repair_attempts + 1):
            full_prompt = prompt
            if feedback:
                full_prompt += (
                    f"\n\nYour previous reply was rejected because: {feedback}\n"
                    "Return a corrected JSON object only."
                )
            raw = self.backend.generate_text(system, full_prompt, temperature)
            try:
                return parser(parse_json_object(raw))
            except SchemaError as exc:
                feedback = str(exc)
        raise LLMError(f"the model returned invalid structured output: {feedback}")
