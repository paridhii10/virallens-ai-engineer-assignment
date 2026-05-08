from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol


class LLMClient(Protocol):
    def generate(self, prompt: str) -> str:
        ...


@dataclass(frozen=True)
class GeminiClient:
    api_key: str
    model: str = "gemini-2.0-flash"
    fallback_model: str = ""
    timeout_seconds: int = 30
    max_retries: int = 3

    def generate(self, prompt: str) -> str:
        models = [self.model]
        if self.fallback_model and self.fallback_model not in models:
            models.append(self.fallback_model)

        errors = []
        for model in models:
            try:
                return self._generate_with_model(prompt, model)
            except RuntimeError as exc:
                errors.append(str(exc))
        raise RuntimeError(" | ".join(errors))

    def _generate_with_model(self, prompt: str, model: str) -> str:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={self.api_key}"
        )
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "topP": 0.9,
                "maxOutputTokens": 900,
            },
        }

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                request = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    data = json.loads(response.read().decode("utf-8"))
                return _extract_text(data)
            except urllib.error.HTTPError as exc:
                error_body = _read_error_body(exc)
                last_error = RuntimeError(f"{model}: HTTP {exc.code}: {error_body}")
                if exc.code not in {429, 500, 502, 503, 504}:
                    break
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = RuntimeError(f"{model}: {exc}")
            time.sleep(min(4 * (2**attempt), 20))

        raise RuntimeError(f"Gemini generation failed: {last_error}")


@dataclass(frozen=True)
class GroqClient:
    api_key: str
    model: str = "llama-3.1-8b-instant"
    timeout_seconds: int = 30
    max_retries: int = 3

    def generate(self, prompt: str) -> str:
        url = "https://api.groq.com/openai/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a precise legal research assistant. Answer only from "
                        "the supplied context and include page-level citations."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 600,
        }

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                request = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.api_key}",
                        "User-Agent": "virallens-rag-assignment/1.0",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    data = json.loads(response.read().decode("utf-8"))
                return _extract_openai_chat_text(data)
            except urllib.error.HTTPError as exc:
                error_body = _read_error_body(exc)
                last_error = RuntimeError(f"{self.model}: HTTP {exc.code}: {error_body}")
                if exc.code not in {429, 500, 502, 503, 504}:
                    break
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = RuntimeError(f"{self.model}: {exc}")
            time.sleep(min(4 * (2**attempt), 20))

        raise RuntimeError(f"Groq generation failed: {last_error}")


def _extract_text(data: dict) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts", [])
    return "\n".join(part.get("text", "") for part in parts).strip()


def _extract_openai_chat_text(data: dict) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    return choices[0].get("message", {}).get("content", "").strip()


def _read_error_body(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        message = data.get("error", {}).get("message")
        status = data.get("error", {}).get("status")
        if message and status:
            return f"{status}: {message}"
        return message or raw[:500]
    except Exception:
        return str(exc)
