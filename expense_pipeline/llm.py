"""Gemini REST client with rate limiting, retries and an on-disk response cache."""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import random
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import requests

log = logging.getLogger(__name__)

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when the model cannot produce a usable answer after all retries."""


class QuotaExhausted(LLMError):
    """Daily quota used up: retrying within this run cannot succeed."""


class RateLimiter:
    """Sliding-window limiter: at most `rpm` calls in any 60 second window."""

    def __init__(self, rpm: int, window: float = 60.0):
        self.rpm = max(1, rpm)
        self.window = window
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            while True:
                now = time.monotonic()
                while self._calls and now - self._calls[0] >= self.window:
                    self._calls.popleft()
                if len(self._calls) < self.rpm:
                    self._calls.append(now)
                    return
                wait = self.window - (now - self._calls[0]) + 0.05
                log.info("Rate limit budget used (%d/min), waiting %.1fs", self.rpm, wait)
                time.sleep(wait)


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        rpm: int = 12,
        max_retries: int = 6,
        timeout: float = 60.0,
        cache_dir: Path | None = None,
    ):
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set (see .env.example)")
        self.api_key = api_key
        self.model = model
        self.limiter = RateLimiter(rpm)
        self.max_retries = max_retries
        self.timeout = timeout
        self.cache_dir = cache_dir
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()

    # ------------------------------------------------------------------ public
    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        pdf_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        parts: list[dict[str, Any]] = [{"text": user_prompt}]
        if pdf_bytes:
            parts.append(
                {"inline_data": {"mime_type": "application/pdf", "data": base64.b64encode(pdf_bytes).decode()}}
            )
        body = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
                "responseSchema": schema,
            },
        }

        key = self._cache_key(body)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        result = self._call_with_retries(body)
        self._cache_put(key, result)
        return result

    # ----------------------------------------------------------------- helpers
    def _call_with_retries(self, body: dict[str, Any]) -> dict[str, Any]:
        url = API_URL.format(model=self.model)
        last_error = "unknown error"
        for attempt in range(1, self.max_retries + 1):
            self.limiter.acquire()
            try:
                resp = self.session.post(
                    url, params={"key": self.api_key}, json=body, timeout=self.timeout
                )
            except requests.RequestException as exc:  # network error, timeout
                last_error = f"network error: {exc.__class__.__name__}"
                self._sleep_backoff(attempt, last_error)
                continue

            if resp.status_code == 200:
                try:
                    return self._parse_response(resp.json())
                except (ValueError, KeyError, IndexError) as exc:
                    # Malformed / truncated JSON from the model: retry is worth it.
                    last_error = f"unparseable model output: {exc}"
                    self._sleep_backoff(attempt, last_error)
                    continue

            if resp.status_code == 429 and self._is_daily_quota(resp):
                raise QuotaExhausted("daily request quota exhausted (resets at midnight Pacific time)")

            if resp.status_code in RETRYABLE_STATUS:
                last_error = f"HTTP {resp.status_code}"
                self._sleep_backoff(attempt, last_error, self._server_retry_delay(resp))
                continue

            # 400/401/403/404: retrying will not help.
            raise LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")

        raise LLMError(f"giving up after {self.max_retries} attempts ({last_error})")

    @staticmethod
    def _parse_response(payload: dict[str, Any]) -> dict[str, Any]:
        candidate = payload["candidates"][0]
        text = "".join(p.get("text", "") for p in candidate["content"]["parts"])
        return json.loads(text)

    @staticmethod
    def _is_daily_quota(resp: requests.Response) -> bool:
        """Per-day quota violations name a *PerDay* quota id; per-minute ones are retryable."""
        return bool(re.search(r"PerDay", resp.text))

    @staticmethod
    def _server_retry_delay(resp: requests.Response) -> float | None:
        """Honour RetryInfo (e.g. "retryDelay": "17s") or Retry-After when present."""
        header = resp.headers.get("Retry-After")
        if header and header.isdigit():
            return float(header)
        match = re.search(r'"retryDelay"\s*:\s*"([\d.]+)s"', resp.text)
        return float(match.group(1)) if match else None

    @staticmethod
    def _sleep_backoff(attempt: int, reason: str, server_delay: float | None = None) -> None:
        delay = server_delay if server_delay is not None else min(60.0, 2.0 ** attempt)
        delay += random.uniform(0, 1.0)
        log.warning("Temporary failure (%s), attempt %d, retrying in %.1fs", reason, attempt, delay)
        time.sleep(delay)

    def _cache_key(self, body: dict[str, Any]) -> str:
        raw = json.dumps({"model": self.model, "body": body}, sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        if not self.cache_dir:
            return None
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def _cache_put(self, key: str, value: dict[str, Any]) -> None:
        if self.cache_dir:
            (self.cache_dir / f"{key}.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
