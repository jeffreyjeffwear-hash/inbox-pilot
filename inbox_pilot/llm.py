"""LLM access: OpenAI-compatible chat providers, backoff, JSON extraction, fallback chain."""

from __future__ import annotations

import json
import os
import random
import re
import time
from collections.abc import Callable
from typing import Any, Protocol

from .config import LLMConfig, ProviderConfig
from .log import get_logger

RETRY_STATUS = {429, 500, 502, 503, 504}


class LLMError(Exception):
    """Provider failed or returned unusable output."""


class RateLimitedError(LLMError):
    """Provider kept returning 429 after all retries."""


class ValidationError(LLMError):
    """LLM output did not match the expected schema."""


class ChatProvider(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class HttpSession(Protocol):
    def post(self, url: str, **kwargs: Any) -> Any: ...


def extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating ```json fences or chatter."""
    if not text or not text.strip():
        raise ValidationError("empty response")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValidationError("no JSON object found") from None
        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValidationError("invalid JSON") from exc
    if not isinstance(data, dict):
        raise ValidationError("JSON is not an object")
    return data


class OpenAICompatibleProvider:
    """POST {base_url}/chat/completions with retries and a per-call throttle."""

    def __init__(
        self,
        cfg: ProviderConfig,
        api_key: str,
        llm_cfg: LLMConfig,
        session: HttpSession | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if session is None:
            import requests

            session = requests.Session()
        self.name = cfg.name
        self._cfg = cfg
        self._key = api_key
        self._llm = llm_cfg
        self._session = session
        self._sleep = sleep
        self._last_call = 0.0

    def _throttle(self) -> None:
        wait = self._llm.min_interval_seconds - (time.monotonic() - self._last_call)
        if wait > 0:
            self._sleep(wait)
        self._last_call = time.monotonic()

    def complete(self, system: str, user: str) -> str:
        payload: dict[str, Any] = {
            "model": self._cfg.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self._llm.temperature,
            **self._cfg.extra,
        }
        if self._cfg.json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        url = f"{self._cfg.base_url}/chat/completions"
        last_status = 0
        for attempt in range(self._llm.max_retries + 1):
            self._throttle()
            retry_after: float | None = None
            try:
                resp = self._session.post(
                    url, json=payload, headers=headers, timeout=self._llm.timeout_seconds
                )
            except Exception as exc:  # network error: retry like a 5xx
                last_status = -1
                get_logger().warning("llm %s network error %s", self.name, type(exc).__name__)
            else:
                last_status = int(resp.status_code)
                if last_status == 200:
                    try:
                        return str(resp.json()["choices"][0]["message"]["content"] or "")
                    except (KeyError, IndexError, TypeError, ValueError) as exc:
                        raise LLMError("malformed provider response") from exc
                if last_status not in RETRY_STATUS:
                    raise LLMError(f"provider {self.name} returned HTTP {last_status}")
                retry_after = _retry_after(resp)
            if attempt == self._llm.max_retries:
                break
            delay = retry_after if retry_after else float(2**attempt)
            delay = min(60.0, delay) + random.uniform(0, 0.5)
            get_logger().info("llm %s status=%s retry in %.1fs", self.name, last_status, delay)
            self._sleep(delay)
        if last_status == 429:
            raise RateLimitedError(f"provider {self.name} rate limited")
        raise LLMError(f"provider {self.name} failed (last status {last_status})")


def _retry_after(resp: Any) -> float | None:
    try:
        value = resp.headers.get("Retry-After")
        return float(value) if value is not None else None
    except (AttributeError, TypeError, ValueError):
        return None


class LLMRouter:
    """Try providers in order. Validate JSON; one repair attempt per provider."""

    def __init__(self, providers: list[ChatProvider]) -> None:
        if not providers:
            raise LLMError("no LLM provider configured")
        self.providers = providers

    @property
    def name(self) -> str:
        return "+".join(p.name for p in self.providers)

    def complete_json(
        self, system: str, user: str, validate: Callable[[dict[str, Any]], Any]
    ) -> Any:
        rate_limited = 0
        for provider in self.providers:
            prompt = user
            for _attempt in range(2):
                try:
                    return validate(extract_json(provider.complete(system, prompt)))
                except ValidationError as exc:
                    get_logger().info("llm %s invalid JSON, repairing", provider.name)
                    prompt = (
                        f"{user}\n\nYour previous answer was rejected ({exc}). "
                        "Reply with ONLY one valid JSON object matching the schema."
                    )
                except RateLimitedError:
                    rate_limited += 1
                    break
                except LLMError:
                    get_logger().info("llm %s failed, trying next provider", provider.name)
                    break
        if rate_limited == len(self.providers):
            raise RateLimitedError("all providers rate limited")
        raise LLMError("all providers failed")


def build_router(cfg: LLMConfig, allow_fake: bool = False) -> LLMRouter:
    providers: list[ChatProvider] = []
    for p in cfg.providers:
        key = os.environ.get(p.api_key_env, "") if p.api_key_env else ""
        if key and p.base_url and p.model:
            providers.append(OpenAICompatibleProvider(p, key, cfg))
    if not providers and allow_fake:
        from .fake_llm import FakeLLM

        providers.append(FakeLLM())
    return LLMRouter(providers)
