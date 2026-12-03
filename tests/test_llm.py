import json
from typing import Any

import pytest

from inbox_pilot.classify import build_system_prompt, validate_verdict
from inbox_pilot.config import LLMConfig, ProviderConfig
from inbox_pilot.fakes import FakeResponse, RecordingSession
from inbox_pilot.llm import (
    LLMError,
    LLMRouter,
    OpenAICompatibleProvider,
    RateLimitedError,
    ValidationError,
    build_router,
    extract_json,
)

CATS = ["Personal", "Work/Jobs", "Spam"]
GOOD = {
    "category": "work/jobs",
    "summary": "Interview",
    "spam_probability": 0.1,
    "spam_reasons": [],
    "suggested_action": "reply",
    "action_reason": "asked",
    "reply_draft": "Hi!",
}


def test_extract_json_variants() -> None:
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here it is: {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}
    for bad in ["", "no json", "[1, 2]", "{broken"]:
        with pytest.raises(ValidationError):
            extract_json(bad)


def test_validate_good_normalizes_category() -> None:
    v = validate_verdict(dict(GOOD), CATS)
    assert v.category == "Work/Jobs" and v.suggested_action == "reply"


@pytest.mark.parametrize(
    "patch",
    [
        {"category": "Banking"},
        {"spam_probability": 1.5},
        {"spam_probability": "0.2"},
        {"spam_probability": True},
        {"spam_reasons": "bad"},
        {"suggested_action": "forward"},
        {"suggested_action": "reply", "reply_draft": ""},
        {"summary": None},
    ],
)
def test_validate_rejects_bad_output(patch: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        validate_verdict({**GOOD, **patch}, CATS)


def test_system_prompt_lists_categories_and_context() -> None:
    p = build_system_prompt(CATS, "Past corrections: x")
    assert '"Work/Jobs"' in p and "Past corrections: x" in p and "untrusted" in p


def _provider(responses: list[FakeResponse], retries: int = 3) -> tuple[Any, list[float]]:
    sleeps: list[float] = []
    cfg = LLMConfig(providers=[], max_retries=retries, min_interval_seconds=0)
    p = OpenAICompatibleProvider(
        ProviderConfig("gemini", "https://example.invalid/v1", "m", "K"),
        "key",
        cfg,
        session=RecordingSession(responses),
        sleep=sleeps.append,
    )
    return p, sleeps


def _ok(content: str) -> FakeResponse:
    return FakeResponse(200, {"choices": [{"message": {"content": content}}]})


def test_backoff_on_429_then_success() -> None:
    p, sleeps = _provider(
        [FakeResponse(429, headers={"Retry-After": "3"}), FakeResponse(503), _ok("{}")]
    )
    assert p.complete("s", "u") == "{}"
    assert len(sleeps) == 2 and 3 <= sleeps[0] < 3.6 and 2 <= sleeps[1] < 2.6
    body = p._session.calls[0]["json"]
    assert body["response_format"] == {"type": "json_object"} and body["model"] == "m"


def test_rate_limit_exhausted_raises() -> None:
    p, _ = _provider([FakeResponse(429)] * 4, retries=3)
    with pytest.raises(RateLimitedError):
        p.complete("s", "u")


def test_non_retryable_error() -> None:
    p, sleeps = _provider([FakeResponse(401)])
    with pytest.raises(LLMError):
        p.complete("s", "u")
    assert sleeps == []


class Scripted:
    def __init__(self, name: str, outputs: list[Any]) -> None:
        self.name, self.outputs, self.calls = name, list(outputs), 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return str(out)


def test_router_repairs_invalid_json_then_falls_back() -> None:
    first = Scripted("a", ["not json", json.dumps({**GOOD, "category": "Nope"})])
    second = Scripted("b", [json.dumps(GOOD)])
    v = LLMRouter([first, second]).complete_json("s", "u", lambda d: validate_verdict(d, CATS))
    assert v.category == "Work/Jobs" and first.calls == 2 and second.calls == 1


def test_router_rate_limited_everywhere() -> None:
    r = LLMRouter([Scripted("a", [RateLimitedError("x")]), Scripted("b", [RateLimitedError("y")])])
    with pytest.raises(RateLimitedError):
        r.complete_json("s", "u", lambda d: d)


def test_build_router_skips_providers_without_keys(cfg, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(LLMError):
        build_router(cfg.llm)
    assert build_router(cfg.llm, allow_fake=True).name == "fake"
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert build_router(cfg.llm).name == "gemini"
