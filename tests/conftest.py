from __future__ import annotations

import socket
from collections.abc import Iterator

import pytest

from inbox_pilot.config import load_config
from inbox_pilot.models import Email


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every test runs offline: any real socket connection fails loudly."""

    def guard(*args: object, **kwargs: object) -> None:
        raise RuntimeError("network access attempted in a test")

    monkeypatch.setattr(socket.socket, "connect", guard)
    for var in (
        "GEMINI_API_KEY",
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "LEARNING_KEY",
        "INBOX_PILOT_DRY_RUN",
        "INBOX_PILOT_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    yield


@pytest.fixture
def cfg():  # type: ignore[no-untyped-def]
    return load_config()


PASS = "mx.google.com; spf=pass smtp.mailfrom=good.com; dkim=pass header.d=good.com; dmarc=pass"


def make_email(**kw: object) -> Email:
    base: dict[str, object] = {
        "id": "m1",
        "thread_id": "t1",
        "sender": "Alice <alice@good.com>",
        "subject": "Hello",
        "body_text": "Hi there",
        "headers": {"authentication-results": PASS},
    }
    base.update(kw)
    return Email(**base)  # type: ignore[arg-type]
