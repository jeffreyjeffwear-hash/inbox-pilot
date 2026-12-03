"""In-memory stand-ins for Gmail and HTTP, used by demo mode and tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .models import Email


class FakeMail:
    """Behaves like GmailClient against an in-memory mailbox."""

    def __init__(self, emails: list[Email]) -> None:
        self.emails: dict[str, Email] = {e.id: e for e in emails}
        self.labels: dict[str, set[str]] = {e.id: {"INBOX", "UNREAD"} for e in emails}
        self._label_ids: dict[str, str] = {n: n for n in ("INBOX", "UNREAD", "SPAM", "TRASH")}
        self.sent: list[dict[str, str]] = []
        self.trashed: list[str] = []

    # --- MailClient protocol -------------------------------------------------
    def list_new_message_ids(self, query: str, max_results: int) -> list[str]:
        processed = self._label_ids.get("InboxPilot/Processed")
        ids = [
            mid
            for mid, lbls in self.labels.items()
            if "INBOX" in lbls and "UNREAD" in lbls and (processed is None or processed not in lbls)
        ]
        return ids[:max_results]

    def get_email(self, message_id: str) -> Email:
        return self.emails[message_id]

    def _ensure(self, name: str) -> str:
        if name not in self._label_ids:
            self._label_ids[name] = f"Label_{len(self._label_ids)}"
        return self._label_ids[name]

    def add_labels(self, message_id: str, names: list[str]) -> None:
        self.labels[message_id] |= {self._ensure(n) for n in names}

    def get_label_ids(self, message_id: str) -> set[str] | None:
        lbls = self.labels.get(message_id)
        return None if lbls is None else set(lbls)

    def label_names(self) -> dict[str, str]:
        return {v: k for k, v in self._label_ids.items()}

    def send_reply(self, email: Email, body: str) -> str:
        self.sent.append(
            {"to": email.reply_address, "subject": f"Re: {email.subject}", "body": body}
        )
        return f"sent-{len(self.sent)}"

    def send_message(self, to: str, subject: str, body: str) -> str:
        self.sent.append({"to": to, "subject": subject, "body": body})
        return f"sent-{len(self.sent)}"

    def trash(self, message_id: str) -> None:
        self.labels[message_id] = (self.labels[message_id] - {"INBOX"}) | {"TRASH"}
        self.trashed.append(message_id)

    # --- helpers to simulate the user acting in the Gmail UI ------------------
    def user_move_category(self, message_id: str, old_label: str, new_label: str) -> None:
        self.labels[message_id].discard(self._ensure(old_label))
        self.labels[message_id].add(self._ensure(new_label))

    def user_mark_spam(self, message_id: str, spam: bool = True) -> None:
        if spam:
            self.labels[message_id] = (self.labels[message_id] - {"INBOX"}) | {"SPAM"}
        else:
            self.labels[message_id] = (self.labels[message_id] - {"SPAM"}) | {"INBOX"}

    def user_restore_from_trash(self, message_id: str) -> None:
        self.labels[message_id] = (self.labels[message_id] - {"TRASH"}) | {"INBOX"}


@dataclass
class FakeResponse:
    status_code: int = 200
    payload: Any = None
    headers: dict[str, str] = field(default_factory=dict)

    def json(self) -> Any:
        return self.payload


class RecordingSession:
    """A fake requests.Session that records calls and returns queued responses."""

    def __init__(self, responses: list[FakeResponse] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._responses = list(responses or [])

    def _next(self, method: str, url: str, kwargs: dict[str, Any]) -> FakeResponse:
        self.calls.append({"method": method, "url": url, **kwargs})
        return self._responses.pop(0) if self._responses else FakeResponse(200, {})

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        return self._next("POST", url, kwargs)

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        return self._next("GET", url, kwargs)

    def put(self, url: str, **kwargs: Any) -> FakeResponse:
        return self._next("PUT", url, kwargs)

    def patch(self, url: str, **kwargs: Any) -> FakeResponse:
        return self._next("PATCH", url, kwargs)
