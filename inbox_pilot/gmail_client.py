"""Gmail API wrapper (google-api-python-client) behind a small MailClient protocol."""

from __future__ import annotations

import base64
import os
from email.message import EmailMessage
from typing import Any, Protocol

from .models import Email

SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]
TOKEN_URI = "https://oauth2.googleapis.com/token"


class MailClient(Protocol):
    def list_new_message_ids(self, query: str, max_results: int) -> list[str]: ...
    def get_email(self, message_id: str) -> Email: ...
    def add_labels(self, message_id: str, names: list[str]) -> None: ...
    def get_label_ids(self, message_id: str) -> set[str] | None: ...
    def label_names(self) -> dict[str, str]: ...
    def send_reply(self, email: Email, body: str) -> str: ...
    def send_message(self, to: str, subject: str, body: str) -> str: ...
    def trash(self, message_id: str) -> None: ...


class MissingCredentialsError(RuntimeError):
    pass


def require_env(*names: str) -> dict[str, str]:
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise MissingCredentialsError("missing environment variables: " + ", ".join(missing))
    return {n: os.environ[n] for n in names}


def _decode(data: str) -> str:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", "replace")


def _walk(part: dict[str, Any], out: dict[str, str]) -> None:
    mime = part.get("mimeType", "")
    data = (part.get("body") or {}).get("data")
    if data and mime == "text/plain" and "text" not in out:
        out["text"] = _decode(data)
    elif data and mime == "text/html" and "html" not in out:
        out["html"] = _decode(data)
    for child in part.get("parts") or []:
        _walk(child, out)


def parse_gmail_message(msg: dict[str, Any]) -> Email:
    payload = msg.get("payload") or {}
    headers: dict[str, str] = {}
    for h in payload.get("headers") or []:
        key = str(h.get("name", "")).lower()
        val = str(h.get("value", ""))
        headers[key] = f"{headers[key]}; {val}" if key in headers else val
    bodies: dict[str, str] = {}
    _walk(payload, bodies)
    return Email(
        id=str(msg["id"]),
        thread_id=str(msg.get("threadId", "")),
        sender=headers.get("from", ""),
        subject=headers.get("subject", ""),
        body_text=bodies.get("text", "") or str(msg.get("snippet", "")),
        body_html=bodies.get("html", ""),
        to=headers.get("to", ""),
        reply_to=headers.get("reply-to", ""),
        date=headers.get("date", ""),
        message_id_header=headers.get("message-id", ""),
        references=headers.get("references", ""),
        headers=headers,
    )


def build_reply(email: Email, body: str, from_addr: str) -> EmailMessage:
    msg = EmailMessage()
    msg["To"] = email.reply_address
    msg["From"] = from_addr
    subject = email.subject or ""
    msg["Subject"] = subject if subject.lower().startswith("re:") else f"Re: {subject}"
    if email.message_id_header:
        msg["In-Reply-To"] = email.message_id_header
        msg["References"] = f"{email.references} {email.message_id_header}".strip()
    msg.set_content(body)
    return msg


def _raw(msg: EmailMessage) -> str:
    return base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")


class GmailClient:
    def __init__(self, service: Any) -> None:
        self._svc = service
        self._labels: dict[str, str] | None = None  # name -> id
        self._me: str | None = None

    @classmethod
    def from_env(cls) -> GmailClient:
        env = require_env("GMAIL_CLIENT_ID", "GMAIL_CLIENT_SECRET", "GMAIL_REFRESH_TOKEN")
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build

        creds = Credentials(
            token=None,
            refresh_token=env["GMAIL_REFRESH_TOKEN"],
            token_uri=TOKEN_URI,
            client_id=env["GMAIL_CLIENT_ID"],
            client_secret=env["GMAIL_CLIENT_SECRET"],
            scopes=SCOPES,
        )
        return cls(build("gmail", "v1", credentials=creds, cache_discovery=False))

    @property
    def _users(self) -> Any:
        return self._svc.users()

    def me(self) -> str:
        if self._me is None:
            self._me = str(self._users.getProfile(userId="me").execute()["emailAddress"])
        return self._me

    def list_new_message_ids(self, query: str, max_results: int) -> list[str]:
        resp = self._users.messages().list(userId="me", q=query, maxResults=max_results).execute()
        return [m["id"] for m in resp.get("messages", [])]

    def get_email(self, message_id: str) -> Email:
        msg = self._users.messages().get(userId="me", id=message_id, format="full").execute()
        return parse_gmail_message(msg)

    def _label_map(self) -> dict[str, str]:
        if self._labels is None:
            resp = self._users.labels().list(userId="me").execute()
            self._labels = {lb["name"]: lb["id"] for lb in resp.get("labels", [])}
        return self._labels

    def label_names(self) -> dict[str, str]:
        return {v: k for k, v in self._label_map().items()}

    def ensure_label(self, name: str) -> str:
        labels = self._label_map()
        if name not in labels:
            body = {
                "name": name,
                "labelListVisibility": "labelShow",
                "messageListVisibility": "show",
            }
            created = self._users.labels().create(userId="me", body=body).execute()
            labels[name] = created["id"]
        return labels[name]

    def add_labels(self, message_id: str, names: list[str]) -> None:
        ids = [self.ensure_label(n) for n in names]
        self._users.messages().modify(
            userId="me", id=message_id, body={"addLabelIds": ids}
        ).execute()

    def get_label_ids(self, message_id: str) -> set[str] | None:
        from googleapiclient.errors import HttpError

        try:
            msg = self._users.messages().get(userId="me", id=message_id, format="minimal").execute()
        except HttpError as exc:
            if getattr(exc.resp, "status", None) == 404:
                return None
            raise
        return set(msg.get("labelIds", []))

    def send_reply(self, email: Email, body: str) -> str:
        raw = _raw(build_reply(email, body, self.me()))
        sent = (
            self._users.messages()
            .send(userId="me", body={"raw": raw, "threadId": email.thread_id})
            .execute()
        )
        return str(sent.get("id", ""))

    def send_message(self, to: str, subject: str, body: str) -> str:
        msg = EmailMessage()
        msg["To"], msg["From"], msg["Subject"] = to, self.me(), subject
        msg.set_content(body)
        sent = self._users.messages().send(userId="me", body={"raw": _raw(msg)}).execute()
        return str(sent.get("id", ""))

    def trash(self, message_id: str) -> None:
        # messages.trash moves to Trash (recoverable for 30 days). We never call delete.
        self._users.messages().trash(userId="me", id=message_id).execute()
