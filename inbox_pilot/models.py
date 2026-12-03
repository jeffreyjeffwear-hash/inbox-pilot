"""Plain data types shared across modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from email.utils import parseaddr
from typing import Literal

ActionKind = Literal["reply", "unsubscribe", "delete"]
UnsubscribeMethod = Literal["one_click", "mailto", "link", "none"]


@dataclass(frozen=True)
class Email:
    """A parsed email message. Header keys are lower-cased."""

    id: str
    thread_id: str
    sender: str
    subject: str
    body_text: str
    body_html: str = ""
    to: str = ""
    reply_to: str = ""
    date: str = ""
    message_id_header: str = ""
    references: str = ""
    headers: dict[str, str] = field(default_factory=dict)

    def header(self, name: str) -> str:
        return self.headers.get(name.lower(), "")

    @property
    def sender_address(self) -> str:
        return parseaddr(self.sender)[1].lower()

    @property
    def sender_name(self) -> str:
        return parseaddr(self.sender)[0]

    @property
    def reply_address(self) -> str:
        """Where a reply should go: Reply-To if present, otherwise From."""
        if self.reply_to:
            addr = parseaddr(self.reply_to)[1].lower()
            if addr:
                return addr
        return self.sender_address


@dataclass(frozen=True)
class UnsubscribeInfo:
    method: UnsubscribeMethod
    url: str = ""
    mailto: str = ""
    mailto_subject: str = ""
    mailto_body: str = ""


@dataclass(frozen=True)
class Analysis:
    """Result of classifying one email (LLM + header signals)."""

    category: str
    summary: str
    spam_score: int  # 0-100, combined
    spam_reasons: list[str]
    suggested_action: Literal["none", "reply", "unsubscribe", "delete"]
    action_reason: str
    reply_draft: str = ""
    header_score: int = 0
    llm_spam_probability: float = 0.0


@dataclass(frozen=True)
class ProposedAction:
    kind: ActionKind
    message_id: str
    thread_id: str
    reason: str
    reply_draft: str = ""
    unsubscribe: UnsubscribeInfo | None = None
