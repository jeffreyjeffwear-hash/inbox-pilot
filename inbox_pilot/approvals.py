"""Human-approval queue backed by GitHub Issues in a PRIVATE repository.

One issue per proposed action. Jeff comments `approve`, `approve` + edited reply
text on the following lines, or `reject`. Only comments by APPROVER_LOGIN count,
and only those posted after the bot's last result comment (so a failed attempt
needs a fresh `approve`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from .log import SafeMessageError
from .models import Analysis, Email, ProposedAction

ISSUE_LABEL = "inbox-pilot"
RESULT_MARKER = "<!-- inbox-pilot:result -->"
BOT_PREFIX = "🤖 InboxPilot:"
_META_RE = re.compile(r"<!--\s*inbox-pilot:meta\s+(\{.*?\})\s*-->", re.DOTALL)
_DECISION_RE = re.compile(r"^\s*/?(approve|approved|reject|rejected)\s*[.!]*\s*$", re.IGNORECASE)

DecisionKind = Literal["approve", "reject"]


@dataclass(frozen=True)
class Decision:
    kind: DecisionKind
    edited_text: str = ""


@dataclass(frozen=True)
class Issue:
    number: int
    title: str
    body: str
    labels: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Comment:
    id: int
    user: str
    body: str
    created_at: str = ""


class ApprovalQueue(Protocol):
    def list_open(self) -> list[Issue]: ...
    def comments(self, number: int) -> list[Comment]: ...
    def open_issue(self, title: str, body: str, labels: list[str]) -> int: ...
    def comment(self, number: int, body: str) -> None: ...
    def close(self, number: int, labels: list[str], not_planned: bool = False) -> None: ...
    def add_labels(self, number: int, labels: list[str]) -> None: ...


# --- parsing ------------------------------------------------------------------


def parse_decision(text: str) -> Decision | None:
    """`approve` / `reject` on the first non-empty line; extra lines = edited reply."""
    lines = (text or "").strip().splitlines()
    if not lines:
        return None
    m = _DECISION_RE.match(lines[0])
    if not m:
        return None
    word = m.group(1).lower()
    if word.startswith("reject"):
        return Decision("reject")
    return Decision("approve", "\n".join(lines[1:]).strip())


def select_decision(comments: list[Comment], approver: str) -> Decision | None:
    """Latest valid decision by the approver after the bot's last result comment."""
    start = 0
    for i, c in enumerate(comments):
        if RESULT_MARKER in c.body:
            start = i + 1
    decision: Decision | None = None
    for c in comments[start:]:
        if c.user.lower() != approver.lower() or c.body.startswith(BOT_PREFIX):
            continue
        parsed = parse_decision(c.body)
        if parsed:
            decision = parsed
    return decision


def parse_metadata(body: str) -> dict[str, Any] | None:
    m = _META_RE.search(body or "")
    if not m:
        return None
    try:
        data = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or data.get("kind") not in {
        "reply",
        "unsubscribe",
        "delete",
        "rule",
    }:
        return None
    return data


def _meta(data: dict[str, Any]) -> str:
    return f"<!-- inbox-pilot:meta {json.dumps(data, separators=(',', ':'))} -->"


# --- rendering ----------------------------------------------------------------


def _quote(text: str) -> str:
    return "\n".join(f"> {line}" for line in (text or "").splitlines()) or "> (empty)"


def render_action_issue(
    action: ProposedAction, email: Email, analysis: Analysis
) -> tuple[str, str]:
    verb = {"reply": "Reply to", "unsubscribe": "Unsubscribe from", "delete": "Trash"}[action.kind]
    title = f"[{action.kind}] {verb}: {email.subject[:80] or '(no subject)'}"
    reasons = "\n".join(f"- {r}" for r in analysis.spam_reasons) or "- none"
    parts = [
        f"**Proposed action:** `{action.kind}` - {action.reason}",
        "",
        "| | |",
        "|---|---|",
        f"| **From** | `{email.sender}` |",
        f"| **Subject** | {email.subject or '(no subject)'} |",
        f"| **Category** | {analysis.category} |",
        f"| **Spam score** | {analysis.spam_score}/100 (headers {analysis.header_score}, "
        f"LLM {analysis.llm_spam_probability:.2f}) |",
        "",
        f"**Summary:** {analysis.summary}",
        "",
        f"**Spam reasons:**\n{reasons}",
    ]
    if action.kind == "reply":
        parts += ["", "**Draft reply:**", "```text", action.reply_draft, "```"]
    if action.kind == "unsubscribe" and action.unsubscribe:
        u = action.unsubscribe
        how = {
            "one_click": "RFC 8058 one-click HTTPS POST",
            "mailto": f"send an unsubscribe email to `{u.mailto}`",
            "link": f"no automatic method - open manually: {u.url}",
            "none": "no unsubscribe method found",
        }[u.method]
        parts += ["", f"**Method:** {how}"]
    if action.kind == "delete":
        parts += [
            "",
            "Moves the message to **Trash** (recoverable for 30 days). Never permanently deleted.",
        ]
    parts += [
        "",
        "### Decide",
        "- [ ] Comment `approve` to do it",
        "- [ ] Comment `reject` to dismiss",
    ]
    if action.kind == "reply":
        parts.append("- [ ] Or comment `approve` and put your edited reply on the lines below it")
    parts += [
        "",
        _meta(
            {
                "v": 1,
                "kind": action.kind,
                "message_id": action.message_id,
                "thread_id": action.thread_id,
                "category": analysis.category,
                "spam_score": analysis.spam_score,
            }
        ),
    ]
    return title, "\n".join(parts)


def render_rule_issue(rule: dict[str, Any]) -> tuple[str, str]:
    if rule["kind"] == "trash":
        title = f"[rule] Auto-trash future mail from {rule['sender']}"
        what = (
            f"You approved trashing mail from `{rule['sender']}` {rule['evidence']} times. "
            "If approved, future messages from this exact sender go straight to Trash "
            "(recoverable for 30 days). Restoring one of them from Trash suspends the rule."
        )
    else:
        title = f"[rule] Always label mail from {rule['sender']} as {rule['category']}"
        what = (
            f"You re-labelled mail from `{rule['sender']}` as **{rule['category']}** "
            f"{rule['evidence']} times. If approved, future mail from it gets that label."
        )
    body = "\n".join(
        [
            "**Proposed auto-rule** (learned from your decisions)",
            "",
            what,
            "",
            "Nothing happens unless you approve this rule once.",
            "",
            "### Decide",
            "- [ ] Comment `approve` to turn the rule on",
            "- [ ] Comment `reject` and it will not be proposed again",
            "",
            _meta({"v": 1, "kind": "rule", "rule_id": rule["id"]}),
        ]
    )
    return title, body


def result_comment(text: str) -> str:
    return f"{BOT_PREFIX} {text}\n\n{RESULT_MARKER}"


# --- GitHub implementation ------------------------------------------------------


class GitHubApprovals:
    API = "https://api.github.com"

    def __init__(self, repo: str, token: str, session: Any | None = None) -> None:
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            raise ValueError("APPROVAL_REPO must look like owner/name")
        if session is None:
            import requests

            session = requests.Session()
        self.repo = repo
        self._s = session
        self._h = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def _url(self, path: str) -> str:
        return f"{self.API}/repos/{self.repo}{path}"

    def _check(self, resp: Any) -> Any:
        if resp.status_code >= 400:
            raise SafeMessageError(f"GitHub API error HTTP {resp.status_code}")
        return resp.json() if resp.status_code != 204 else None

    def list_open(self) -> list[Issue]:
        out: list[Issue] = []
        page = 1
        while True:
            data = self._check(
                self._s.get(
                    self._url("/issues"),
                    headers=self._h,
                    timeout=30,
                    params={"state": "open", "labels": ISSUE_LABEL, "per_page": 100, "page": page},
                )
            )
            for it in data:
                if "pull_request" in it:
                    continue
                out.append(
                    Issue(
                        int(it["number"]),
                        it.get("title", ""),
                        it.get("body") or "",
                        [lb["name"] for lb in it.get("labels", [])],
                    )
                )
            if len(data) < 100:
                return out
            page += 1

    def comments(self, number: int) -> list[Comment]:
        out: list[Comment] = []
        page = 1
        while True:
            data = self._check(
                self._s.get(
                    self._url(f"/issues/{number}/comments"),
                    headers=self._h,
                    timeout=30,
                    params={"per_page": 100, "page": page},
                )
            )
            out += [
                Comment(
                    int(c["id"]),
                    (c.get("user") or {}).get("login", ""),
                    c.get("body") or "",
                    c.get("created_at", ""),
                )
                for c in data
            ]
            if len(data) < 100:
                return out
            page += 1

    def open_issue(self, title: str, body: str, labels: list[str]) -> int:
        data = self._check(
            self._s.post(
                self._url("/issues"),
                headers=self._h,
                timeout=30,
                json={"title": title, "body": body, "labels": [ISSUE_LABEL, *labels]},
            )
        )
        return int(data["number"])

    def comment(self, number: int, body: str) -> None:
        self._check(
            self._s.post(
                self._url(f"/issues/{number}/comments"),
                headers=self._h,
                timeout=30,
                json={"body": body},
            )
        )

    def add_labels(self, number: int, labels: list[str]) -> None:
        self._check(
            self._s.post(
                self._url(f"/issues/{number}/labels"),
                headers=self._h,
                timeout=30,
                json={"labels": labels},
            )
        )

    def close(self, number: int, labels: list[str], not_planned: bool = False) -> None:
        if labels:
            self.add_labels(number, labels)
        self._check(
            self._s.patch(
                self._url(f"/issues/{number}"),
                headers=self._h,
                timeout=30,
                json={
                    "state": "closed",
                    "state_reason": "not_planned" if not_planned else "completed",
                },
            )
        )


class InMemoryApprovals:
    """Approval queue for demo mode and tests."""

    def __init__(self, approver: str = "jeff") -> None:
        self.approver = approver
        self.issues: dict[int, dict[str, Any]] = {}

    def list_open(self) -> list[Issue]:
        return [
            Issue(n, i["title"], i["body"], list(i["labels"]))
            for n, i in self.issues.items()
            if i["state"] == "open"
        ]

    def comments(self, number: int) -> list[Comment]:
        return list(self.issues[number]["comments"])

    def open_issue(self, title: str, body: str, labels: list[str]) -> int:
        n = len(self.issues) + 1
        self.issues[n] = {
            "title": title,
            "body": body,
            "labels": [ISSUE_LABEL, *labels],
            "state": "open",
            "comments": [],
        }
        return n

    def comment(self, number: int, body: str, user: str | None = None) -> None:
        cs = self.issues[number]["comments"]
        cs.append(Comment(len(cs) + 1, user or self.approver, body))

    def add_labels(self, number: int, labels: list[str]) -> None:
        self.issues[number]["labels"] += labels

    def close(self, number: int, labels: list[str], not_planned: bool = False) -> None:
        self.add_labels(number, labels)
        self.issues[number]["state"] = "closed"
