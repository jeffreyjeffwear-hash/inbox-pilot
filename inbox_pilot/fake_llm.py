"""Offline stand-in for an LLM: keyword heuristics that emit the same JSON schema.

Used by demo mode (and tests) when no API key is present, so the full
pipeline - including JSON validation - runs with no network and no credentials.
"""

from __future__ import annotations

import json
import re

_RULES: list[tuple[str, list[str]]] = [
    ("Receipts", ["receipt", "invoice", "order #", "payment received", "your order"]),
    ("Work/Jobs", ["interview", "recruiter", "position", "application", "role", "hiring"]),
    ("School", ["assignment", "course", "professor", "semester", "tuition", "syllabus"]),
    ("Newsletters", ["newsletter", "weekly", "issue #", "digest", "edition"]),
    ("Promotions", ["% off", "sale", "deal", "coupon", "limited time", "promo"]),
    (
        "Notifications",
        ["notification", "alert", "workflow", "build failed", "security alert", "sign-in", "ci "],
    ),
]
_SPAM_WORDS = [
    "verify your account",
    "suspended",
    "gift card",
    "wire transfer",
    "airdrop",
    "claim your",
    "winner",
    "congratulations",
    "urgent",
    "act now",
    "$5,000",
    "seed phrase",
    "password expires",
    "unusual activity",
    "prize",
]


def _field(prompt: str, name: str) -> str:
    m = re.search(rf"^{name}: (.*)$", prompt, re.MULTILINE)
    return m.group(1) if m else ""


class FakeLLM:
    name = "fake"

    def complete(self, system: str, user: str) -> str:
        text = user.lower()
        sender = _field(user, "From")
        signals = _field(user, "Header-Spam-Signals")
        hits = [w for w in _SPAM_WORDS if w in text]
        prob = min(1.0, 0.2 * len(hits) + (0.2 if signals not in {"", "none"} else 0.0))
        category = "Personal"
        for cat, words in _RULES:
            if any(w in text for w in words):
                category = cat
                break
        if prob >= 0.6:
            category = "Spam"
        action, reason, draft = "none", "nothing needed", ""
        noreply = re.search(r"no-?reply|notifications?@", sender.lower())
        if category == "Spam":
            action, reason = "delete", "looks like spam/phishing"
        elif category in {"Newsletters", "Promotions"} and "has-list-unsubscribe: yes" in text:
            action, reason = "unsubscribe", "bulk mail you can opt out of"
        elif category in {"Personal", "Work/Jobs"} and "?" in text and not noreply:
            name = sender.split("<")[0].strip().split(" ")[0] or "there"
            action, reason = "reply", "sender asked a question"
            draft = f"Hi {name},\n\nThanks for reaching out! That works for me.\n\nBest,\nJeff"
        return json.dumps(
            {
                "category": category,
                "summary": f"(offline heuristic) {category.lower()} email",
                "spam_probability": round(prob, 2),
                "spam_reasons": [f"contains '{w}'" for w in hits[:5]],
                "suggested_action": action,
                "action_reason": reason,
                "reply_draft": draft,
            }
        )
