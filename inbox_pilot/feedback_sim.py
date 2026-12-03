"""Simulated feedback loop for demo mode: watch the local model improve as 'Jeff' corrects it.

A seeded generator produces a synthetic 'personal inbox' (school, job hunt,
side projects, plus the kind of scams that target students and job seekers),
which the generic bootstrap data has never seen. Each round, Jeff corrects the
messages the model currently gets wrong; we retrain and re-score a held-out set.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from .config import Config
from .learn import bootstrap_examples, compute_weights
from .ml import LocalModel, featurize

_T: dict[str, list[tuple[list[str], list[str]]]] = {
    "School": [
        (
            [
                "Assignment {n} feedback is available",
                "Quiz {n} opens tomorrow",
                "Lab {n} rubric updated",
                "Discussion board reply on module {n}",
            ],
            ["northfield.example.edu", "canvas.example.edu"],
        ),
    ],
    "Work/Jobs": [
        (
            [
                "Next steps for the junior developer role",
                "Phone screen scheduling for backend role",
                "Your application to {co} was viewed",
                "Take-home coding exercise from {co}",
            ],
            ["greenhouse.io", "lever.co", "knoxsoftware.example.com"],
        ),
    ],
    "Receipts": [
        (
            [
                "Receipt for your {co} subscription",
                "Payment confirmation order {n}",
                "Your invoice {n} is paid",
                "Action required: update your payment method for {co}",
            ],
            ["render.com", "netlify.com", "stripe.com"],
        ),
    ],
    "Notifications": [
        (
            [
                "Deploy succeeded for crewpilot",
                "New login to your {co} account, verify it was you",
                "Workflow run completed on main",
                "Twilio usage alert threshold reached",
                "Confirm your email address to activate your {co} account",
            ],
            ["github.com", "render.com", "twilio.com"],
        ),
    ],
    "Newsletters": [
        (
            [
                "This week in AI tools issue {n}",
                "Python digest edition {n}",
                "Frontend weekly roundup {n}",
            ],
            ["substack.com", "beehiiv.com"],
        ),
    ],
    "Personal": [
        (
            [
                "Fishing trip Saturday?",
                "Dinner at mom's on Sunday",
                "Pics from the cookout",
                "Can you help me move next weekend?",
            ],
            ["gmail.com", "yahoo.com"],
        ),
    ],
}
_SPAM: list[tuple[list[str], list[str], list[str]]] = [
    (
        [
            "Federal student aid forgiveness program enrollment for online college learners",
            "Tuition reimbursement grant enrollment open for AI students",
            "Student aid office: confirm enrollment for spring disbursement",
        ],
        ["studentaid-office.com", "fsa-center.net"],
        ["dmarc_fail", "display_name_spoof"],
    ),
    (
        [
            "Recruiter: remote AI trainer role $65/hr, onboarding via Telegram",
            "Hiring manager here, equipment check will be mailed for your home office",
            "Part-time payroll assistant role, process transfers from home",
        ],
        ["gmail.com", "outlook.com"],
        ["replyto_mismatch"],
    ),
    (
        [
            "Early AI builders allocation: connect wallet before snapshot",
            "Your $AGENT token allocation is ready in the builder portal",
            "GPU credit program for developers, link wallet to keep credits",
        ],
        ["builders-portal.xyz", "agent-token.top"],
        ["suspicious_tld", "dkim_none"],
    ),
    (
        [
            "GitHub repository flagged for deletion, review within 24h",
            "Render workspace paused, billing review required",
        ],
        ["github-trust-team.com", "render-workspace.net"],
        ["dmarc_fail", "link_text_mismatch"],
    ),
]
_COS = ["Acme", "Knox Software", "Pilot Labs", "Volunteer Tech", "Smoky Data"]
_NOISE = ["today", "update", "account", "please", "thanks", "new", "your", "info", "details"]


def generate(n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    cats = list(_T)
    for _ in range(n):
        if rng.random() < 0.35:
            subjects, domains, flags = rng.choice(_SPAM)
            text, cat, spam = rng.choice(subjects), "Spam", 1
            fl = [f for f in flags if rng.random() < 0.3]
        else:
            cat = rng.choice(cats)
            subjects, domains = rng.choice(_T[cat])
            text, spam, fl = rng.choice(subjects), 0, []
        text = text.format(n=rng.randint(1, 300), co=rng.choice(_COS))
        text += " " + " ".join(rng.sample(_NOISE, 3))
        out.append(
            {
                "text": text,
                "sender_domain": rng.choice(domains),
                "flags": fl,
                "spam": spam,
                "category": cat,
                "source": "simulated",
                "weight": 1.0,
            }
        )
    return out


@dataclass
class Round:
    round: int
    personal_examples: int
    spam_weight: float
    spam_accuracy: float
    category_accuracy: float | None


def _feats(ex: dict[str, Any]) -> str:
    return featurize(ex["text"], ex["sender_domain"], ex["flags"])


def _score(model: LocalModel, data: list[dict[str, Any]]) -> tuple[float, float | None]:
    spam_ok = 0
    cat_ok = 0
    for ex in data:
        p = model.spam_probability(_feats(ex))
        spam_ok += int((p or 0.0) >= 0.5) == ex["spam"]
        probs = model.category_probabilities(_feats(ex))
        if probs:
            cat_ok += max(probs, key=lambda c: probs[c]) == ex["category"]
    cat_acc = cat_ok / len(data) if model.category is not None else None
    return spam_ok / len(data), cat_acc


def simulate(cfg: Config, rounds: int = 5, per_round: int = 12, seed: int = 7) -> list[Round]:
    pool, holdout = generate(200, seed), generate(80, seed + 1)
    boot = bootstrap_examples()
    learned: list[dict[str, Any]] = []
    out: list[Round] = []
    for r in range(rounds + 1):
        model = LocalModel.train(boot + learned)
        spam_acc, cat_acc = _score(model, holdout)
        out.append(
            Round(r, len(learned), compute_weights(model, cfg).spam_local, spam_acc, cat_acc)
        )
        if r == rounds:
            break

        # Jeff corrects what the model currently gets wrong (or is least sure about).
        def uncertainty(ex: dict[str, Any], m: LocalModel = model) -> float:
            p = m.spam_probability(_feats(ex)) or 0.5
            wrong = int(p >= 0.5) != ex["spam"]
            return (0 if wrong else 1) + abs(p - 0.5)

        pool.sort(key=uncertainty)
        learned += pool[:per_round]
        pool = pool[per_round:]
    return out
