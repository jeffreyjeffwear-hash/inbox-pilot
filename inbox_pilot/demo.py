"""`python -m inbox_pilot --demo`: the full pipeline on a bundled fake inbox, offline.

Everything here is fake data, so (unlike real runs) it is fine to print subjects.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from importlib import resources
from typing import Any

from .approvals import InMemoryApprovals, parse_metadata
from .config import Config
from .fake_llm import FakeLLM
from .fakes import FakeMail, FakeResponse, RecordingSession
from .feedback_sim import simulate
from .learn import Learner, load_state
from .llm import LLMRouter, build_router
from .models import Email
from .pipeline import EmailResult, Pipeline, RunReport
from .store import MemoryStore

APPROVER = "jeffreyjeffwear-hash"


def load_demo_emails() -> list[Email]:
    raw = json.loads(
        resources.files("inbox_pilot").joinpath("data/demo_inbox.json").read_text("utf-8")
    )
    return [Email(**{k: v for k, v in e.items() if k in Email.__dataclass_fields__}) for e in raw]


def _cut(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def table(rows: list[list[str]], headers: list[str]) -> str:
    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)
    ]

    def line(cells: list[str]) -> str:
        return "│ " + " │ ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True)) + " │"

    bar = "─" * (sum(widths) + 3 * len(widths) - 1)
    return "\n".join([f"┌{bar}┐", line(headers), f"├{bar}┤", *map(line, rows), f"└{bar}┘"])


def _result_rows(results: list[EmailResult]) -> list[list[str]]:
    rows = []
    for i, r in enumerate(results, 1):
        action = r.action.kind if r.action else "-"
        if r.action and r.action.kind == "unsubscribe" and r.action.unsubscribe:
            action += f" ({r.action.unsubscribe.method})"
        if r.rule:
            action = f"auto-trash (rule {r.rule})"
        rows.append(
            [
                str(i),
                _cut(r.email.sender_address, 30),
                _cut(r.email.subject, 40),
                r.analysis.category,
                f"{r.analysis.spam_score:>3}",
                action,
            ]
        )
    return rows


def run_demo(
    cfg: Config, force_fake: bool = False, out: Callable[[str], None] = print
) -> dict[str, Any]:
    cfg = dataclasses.replace(cfg, dry_run=False)
    router = LLMRouter([FakeLLM()]) if force_fake else build_router(cfg.llm, allow_fake=True)
    mail = FakeMail(load_demo_emails())
    approvals = InMemoryApprovals(APPROVER)
    store = MemoryStore()
    state, model = load_state(store)
    learner = Learner(cfg, state, model)
    http = RecordingSession([FakeResponse(200, {})])
    pipe = Pipeline(cfg, mail, router, approvals, APPROVER, learner, store, http)

    llm_name = router.name + (
        " (offline heuristic, no API key needed)" if router.name == "fake" else ""
    )
    out(f"\nInboxPilot demo - fake inbox of {len(mail.emails)} emails · LLM: {llm_name}")
    out("Nothing leaves this machine: Gmail, GitHub and HTTP are in-memory fakes.\n")

    # Run 1: triage ------------------------------------------------------------
    out("① Triage: categorize, score spam, propose actions")
    r1 = pipe.run()
    out(table(_result_rows(r1.results), ["#", "From", "Subject", "Category", "Spam", "Action"]))
    out(
        f"  labelled {r1.labeled} · approval issues opened {r1.issues_opened} · "
        f"local spam-model weight {learner.weights().spam_local:.2f}\n"
    )
    reply_issue = next((n for n, i in approvals.issues.items() if "[reply]" in i["title"]), None)
    if reply_issue:
        body = approvals.issues[reply_issue]["body"]
        shown = body.split("<!--")[0].strip().splitlines()
        preview = "\n".join("    " + ln for ln in shown)
        out(f"  Preview of approval issue #{reply_issue}:\n{preview}\n")

    # Run 2: Jeff decides on GitHub -------------------------------------------
    out("② Jeff reviews the issues on GitHub (simulated comments)")
    for n, issue in list(approvals.issues.items()):
        meta = parse_metadata(issue["body"]) or {}
        if meta.get("kind") == "delete":
            approvals.comment(n, "approve")
        elif meta.get("kind") == "reply" and "interview" in issue["title"].lower():
            approvals.comment(
                n,
                "approve\nHi Dana,\n\nThanks for reaching out! Tuesday after "
                "1pm ET works great for me.\n\nBest,\nJeff Wear",
            )
        elif meta.get("kind") == "reply" or (
            meta.get("kind") == "unsubscribe" and "Dev Weekly" in issue["title"]
        ):
            approvals.comment(n, "approve")
        elif meta.get("kind") == "unsubscribe":
            approvals.comment(n, "reject")
    r2 = pipe.run()
    for n, issue in approvals.issues.items():
        last = issue["comments"][-1].body.split("\n")[0] if issue["comments"] else ""
        if "InboxPilot:" in last:
            out(f"  #{n:<2} {_cut(issue['title'], 58):<58} → {last.replace('🤖 InboxPilot: ', '')}")
    out(
        f"  executed {r2.executed} · rejected {r2.rejected} · failed {r2.failed} · "
        f"sent {len(mail.sent)} email(s) · one-click POSTs {len(http.calls)} · "
        f"trashed {len(mail.trashed)}"
    )
    rule_issue = next((n for n, i in approvals.issues.items() if "[rule]" in i["title"]), None)
    if rule_issue:
        out(f"  learned: new rule proposal #{rule_issue}: {approvals.issues[rule_issue]['title']}")
    out("")

    # Run 3: Gmail corrections + rule ---------------------------------------
    out("③ Jeff corrects things in Gmail, approves the rule, and new mail arrives")
    promo = next(r for r in r1.results if "gearhub" in r.email.sender_address)
    ci = next(r for r in r1.results if "github.com" in r.email.sender_address)
    mail.user_mark_spam(promo.email.id)
    mail.user_move_category(
        ci.email.id, cfg.label_for(ci.analysis.category), cfg.label_for("Work/Jobs")
    )
    if rule_issue:
        approvals.comment(rule_issue, "approve")
    spammy = next(e for e in mail.emails.values() if "prize-center" in e.sender_address)
    new = dataclasses.replace(
        spammy, id="demo13", thread_id="t13", subject="Winner! Your $500 reward is ready"
    )
    mail.emails[new.id] = new
    mail.labels[new.id] = {"INBOX", "UNREAD"}
    before = dataclasses.replace(learner.counts)
    r3 = pipe.run()
    c = learner.counts
    out(
        f"  captured feedback: {c.category_corrections - before.category_corrections} label "
        f"move(s), {c.spam_marks - before.spam_marks} 'mark as spam'; rule approved"
    )
    for row in _result_rows(r3.results):
        out(f"  new mail: {row[1]} · '{row[2]}' → {row[5]}")
    ctx = learner.prompt_context("github.com")
    out("  few-shot context now added to LLM prompts:")
    out("\n".join("    " + ln for ln in ctx.splitlines()[:9]))
    out(f"  personal examples learned: {len(learner.state.examples)}\n")

    # Learning curve ------------------------------------------------------------
    out("④ Simulated feedback loop on a synthetic 'personal inbox' (held-out test set)")
    rounds = simulate(cfg)
    rows = [
        [
            str(r.round),
            str(r.personal_examples),
            f"{r.spam_weight:.2f}",
            f"{r.spam_accuracy:.0%}",
            "n/a" if r.category_accuracy is None else f"{r.category_accuracy:.0%}",
        ]
        for r in rounds
    ]
    out(table(rows, ["Round", "Jeff's corrections", "Local weight", "Spam acc", "Category acc"]))
    out("\nDone. Real runs print only counts and opaque ids - never subjects or addresses.")
    return {
        "run1": r1,
        "run2": r2,
        "run3": r3,
        "mail": mail,
        "approvals": approvals,
        "learner": learner,
        "rounds": rounds,
        "http": http,
    }


__all__ = ["run_demo", "load_demo_emails", "table", "RunReport"]
