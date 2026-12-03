"""One agent run: learn from feedback -> execute approved actions -> triage new mail."""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from typing import Any

from .approvals import (
    ApprovalQueue,
    Decision,
    Issue,
    parse_metadata,
    render_action_issue,
    render_rule_issue,
    result_comment,
    select_decision,
)
from .classify import ask_llm
from .config import Config
from .gmail_client import MailClient
from .learn import Learner, Weights, blend, save_state
from .llm import LLMError, LLMRouter, RateLimitedError
from .log import SafeMessageError, get_logger, opaque_id, safe_error
from .models import Analysis, Email, ProposedAction
from .spam import header_signals
from .unsubscribe import one_click_unsubscribe, parse_list_unsubscribe

_NOREPLY_RE = re.compile(r"(no-?reply|do-?not-?reply|notifications?|mailer-daemon)@", re.I)
_DRAFT_RE = re.compile(r"\*\*Draft reply:\*\*\n```text\n(.*?)\n```", re.DOTALL)


@dataclass
class EmailResult:
    email: Email
    analysis: Analysis
    action: ProposedAction | None
    issue: int | None = None
    rule: str | None = None


@dataclass
class RunReport:
    fetched: int = 0
    analyzed: int = 0
    labeled: int = 0
    skipped: int = 0
    issues_opened: int = 0
    executed: int = 0
    rejected: int = 0
    failed: int = 0
    rule_actions: int = 0
    rules_proposed: int = 0
    rate_limited: bool = False
    results: list[EmailResult] = field(default_factory=list)

    def counts(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d.pop("results")
        return d


def propose_action(cfg: Config, email: Email, analysis: Analysis) -> ProposedAction | None:
    if analysis.spam_score >= cfg.spam_threshold:
        if not cfg.propose_delete:
            return None
        return ProposedAction(
            "delete",
            email.id,
            email.thread_id,
            f"spam score {analysis.spam_score} >= {cfg.spam_threshold}",
        )
    if (
        analysis.suggested_action == "unsubscribe"
        and cfg.propose_unsubscribe
        and analysis.category in {"Newsletters", "Promotions"}
    ):
        info = parse_list_unsubscribe(
            email.header("list-unsubscribe"), email.header("list-unsubscribe-post")
        )
        if info.method != "none":
            return ProposedAction(
                "unsubscribe",
                email.id,
                email.thread_id,
                analysis.action_reason or "bulk mail",
                unsubscribe=info,
            )
    if (
        analysis.suggested_action == "reply"
        and cfg.propose_replies
        and analysis.reply_draft
        and not _NOREPLY_RE.search(email.reply_address)
    ):
        return ProposedAction(
            "reply",
            email.id,
            email.thread_id,
            analysis.action_reason or "sender asked a question",
            reply_draft=analysis.reply_draft,
        )
    return None


class _StopRun(Exception):
    pass


class Pipeline:
    def __init__(
        self,
        cfg: Config,
        mail: MailClient,
        router: LLMRouter,
        approvals: ApprovalQueue,
        approver: str,
        learner: Learner | None = None,
        store: Any | None = None,
        http: Any | None = None,
        dry_run: bool | None = None,
    ) -> None:
        self.cfg = cfg
        self.mail = mail
        self.router = router
        self.approvals = approvals
        self.approver = approver
        self.learner = learner
        self.store = store
        self.http = http
        self.dry_run = cfg.dry_run if dry_run is None else dry_run
        self.log = get_logger()

    # ---------------------------------------------------------------- run
    def run(self) -> RunReport:
        report = RunReport()
        try:
            open_issues = self.approvals.list_open()
            if self.learner:
                fb = self.learner.capture_gmail_feedback(self.mail)
                self.log.info("learning: captured %d Gmail feedback events", fb.total())
            if self.dry_run:
                self.log.info("dry run: approvals not executed, nothing labelled or opened")
            else:
                self.process_approvals(open_issues, report)
            if self.learner:
                self.learner.train_if_needed()
                w = self.learner.weights()
                self.log.info(
                    "learning: local weights spam=%.2f category=%.2f",
                    w.spam_local,
                    w.category_local,
                )
                if not self.dry_run:
                    self._open_rule_issues(report)
            existing = set()
            for issue in open_issues:
                meta = parse_metadata(issue.body)
                if meta and meta.get("message_id"):
                    existing.add((meta["message_id"], meta["kind"]))
            processed = self.cfg.processed_label.replace("/", "-").replace(" ", "-")
            query = f"{self.cfg.gmail_query} -label:{processed}"
            ids = self.mail.list_new_message_ids(query, self.cfg.max_emails_per_run)
            report.fetched = len(ids)
            for mid in ids:
                try:
                    self._process_one(mid, existing, report)
                except _StopRun:
                    break
                except Exception as exc:  # one bad email must not kill the run
                    report.skipped += 1
                    self.log.warning("email %s skipped: %s", opaque_id(mid), safe_error(exc))
        finally:
            if self.learner and self.store and self.learner.changed and not self.dry_run:
                save_state(self.store, self.learner.state, self.learner.model)
                self.log.info(
                    "learning: saved %d examples to private store", len(self.learner.state.examples)
                )
        self.log.info("run summary %s", report.counts())
        return report

    # ---------------------------------------------------------------- triage
    def _process_one(self, mid: str, existing: set[tuple[str, str]], report: RunReport) -> None:
        email = self.mail.get_email(mid)
        header = header_signals(email)
        features = Learner.features_for(email, header)
        context = self.learner.prompt_context(features["sender_domain"]) if self.learner else ""
        try:
            verdict = ask_llm(
                self.router, email, header, self.cfg.categories, self.cfg.max_body_chars, context
            )
        except RateLimitedError:
            report.rate_limited = True
            self.log.warning("LLM rate limited; stopping, remaining mail stays for next run")
            raise _StopRun from None
        except LLMError as exc:
            report.skipped += 1
            self.log.warning("email %s skipped: %s", opaque_id(mid), safe_error(exc))
            return
        model_spam, model_cats = self.learner.predict(features) if self.learner else (None, None)
        weights = self.learner.weights() if self.learner else None
        analysis = blend(
            header,
            verdict,
            model_spam,
            model_cats,
            weights or Weights(0.0, 0.0),
            self.cfg.categories,
            self.cfg.spam_threshold,
        )
        report.analyzed += 1

        rules = self.learner.active_rules_for(email.sender_address) if self.learner else []
        for r in rules:
            if r["kind"] == "label" and r.get("category") in self.cfg.categories:
                analysis = dataclasses.replace(analysis, category=r["category"])
        trash_rule = next((r for r in rules if r["kind"] == "trash"), None)
        if trash_rule:
            result = EmailResult(email, analysis, None, rule=trash_rule["id"])
            report.results.append(result)
            if not self.dry_run:
                self.mail.add_labels(
                    mid, [self.cfg.label_for(analysis.category), self.cfg.processed_label]
                )
                self.mail.trash(mid)
                report.rule_actions += 1
                report.labeled += 1
                if self.learner:
                    self.learner.track(email, analysis, features, trashed=True)
            return

        action = propose_action(self.cfg, email, analysis)
        result = EmailResult(email, analysis, action)
        report.results.append(result)
        if self.dry_run:
            return
        if action and (mid, action.kind) not in existing:
            title, body = render_action_issue(action, email, analysis)
            result.issue = self.approvals.open_issue(title, body, [action.kind])
            existing.add((mid, action.kind))
            report.issues_opened += 1
        self.mail.add_labels(mid, [self.cfg.label_for(analysis.category), self.cfg.processed_label])
        report.labeled += 1
        if self.learner:
            self.learner.track(email, analysis, features)

    # ---------------------------------------------------------------- approvals
    def process_approvals(self, issues: list[Issue], report: RunReport) -> None:
        for issue in issues:
            meta = parse_metadata(issue.body)
            if not meta:
                continue
            decision = select_decision(self.approvals.comments(issue.number), self.approver)
            if decision is None:
                continue
            if meta["kind"] == "rule":
                self._decide_rule(issue, meta, decision, report)
            else:
                self._execute(issue, meta, decision, report)

    def _decide_rule(
        self, issue: Issue, meta: dict[str, Any], decision: Decision, report: RunReport
    ) -> None:
        approved = decision.kind == "approve"
        if self.learner:
            self.learner.set_rule_status(
                str(meta.get("rule_id")), "active" if approved else "rejected"
            )
        msg = "Rule is now active." if approved else "Rule rejected; it won't be proposed again."
        self.approvals.comment(issue.number, result_comment(msg))
        self.approvals.close(
            issue.number, ["done" if approved else "rejected"], not_planned=not approved
        )
        if approved:
            report.executed += 1
        else:
            report.rejected += 1

    def _execute(
        self, issue: Issue, meta: dict[str, Any], decision: Decision, report: RunReport
    ) -> None:
        mid = str(meta["message_id"])
        try:
            email = self.mail.get_email(mid)
            features = self._features(mid, email)
            draft_m = _DRAFT_RE.search(issue.body)
            draft = draft_m.group(1) if draft_m else ""
            if decision.kind == "reject":
                if self.learner:
                    self.learner.record_decision(meta, False, features, email.sender_address)
                self.approvals.comment(issue.number, result_comment("Rejected. Nothing was done."))
                self.approvals.close(issue.number, ["rejected"], not_planned=True)
                report.rejected += 1
                return
            outcome = self._do(meta["kind"], email, decision, draft)
            if self.learner:
                self.learner.record_decision(
                    meta,
                    True,
                    features,
                    email.sender_address,
                    draft=draft,
                    edited=decision.edited_text,
                )
            self.approvals.comment(issue.number, result_comment(outcome))
            self.approvals.close(issue.number, ["done"])
            report.executed += 1
        except Exception as exc:
            report.failed += 1
            self.log.warning(
                "approved action on issue #%d failed: %s", issue.number, safe_error(exc)
            )
            self.approvals.comment(
                issue.number,
                result_comment(f"Failed ({safe_error(exc)}). Comment `approve` again to retry."),
            )
            self.approvals.add_labels(issue.number, ["failed"])

    def _features(self, mid: str, email: Email) -> dict[str, Any]:
        if self.learner and mid in self.learner.state.tracked:
            return dict(self.learner.state.tracked[mid]["features"])
        return Learner.features_for(email, header_signals(email))

    def _do(self, kind: str, email: Email, decision: Decision, draft: str) -> str:
        if kind == "delete":
            self.mail.trash(email.id)
            return "Moved to Trash (recoverable for 30 days)."
        if kind == "reply":
            body = decision.edited_text or draft
            if not body:
                raise ValueError("no reply text")
            self.mail.send_reply(email, body)
            return "Reply sent" + (" (your edited version)." if decision.edited_text else ".")
        if kind == "unsubscribe":
            # Re-derive the target from Gmail, never from editable issue text.
            info = parse_list_unsubscribe(
                email.header("list-unsubscribe"), email.header("list-unsubscribe-post")
            )
            if info.method == "one_click":
                if self.http is None:
                    import requests

                    self.http = requests.Session()
                status = one_click_unsubscribe(info.url, self.http)
                if not 200 <= status < 300:
                    raise SafeMessageError(f"one-click unsubscribe returned HTTP {status}")
                return f"Unsubscribed via one-click POST (HTTP {status})."
            if info.method == "mailto":
                self.mail.send_message(info.mailto, info.mailto_subject, info.mailto_body)
                return "Unsubscribe email sent."
            if info.method == "link":
                return f"No automatic method. Open this link to unsubscribe: {info.url}"
            return "No unsubscribe method found; nothing done."
        raise ValueError("unknown action kind")

    def _open_rule_issues(self, report: RunReport) -> None:
        assert self.learner is not None
        self.learner.propose_rules()
        for rule in self.learner.state.rules:
            if rule["status"] == "proposed" and rule.get("issue") is None:
                title, body = render_rule_issue(rule)
                rule["issue"] = self.approvals.open_issue(title, body, ["rule"])
                self.learner.changed = True
                report.rules_proposed += 1
