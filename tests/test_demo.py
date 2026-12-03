import json
import logging
from importlib import resources

import pytest

from inbox_pilot.__main__ import main
from inbox_pilot.approvals import InMemoryApprovals
from inbox_pilot.demo import load_demo_emails, run_demo
from inbox_pilot.fake_llm import FakeLLM
from inbox_pilot.fakes import FakeMail
from inbox_pilot.learn import Learner, LearningState
from inbox_pilot.llm import LLMRouter
from inbox_pilot.log import opaque_id, setup_logging
from inbox_pilot.pipeline import Pipeline
from inbox_pilot.stats import run_stats
from inbox_pilot.store import MemoryStore


def _by_sender(results, needle):  # type: ignore[no-untyped-def]
    return next(r for r in results if needle in r.email.sender_address)


def test_demo_inbox_is_valid() -> None:
    raw = json.loads(resources.files("inbox_pilot").joinpath("data/demo_inbox.json").read_text())
    assert 10 <= len(raw) <= 12
    assert len(load_demo_emails()) == len(raw)


def test_demo_end_to_end(cfg) -> None:  # type: ignore[no-untyped-def]
    lines: list[str] = []
    res = run_demo(cfg, force_fake=True, out=lines.append)
    r1 = res["run1"]
    assert r1.analyzed == 12 and r1.skipped == 0
    phish = _by_sender(r1.results, "paypa1")
    assert phish.analysis.category == "Spam" and phish.action.kind == "delete"
    assert phish.analysis.spam_score >= 80
    news = _by_sender(r1.results, "devweekly")
    assert news.analysis.category == "Newsletters"
    assert news.action.kind == "unsubscribe" and news.action.unsubscribe.method == "one_click"
    job = _by_sender(r1.results, "knoxsoftware")
    assert job.analysis.category == "Work/Jobs" and job.action.kind == "reply"
    assert _by_sender(r1.results, "cloudhost").analysis.category == "Receipts"
    assert _by_sender(r1.results, "notifications@github").action is None

    # Nothing executed until approved; then exactly what was approved.
    assert res["run2"].executed == 8 and res["run2"].rejected == 1
    mail = res["mail"]
    assert len(mail.trashed) >= 5 and len(res["http"].calls) == 1
    assert any("Tuesday after 1pm" in m["body"] for m in mail.sent)
    assert not any("gearhub" in m["to"] for m in mail.sent)  # rejected unsubscribe

    # Learning: rule proposed, approved, then applied to new mail.
    assert res["run2"].rules_proposed == 1
    assert res["run3"].rule_actions == 1 and "demo13" in mail.trashed
    learner = res["learner"]
    assert learner.counts.category_corrections == 1 and learner.counts.spam_marks == 1
    rounds = res["rounds"]
    assert rounds[-1].spam_accuracy >= rounds[0].spam_accuracy
    assert rounds[-1].spam_weight > rounds[0].spam_weight
    assert rounds[-1].category_accuracy and rounds[-1].category_accuracy > 0.6
    text = "\n".join(lines)
    assert "Category" in text and "Spam acc" in text


def test_cli_demo_runs_offline(capsys) -> None:  # type: ignore[no-untyped-def]
    assert main(["--demo", "--fake-llm"]) == 0
    assert "InboxPilot demo" in capsys.readouterr().out


def test_real_run_without_credentials_fails_cleanly(capsys, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    for v in ("APPROVAL_REPO", "APPROVAL_TOKEN", "APPROVER_LOGIN"):
        monkeypatch.delenv(v, raising=False)
    assert main([]) == 1
    assert "APPROVAL_REPO" in capsys.readouterr().err


def test_logs_never_contain_email_content(cfg, caplog) -> None:  # type: ignore[no-untyped-def]
    logger = setup_logging()
    logger.propagate = True
    emails = load_demo_emails()
    pipe = Pipeline(
        cfg,
        FakeMail(emails),
        LLMRouter([FakeLLM()]),
        InMemoryApprovals("jeff"),
        "jeff",
        Learner(cfg, LearningState()),
        MemoryStore(),
    )
    with caplog.at_level(logging.DEBUG, logger="inbox_pilot"):
        pipe.run()
    logs = caplog.text
    assert "run summary" in logs
    for e in emails:
        assert e.subject not in logs
        assert e.sender_address not in logs
        assert e.id not in logs or opaque_id(e.id) in logs
        assert e.body_text[:30] not in logs


def test_dry_run_changes_nothing(cfg) -> None:  # type: ignore[no-untyped-def]
    mail = FakeMail(load_demo_emails())
    q = InMemoryApprovals("jeff")
    report = Pipeline(cfg, mail, LLMRouter([FakeLLM()]), q, "jeff", dry_run=True).run()
    assert report.analyzed == 12 and report.issues_opened == 0 and q.issues == {}
    assert all(lbls == {"INBOX", "UNREAD"} for lbls in mail.labels.values())


def test_stats_hides_words_in_ci(cfg, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    out: list[str] = []
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    res = run_stats(cfg, None, out=out.append)
    assert res["spam_cv"] is not None
    text = "\n".join(out)
    assert "cross-validated accuracy" in text and "(words hidden in CI logs)" in text
    assert "prize" not in text


@pytest.mark.parametrize("flag", ["--stats"])
def test_cli_stats(flag, capsys, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.delenv("APPROVAL_REPO", raising=False)
    assert main([flag]) == 0
    assert "learning stats" in capsys.readouterr().out
