import dataclasses

import pytest

from inbox_pilot.approvals import (
    BOT_PREFIX,
    Comment,
    GitHubApprovals,
    InMemoryApprovals,
    parse_decision,
    parse_metadata,
    render_action_issue,
    result_comment,
    select_decision,
)
from inbox_pilot.fake_llm import FakeLLM
from inbox_pilot.fakes import FakeMail, FakeResponse, RecordingSession
from inbox_pilot.llm import LLMRouter
from inbox_pilot.models import Analysis, ProposedAction
from inbox_pilot.pipeline import Pipeline, RunReport

from .conftest import make_email

JEFF = "jeffreyjeffwear-hash"


@pytest.mark.parametrize(
    "text,kind,edited",
    [
        ("approve", "approve", ""),
        ("Approve.", "approve", ""),
        ("/approve", "approve", ""),
        ("APPROVED!", "approve", ""),
        ("reject", "reject", ""),
        (
            "approve\nHi Dana,\n\nTuesday works.\nJeff",
            "approve",
            "Hi Dana,\n\nTuesday works.\nJeff",
        ),
        ("\n\n  approve  \n  edited text  ", "approve", "edited text"),
    ],
)
def test_parse_decision(text: str, kind: str, edited: str) -> None:
    d = parse_decision(text)
    assert d is not None and d.kind == kind and d.edited_text == edited


@pytest.mark.parametrize(
    "text",
    [
        "",
        "I approve",
        "don't approve",
        "approve this later please",
        "looks good",
        "rejection reasons",
    ],
)
def test_parse_decision_ignores_non_commands(text: str) -> None:
    assert parse_decision(text) is None


def test_select_decision_only_from_approver_and_after_last_result() -> None:
    comments = [
        Comment(1, JEFF, "approve"),
        Comment(2, JEFF, result_comment("Failed (HttpError). Comment approve again.")),
        Comment(3, "random-user", "approve"),
    ]
    assert select_decision(comments, JEFF) is None  # stranger + old approval ignored
    comments.append(Comment(4, JEFF, "reject"))
    comments.append(Comment(5, JEFF, "approve"))
    d = select_decision(comments, JEFF)
    assert d is not None and d.kind == "approve"  # latest wins
    assert select_decision([Comment(1, JEFF, f"{BOT_PREFIX} approve")], JEFF) is None


def _analysis() -> Analysis:
    return Analysis(
        "Work/Jobs", "Interview request", 5, [], "reply", "asked a question", "Hi!\nSure.", 0, 0.05
    )


def test_issue_body_metadata_roundtrip() -> None:
    email = make_email(id="abc", thread_id="t9", subject="Interview")
    action = ProposedAction("reply", "abc", "t9", "asked", reply_draft="Hi!\nSure.")
    title, body = render_action_issue(action, email, _analysis())
    assert title.startswith("[reply]")
    assert "```text\nHi!\nSure.\n```" in body
    assert "- [ ] Comment `approve`" in body
    meta = parse_metadata(body)
    assert meta == {
        "v": 1,
        "kind": "reply",
        "message_id": "abc",
        "thread_id": "t9",
        "category": "Work/Jobs",
        "spam_score": 5,
    }
    assert parse_metadata("no meta here") is None
    assert parse_metadata('<!-- inbox-pilot:meta {"kind":"rm -rf"} -->') is None


def _pipeline(mail: FakeMail, q: InMemoryApprovals, cfg, http=None) -> Pipeline:  # type: ignore[no-untyped-def]
    return Pipeline(cfg, mail, LLMRouter([FakeLLM()]), q, JEFF, http=http)


def test_approved_reply_uses_edited_text_and_closes_issue(cfg) -> None:  # type: ignore[no-untyped-def]
    email = make_email(id="m1", subject="Interview?", sender="Dana <dana@corp.com>")
    mail, q = FakeMail([email]), InMemoryApprovals(JEFF)
    _, body = render_action_issue(
        ProposedAction("reply", "m1", "t1", "q", reply_draft="Draft"), email, _analysis()
    )
    n = q.open_issue("[reply] x", body, ["reply"])
    q.comment(n, "approve\nMy own words.\nJeff")
    report = RunReport()
    _pipeline(mail, q, cfg).process_approvals(q.list_open(), report)
    assert report.executed == 1
    assert mail.sent == [
        {"to": "dana@corp.com", "subject": "Re: Interview?", "body": "My own words.\nJeff"}
    ]
    assert q.issues[n]["state"] == "closed" and "done" in q.issues[n]["labels"]
    assert "Reply sent" in q.issues[n]["comments"][-1].body


def test_reject_and_stranger_approval(cfg) -> None:  # type: ignore[no-untyped-def]
    email = make_email(id="m1")
    mail, q = FakeMail([email]), InMemoryApprovals(JEFF)
    _, body = render_action_issue(
        ProposedAction("delete", "m1", "t1", "spam"),
        email,
        dataclasses.replace(_analysis(), spam_score=95),
    )
    a = q.open_issue("[delete] a", body, ["delete"])
    b = q.open_issue("[delete] b", body, ["delete"])
    q.comment(a, "reject")
    q.comment(b, "approve", user="attacker")
    report = RunReport()
    _pipeline(mail, q, cfg).process_approvals(q.list_open(), report)
    assert mail.trashed == []
    assert report.rejected == 1
    assert q.issues[a]["state"] == "closed" and q.issues[b]["state"] == "open"


def test_unsubscribe_target_comes_from_gmail_not_issue(cfg) -> None:  # type: ignore[no-untyped-def]
    email = make_email(
        id="m1",
        headers={
            "list-unsubscribe": "<https://news.com/u/1>",
            "list-unsubscribe-post": "List-Unsubscribe=One-Click",
        },
    )
    mail, q = FakeMail([email]), InMemoryApprovals(JEFF)
    body = (
        '<!-- inbox-pilot:meta {"kind":"unsubscribe","message_id":"m1","thread_id":"t1"} -->'
        "\n**Method:** https://evil.example/steal"
    )
    n = q.open_issue("[unsubscribe] x", body, [])
    q.comment(n, "approve")
    http = RecordingSession([FakeResponse(200)])
    _pipeline(mail, q, cfg, http).process_approvals(q.list_open(), RunReport())
    assert [c["url"] for c in http.calls] == ["https://news.com/u/1"]


def test_failed_action_stays_open_and_needs_new_approval(cfg) -> None:  # type: ignore[no-untyped-def]
    mail, q = FakeMail([]), InMemoryApprovals(JEFF)  # message no longer exists
    n = q.open_issue(
        "[delete] x", '<!-- inbox-pilot:meta {"kind":"delete","message_id":"gone"} -->', []
    )
    q.comment(n, "approve")
    report = RunReport()
    p = _pipeline(mail, q, cfg)
    p.process_approvals(q.list_open(), report)
    assert report.failed == 1 and q.issues[n]["state"] == "open"
    report2 = RunReport()
    p.process_approvals(q.list_open(), report2)
    assert report2.failed == 0  # not retried until Jeff approves again


def test_github_client_requests() -> None:
    s = RecordingSession(
        [
            FakeResponse(201, {"number": 7}),
            FakeResponse(201, {}),
            FakeResponse(200, {}),
            FakeResponse(200, {}),
        ]
    )
    gh = GitHubApprovals("jeff/approvals", "tok", session=s)
    assert gh.open_issue("t", "b", ["delete"]) == 7
    gh.comment(7, "hi")
    gh.close(7, ["done"])
    assert s.calls[0]["url"] == "https://api.github.com/repos/jeff/approvals/issues"
    assert s.calls[0]["json"]["labels"] == ["inbox-pilot", "delete"]
    assert s.calls[0]["headers"]["Authorization"] == "Bearer tok"
    assert s.calls[-1]["method"] == "PATCH" and s.calls[-1]["json"]["state"] == "closed"
    with pytest.raises(ValueError):
        GitHubApprovals("not a repo", "tok", session=s)
