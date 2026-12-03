import base64

from inbox_pilot.fakes import FakeResponse, RecordingSession
from inbox_pilot.gmail_client import build_reply, parse_gmail_message
from inbox_pilot.store import GitHubContentsStore

from .conftest import make_email


def _b64(s: str) -> str:
    return base64.urlsafe_b64encode(s.encode()).decode().rstrip("=")


def test_parse_gmail_message_multipart_and_headers() -> None:
    msg = {
        "id": "abc",
        "threadId": "t1",
        "snippet": "snip",
        "payload": {
            "mimeType": "multipart/alternative",
            "headers": [
                {"name": "From", "value": "Dana <dana@corp.com>"},
                {"name": "Subject", "value": "Hi"},
                {"name": "Authentication-Results", "value": "spf=pass"},
                {"name": "Authentication-Results", "value": "dmarc=fail"},
                {"name": "Message-ID", "value": "<x@corp.com>"},
            ],
            "parts": [
                {"mimeType": "text/plain", "body": {"data": _b64("plain body")}},
                {"mimeType": "text/html", "body": {"data": _b64("<b>html</b>")}},
            ],
        },
    }
    e = parse_gmail_message(msg)
    assert e.id == "abc" and e.subject == "Hi" and e.body_text == "plain body"
    assert e.body_html == "<b>html</b>"
    assert e.header("authentication-results") == "spf=pass; dmarc=fail"


def test_build_reply_threads_correctly() -> None:
    e = make_email(
        subject="Interview",
        reply_to="Recruiting <jobs@corp.com>",
        message_id_header="<m1@corp.com>",
        references="<m0@corp.com>",
    )
    msg = build_reply(e, "Thanks!", "me@gmail.com")
    assert msg["To"] == "jobs@corp.com" and msg["Subject"] == "Re: Interview"
    assert msg["In-Reply-To"] == "<m1@corp.com>"
    assert msg["References"] == "<m0@corp.com> <m1@corp.com>"
    assert build_reply(make_email(subject="Re: x"), "y", "me@x.com")["Subject"] == "Re: x"


def test_github_contents_store_read_write() -> None:
    s = RecordingSession(
        [
            FakeResponse(404),  # first read: file missing
            FakeResponse(201, {"content": {"sha": "s1"}}),  # create
            FakeResponse(200, {"content": {"sha": "s2"}}),  # update
        ]
    )
    store = GitHubContentsStore("jeff/approvals", "tok", "inbox-pilot-data", session=s)
    store.write("state.json", b"{}", "msg")
    store.write("state.json", b'{"a":1}', "msg")
    create, update = s.calls[1], s.calls[2]
    assert create["url"].endswith("/repos/jeff/approvals/contents/inbox-pilot-data/state.json")
    assert "sha" not in create["json"] and update["json"]["sha"] == "s1"
    assert base64.b64decode(update["json"]["content"]) == b'{"a":1}'
    s2 = RecordingSession([FakeResponse(200, {"sha": "q", "content": base64.b64encode(b"hi")})])
    assert GitHubContentsStore("a/b", "t", "p", session=s2).read("x") == b"hi"
