import pytest

from inbox_pilot.fakes import FakeResponse, RecordingSession
from inbox_pilot.unsubscribe import is_safe_url, one_click_unsubscribe, parse_list_unsubscribe

ONE_CLICK = "List-Unsubscribe=One-Click"


def test_one_click_preferred_when_post_header_present() -> None:
    info = parse_list_unsubscribe(
        "<mailto:u@list.com?subject=unsub>, <https://list.com/u/123>", ONE_CLICK
    )
    assert info.method == "one_click"
    assert info.url == "https://list.com/u/123"


def test_mailto_when_no_post_header() -> None:
    info = parse_list_unsubscribe("<https://list.com/u/1>, <mailto:u@list.com?subject=remove%20me>")
    assert info.method == "mailto"
    assert info.mailto == "u@list.com"
    assert info.mailto_subject == "remove me"
    assert info.url == "https://list.com/u/1"


def test_link_only_is_manual() -> None:
    info = parse_list_unsubscribe("<http://list.com/unsub>")
    assert info.method == "link"
    assert info.url == "http://list.com/unsub"


def test_one_click_needs_https() -> None:
    info = parse_list_unsubscribe("<http://list.com/unsub>", ONE_CLICK)
    assert info.method == "link"


@pytest.mark.parametrize("header", ["", "garbage", "<>", "<ftp://x.com/u>"])
def test_none_or_malformed(header: str) -> None:
    assert parse_list_unsubscribe(header).method == "none"


@pytest.mark.parametrize(
    "url,ok",
    [
        ("https://list.com/u", True),
        ("http://list.com/u", False),
        ("https://localhost/u", False),
        ("https://10.0.0.5/u", False),
        ("https://user:pw@list.com/u", False),
        ("https://printer.local/u", False),
    ],
)
def test_is_safe_url(url: str, ok: bool) -> None:
    assert is_safe_url(url) is ok


def test_one_click_post_follows_rfc8058() -> None:
    session = RecordingSession([FakeResponse(202)])
    assert one_click_unsubscribe("https://list.com/u/1", session) == 202
    call = session.calls[0]
    assert call["method"] == "POST"
    assert call["data"] == "List-Unsubscribe=One-Click"
    assert call["headers"]["Content-Type"] == "application/x-www-form-urlencoded"
    assert call["allow_redirects"] is False


def test_one_click_refuses_unsafe_url() -> None:
    with pytest.raises(ValueError):
        one_click_unsubscribe("https://127.0.0.1/u", RecordingSession())
