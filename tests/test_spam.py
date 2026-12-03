from inbox_pilot.spam import base_domain, extract_links, header_signals, parse_auth_results

from .conftest import make_email


def test_clean_email_scores_zero() -> None:
    sig = header_signals(make_email())
    assert sig.score == 0
    assert sig.flags == []


def test_phishing_signals_stack_up() -> None:
    email = make_email(
        sender="PayPal Support <service@secure-paypa1.com>",
        reply_to="x@other-domain.ru",
        body_html='<a href="http://evil.example.net/login">https://www.paypal.com/signin</a>',
        headers={
            "authentication-results": (
                "mx; spf=fail smtp.mailfrom=secure-paypa1.com; dkim=none; dmarc=fail"
            )
        },
    )
    sig = header_signals(email)
    for flag in (
        "dmarc_fail",
        "spf_fail",
        "replyto_mismatch",
        "display_name_spoof",
        "link_text_mismatch",
    ):
        assert flag in sig.flags
    assert sig.score == 100
    assert sig.reasons[0].startswith("DMARC")


def test_missing_auth_and_ip_link() -> None:
    email = make_email(headers={}, body_text="go to http://192.168.4.20/pay now")
    sig = header_signals(email)
    assert "no_auth_results" in sig.flags and "ip_link" in sig.flags


def test_dkim_pass_wins_when_any_signature_passes() -> None:
    res = parse_auth_results("spf=pass; dkim=fail header.d=a.com; dkim=pass header.d=b.com")
    assert res == {"spf": "pass", "dkim": "pass"}


def test_reply_to_same_domain_is_fine_and_subdomains_match() -> None:
    sig = header_signals(make_email(sender="a@mail.good.com", reply_to="b@good.com"))
    assert "replyto_mismatch" not in sig.flags
    assert base_domain("news.bbc.co.uk") == "bbc.co.uk"


def test_extract_links_handles_bad_html() -> None:
    links = extract_links('<a href="https://x.com">x.com</a><a href=', "see https://y.org/z")
    assert ("https://x.com", "x.com") in links
    assert ("https://y.org/z", "") in links


def test_shortener_and_suspicious_tld() -> None:
    sig = header_signals(
        make_email(sender="win@prizes.top", body_html='<a href="https://bit.ly/abc">Claim</a>')
    )
    assert {"shortener_link", "suspicious_tld"} <= set(sig.flags)
