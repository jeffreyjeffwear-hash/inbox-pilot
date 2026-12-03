"""Header and link based spam/phishing signals (no network, deterministic)."""

from __future__ import annotations

import contextlib
import ipaddress
import re
from dataclasses import dataclass
from email.utils import parseaddr
from html.parser import HTMLParser
from urllib.parse import urlparse

from .models import Email

SHORTENERS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "rb.gy",
    "cutt.ly",
    "shorturl.at",
}
SUSPICIOUS_TLDS = {
    "zip",
    "mov",
    "top",
    "xyz",
    "click",
    "country",
    "gq",
    "tk",
    "ml",
    "cf",
    "work",
    "rest",
    "cam",
    "loan",
}
BRANDS = [
    "paypal",
    "apple",
    "microsoft",
    "amazon",
    "google",
    "netflix",
    "chase",
    "wellsfargo",
    "bankofamerica",
    "irs",
    "usps",
    "fedex",
    "dhl",
    "coinbase",
    "venmo",
    "docusign",
]
TWO_PART_SUFFIXES = {"co.uk", "com.au", "co.jp", "co.in", "com.br", "co.nz", "ac.uk", "org.uk"}

_AUTH_RE = re.compile(r"\b(spf|dkim|dmarc)\s*=\s*([a-z]+)", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)
_DOMAINISH_RE = re.compile(r"\b([a-z0-9-]+\.(?:com|net|org|io|co|us|gov))\b", re.IGNORECASE)

# (flag, points, human reason)
WEIGHTS: dict[str, tuple[int, str]] = {
    "spf_fail": (20, "SPF failed: sender server not authorised for this domain"),
    "spf_softfail": (10, "SPF softfail"),
    "dkim_fail": (20, "DKIM signature failed"),
    "dkim_none": (8, "No DKIM signature"),
    "dmarc_fail": (30, "DMARC failed: From domain could be spoofed"),
    "no_auth_results": (5, "No Authentication-Results header"),
    "replyto_mismatch": (15, "Reply-To goes to a different domain than From"),
    "display_name_spoof": (15, "Display name impersonates a brand/domain it is not sent from"),
    "link_text_mismatch": (20, "Link text shows one domain but points to another"),
    "ip_link": (15, "Link points to a raw IP address"),
    "punycode_link": (15, "Link uses a punycode (look-alike) domain"),
    "suspicious_tld": (10, "Link or sender uses a high-abuse top-level domain"),
    "shortener_link": (5, "Link uses a URL shortener"),
}


@dataclass(frozen=True)
class HeaderSignals:
    score: int  # 0-100
    reasons: list[str]
    flags: list[str]


def base_domain(host: str) -> str:
    host = host.lower().strip(".").split(":")[0]
    parts = host.split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in TWO_PART_SUFFIXES:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def domain_of(address: str) -> str:
    addr = parseaddr(address)[1]
    return base_domain(addr.rsplit("@", 1)[1]) if "@" in addr else ""


def parse_auth_results(value: str) -> dict[str, str]:
    """Return {'spf': 'pass', 'dkim': 'fail', ...}. dkim=pass wins if any signature passed."""
    out: dict[str, str] = {}
    for mech, result in _AUTH_RE.findall(value or ""):
        mech, result = mech.lower(), result.lower()
        if mech == "dkim" and out.get("dkim") == "pass":
            continue
        if mech not in out or (mech == "dkim" and result == "pass"):
            out[mech] = result
    return out


class _LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self._href = dict(attrs).get("href") or ""
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href is not None:
            self.links.append((self._href, "".join(self._text).strip()))
            self._href = None


def extract_links(html: str, text: str = "") -> list[tuple[str, str]]:
    """(href, anchor_text) pairs from HTML anchors plus bare URLs in plain text."""
    links: list[tuple[str, str]] = []
    if html:
        parser = _LinkParser()
        with contextlib.suppress(Exception):  # malformed HTML must never crash the run
            parser.feed(html)
        links.extend(parser.links)
    links.extend((u, "") for u in _URL_RE.findall(text or ""))
    return links


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def _link_flags(links: list[tuple[str, str]]) -> set[str]:
    flags: set[str] = set()
    for href, anchor in links:
        parsed = urlparse(href.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            continue
        host = parsed.hostname.lower()
        if _is_ip(host):
            flags.add("ip_link")
            continue
        if "xn--" in host:
            flags.add("punycode_link")
        if host.rsplit(".", 1)[-1] in SUSPICIOUS_TLDS:
            flags.add("suspicious_tld")
        if base_domain(host) in SHORTENERS:
            flags.add("shortener_link")
        shown = _URL_RE.search(anchor) or _DOMAINISH_RE.search(anchor)
        if shown:
            shown_host = urlparse(shown.group(0)).hostname or shown.group(0)
            if base_domain(shown_host) != base_domain(host):
                flags.add("link_text_mismatch")
    return flags


def header_signals(email: Email) -> HeaderSignals:
    flags: set[str] = set()
    auth_header = email.header("authentication-results")
    if not auth_header:
        flags.add("no_auth_results")
    else:
        auth = parse_auth_results(auth_header)
        if auth.get("spf") in {"fail", "permerror"}:
            flags.add("spf_fail")
        elif auth.get("spf") == "softfail":
            flags.add("spf_softfail")
        if auth.get("dkim") in {"fail", "permerror"}:
            flags.add("dkim_fail")
        elif auth.get("dkim") in {None, "none"}:
            flags.add("dkim_none")
        if auth.get("dmarc") in {"fail", "quarantine", "reject"}:
            flags.add("dmarc_fail")

    from_domain = domain_of(email.sender)
    if email.reply_to:
        rt_domain = domain_of(email.reply_to)
        if rt_domain and from_domain and rt_domain != from_domain:
            flags.add("replyto_mismatch")

    name = email.sender_name.lower().replace(" ", "")
    compact_domain = from_domain.replace("-", "").replace(".", "")
    for brand in BRANDS:
        if brand in name and brand not in compact_domain:
            flags.add("display_name_spoof")
            break
    m = _DOMAINISH_RE.search(email.sender_name)
    if m and base_domain(m.group(1)) != from_domain:
        flags.add("display_name_spoof")
    if from_domain.rsplit(".", 1)[-1] in SUSPICIOUS_TLDS:
        flags.add("suspicious_tld")

    flags |= _link_flags(extract_links(email.body_html, email.body_text))
    ordered = sorted(flags, key=lambda f: -WEIGHTS[f][0])
    score = min(100, sum(WEIGHTS[f][0] for f in ordered))
    return HeaderSignals(score=score, reasons=[WEIGHTS[f][1] for f in ordered], flags=ordered)
