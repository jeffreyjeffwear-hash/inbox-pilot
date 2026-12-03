"""List-Unsubscribe parsing (RFC 2369) and one-click unsubscribe (RFC 8058)."""

from __future__ import annotations

import ipaddress
import re
from typing import Any, Protocol
from urllib.parse import parse_qs, unquote, urlparse

from .models import UnsubscribeInfo

_ENTRY_RE = re.compile(r"<\s*([^>]+?)\s*>")


class HttpSession(Protocol):
    def post(self, url: str, **kwargs: Any) -> Any: ...


def parse_list_unsubscribe(header: str, post_header: str = "") -> UnsubscribeInfo:
    """Pick the best unsubscribe method.

    Priority: RFC 8058 one-click HTTPS POST (requires List-Unsubscribe-Post)
    > mailto > plain web link (manual) > none.
    """
    entries = _ENTRY_RE.findall(header or "")
    https = [e for e in entries if e.lower().startswith("https://")]
    http_any = [e for e in entries if e.lower().startswith(("https://", "http://"))]
    mailtos = [e for e in entries if e.lower().startswith("mailto:")]
    one_click = "list-unsubscribe=one-click" in (post_header or "").lower().replace(" ", "")

    if one_click and https and is_safe_url(https[0]):
        return UnsubscribeInfo(method="one_click", url=https[0])
    if mailtos:
        parsed = urlparse(mailtos[0])
        address = unquote(parsed.path)
        if "@" in address:
            q = parse_qs(parsed.query)
            return UnsubscribeInfo(
                method="mailto",
                mailto=address,
                mailto_subject=q.get("subject", ["unsubscribe"])[0],
                mailto_body=q.get("body", ["unsubscribe"])[0],
                url=http_any[0] if http_any else "",
            )
    if http_any:
        return UnsubscribeInfo(method="link", url=http_any[0])
    return UnsubscribeInfo(method="none")


def is_safe_url(url: str) -> bool:
    """HTTPS only, no credentials, no localhost / private / literal IP hosts."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        return False
    host = parsed.hostname.lower()
    if host in {"localhost"} or host.endswith((".local", ".internal", ".localhost")):
        return False
    try:
        ipaddress.ip_address(host.strip("[]"))
        return False  # literal IPs are never legitimate unsubscribe hosts
    except ValueError:
        return True


def one_click_unsubscribe(url: str, session: HttpSession, timeout: float = 20.0) -> int:
    """Perform the RFC 8058 POST. Returns the HTTP status code."""
    if not is_safe_url(url):
        raise ValueError("unsafe unsubscribe URL")
    resp = session.post(
        url,
        data="List-Unsubscribe=One-Click",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=timeout,
        allow_redirects=False,
    )
    return int(resp.status_code)
