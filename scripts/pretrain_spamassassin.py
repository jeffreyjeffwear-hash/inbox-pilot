#!/usr/bin/env python3
"""Optional: pretrain the local spam model on the public SpamAssassin corpus.

Downloads the corpus at runtime (nothing is committed to this repo), extracts
features (subject + snippet, sender domain, header flags) and writes them as
`pretrain.jsonl`. Upload to your PRIVATE store so every run uses it:

    python scripts/pretrain_spamassassin.py --out pretrain.jsonl
    python scripts/pretrain_spamassassin.py --upload   # needs APPROVAL_REPO + APPROVAL_TOKEN

Corpus: https://spamassassin.apache.org/old/publiccorpus/ (see its readme for terms).
"""

from __future__ import annotations

import argparse
import email
import email.policy
import io
import json
import random
import sys
import tarfile
from email.utils import parseaddr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BASE = "https://spamassassin.apache.org/old/publiccorpus/"
ARCHIVES = {
    "20030228_easy_ham.tar.bz2": 0,
    "20030228_hard_ham.tar.bz2": 0,
    "20030228_spam.tar.bz2": 1,
    "20050311_spam_2.tar.bz2": 1,
}


def _features(raw: bytes, label: int) -> dict[str, object] | None:
    from inbox_pilot.models import Email
    from inbox_pilot.spam import domain_of, header_signals

    try:
        msg = email.message_from_bytes(raw, policy=email.policy.default)
        body = msg.get_body(preferencelist=("plain", "html"))
        text = body.get_content() if body else ""
    except Exception:
        return None
    headers = {k.lower(): str(v) for k, v in msg.items()}
    e = Email(
        id="x",
        thread_id="x",
        sender=headers.get("from", ""),
        subject=headers.get("subject", ""),
        body_text=str(text)[:2000],
        reply_to=headers.get("reply-to", ""),
        headers=headers,
    )
    sig = header_signals(e)
    flags = [f for f in sig.flags if f not in {"no_auth_results", "dkim_none"}]  # 2003-era mail
    snippet = " ".join(str(text).split())[:300]
    if not parseaddr(e.sender)[1]:
        return None
    return {
        "text": f"{e.subject} {snippet}".strip(),
        "sender_domain": domain_of(e.sender),
        "flags": flags,
        "spam": label,
        "source": "pretrain",
        "weight": 0.5,
    }


def build(limit_per_archive: int, seed: int) -> list[dict[str, object]]:
    import requests

    rng = random.Random(seed)
    out: list[dict[str, object]] = []
    for name, label in ARCHIVES.items():
        print(f"downloading {name} ...", file=sys.stderr)
        resp = requests.get(BASE + name, timeout=120)
        resp.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:bz2") as tar:
            members = [m for m in tar.getmembers() if m.isfile() and "cmds" not in m.name]
            rng.shuffle(members)
            for m in members[:limit_per_archive]:
                f = tar.extractfile(m)
                if f and (ex := _features(f.read(), label)):
                    out.append(ex)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default="pretrain.jsonl")
    ap.add_argument("--limit", type=int, default=600, help="messages per archive")
    ap.add_argument("--upload", action="store_true", help="upload to the private store")
    args = ap.parse_args()
    examples = build(args.limit, seed=0)
    data = "".join(json.dumps(e) + "\n" for e in examples).encode()
    Path(args.out).write_bytes(data)
    print(f"wrote {len(examples)} examples to {args.out}", file=sys.stderr)
    if args.upload:
        from inbox_pilot.config import load_config
        from inbox_pilot.store import store_from_env

        store = store_from_env(load_config().learning.data_path)
        if store is None:
            print("set APPROVAL_REPO and APPROVAL_TOKEN to upload", file=sys.stderr)
            return 2
        store.write("pretrain.jsonl", data, "inbox-pilot: add SpamAssassin pretrain set")
        print("uploaded pretrain.jsonl to the private store", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
