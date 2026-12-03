"""Private persistence for learning data.

Blobs (examples.jsonl, state.json, model.joblib) live in the PRIVATE approvals
repo via the GitHub contents API - never in the public code repo. If the
LEARNING_KEY env var holds a Fernet key, every blob is encrypted and
authenticated before upload.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any, Protocol

from .log import SafeMessageError

_ENC_MAGIC = b"IPENC1:"


class BlobStore(Protocol):
    @property
    def encrypted(self) -> bool: ...
    def read(self, name: str) -> bytes | None: ...
    def write(self, name: str, data: bytes, message: str) -> None: ...


class MemoryStore:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    @property
    def encrypted(self) -> bool:
        return False

    def read(self, name: str) -> bytes | None:
        return self.blobs.get(name)

    def write(self, name: str, data: bytes, message: str) -> None:
        self.blobs[name] = data


class LocalDirStore:
    """For local development (`--data-dir`). Keep the directory out of git."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    @property
    def encrypted(self) -> bool:
        return False

    def read(self, name: str) -> bytes | None:
        p = self.root / name
        return p.read_bytes() if p.exists() else None

    def write(self, name: str, data: bytes, message: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / name).write_bytes(data)


class GitHubContentsStore:
    API = "https://api.github.com"

    def __init__(self, repo: str, token: str, prefix: str, session: Any | None = None) -> None:
        if session is None:
            import requests

            session = requests.Session()
        self._s = session
        self.repo = repo
        self.prefix = prefix.strip("/")
        self._h = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        self._sha: dict[str, str] = {}

    @property
    def encrypted(self) -> bool:
        return False

    def _url(self, name: str) -> str:
        return f"{self.API}/repos/{self.repo}/contents/{self.prefix}/{name}"

    def read(self, name: str) -> bytes | None:
        resp = self._s.get(self._url(name), headers=self._h, timeout=30)
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            raise SafeMessageError(f"GitHub contents read failed HTTP {resp.status_code}")
        data = resp.json()
        self._sha[name] = data["sha"]
        if data.get("content"):
            return base64.b64decode(data["content"])
        # Files > 1 MB come back without inline content; fetch the raw bytes.
        raw = self._s.get(
            self._url(name),
            timeout=60,
            headers={**self._h, "Accept": "application/vnd.github.raw+json"},
        )
        if raw.status_code >= 400:
            raise SafeMessageError(f"GitHub contents raw read failed HTTP {raw.status_code}")
        return bytes(raw.content)

    def write(self, name: str, data: bytes, message: str) -> None:
        if name not in self._sha:
            self.read(name)  # learn the current sha (needed to update an existing file)
        body: dict[str, Any] = {"message": message, "content": base64.b64encode(data).decode()}
        if name in self._sha:
            body["sha"] = self._sha[name]
        resp = self._s.put(self._url(name), headers=self._h, json=body, timeout=60)
        if resp.status_code >= 400:
            raise SafeMessageError(f"GitHub contents write failed HTTP {resp.status_code}")
        self._sha[name] = resp.json()["content"]["sha"]


class EncryptedStore:
    """Wraps a store with Fernet (AES-128-CBC + HMAC-SHA256) authenticated encryption."""

    def __init__(self, inner: BlobStore, key: str) -> None:
        from cryptography.fernet import Fernet

        self._inner = inner
        self._f = Fernet(key.encode())

    @property
    def encrypted(self) -> bool:
        return True

    def read(self, name: str) -> bytes | None:
        data = self._inner.read(name)
        if data is None:
            return None
        if not data.startswith(_ENC_MAGIC):
            raise SafeMessageError("stored blob is not encrypted; refusing to load")
        return self._f.decrypt(data[len(_ENC_MAGIC) :])

    def write(self, name: str, data: bytes, message: str) -> None:
        self._inner.write(name, _ENC_MAGIC + self._f.encrypt(data), message)


def store_from_env(prefix: str) -> BlobStore | None:
    repo, token = os.environ.get("APPROVAL_REPO"), os.environ.get("APPROVAL_TOKEN")
    if not repo or not token:
        return None
    store: BlobStore = GitHubContentsStore(repo, token, prefix)
    key = os.environ.get("LEARNING_KEY")
    return EncryptedStore(store, key) if key else store
