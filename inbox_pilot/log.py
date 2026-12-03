"""Privacy-safe logging.

The code repo is public, so GitHub Actions logs are public too. Rules:
  * never log subjects, bodies, names or addresses;
  * only log counts and opaque ids (a short hash of the Gmail message id);
  * log exception *types*, not messages (messages can echo request data).
"""

from __future__ import annotations

import hashlib
import logging
import sys

_LOGGER_NAME = "inbox_pilot"


def setup_logging(verbose: bool = False) -> logging.Logger:
    level = logging.DEBUG if verbose else logging.INFO
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger = logging.getLogger(_LOGGER_NAME)
    logger.handlers[:] = [handler]
    logger.setLevel(level)
    logger.propagate = False
    # Third-party libraries can log request URLs/bodies at DEBUG. Keep them quiet.
    for noisy in ("googleapiclient", "google", "urllib3", "requests", "oauthlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(_LOGGER_NAME)


def opaque_id(value: str) -> str:
    """A short, stable, non-reversible id that is safe to print in public logs."""
    return "m_" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]


class SafeMessageError(RuntimeError):
    """An error whose message we wrote ourselves and know holds no user data."""


def safe_error(exc: BaseException) -> str:
    """Describe an exception without its message (which may contain data)."""
    if isinstance(exc, SafeMessageError):
        return f"{type(exc).__name__}: {exc}"
    status = getattr(getattr(exc, "resp", None), "status", None) or getattr(exc, "status", None)
    return f"{type(exc).__name__}" + (f"(status={status})" if status else "")
