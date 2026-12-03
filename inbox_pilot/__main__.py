"""Command line entry point: `python -m inbox_pilot [--demo | --stats] [...]`."""

from __future__ import annotations

import argparse
import os
import sys

from .config import load_config
from .log import safe_error, setup_logging


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="inbox_pilot", description="AI email agent for Gmail")
    ap.add_argument("--demo", action="store_true", help="run on a bundled fake inbox (offline)")
    ap.add_argument("--stats", action="store_true", help="show what the agent has learned")
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--dry-run", action="store_true", help="classify only, change nothing")
    ap.add_argument("--fake-llm", action="store_true", help="demo: force the offline fake LLM")
    ap.add_argument(
        "--data-dir",
        default=None,
        help="local folder for learning data instead of the private repo (dev only)",
    )
    ap.add_argument(
        "--show-signals",
        action="store_true",
        help="--stats: print learned words even inside GitHub Actions",
    )
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    logger = setup_logging(args.verbose)
    cfg = load_config(args.config)

    if args.demo:
        import logging

        from .demo import run_demo

        if not args.verbose:
            logger.setLevel(logging.WARNING)  # keep the demo output readable
        run_demo(cfg, force_fake=args.fake_llm)
        return 0

    from .store import EncryptedStore, LocalDirStore, store_from_env

    def make_store():  # type: ignore[no-untyped-def]
        if args.data_dir:
            local = LocalDirStore(args.data_dir)
            key = os.environ.get("LEARNING_KEY")
            return EncryptedStore(local, key) if key else local
        return store_from_env(cfg.learning.data_path)

    if args.stats:
        from .stats import run_stats

        run_stats(cfg, make_store(), show_signals=args.show_signals)
        return 0

    try:
        from .approvals import GitHubApprovals
        from .gmail_client import GmailClient, require_env
        from .learn import Learner, load_state
        from .llm import build_router
        from .pipeline import Pipeline

        env = require_env("APPROVAL_REPO", "APPROVAL_TOKEN", "APPROVER_LOGIN")
        router = build_router(cfg.llm)
        mail = GmailClient.from_env()
        approvals = GitHubApprovals(env["APPROVAL_REPO"], env["APPROVAL_TOKEN"])
        store = make_store() if cfg.learning.enabled else None
        learner = None
        if store is not None:
            state, model = load_state(store)
            learner = Learner(cfg, state, model)
        Pipeline(
            cfg,
            mail,
            router,
            approvals,
            env["APPROVER_LOGIN"],
            learner,
            store,
            dry_run=args.dry_run or cfg.dry_run,
        ).run()
    except Exception as exc:  # message may contain data; print the type only
        from .gmail_client import MissingCredentialsError
        from .llm import LLMError

        safe = isinstance(exc, MissingCredentialsError) or (
            type(exc) is LLMError and "no LLM provider" in str(exc)
        )
        logger.error("run failed: %s", str(exc) if safe else safe_error(exc))
        if args.verbose and os.environ.get("GITHUB_ACTIONS") != "true":
            raise
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
