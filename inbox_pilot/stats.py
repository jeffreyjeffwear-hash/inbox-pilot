"""`python -m inbox_pilot --stats`: what the agent has learned (counts and accuracy)."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable
from typing import Any

from .config import Config
from .learn import Learner, bootstrap_examples, load_state


def _readable(token: str, reveal: bool) -> str:
    def one(t: str) -> str:
        if t.startswith("__hdr_"):
            return "header:" + t[6:].replace("_", "-")
        if t.startswith("__dom_"):
            return ("domain:" + t[6:]) if reveal else "(a sender domain)"
        return t if reveal else "(word)"

    return " + ".join(one(t) for t in token.split())


def run_stats(
    cfg: Config, store: Any | None, show_signals: bool = False, out: Callable[[str], None] = print
) -> dict[str, Any]:
    in_ci = os.environ.get("GITHUB_ACTIONS") == "true"
    reveal = show_signals or not in_ci  # never print learned words into public CI logs
    if store is not None:
        state, model = load_state(store)
        source = "private store"
    else:
        from .learn import LearningState

        state, model = LearningState(), None
        source = "none configured (bootstrap data only)"
    learner = Learner(cfg, state, model)
    m = learner.train_if_needed(force=True)
    w = learner.weights()
    by_source = Counter(e.get("source", "?") for e in state.examples)
    spam_n = sum(1 for e in state.examples if e.get("spam") in (0, 1))
    cat_n = sum(1 for e in state.examples if e.get("category"))
    rules = Counter(r["status"] for r in state.rules)

    def pct(v: float | None) -> str:
        return "n/a (needs more examples)" if v is None else f"{v:.1%}"

    out(f"InboxPilot learning stats · data: {source}")
    out(
        f"  personal examples : {len(state.examples)} "
        f"(spam-labelled {spam_n}, category-labelled {cat_n})"
    )
    out(
        "  by source         : "
        + (", ".join(f"{k}={v}" for k, v in sorted(by_source.items())) or "none yet")
    )
    out(f"  bootstrap examples: {len(bootstrap_examples())}")
    out(f"  spam model        : cross-validated accuracy {pct(m.spam_cv_accuracy)}")
    out(f"  category model    : cross-validated accuracy {pct(m.category_cv_accuracy)}")
    out(
        f"  blend weights     : local spam {w.spam_local:.2f}, local category "
        f"{w.category_local:.2f}"
    )
    out(f"  tracked messages  : {len(state.tracked)} · reply style samples: {len(state.style)}")
    out(
        "  sender rules      : "
        + (", ".join(f"{k}={v}" for k, v in sorted(rules.items())) or "none")
    )
    signals = m.top_spam_signals(10)
    if signals:
        out("  top spam signals  :" + ("" if reveal else " (words hidden in CI logs)"))
        for tok, coef in signals:
            out(f"     {coef:+.2f}  {_readable(tok, reveal)}")
    return {
        "examples": len(state.examples),
        "spam_cv": m.spam_cv_accuracy,
        "category_cv": m.category_cv_accuracy,
        "signals": signals,
    }
