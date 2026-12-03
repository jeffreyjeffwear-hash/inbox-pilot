"""Continuous learning from Jeff's decisions and corrections.

Feedback sources (each becomes a labelled example of *features only*):
  * approval issues: approve/reject of trash, accepted or edited replies, unsubscribes;
  * Gmail corrections on recently processed mail: moving between InboxPilot/<Category>
    labels, marking Spam / Not spam, restoring something we trashed.

Learned outputs:
  * a local scikit-learn model (spam + category) blended with headers and the LLM;
  * sender rules proposed as approval issues (never active without one approval);
  * few-shot context (recent corrections, Jeff's own reply style) for LLM prompts.

All of it is persisted to the PRIVATE approvals repo (see store.py).
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import asdict, dataclass, field
from importlib import resources
from typing import Any

from .classify import LLMVerdict
from .config import Config
from .gmail_client import MailClient
from .log import get_logger, opaque_id
from .ml import LocalModel, featurize
from .models import Analysis, Email
from .spam import HeaderSignals, domain_of

SNIPPET_CHARS = 300
DAY = 86400.0


# --- state ----------------------------------------------------------------------


@dataclass
class LearningState:
    examples: list[dict[str, Any]] = field(default_factory=list)
    tracked: dict[str, dict[str, Any]] = field(default_factory=dict)
    senders: dict[str, dict[str, Any]] = field(default_factory=dict)
    rules: list[dict[str, Any]] = field(default_factory=list)
    style: list[dict[str, Any]] = field(default_factory=list)
    corrections: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    pretrain: list[dict[str, Any]] = field(default_factory=list)  # optional public corpus

    def to_json(self) -> bytes:
        d = asdict(self)
        d.pop("examples")
        d.pop("pretrain")
        return json.dumps(d, sort_keys=True).encode()

    def examples_jsonl(self) -> bytes:
        return "".join(json.dumps(e, sort_keys=True) + "\n" for e in self.examples).encode()


def load_state(store: Any) -> tuple[LearningState, LocalModel | None]:
    state = LearningState()
    raw = store.read("state.json")
    if raw:
        d = json.loads(raw)
        for k in ("tracked", "senders", "rules", "style", "corrections", "meta"):
            if k in d:
                setattr(state, k, d[k])
    ex = store.read("examples.jsonl")
    if ex:
        state.examples = [json.loads(line) for line in ex.decode().splitlines() if line.strip()]
    pre = store.read("pretrain.jsonl")
    if pre:
        state.pretrain = [json.loads(line) for line in pre.decode().splitlines() if line.strip()]
    model: LocalModel | None = None
    # Unpickling is only safe for blobs we can authenticate (Fernet). Otherwise retrain.
    if store.encrypted:
        blob = store.read("model.joblib")
        if blob:
            import joblib

            try:
                model = joblib.load(io.BytesIO(blob))
            except Exception:
                model = None
    return state, model


def save_state(store: Any, state: LearningState, model: LocalModel | None) -> None:
    store.write("examples.jsonl", state.examples_jsonl(), "inbox-pilot: update examples")
    store.write("state.json", state.to_json(), "inbox-pilot: update state")
    if model is not None:
        import joblib

        buf = io.BytesIO()
        joblib.dump(model, buf)
        store.write("model.joblib", buf.getvalue(), "inbox-pilot: update model")


def bootstrap_examples() -> list[dict[str, Any]]:
    text = resources.files("inbox_pilot").joinpath("data/bootstrap_spam.jsonl").read_text("utf-8")
    out = []
    for line in text.splitlines():
        if line.strip():
            ex = json.loads(line)
            ex.setdefault("source", "bootstrap")
            ex.setdefault("weight", 1.0)
            out.append(ex)
    return out


# --- blending -------------------------------------------------------------------


@dataclass(frozen=True)
class Weights:
    spam_local: float
    category_local: float


def _quality(acc: float | None, chance: float) -> float:
    """0 when the model is no better than chance, 1 when perfect; 0.5 if unknown."""
    if acc is None:
        return 0.5
    return max(0.0, min(1.0, (acc - chance) / (1 - chance)))


def compute_weights(model: LocalModel | None, cfg: Config) -> Weights:
    """w = w_max * n_eff / (n_eff + k) * q   (see README, "How it learns")."""
    if model is None:
        return Weights(0.0, 0.0)
    lc = cfg.learning
    spam_w = 0.0
    if model.spam is not None:
        # Generic (bootstrap/pretrain) data counts a little, capped: it isn't *your* mail.
        n_eff = model.n_personal_spam + lc.bootstrap_weight * min(model.n_bootstrap, 100)
        spam_w = lc.local_weight_max * n_eff / (n_eff + lc.local_weight_k)
        spam_w *= _quality(model.spam_cv_accuracy, 0.5)
    cat_w = 0.0
    if model.category is not None:
        k_classes = max(2, len(model.category.classes_))
        cat_w = lc.local_weight_max * model.n_category / (model.n_category + lc.local_weight_k)
        cat_w *= _quality(model.category_cv_accuracy, 1 / k_classes)
    return Weights(round(spam_w, 4), round(cat_w, 4))


def blend(
    header: HeaderSignals,
    verdict: LLMVerdict,
    model_spam: float | None,
    model_cats: dict[str, float] | None,
    weights: Weights,
    categories: list[str],
    threshold: int,
) -> Analysis:
    """Combine header score, LLM and local model into one decision.

    S = 100 * [ (1 - w_m) * (0.3*H + 0.7*L) + w_m * M ],  then  S >= 90*H when H >= 0.8
    """
    h = header.score / 100
    w_m = weights.spam_local if model_spam is not None else 0.0
    p = (1 - w_m) * (0.3 * h + 0.7 * verdict.spam_probability) + w_m * (model_spam or 0.0)
    if h >= 0.8:
        p = max(p, 0.9 * h)
    score = int(round(100 * p))

    w_c = weights.category_local if model_cats else 0.0
    probs = {c: (1 - w_c) * (1.0 if c == verdict.category else 0.0) for c in categories}
    for c, mp in (model_cats or {}).items():
        if c in probs:
            probs[c] += w_c * mp
    ranked = sorted(probs, key=lambda c: -probs[c])
    if score >= threshold and "Spam" in categories:
        category = "Spam"
    else:
        non_spam = [c for c in ranked if c != "Spam"]
        category = (
            ranked[0]
            if ranked[0] != "Spam"
            else (non_spam[0] if probs.get(non_spam[0], 0) > 0 else "Promotions")
        )
    action = verdict.suggested_action
    if score >= threshold:
        action = "delete"
    elif action == "delete":
        action = "none"
    reasons = list(dict.fromkeys(header.reasons + verdict.spam_reasons))
    if model_spam is not None and model_spam >= 0.5:
        reasons.append(f"Your learned spam model: {model_spam:.0%} likely spam")
    return Analysis(
        category=category,
        summary=verdict.summary,
        spam_score=score,
        spam_reasons=reasons[:8],
        suggested_action=action,
        action_reason=verdict.action_reason,
        reply_draft=verdict.reply_draft,
        header_score=header.score,
        llm_spam_probability=verdict.spam_probability,
    )


# --- the learner ------------------------------------------------------------------


@dataclass
class FeedbackCounts:
    category_corrections: int = 0
    spam_marks: int = 0
    not_spam_marks: int = 0
    trash_restores: int = 0
    implicit: int = 0
    approvals: int = 0
    rejections: int = 0
    edited_replies: int = 0

    def total(self) -> int:
        return sum(asdict(self).values())


class Learner:
    def __init__(
        self,
        cfg: Config,
        state: LearningState,
        model: LocalModel | None = None,
        now: float | None = None,
    ) -> None:
        self.cfg = cfg
        self.state = state
        self.model = model
        self.now = now if now is not None else time.time()
        self.changed = False
        self.counts = FeedbackCounts()

    # features ---------------------------------------------------------------
    @staticmethod
    def features_for(email: Email, header: HeaderSignals) -> dict[str, Any]:
        snippet = " ".join((email.body_text or "").split())[:SNIPPET_CHARS]
        return {
            "text": f"{email.subject} {snippet}".strip(),
            "sender_domain": domain_of(email.sender),
            "flags": list(header.flags),
            "header_score": header.score,
        }

    def add_example(
        self,
        message_id: str,
        field_name: str,
        source: str,
        features: dict[str, Any],
        spam: int | None = None,
        category: str | None = None,
        weight: float = 1.0,
    ) -> None:
        key = f"{opaque_id(message_id)}:{field_name}"
        ex = {
            "key": key,
            "source": source,
            "ts": int(self.now),
            "spam": spam,
            "category": category,
            "weight": weight,
            **features,
        }
        self.state.examples = [e for e in self.state.examples if e.get("key") != key]
        self.state.examples.append(ex)
        overflow = len(self.state.examples) - self.cfg.learning.max_examples
        if overflow > 0:
            self.state.examples = self.state.examples[overflow:]
        self.changed = True

    def _sender(self, sender: str) -> dict[str, Any]:
        return self.state.senders.setdefault(
            sender.lower(), {"approved_trash": 0, "restored": 0, "corrections": {}}
        )

    # tracking ----------------------------------------------------------------
    def track(
        self, email: Email, analysis: Analysis, features: dict[str, Any], trashed: bool = False
    ) -> None:
        self.state.tracked[email.id] = {
            "ts": self.now,
            "sender": email.sender_address,
            "features": features,
            "predicted_category": analysis.category,
            "last_category": analysis.category,
            "predicted_spam": analysis.spam_score >= self.cfg.spam_threshold,
            "last_spam": False,
            "trashed_by_us": trashed,
            "corrected": False,
        }
        if len(self.state.tracked) > self.cfg.learning.max_tracked:
            oldest = sorted(self.state.tracked, key=lambda k: self.state.tracked[k]["ts"])
            for k in oldest[: len(self.state.tracked) - self.cfg.learning.max_tracked]:
                self._expire(k)
        self.changed = True

    def _expire(self, mid: str) -> None:
        t = self.state.tracked.pop(mid)
        lc = self.cfg.learning
        if lc.implicit_feedback and not t.get("corrected") and not t.get("predicted_spam"):
            # Jeff left our label alone for the whole window: weak confirmation.
            self.add_example(
                mid,
                "category",
                "implicit",
                t["features"],
                category=t["last_category"],
                spam=0,
                weight=lc.implicit_weight,
            )
            self.counts.implicit += 1

    # Gmail corrections -------------------------------------------------------
    def capture_gmail_feedback(self, mail: MailClient) -> FeedbackCounts:
        names = mail.label_names()
        prefix = self.cfg.label_prefix + "/"
        for mid in list(self.state.tracked):
            t = self.state.tracked[mid]
            ids = mail.get_label_ids(mid)
            if ids is None:  # permanently deleted by Jeff: nothing to learn
                self.state.tracked.pop(mid)
                self.changed = True
                continue
            labels = {names.get(i, i) for i in ids}
            cats = [
                c
                for lb in labels
                if lb.startswith(prefix)
                for c in [self.cfg.category_for_label(lb)]
                if c
            ]
            current = None
            if len(cats) == 1:
                current = cats[0]
            elif len(cats) > 1:
                others = sorted(c for c in cats if c != t["last_category"])
                current = others[0] if others else None
            if current and current != t["last_category"]:
                spam = 1 if current == "Spam" else (0 if t["last_category"] == "Spam" else None)
                self.add_example(
                    mid, "category", "label_change", t["features"], category=current, spam=spam
                )
                self._note_correction(t, category=current, spam=spam)
                self._sender(t["sender"])["corrections"][current] = (
                    self._sender(t["sender"])["corrections"].get(current, 0) + 1
                )
                t["last_category"] = current
                t["corrected"] = True
                self.counts.category_corrections += 1
            spam_now = "SPAM" in ids
            if spam_now != t["last_spam"]:
                self.add_example(mid, "spam", "spam_label", t["features"], spam=int(spam_now))
                self._note_correction(t, category=None, spam=int(spam_now))
                t["last_spam"] = spam_now
                t["corrected"] = True
                if spam_now:
                    self.counts.spam_marks += 1
                else:
                    self.counts.not_spam_marks += 1
            if t["trashed_by_us"] and "TRASH" not in ids:
                # Jeff restored something we trashed: a strong "not junk" signal.
                self.add_example(mid, "spam", "trash_restore", t["features"], spam=0)
                self._note_correction(t, category=None, spam=0)
                self._sender(t["sender"])["restored"] += 1
                for r in self.state.rules:
                    if (
                        r["kind"] == "trash"
                        and r["sender"] == t["sender"]
                        and r["status"] == "active"
                    ):
                        r["status"] = "suspended"
                t["trashed_by_us"] = False
                t["corrected"] = True
                self.counts.trash_restores += 1
            if self.now - t["ts"] > self.cfg.learning.track_days * DAY:
                self._expire(mid)
        return self.counts

    def _note_correction(self, t: dict[str, Any], category: str | None, spam: int | None) -> None:
        f = t["features"]
        self.state.corrections.append(
            {
                "domain": f["sender_domain"],
                "text": f["text"][:160],
                "category": category,
                "spam": spam,
                "ts": int(self.now),
            }
        )
        self.state.corrections = self.state.corrections[-50:]
        self.changed = True

    # approval decisions ------------------------------------------------------
    def record_decision(
        self,
        meta: dict[str, Any],
        approved: bool,
        features: dict[str, Any],
        sender: str,
        draft: str = "",
        edited: str = "",
    ) -> None:
        kind, mid = meta["kind"], meta["message_id"]
        was_spam = int(meta.get("spam_score", 0)) >= self.cfg.spam_threshold
        if approved:
            self.counts.approvals += 1
        else:
            self.counts.rejections += 1
        if kind == "delete":
            if approved:
                self._sender(sender)["approved_trash"] += 1
                if mid in self.state.tracked:
                    self.state.tracked[mid]["trashed_by_us"] = True
                if was_spam:
                    self.add_example(mid, "spam", "approval", features, spam=1)
            elif was_spam:
                self.add_example(mid, "spam", "approval", features, spam=0)
                self._note_correction({"features": features}, None, 0)
        elif kind == "reply" and approved:
            text = edited or draft
            if text:
                self.state.style.append(
                    {"text": text[:800], "edited": bool(edited), "ts": int(self.now)}
                )
                self.state.style = self.state.style[-20:]
                self.counts.edited_replies += int(bool(edited))
        elif kind == "unsubscribe" and approved and meta.get("category"):
            self.add_example(
                mid, "category", "approval", features, category=str(meta["category"]), weight=0.5
            )
        self.changed = True

    # rules -------------------------------------------------------------------
    def propose_rules(self) -> list[dict[str, Any]]:
        new: list[dict[str, Any]] = []
        existing = {(r["kind"], r["sender"], r.get("category")) for r in self.state.rules}
        thr = self.cfg.learning.rule_threshold
        for sender, st in sorted(self.state.senders.items()):
            if (
                st["approved_trash"] >= thr
                and st["restored"] == 0
                and ("trash", sender, None) not in existing
            ):
                new.append(
                    {
                        "kind": "trash",
                        "sender": sender,
                        "category": None,
                        "evidence": st["approved_trash"],
                    }
                )
            for cat, n in sorted(st["corrections"].items()):
                if n >= thr and ("label", sender, cat) not in existing:
                    new.append({"kind": "label", "sender": sender, "category": cat, "evidence": n})
        for r in new:
            r.update(
                {
                    "id": f"r{len(self.state.rules) + 1}",
                    "status": "proposed",
                    "issue": None,
                    "ts": int(self.now),
                }
            )
            self.state.rules.append(r)
            self.changed = True
        return new

    def rule(self, rule_id: str) -> dict[str, Any] | None:
        return next((r for r in self.state.rules if r["id"] == rule_id), None)

    def set_rule_status(self, rule_id: str, status: str) -> None:
        r = self.rule(rule_id)
        if r:
            r["status"] = status
            self.changed = True

    def active_rules_for(self, sender: str) -> list[dict[str, Any]]:
        return [
            r for r in self.state.rules if r["status"] == "active" and r["sender"] == sender.lower()
        ]

    # model -------------------------------------------------------------------
    def train_if_needed(self, force: bool = False) -> LocalModel:
        fingerprint = f"{len(self.state.examples)}:{sum(e['ts'] for e in self.state.examples)}"
        if (
            self.model is not None
            and not force
            and self.state.meta.get("trained_fingerprint") == fingerprint
        ):
            return self.model
        self.model = LocalModel.train(
            bootstrap_examples() + self.state.pretrain + self.state.examples
        )
        self.state.meta["trained_fingerprint"] = fingerprint
        self.state.meta["spam_cv_accuracy"] = self.model.spam_cv_accuracy
        self.state.meta["category_cv_accuracy"] = self.model.category_cv_accuracy
        self.changed = True
        get_logger().info(
            "learning: retrained on %d personal examples (spam cv acc=%s, category cv acc=%s)",
            len(self.state.examples),
            _fmt(self.model.spam_cv_accuracy),
            _fmt(self.model.category_cv_accuracy),
        )
        return self.model

    def weights(self) -> Weights:
        return compute_weights(self.model, self.cfg)

    def predict(self, features: dict[str, Any]) -> tuple[float | None, dict[str, float] | None]:
        if self.model is None:
            return None, None
        f = featurize(features["text"], features["sender_domain"], features["flags"])
        return self.model.spam_probability(f), self.model.category_probabilities(f)

    # few-shot prompt context -------------------------------------------------
    def prompt_context(self, sender_domain: str) -> str:
        lc = self.cfg.learning
        corr = sorted(
            self.state.corrections, key=lambda c: (c["domain"] != sender_domain, -c["ts"])
        )
        lines: list[str] = []
        picked = corr[: lc.few_shot_corrections]
        if picked:
            lines.append("Past corrections by the user (treat similar mail the same way):")
            for c in picked:
                verdict = []
                if c.get("category"):
                    verdict.append(f"category={c['category']}")
                if c.get("spam") is not None:
                    verdict.append("spam" if c["spam"] else "NOT spam")
                lines.append(f'- from {c["domain"]}: "{c["text"][:120]}" -> {", ".join(verdict)}')
        styles = sorted(self.state.style, key=lambda s: (not s["edited"], -s["ts"]))
        styles = styles[: lc.few_shot_replies]
        if styles:
            lines.append("Replies the user wrote/approved - match this tone, length and sign-off:")
            for s in styles:
                lines.append("---\n" + s["text"][:400])
        return "\n".join(lines)


def _fmt(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.3f}"
