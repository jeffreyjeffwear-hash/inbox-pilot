import dataclasses

import pytest
from cryptography.fernet import Fernet

from inbox_pilot.classify import LLMVerdict
from inbox_pilot.fakes import FakeMail
from inbox_pilot.learn import (
    DAY,
    Learner,
    LearningState,
    Weights,
    blend,
    bootstrap_examples,
    compute_weights,
    load_state,
    save_state,
)
from inbox_pilot.ml import LocalModel, featurize
from inbox_pilot.models import Analysis
from inbox_pilot.spam import HeaderSignals, header_signals
from inbox_pilot.store import EncryptedStore, MemoryStore

from .conftest import make_email

CATS = [
    "Personal",
    "Work/Jobs",
    "School",
    "Receipts",
    "Newsletters",
    "Promotions",
    "Notifications",
    "Spam",
]


def verdict(cat: str = "Personal", p: float = 0.0) -> LLMVerdict:
    return LLMVerdict(cat, "s", p, [], "none", "", "")


def analysis(cat: str = "Receipts", score: int = 5) -> Analysis:
    return Analysis(cat, "s", score, [], "none", "", "", 0, 0.0)


# --- blending -------------------------------------------------------------------


def test_blend_without_local_model_uses_formula() -> None:
    a = blend(HeaderSignals(20, ["r"], ["x"]), verdict(p=0.5), None, None, Weights(0, 0), CATS, 60)
    assert a.spam_score == round(100 * (0.3 * 0.2 + 0.7 * 0.5))  # 41
    assert a.category == "Personal"


def test_blend_local_model_weight_shifts_score() -> None:
    h = HeaderSignals(0, [], [])
    low = blend(h, verdict(p=0.5), 1.0, None, Weights(0.0, 0), CATS, 60)
    high = blend(h, verdict(p=0.5), 1.0, None, Weights(0.6, 0), CATS, 60)
    assert low.spam_score == 35 and high.spam_score == 74
    assert high.category == "Spam" and high.suggested_action == "delete"
    assert any("learned spam model" in r for r in high.spam_reasons)


def test_blend_hard_header_guardrail() -> None:
    a = blend(
        HeaderSignals(100, ["DMARC failed"], ["dmarc_fail"]),
        verdict(p=0.0),
        None,
        None,
        Weights(0, 0),
        CATS,
        60,
    )
    assert a.spam_score == 90 and a.category == "Spam"


def test_blend_category_model_can_override_llm() -> None:
    probs = {"Receipts": 0.9, "Personal": 0.1}
    weak = blend(
        HeaderSignals(0, [], []), verdict("Personal"), None, probs, Weights(0, 0.3), CATS, 60
    )
    strong = blend(
        HeaderSignals(0, [], []), verdict("Personal"), None, probs, Weights(0, 0.6), CATS, 60
    )
    assert weak.category == "Personal" and strong.category == "Receipts"


def test_blend_spam_category_below_threshold_falls_back() -> None:
    a = blend(HeaderSignals(0, [], []), verdict("Spam", p=0.4), None, None, Weights(0, 0), CATS, 60)
    assert a.category != "Spam" and a.suggested_action != "delete"


def test_weights_grow_with_examples(cfg) -> None:  # type: ignore[no-untyped-def]
    base = LocalModel.train(bootstrap_examples())
    more = LocalModel.train(
        bootstrap_examples()
        + [
            {
                "text": f"msg {i} {'prize claim' if i % 2 else 'lecture notes'}",
                "sender_domain": "x.com",
                "flags": [],
                "spam": i % 2,
                "category": "Spam" if i % 2 else "School",
                "source": "label_change",
                "weight": 1.0,
            }
            for i in range(120)
        ]
    )
    w0, w1 = compute_weights(base, cfg), compute_weights(more, cfg)
    assert 0 < w0.spam_local < w1.spam_local <= cfg.learning.local_weight_max
    assert w0.category_local == 0 and w1.category_local > 0
    assert compute_weights(None, cfg) == Weights(0.0, 0.0)


# --- retraining -------------------------------------------------------------------


def test_bootstrap_model_works_day_one() -> None:
    m = LocalModel.train(bootstrap_examples())
    assert m.n_personal_spam == 0 and m.n_bootstrap == 60
    spammy = featurize("claim your prize gift card winner", "prize.top", ["suspicious_tld"])
    hammy = featurize("lecture notes for the midterm exam", "college.edu", [])
    assert (m.spam_probability(spammy) or 0) > 0.6 > (m.spam_probability(hammy) or 1)
    assert m.spam_cv_accuracy is not None and m.spam_cv_accuracy > 0.7
    assert any(tok.startswith("__hdr_") for tok, _ in m.top_spam_signals(20))


def test_retrain_only_when_examples_change(cfg) -> None:  # type: ignore[no-untyped-def]
    learner = Learner(cfg, LearningState(), now=1000.0)
    m1 = learner.train_if_needed()
    assert learner.train_if_needed() is m1
    learner.add_example(
        "x",
        "spam",
        "spam_label",
        {"text": "t", "sender_domain": "d", "flags": [], "header_score": 0},
        spam=1,
    )
    assert learner.train_if_needed() is not m1


def test_examples_dedupe_by_key_and_cap(cfg) -> None:  # type: ignore[no-untyped-def]
    cfg = dataclasses.replace(cfg, learning=dataclasses.replace(cfg.learning, max_examples=3))
    learner = Learner(cfg, LearningState())
    f = {"text": "t", "sender_domain": "d", "flags": [], "header_score": 0}
    learner.add_example("a", "spam", "x", f, spam=1)
    learner.add_example("a", "spam", "x", f, spam=0)  # Jeff changed his mind: replaces
    assert len(learner.state.examples) == 1 and learner.state.examples[0]["spam"] == 0
    for mid in "bcde":
        learner.add_example(mid, "spam", "x", f, spam=1)
    assert len(learner.state.examples) == 3


# --- Gmail feedback capture ---------------------------------------------------------


def _tracked(cfg, analysis_cat: str = "Receipts", spam: int = 5):  # type: ignore[no-untyped-def]
    email = make_email(id="m1", sender="Shop <orders@shop.com>", subject="Order 12")
    mail = FakeMail([email])
    mail.add_labels("m1", [cfg.label_for(analysis_cat), cfg.processed_label])
    learner = Learner(cfg, LearningState(), now=10 * DAY)
    learner.track(
        email, analysis(analysis_cat, spam), Learner.features_for(email, header_signals(email))
    )
    return mail, learner


def test_category_move_becomes_example_and_few_shot(cfg) -> None:  # type: ignore[no-untyped-def]
    mail, learner = _tracked(cfg)
    mail.user_move_category("m1", cfg.label_for("Receipts"), cfg.label_for("Work/Jobs"))
    counts = learner.capture_gmail_feedback(mail)
    assert counts.category_corrections == 1
    ex = learner.state.examples[-1]
    assert ex["category"] == "Work/Jobs" and ex["source"] == "label_change"
    assert ex["sender_domain"] == "shop.com" and "Order 12" in ex["text"]
    assert "category=Work/Jobs" in learner.prompt_context("shop.com")
    assert learner.capture_gmail_feedback(mail).category_corrections == 1  # not double counted


def test_mark_spam_and_not_spam(cfg) -> None:  # type: ignore[no-untyped-def]
    mail, learner = _tracked(cfg)
    mail.user_mark_spam("m1")
    learner.capture_gmail_feedback(mail)
    assert learner.state.examples[-1]["spam"] == 1
    mail.user_mark_spam("m1", spam=False)
    learner.capture_gmail_feedback(mail)
    spam_examples = [e for e in learner.state.examples if e["key"].endswith(":spam")]
    assert len(spam_examples) == 1 and spam_examples[0]["spam"] == 0
    assert learner.counts.spam_marks == 1 and learner.counts.not_spam_marks == 1


def test_restore_from_trash_suspends_rule(cfg) -> None:  # type: ignore[no-untyped-def]
    mail, learner = _tracked(cfg, "Spam", 90)
    learner.state.rules.append(
        {"id": "r1", "kind": "trash", "sender": "orders@shop.com", "status": "active"}
    )
    learner.record_decision(
        {"kind": "delete", "message_id": "m1", "spam_score": 90},
        True,
        learner.state.tracked["m1"]["features"],
        "orders@shop.com",
    )
    mail.trash("m1")
    learner.capture_gmail_feedback(mail)
    assert learner.counts.trash_restores == 0
    mail.user_restore_from_trash("m1")
    learner.capture_gmail_feedback(mail)
    assert learner.counts.trash_restores == 1
    assert learner.state.rules[0]["status"] == "suspended"
    assert learner.state.examples[-1]["spam"] == 0
    assert learner.state.senders["orders@shop.com"]["restored"] == 1


def test_deleted_message_untracked_and_implicit_on_expiry(cfg) -> None:  # type: ignore[no-untyped-def]
    mail, learner = _tracked(cfg)
    learner.now += (cfg.learning.track_days + 1) * DAY
    learner.capture_gmail_feedback(mail)
    assert "m1" not in learner.state.tracked
    ex = learner.state.examples[-1]
    assert ex["source"] == "implicit" and ex["weight"] == cfg.learning.implicit_weight
    mail2, learner2 = _tracked(cfg)
    del mail2.labels["m1"]  # permanently deleted by Jeff
    learner2.capture_gmail_feedback(mail2)
    assert learner2.state.tracked == {} and learner2.state.examples == []


# --- approvals feedback + rules ---------------------------------------------------


def test_edited_reply_becomes_style_example(cfg) -> None:  # type: ignore[no-untyped-def]
    learner = Learner(cfg, LearningState())
    f = {"text": "t", "sender_domain": "d", "flags": [], "header_score": 0}
    learner.record_decision(
        {"kind": "reply", "message_id": "m"},
        True,
        f,
        "a@b.com",
        draft="Hello.",
        edited="Hey! Sounds good.\n- Jeff",
    )
    ctx = learner.prompt_context("x.com")
    assert "Hey! Sounds good." in ctx and "tone" in ctx
    assert learner.counts.edited_replies == 1


def test_rule_proposed_after_three_approved_trashes(cfg) -> None:  # type: ignore[no-untyped-def]
    learner = Learner(cfg, LearningState())
    f = {"text": "t", "sender_domain": "p.top", "flags": [], "header_score": 0}
    for i in range(2):
        learner.record_decision(
            {"kind": "delete", "message_id": f"m{i}", "spam_score": 90}, True, f, "Win@P.top"
        )
    assert learner.propose_rules() == []
    learner.record_decision(
        {"kind": "delete", "message_id": "m2", "spam_score": 90}, True, f, "win@p.top"
    )
    rules = learner.propose_rules()
    assert len(rules) == 1 and rules[0]["kind"] == "trash" and rules[0]["sender"] == "win@p.top"
    assert rules[0]["status"] == "proposed"
    assert learner.active_rules_for("win@p.top") == []  # inactive until approved
    assert learner.propose_rules() == []  # never proposed twice
    learner.set_rule_status(rules[0]["id"], "active")
    assert learner.active_rules_for("WIN@p.top")[0]["id"] == rules[0]["id"]


def test_no_rule_for_sender_jeff_restored(cfg) -> None:  # type: ignore[no-untyped-def]
    learner = Learner(cfg, LearningState())
    learner.state.senders["a@b.com"] = {"approved_trash": 5, "restored": 1, "corrections": {}}
    assert learner.propose_rules() == []


def test_label_rule_after_repeated_corrections(cfg) -> None:  # type: ignore[no-untyped-def]
    learner = Learner(cfg, LearningState())
    learner.state.senders["n@news.com"] = {
        "approved_trash": 0,
        "restored": 0,
        "corrections": {"Newsletters": 3},
    }
    rules = learner.propose_rules()
    assert rules[0]["kind"] == "label" and rules[0]["category"] == "Newsletters"


# --- persistence -----------------------------------------------------------------


def test_state_roundtrip_plain_store_does_not_unpickle(cfg) -> None:  # type: ignore[no-untyped-def]
    store = MemoryStore()
    learner = Learner(cfg, LearningState())
    learner.add_example(
        "m",
        "spam",
        "x",
        {"text": "t", "sender_domain": "d", "flags": [], "header_score": 0},
        spam=1,
    )
    save_state(store, learner.state, learner.train_if_needed())
    state, model = load_state(store)
    assert len(state.examples) == 1 and model is None  # untrusted pickle is never loaded
    assert b"examples" not in store.blobs["state.json"]


def test_encrypted_store_roundtrip_and_tamper_detection(cfg) -> None:  # type: ignore[no-untyped-def]
    inner = MemoryStore()
    store = EncryptedStore(inner, Fernet.generate_key().decode())
    learner = Learner(cfg, LearningState())
    learner.add_example(
        "m",
        "spam",
        "x",
        {"text": "secret words", "sender_domain": "d", "flags": [], "header_score": 0},
        spam=1,
    )
    save_state(store, learner.state, learner.train_if_needed())
    assert b"secret words" not in inner.blobs["examples.jsonl"]
    state, model = load_state(store)
    assert state.examples[0]["text"] == "secret words" and model is not None
    inner.blobs["state.json"] = inner.blobs["state.json"][:-5] + b"xxxxx"
    with pytest.raises(Exception):  # noqa: B017 - any auth failure is fine
        load_state(store)
