"""Local, private ML models (scikit-learn): spam vs not-spam, and category.

Features are a single text string: subject + snippet words, plus synthetic
tokens for the sender domain (`__dom_example_com`) and header flags
(`__hdr_dmarc_fail`). TF-IDF (1-2 grams) -> LogisticRegression.
Training is cheap (thousands of short strings), so we retrain from the full
example set whenever new feedback arrives instead of trusting a stored model.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

MIN_SPAM_EXAMPLES = 8
MIN_CATEGORY_EXAMPLES = 10


def featurize(text: str, sender_domain: str, flags: list[str]) -> str:
    dom = re.sub(r"[^a-z0-9]+", "_", (sender_domain or "unknown").lower())
    extra = [f"__dom_{dom}"] + [f"__hdr_{f}" for f in flags]
    return f"{text.lower()} {' '.join(extra)}"


def _pipeline(c: float = 4.0) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                    max_features=50000,
                    token_pattern=r"(?u)\b\w\w+\b",
                ),
            ),
            ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=2000)),
        ]
    )


def _cv_accuracy(x: list[str], y: list[Any]) -> float | None:
    counts: dict[Any, int] = {}
    for label in y:
        counts[label] = counts.get(label, 0) + 1
    if len(counts) < 2:
        return None
    folds = min(5, min(counts.values()))
    if folds < 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scores = cross_val_score(
            _pipeline(), x, y, cv=StratifiedKFold(folds, shuffle=True, random_state=0)
        )
    return float(scores.mean())


@dataclass
class LocalModel:
    spam: Pipeline | None = None
    category: Pipeline | None = None
    n_personal_spam: int = 0
    n_bootstrap: int = 0
    n_category: int = 0
    spam_cv_accuracy: float | None = None
    category_cv_accuracy: float | None = None
    trained_on: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def train(cls, examples: list[dict[str, Any]], cross_validate: bool = True) -> LocalModel:
        m = cls(trained_on=len(examples))
        spam_x: list[str] = []
        spam_y: list[int] = []
        spam_w: list[float] = []
        cat_x: list[str] = []
        cat_y: list[str] = []
        cat_w: list[float] = []
        for ex in examples:
            feats = featurize(ex.get("text", ""), ex.get("sender_domain", ""), ex.get("flags", []))
            weight = float(ex.get("weight", 1.0))
            if ex.get("spam") in (0, 1):
                spam_x.append(feats)
                spam_y.append(int(ex["spam"]))
                spam_w.append(weight)
                if ex.get("source") in {"bootstrap", "pretrain"}:
                    m.n_bootstrap += 1
                else:
                    m.n_personal_spam += 1
            if ex.get("category") and ex.get("source") not in {"bootstrap", "pretrain"}:
                cat_x.append(feats)
                cat_y.append(str(ex["category"]))
                cat_w.append(weight)
        if len(spam_x) >= MIN_SPAM_EXAMPLES and len(set(spam_y)) == 2:
            m.spam = _pipeline().fit(spam_x, spam_y, clf__sample_weight=spam_w)
            if cross_validate:
                m.spam_cv_accuracy = _cv_accuracy(spam_x, spam_y)
        m.n_category = len(cat_x)
        if len(cat_x) >= MIN_CATEGORY_EXAMPLES and len(set(cat_y)) >= 2:
            m.category = _pipeline().fit(cat_x, cat_y, clf__sample_weight=cat_w)
            if cross_validate:
                m.category_cv_accuracy = _cv_accuracy(cat_x, cat_y)
        return m

    def spam_probability(self, features: str) -> float | None:
        if self.spam is None:
            return None
        return float(self.spam.predict_proba([features])[0][1])

    def category_probabilities(self, features: str) -> dict[str, float] | None:
        if self.category is None:
            return None
        probs = self.category.predict_proba([features])[0]
        return {str(c): float(p) for c, p in zip(self.category.classes_, probs, strict=True)}

    def top_spam_signals(self, k: int = 10) -> list[tuple[str, float]]:
        if self.spam is None:
            return []
        names = self.spam.named_steps["tfidf"].get_feature_names_out()
        coefs = self.spam.named_steps["clf"].coef_[0]
        ranked = sorted(zip(names, coefs, strict=True), key=lambda t: -t[1])[:k]
        return [(str(n), float(c)) for n, c in ranked if c > 0]
