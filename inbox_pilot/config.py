"""Load config.yaml into typed dataclasses (with safe defaults)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CATEGORIES = [
    "Personal",
    "Work/Jobs",
    "School",
    "Receipts",
    "Newsletters",
    "Promotions",
    "Notifications",
    "Spam",
]


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    model: str
    api_key_env: str
    json_mode: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMConfig:
    providers: list[ProviderConfig]
    temperature: float = 0.2
    timeout_seconds: float = 60.0
    max_retries: int = 5
    min_interval_seconds: float = 4.0


@dataclass(frozen=True)
class LearningConfig:
    enabled: bool = True
    data_path: str = "inbox-pilot-data"
    track_days: int = 14
    max_tracked: int = 150
    max_examples: int = 5000
    implicit_feedback: bool = True
    implicit_weight: float = 0.25
    rule_threshold: int = 3
    local_weight_max: float = 0.6
    local_weight_k: float = 50.0
    bootstrap_weight: float = 0.2
    few_shot_corrections: int = 5
    few_shot_replies: int = 3


@dataclass(frozen=True)
class Config:
    categories: list[str]
    llm: LLMConfig
    learning: LearningConfig
    dry_run: bool = False
    max_emails_per_run: int = 20
    max_body_chars: int = 4000
    label_prefix: str = "InboxPilot"
    gmail_query: str = "in:inbox is:unread"
    spam_threshold: int = 60
    propose_replies: bool = True
    propose_unsubscribe: bool = True
    propose_delete: bool = True

    @property
    def processed_label(self) -> str:
        return f"{self.label_prefix}/Processed"

    def label_for(self, category: str) -> str:
        # Gmail treats "/" as nesting, so "Work/Jobs" becomes "InboxPilot/Work-Jobs".
        return f"{self.label_prefix}/{category.replace('/', '-')}"

    def category_for_label(self, label: str) -> str | None:
        for cat in self.categories:
            if self.label_for(cat) == label:
                return cat
        return None


def _env_bool(name: str) -> bool | None:
    val = os.environ.get(name)
    if val is None or val == "":
        return None
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _provider(raw: dict[str, Any]) -> ProviderConfig:
    base_url = raw.get("base_url") or os.environ.get(raw.get("base_url_env", ""), "")
    model = raw.get("model") or os.environ.get(raw.get("model_env", ""), "")
    return ProviderConfig(
        name=str(raw.get("name", "provider")),
        base_url=str(base_url).rstrip("/"),
        model=str(model),
        api_key_env=str(raw.get("api_key_env", "")),
        json_mode=bool(raw.get("json_mode", True)),
        extra=dict(raw.get("extra") or {}),
    )


def load_config(path: str | Path | None = None) -> Config:
    raw: dict[str, Any] = {}
    p = Path(path) if path else Path(__file__).resolve().parent.parent / "config.yaml"
    if p.exists():
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}

    llm_raw = raw.get("llm") or {}
    providers = [_provider(x) for x in (llm_raw.get("providers") or [])]
    model_override = os.environ.get("INBOX_PILOT_MODEL")
    if model_override and providers:
        first = providers[0]
        providers[0] = ProviderConfig(
            first.name,
            first.base_url,
            model_override,
            first.api_key_env,
            first.json_mode,
            first.extra,
        )
    llm = LLMConfig(
        providers=providers,
        temperature=float(llm_raw.get("temperature", 0.2)),
        timeout_seconds=float(llm_raw.get("timeout_seconds", 60)),
        max_retries=int(llm_raw.get("max_retries", 5)),
        min_interval_seconds=float(llm_raw.get("min_interval_seconds", 4)),
    )
    lr = raw.get("learning") or {}
    known = LearningConfig.__annotations__
    learning = LearningConfig(**{k: v for k, v in lr.items() if k in known})

    actions = raw.get("actions") or {}
    spam = raw.get("spam") or {}
    dry_env = _env_bool("INBOX_PILOT_DRY_RUN")
    return Config(
        categories=list(raw.get("categories") or DEFAULT_CATEGORIES),
        llm=llm,
        learning=learning,
        dry_run=dry_env if dry_env is not None else bool(raw.get("dry_run", False)),
        max_emails_per_run=int(raw.get("max_emails_per_run", 20)),
        max_body_chars=int(raw.get("max_body_chars", 4000)),
        label_prefix=str(raw.get("label_prefix", "InboxPilot")),
        gmail_query=str(raw.get("gmail_query", "in:inbox is:unread")),
        spam_threshold=int(spam.get("threshold", 60)),
        propose_replies=bool(actions.get("propose_replies", True)),
        propose_unsubscribe=bool(actions.get("propose_unsubscribe", True)),
        propose_delete=bool(actions.get("propose_delete", True)),
    )
