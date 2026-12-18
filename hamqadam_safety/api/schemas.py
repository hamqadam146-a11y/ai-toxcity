from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ID_PATTERN = r"^[A-Za-z0-9_\-:.@]{1,128}$"


class ModerationCheckIn(BaseModel):
    request_id: str = Field(..., min_length=8, max_length=128, pattern=ID_PATTERN,
                            description="Client/server generated idempotency key; retries MUST reuse it")
    sender_id: str = Field(..., pattern=ID_PATTERN, description="Authenticated sender (verified by the chat backend)")
    recipient_id: str | None = Field(None, pattern=ID_PATTERN)
    conversation_id: str | None = Field(None, pattern=ID_PATTERN)
    message_id: str | None = Field(None, pattern=ID_PATTERN, description="Set for edits (content_type=chat_edit)")
    text: str = Field(..., min_length=1, max_length=5000)
    content_type: Literal["chat", "chat_edit", "profile_bio", "proposal", "other"] = "chat"
    platform: Literal["android", "ios", "web", "server"] | None = None


class AnalyzeIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    rules_version: str | None = None


class ReviewIn(BaseModel):
    outcome: Literal["confirmed", "false_positive", "dismissed"]
    note: str = Field("", max_length=1000)
    correct_labels: list[str] | None = Field(None, description="Optional ground-truth labels for retraining")


class RestrictionCreateIn(BaseModel):
    user_id: str = Field(..., pattern=ID_PATTERN)
    kind: Literal["temporary", "suspension", "ban"] = "temporary"
    scope: Literal["global_send", "recipient"] = "global_send"
    recipient_id: str | None = Field(None, pattern=ID_PATTERN)
    minutes: float | None = Field(None, gt=0, le=525600)
    reason: str = Field(..., min_length=3, max_length=500)


class RestrictionChangeIn(BaseModel):
    minutes: float | None = Field(None, gt=0, le=525600, description="New duration from now; null = until lifted")
    reason: str = Field(..., min_length=3, max_length=500)


class WarnIn(BaseModel):
    user_id: str = Field(..., pattern=ID_PATTERN)
    reason: str = Field(..., min_length=3, max_length=500)


class RulesDraftIn(BaseModel):
    rules: dict
    notes: str = Field("", max_length=1000)


class KeywordChangeIn(BaseModel):
    new_version: str = Field(..., min_length=1, max_length=40)
    label: Literal["toxicity", "threat", "sexual", "money_request", "fraud", "contact_request", "spam_promo"]
    lang: Literal["en", "roman_ur", "ur"]
    mode: Literal["block", "signal"] = "signal"
    add: list[str] = Field(default_factory=list)
    remove: list[str] = Field(default_factory=list)
    notes: str = Field("", max_length=1000)


class DomainChangeIn(BaseModel):
    new_version: str = Field(..., min_length=1, max_length=40)
    list: Literal["allowlist", "music", "shorteners", "weak_tld_known"]
    add: list[str] = Field(default_factory=list)
    remove: list[str] = Field(default_factory=list)
    notes: str = Field("", max_length=1000)


class PublishIn(BaseModel):
    force: bool = False


class DemoSendIn(BaseModel):
    sender_id: str = Field("demo_user_a", pattern=ID_PATTERN)
    recipient_id: str = Field("demo_user_b", pattern=ID_PATTERN)
    request_id: str = Field(..., min_length=8, max_length=128, pattern=ID_PATTERN)
    text: str = Field(..., min_length=1, max_length=5000)
