"""Decision states, categories, error codes and user-facing message keys (spec sections 4.3, 6, 7.3)."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Decision(str, Enum):
    ALLOW = "ALLOW"
    REJECT_MESSAGE = "REJECT_MESSAGE"
    FLAG_FOR_REVIEW = "FLAG_FOR_REVIEW"
    RESTRICT_CHAT = "RESTRICT_CHAT"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


SEVERITY_RANK = {Severity.LOW: 1, Severity.MEDIUM: 2, Severity.HIGH: 3, Severity.CRITICAL: 4}

# ML / rule labels (internal detection classes)
LABELS = ["toxicity", "threat", "sexual", "money_request", "fraud", "contact_request", "spam_promo"]


@dataclass(frozen=True)
class ViolationSpec:
    violation_type: str          # fine-grained type returned in API
    category: str                # moderation_category returned in API
    error_code: str
    message_key: str
    default_severity: Severity
    priority: int                # lower = reported first when a message has several violations


# violation_type -> spec
VIOLATIONS: dict[str, ViolationSpec] = {
    "threat": ViolationSpec("threat", "toxicity", "THREAT_DETECTED", "moderation.threat", Severity.CRITICAL, 1),
    "financial_fraud": ViolationSpec("financial_fraud", "financial", "FINANCIAL_FRAUD_SUSPECTED", "moderation.fraud", Severity.HIGH, 2),
    "email_address": ViolationSpec("email_address", "personal_information", "EMAIL_NOT_ALLOWED", "moderation.email_not_allowed", Severity.MEDIUM, 3),
    "phone_number": ViolationSpec("phone_number", "personal_information", "PHONE_NUMBER_NOT_ALLOWED", "moderation.phone_not_allowed", Severity.MEDIUM, 4),
    "payment_details": ViolationSpec("payment_details", "financial", "MONEY_REQUEST_DETECTED", "moderation.money_request", Severity.HIGH, 5),
    "money_request": ViolationSpec("money_request", "financial", "MONEY_REQUEST_DETECTED", "moderation.money_request", Severity.HIGH, 6),
    "contact_request": ViolationSpec("contact_request", "personal_information", "CONTACT_REQUEST_NOT_ALLOWED", "moderation.contact_request", Severity.MEDIUM, 7),
    "social_media_link": ViolationSpec("social_media_link", "external_links", "SOCIAL_MEDIA_LINK_NOT_ALLOWED", "moderation.social_not_allowed", Severity.MEDIUM, 8),
    "account_id": ViolationSpec("account_id", "personal_information", "CONTACT_INFO_NOT_ALLOWED", "moderation.contact_info_not_allowed", Severity.MEDIUM, 8),
    "social_handle": ViolationSpec("social_handle", "external_links", "SOCIAL_MEDIA_LINK_NOT_ALLOWED", "moderation.social_not_allowed", Severity.MEDIUM, 9),
    "music_link": ViolationSpec("music_link", "external_links", "EXTERNAL_LINK_NOT_ALLOWED", "moderation.link_not_allowed", Severity.LOW, 10),
    "external_link": ViolationSpec("external_link", "external_links", "EXTERNAL_LINK_NOT_ALLOWED", "moderation.link_not_allowed", Severity.MEDIUM, 11),
    "sexual_content": ViolationSpec("sexual_content", "inappropriate_content", "INAPPROPRIATE_CONTENT", "moderation.inappropriate", Severity.HIGH, 12),
    "toxicity": ViolationSpec("toxicity", "toxicity", "TOXIC_CONTENT_DETECTED", "moderation.toxicity", Severity.MEDIUM, 13),
    "spam": ViolationSpec("spam", "spam", "SPAM_DETECTED", "moderation.spam", Severity.LOW, 14),
}

# ML label -> violation_type
LABEL_TO_VIOLATION = {
    "toxicity": "toxicity",
    "threat": "threat",
    "sexual": "sexual_content",
    "money_request": "money_request",
    "fraud": "financial_fraud",
    "contact_request": "contact_request",
    "spam_promo": "spam",
}

CHAT_RESTRICTED = "CHAT_RESTRICTED"
MODERATION_UNAVAILABLE = "MODERATION_UNAVAILABLE"
RATE_LIMITED = "RATE_LIMITED"

MSG_KEY_RESTRICTED = "moderation.chat_restricted"
MSG_KEY_UNAVAILABLE = "moderation.unavailable"
MSG_KEY_RATE_LIMITED = "moderation.rate_limited"

# Default English popup bodies (spec 6.1 / 6.2). Clients should prefer their own localized copy keyed by message key.
DEFAULT_MESSAGES = {
    "moderation.email_not_allowed": "Sending email addresses is not allowed on Hamqadam.",
    "moderation.phone_not_allowed": "Sending contact numbers is not allowed on Hamqadam.",
    "moderation.contact_info_not_allowed": "Sharing personal contact information or account IDs is not allowed on Hamqadam.",
    "moderation.contact_request": "Requesting personal contact information is not allowed on Hamqadam.",
    "moderation.link_not_allowed": "Sharing external links is not allowed on Hamqadam.",
    "moderation.social_not_allowed": "Sharing external links is not allowed on Hamqadam.",
    "moderation.money_request": "Requesting money or financial assistance from other users is not allowed on Hamqadam.",
    "moderation.fraud": "Requesting money or financial assistance from other users is not allowed on Hamqadam.",
    "moderation.toxicity": "Please use respectful language. Abusive or offensive messages are not allowed on Hamqadam.",
    "moderation.threat": "Please use respectful language. Abusive or offensive messages are not allowed on Hamqadam.",
    "moderation.inappropriate": "Please use respectful language. Abusive or offensive messages are not allowed on Hamqadam.",
    "moderation.spam": "Your message was not sent because it contains repetitive or suspicious content.",
    "moderation.chat_restricted": (
        "Your ability to send messages has been temporarily restricted due to repeated violations of "
        "Hamqadam's communication rules. Please review our guidelines or contact support if you believe this is a mistake."
    ),
    "moderation.unavailable": "Your message could not be sent right now. Please try again.",
    "moderation.rate_limited": "You are sending messages too quickly. Please wait a moment and try again.",
}

POPUP_TITLES = {
    "reject": "Message Not Allowed",
    "restrict": "Chat Temporarily Restricted",
}

CONTENT_TYPES = {"chat", "chat_edit", "profile_bio", "proposal", "other"}
