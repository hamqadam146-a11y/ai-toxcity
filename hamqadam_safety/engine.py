"""Moderation engine: deterministic validators + rule patterns + ML intent model + behaviour -> one decision.

Pipeline (spec 7.1):
  1. restriction check (restricted users are rejected server-side with CHAT_RESTRICTED)
  2. normalisation (EN / UR / Roman-UR views)
  3. deterministic checks: e-mail, phone, URL, social handle, payment details
  4. intent patterns + lexicons + ML probabilities, fused per category with category thresholds
  5. behavioural spam + split-number detection
  6. decision + repeat-offender escalation (atomic with event insert)
"""
from __future__ import annotations

import hashlib
import re
import logging
import time
from dataclasses import dataclass, field

from .classifier import IntentClassifier, ModelUnavailable
from .constants import (CHAT_RESTRICTED, DEFAULT_MESSAGES, LABEL_TO_VIOLATION, LABELS, MODERATION_UNAVAILABLE,
                        MSG_KEY_RESTRICTED, MSG_KEY_UNAVAILABLE, SEVERITY_RANK, VIOLATIONS, Decision, Severity)
from .db import Database, new_id
from .detectors import (Finding, detect_emails, detect_links, detect_payment_details, detect_phones,
                        detect_social_handles)
from .normalize import TextViews, build_views
from .policy import PolicyEngine, Restriction
from .rules import RuleSet
from .security import ContentCipher, mask_text
from .spam import SpamDetector

log = logging.getLogger("hamqadam.engine")

LEXICON_BLOCK_CONFIDENCE = 0.95
LEXICON_SIGNAL_WEIGHT = 0.2
MAX_SIGNAL_BOOST = 0.45


@dataclass
class ModerationRequest:
    request_id: str
    sender_id: str
    text: str
    recipient_id: str | None = None
    conversation_id: str | None = None
    message_id: str | None = None
    content_type: str = "chat"
    platform: str | None = None


@dataclass
class Analysis:
    """Pure content analysis (no side effects) - also used by the release gate and offline evaluation."""
    violations: list[Finding] = field(default_factory=list)   # score >= block threshold
    reviews: list[Finding] = field(default_factory=list)      # review <= score < block
    scores: dict[str, float] = field(default_factory=dict)
    ml: dict[str, float] | None = None
    reason_codes: list[str] = field(default_factory=list)


@dataclass
class ModerationResult:
    http_status: int
    body: dict
    decision: Decision


class ModerationUnavailableError(RuntimeError):
    pass


def _ts_iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


_NEGATION_BEFORE = re.compile(
    r"(?:\bnever|\bdon'?t|\bdo\s+not|\bdont|\bshould\s+not|\bshouldn'?t|\bmust\s+not|\bnot\s+to|\bmat|\bkabhi\s+bhi|\bkabhi)"
    r"\s+(?:\w+\s+)?$")


def violation_sort_key(f: Finding):
    """Deterministic evidence (validators, patterns, behaviour) outranks ML-only findings; then category priority."""
    return (1 if f.source in ("ml", "signals") else 0, VIOLATIONS[f.violation_type].priority, -f.confidence)


# words that may surround an insult without changing who it is aimed at
_INSULT_FILLER = set(
    "tu tum tm tujhe tujh tera teri tere aap ap abe abey abay oye oy oe oey saale sale saala sala you u ur your are r a an "
    "is ho hai hy he h hain ye yeh wo woh bilkul bohat bohot bht bahut boht ek aik pura poora total complete such big "
    "very so insaan insan aadmi admi aurat ladki larki ladka larka banda bandi chal ja ki ka ke kay aulad bacha bachay bache "
    "nasal kahin kahi ke ki kya kia hi bhi to toh na yaar yar bro mat kar kr karo kro band "
    "تو تم تجھے تیرا تیری تیرے آپ ابے اوئے ہو ہے ہیں یہ وہ بہت بالکل ایک انسان آدمی عورت لڑکی لڑکا کی کا کے اولاد بچہ بچے چل جا".split())
_INSULT_NOT_ALONE = {"damn", "bloody", "crap", "shut up", "get lost", "go to hell"}


def _is_bare_insult(text: str, rules: RuleSet) -> bool:
    words = re.findall(r"[^\W\d_]+", text)
    if not words or len(words) > 5:
        return False
    rest = " " + " ".join(words) + " "
    hit = False
    for lx in rules.lexicons:
        if lx.label != "toxicity" or lx.mode != "signal":
            continue
        new = lx.regex.sub(lambda m: " " if m.group(0).strip() not in _INSULT_NOT_ALONE else m.group(0), rest)
        if new != rest:
            hit, rest = True, new
    return hit and all(w in _INSULT_FILLER for w in rest.split())


def analyze(views: TextViews, rules: RuleSet, ml_probs: dict[str, float] | None) -> Analysis:
    """Fuse all evidence into per-violation-type scores and split into violations / review items."""
    a = Analysis(ml=ml_probs)
    det_findings: list[Finding] = []
    det_findings += detect_emails(views, rules)
    det_findings += detect_payment_details(views, rules)
    det_findings += detect_phones(views, rules)
    det_findings += detect_links(views, rules)
    det_findings += detect_social_handles(views, rules)

    # allowlisted phrases are removed before intent matching
    text = views.deob
    for p in rules.allowlist_phrases:
        text = p.sub(" ", text)

    block_hit: dict[str, tuple[float, str]] = {}
    signal: dict[str, float] = {lab: 0.0 for lab in LABELS}
    for p in rules.patterns:
        m = p.regex.search(text)
        if m:
            # "you should never share your OTP", "don't send money to strangers" -> advice, not a request
            negated = p.label not in ("toxicity", "sexual") and _NEGATION_BEFORE.search(text[:m.start()])
            if p.mode == "block" and negated:
                signal[p.label] += 0.1
                a.reason_codes.append(f"negated:{p.id}")
            elif p.mode == "block":
                if p.confidence > block_hit.get(p.label, (0.0, ""))[0]:
                    block_hit[p.label] = (p.confidence, f"pattern:{p.id}")
            else:
                signal[p.label] += p.weight
                a.reason_codes.append(f"signal:{p.id}")
    for lx in rules.lexicons:
        m = lx.regex.search(text)
        if not m:
            continue
        if lx.mode == "block":
            if LEXICON_BLOCK_CONFIDENCE > block_hit.get(lx.label, (0.0, ""))[0]:
                block_hit[lx.label] = (LEXICON_BLOCK_CONFIDENCE, f"lexicon:{lx.label}:{lx.lang}")
        else:
            signal[lx.label] += LEXICON_SIGNAL_WEIGHT
            a.reason_codes.append(f"keyword:{lx.label}:{lx.lang}")

    # a message that is nothing but an insult ("kutta", "abe kamine", "کتے", "mc") is aimed at the recipient
    if "toxicity" not in block_hit and signal["toxicity"] > 0 and _is_bare_insult(text, rules):
        block_hit["toxicity"] = (0.92, "pattern:bare_insult")

    label_findings: list[Finding] = []
    for lab in LABELS:
        vt = LABEL_TO_VIOLATION[lab]
        p = (ml_probs or {}).get(lab, 0.0)
        boost = min(signal[lab], MAX_SIGNAL_BOOST)
        score = min(0.99, p + boost) if ml_probs is not None else boost
        source = "ml" if ml_probs is not None else "signals"
        if lab in block_hit:  # rule evidence: keep the higher score but attribute it to the rule
            score, source = max(score, block_hit[lab][0]), block_hit[lab][1]
        a.scores[vt] = round(max(a.scores.get(vt, 0.0), score), 4)
        if score > 0:
            label_findings.append(Finding(vt, score, source))

    for f in det_findings:
        a.scores[f.violation_type] = max(a.scores.get(f.violation_type, 0.0), f.confidence)

    for f in det_findings + label_findings:
        cfg = rules.category(f.violation_type)
        if not cfg.get("enabled", True):
            continue
        if f.confidence >= cfg.get("block_threshold", 0.9):
            a.violations.append(f)
        elif f.confidence >= cfg.get("review_threshold", 0.7):
            a.reviews.append(f)

    a.violations.sort(key=violation_sort_key)
    a.reviews.sort(key=lambda f: -f.confidence)
    a.reason_codes = [f"{f.violation_type}:{f.source}" for f in a.violations + a.reviews] + a.reason_codes
    return a


class ModerationEngine:
    def __init__(self, db: Database, cipher: ContentCipher, classifier: IntentClassifier | None, rules_provider):
        """``rules_provider`` is a RuleSet or a zero-arg callable returning the active RuleSet (hot reload)."""
        self.db = db
        self.cipher = cipher
        self.classifier = classifier
        self._rules_provider = rules_provider if callable(rules_provider) else (lambda: rules_provider)
        self.policy = PolicyEngine(db)
        self.spam = SpamDetector(db)

    @property
    def rules(self) -> RuleSet:
        return self._rules_provider()

    @property
    def model_version(self) -> str:
        return self.classifier.version if self.classifier and self.classifier.ready else "unavailable"

    # ------------------------------------------------------------------------------------------ analysis
    def ml_probs(self, texts: list[str], rules: RuleSet) -> list[dict[str, float]] | None:
        if not rules.service.get("ml_enabled", True):
            return None
        if self.classifier is None or not self.classifier.ready:
            raise ModelUnavailable("intent model not loaded")
        return self.classifier.predict(texts)

    def analyze_text(self, text: str, rules: RuleSet | None = None) -> Analysis:
        rules = rules or self.rules
        views = build_views(text)
        try:
            probs = self.ml_probs([views.deob], rules)
            ml = probs[0] if probs else None
        except ModelUnavailable:
            ml = None
        return analyze(views, rules, ml)

    # ------------------------------------------------------------------------------------------ main entry point
    def moderate(self, req: ModerationRequest) -> ModerationResult:
        rules = self.rules
        now = time.time()
        ct_cfg = rules.content_types.get(req.content_type, {"enabled": True, "escalate": False})
        is_chat = req.content_type in ("chat", "chat_edit", "proposal")
        counts_toward_escalation = req.content_type in ("chat", "chat_edit", "proposal", "profile_bio")

        # 1. restriction gate
        if is_chat:
            restriction = self.policy.active_restriction(req.sender_id, req.recipient_id, now)
            if restriction:
                event_id = new_id("evt")
                self.db.insert_event(self._event_row(req, event_id, Decision.RESTRICT_CHAT, CHAT_RESTRICTED, None, None,
                                                     None, None, [], [], rules, now, counted=False,
                                                     restriction_id=restriction.restriction_id, store_content=False))
                return self._restricted_response(event_id, restriction, None)

        if not ct_cfg.get("enabled", True):
            return self._allow_response(None, delivered=True)

        # 2-4. content analysis
        views = build_views(req.text)
        ml_unavailable = False
        try:
            probs = self.ml_probs([views.deob], rules)
            ml = probs[0] if probs else None
        except Exception as e:  # noqa: BLE001 - any model failure is handled by fail mode
            log.error("intent model failure: %s", e)
            ml, ml_unavailable = None, True
        analysis = analyze(views, rules, ml)

        # 5. behaviour
        spam_cfg = rules.spam
        behaviour, fp_row = self.spam.check(
            sender_id=req.sender_id, recipient_id=req.recipient_id, conversation_id=req.conversation_id, views=views,
            cfg=spam_cfg, check_duplicates=bool(ct_cfg.get("check_duplicates", req.content_type == "chat")), now=now)
        for f in behaviour:
            cfg = rules.category(f.violation_type)
            if cfg.get("enabled", True) and f.confidence >= cfg.get("block_threshold", 0.9):
                analysis.violations.append(f)
                analysis.reason_codes.insert(0, f"{f.violation_type}:{f.source}")
        analysis.violations.sort(key=violation_sort_key)

        # fail-closed: no ML and no deterministic rejection -> do not deliver unverified content
        if ml_unavailable and not analysis.violations and rules.service.get("fail_mode", "closed") == "closed":
            raise ModerationUnavailableError("intent model unavailable")

        # 6. decision
        if analysis.violations:
            result = self._reject(req, analysis, rules, now, escalate=ct_cfg.get("escalate", True) and counts_toward_escalation)
        elif analysis.reviews:
            result = self._flag(req, analysis, rules, now)
        else:
            result = self._allow_response(None, delivered=True)
        self.spam.record(fp_row)
        return result

    # ------------------------------------------------------------------------------------------ outcomes
    def _reject(self, req: ModerationRequest, a: Analysis, rules: RuleSet, now: float, escalate: bool) -> ModerationResult:
        primary = a.violations[0]
        spec = VIOLATIONS[primary.violation_type]
        cat_cfg = rules.category(primary.violation_type)
        severity = cat_cfg.get("severity", spec.default_severity.value)
        weight = float(cat_cfg.get("escalation_weight", 1))
        admin_review = bool(cat_cfg.get("admin_review", False)) or severity == Severity.CRITICAL.value
        event_id = new_id("evt")
        all_codes = sorted({VIOLATIONS[f.violation_type].error_code for f in a.violations})
        restriction: Restriction | None = None
        with self.db.tx(immediate=True) as c:
            row = self._event_row(req, event_id, Decision.REJECT_MESSAGE, spec.error_code, spec.category, primary.violation_type,
                                  severity, primary.confidence, a.reason_codes, all_codes, rules, now,
                                  counted=escalate, weight=weight, requires_admin_review=admin_review)
            self.db.insert_event(row, conn=c)
            if escalate:
                restriction = self.policy.evaluate(c, user_id=req.sender_id, recipient_id=req.recipient_id,
                                                   category=spec.category, violation_type=primary.violation_type,
                                                   event_id=event_id, esc=rules.escalation, now=now)
                if restriction:
                    needs = int(admin_review or restriction.requires_admin_review)
                    c.execute("UPDATE events SET decision=?, restriction_id=?, requires_admin_review=?, "
                              "review_status=CASE WHEN ?=1 AND review_status='none' THEN 'pending' ELSE review_status END "
                              "WHERE event_id=?",
                              (Decision.RESTRICT_CHAT.value, restriction.restriction_id, needs, needs, event_id))
        if restriction:
            return self._restricted_response(event_id, restriction, spec, severity=severity,
                                             admin_review=admin_review or restriction.requires_admin_review)
        body = {
            "success": False,
            "decision": Decision.REJECT_MESSAGE.value,
            "message_status": "rejected",
            "error_code": spec.error_code,
            "moderation_category": spec.category,
            "violation_type": primary.violation_type,
            "severity": severity,
            "user_message_key": spec.message_key,
            "user_message": DEFAULT_MESSAGES[spec.message_key],
            "message_delivered": False,
            "retryable": False,
            "restriction": {"active": False, "scope": None, "expires_at": None},
            "requires_admin_review": admin_review,
            "event_id": event_id,
        }
        return ModerationResult(422, body, Decision.REJECT_MESSAGE)

    def _flag(self, req: ModerationRequest, a: Analysis, rules: RuleSet, now: float) -> ModerationResult:
        top = a.reviews[0]
        spec = VIOLATIONS[top.violation_type]
        cat_cfg = rules.category(top.violation_type)
        event_id = new_id("evt")
        self.db.insert_event(self._event_row(req, event_id, Decision.FLAG_FOR_REVIEW, None, spec.category, top.violation_type,
                                             cat_cfg.get("severity", spec.default_severity.value), top.confidence,
                                             a.reason_codes, [], rules, now, counted=False, requires_admin_review=True))
        blocks = bool(rules.service.get("review_blocks_delivery", False))
        if blocks:
            body = {
                "success": False, "decision": Decision.FLAG_FOR_REVIEW.value, "message_status": "pending_review",
                "error_code": None, "moderation_category": spec.category, "violation_type": top.violation_type,
                "user_message_key": "moderation.pending_review", "user_message": None, "message_delivered": False,
                "retryable": False, "restriction": {"active": False, "scope": None, "expires_at": None},
                "requires_admin_review": True, "event_id": event_id,
            }
            return ModerationResult(202, body, Decision.FLAG_FOR_REVIEW)
        # Delivered normally: no popup, no user-facing message (spec 4.2 / 4.3)
        body = self._allow_response(event_id, delivered=True).body
        body["decision"] = Decision.FLAG_FOR_REVIEW.value
        body["requires_admin_review"] = True
        return ModerationResult(200, body, Decision.FLAG_FOR_REVIEW)

    def _allow_response(self, event_id: str | None, delivered: bool) -> ModerationResult:
        return ModerationResult(200, {
            "success": True,
            "decision": Decision.ALLOW.value,
            "message_status": "approved",
            "error_code": None,
            "moderation_category": None,
            "violation_type": None,
            "user_message_key": None,
            "user_message": None,
            "message_delivered": delivered,
            "retryable": False,
            "restriction": {"active": False, "scope": None, "expires_at": None},
            "requires_admin_review": False,
            "event_id": event_id,
        }, Decision.ALLOW)

    def _restricted_response(self, event_id: str, r: Restriction, spec, severity: str | None = None,
                             admin_review: bool = False) -> ModerationResult:
        body = {
            "success": False,
            "decision": Decision.RESTRICT_CHAT.value,
            "message_status": "rejected",
            "error_code": CHAT_RESTRICTED,
            "moderation_category": spec.category if spec else None,
            "violation_type": spec.violation_type if spec else None,
            "triggering_error_code": spec.error_code if spec else None,
            "severity": severity,
            "user_message_key": MSG_KEY_RESTRICTED,
            "user_message": DEFAULT_MESSAGES[MSG_KEY_RESTRICTED],
            "message_delivered": False,
            "retryable": False,
            "restriction": {
                "active": True,
                "restriction_id": r.restriction_id,
                "scope": r.scope,
                "recipient_id": r.recipient_id,
                "kind": r.kind,
                "reason": r.reason,
                "starts_at": _ts_iso(r.starts_at),
                "expires_at": _ts_iso(r.expires_at),
            },
            "requires_admin_review": admin_review,
            "event_id": event_id,
        }
        return ModerationResult(403, body, Decision.RESTRICT_CHAT)

    @staticmethod
    def unavailable_response(event_id: str | None = None) -> dict:
        return {
            "success": False,
            "decision": Decision.REJECT_MESSAGE.value,
            "message_status": "failed",
            "error_code": MODERATION_UNAVAILABLE,
            "moderation_category": None,
            "violation_type": None,
            "user_message_key": MSG_KEY_UNAVAILABLE,
            "user_message": DEFAULT_MESSAGES[MSG_KEY_UNAVAILABLE],
            "message_delivered": False,
            "retryable": True,
            "restriction": {"active": False, "scope": None, "expires_at": None},
            "requires_admin_review": False,
            "event_id": event_id,
        }

    # ------------------------------------------------------------------------------------------ persistence helpers
    def _event_row(self, req: ModerationRequest, event_id: str, decision: Decision, error_code, category, violation_type,
                   severity, confidence, reasons, all_codes, rules: RuleSet, now: float, *, counted: bool,
                   weight: float = 1.0, requires_admin_review: bool = False, restriction_id: str | None = None,
                   store_content: bool = True) -> dict:
        return {
            "event_id": event_id,
            "request_id": req.request_id,
            "message_id": req.message_id,
            "sender_id": req.sender_id,
            "recipient_id": req.recipient_id,
            "conversation_id": req.conversation_id,
            "content_type": req.content_type,
            "platform": req.platform,
            "decision": decision.value,
            "error_code": error_code,
            "category": category,
            "violation_type": violation_type,
            "severity": severity,
            "confidence": confidence,
            "reason_codes": reasons[:20],
            "all_violations": all_codes,
            "content_enc": self.cipher.encrypt(req.text) if store_content else None,
            "content_masked": mask_text(req.text) if store_content else None,
            "counted": int(counted),
            "weight": weight,
            "requires_admin_review": int(requires_admin_review),
            "review_status": "pending" if requires_admin_review else "none",
            "restriction_id": restriction_id,
            "rules_version": rules.version,
            "model_version": self.model_version,
            "created_at": now,
        }


def text_hash(text: str, content_type: str, recipient: str | None) -> str:
    return hashlib.sha256(f"{content_type}\x1f{recipient or ''}\x1f{text}".encode("utf-8")).hexdigest()
