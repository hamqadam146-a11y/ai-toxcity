"""Compile a rule-set JSON document into fast matchers (spec 8: centrally configurable, versioned rules)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .constants import LABELS, VIOLATIONS
from .normalize import squeeze_repeats

_LATIN = re.compile(r"[a-z]")


class RuleValidationError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def _term_to_regex(term: str) -> str:
    term = term.strip().lower()
    prefix = term.endswith("*")
    term = term.rstrip("*").strip()
    if not term:
        raise ValueError("empty term")
    parts: list[str] = []
    latin = bool(_LATIN.search(term))
    collapsed = re.sub(r"(.)\1+", r"\1", term) if latin else term
    for i, ch in enumerate(collapsed):
        if ch.isspace():
            parts.append(r"\s+" if latin else r"\s*")
        elif latin and ch.isalpha():
            if 0 < i < len(collapsed) - 1 and len(collapsed) >= 4:
                parts.append(f"(?:{re.escape(ch)}+|[*#])")  # f*ck, sh#t
            else:
                parts.append(f"{re.escape(ch)}+")
        else:
            parts.append(re.escape(ch))
    body = "".join(parts)
    return rf"(?<!\w){body}" + ("" if prefix else r"(?!\w)")


def _words_regex(words: list[str]) -> re.Pattern:
    alts = sorted({w.strip().lower() for w in words if w.strip()}, key=len, reverse=True)
    if not alts:
        return re.compile(r"(?!x)x")
    body = "|".join(re.escape(squeeze_repeats(w)).replace(r"\ ", r"\s+") for w in alts)
    return re.compile(rf"(?<!\w)(?:{body})(?!\w)")


@dataclass
class CompiledPattern:
    id: str
    label: str
    lang: str
    mode: str
    confidence: float
    weight: float
    regex: re.Pattern


@dataclass
class CompiledLexicon:
    label: str
    lang: str
    mode: str
    regex: re.Pattern


@dataclass
class RuleSet:
    version: str
    raw: dict
    categories: dict[str, dict]
    patterns: list[CompiledPattern]
    lexicons: list[CompiledLexicon]
    allowlist_phrases: list[re.Pattern]
    allowlist_domains: list[str]
    allowlist_emails: set[str]
    social_domains: dict[str, str]
    music_domains: list[str]
    shortener_domains: list[str]
    weak_tld_known_domains: list[str]
    email_providers: list[str]
    email_tlds: set[str]
    phone_min_confidence: float
    contact_context_re: re.Pattern
    non_phone_context_re: re.Pattern
    payment_context_re: re.Pattern
    payment_context_pattern: str
    social_platform_words_re: str
    handle_stopwords: set[str]
    offplatform_invite_re: re.Pattern
    spam: dict
    escalation: dict
    content_types: dict
    service: dict
    release_gate: dict
    signal_weights: dict[str, float] = field(default_factory=dict)

    def category(self, violation_type: str) -> dict:
        return self.categories.get(violation_type, {"enabled": True, "block_threshold": 0.9, "review_threshold": 0.7,
                                                    "severity": VIOLATIONS[violation_type].default_severity.value,
                                                    "escalation_weight": 1})


def compile_rules(doc: dict[str, Any]) -> RuleSet:
    """Compile and validate a rule document. Raises RuleValidationError listing every problem found."""
    errors: list[str] = []

    def rx(pattern: str, where: str, flags: int = 0) -> re.Pattern:
        try:
            return re.compile(pattern, flags)
        except re.error as e:
            errors.append(f"{where}: invalid regex ({e})")
            return re.compile(r"(?!x)x")

    version = str(doc.get("version") or "").strip()
    if not version:
        errors.append("version: required")

    categories = doc.get("categories", {})
    for vt, cfg in categories.items():
        if vt not in VIOLATIONS:
            errors.append(f"categories.{vt}: unknown violation type")
            continue
        b, r = cfg.get("block_threshold", 0.9), cfg.get("review_threshold", 0.7)
        if not (0 < b <= 1 and 0 < r <= 1 and r <= b):
            errors.append(f"categories.{vt}: thresholds must satisfy 0 < review <= block <= 1")
        if cfg.get("severity") not in ("low", "medium", "high", "critical"):
            errors.append(f"categories.{vt}: severity must be low|medium|high|critical")

    patterns: list[CompiledPattern] = []
    seen_ids: set[str] = set()
    for i, p in enumerate(doc.get("patterns", [])):
        pid = p.get("id") or f"pattern_{i}"
        if pid in seen_ids:
            errors.append(f"patterns.{pid}: duplicate id")
        seen_ids.add(pid)
        if p.get("label") not in LABELS:
            errors.append(f"patterns.{pid}: label must be one of {LABELS}")
            continue
        if p.get("mode", "block") not in ("block", "signal"):
            errors.append(f"patterns.{pid}: mode must be block|signal")
        if not p.get("enabled", True):
            continue
        patterns.append(CompiledPattern(
            id=pid, label=p["label"], lang=p.get("lang", "any"), mode=p.get("mode", "block"),
            confidence=float(p.get("confidence", 0.95)), weight=float(p.get("weight", 0.3)),
            regex=rx(p.get("regex", ""), f"patterns.{pid}"),
        ))

    lexicons: list[CompiledLexicon] = []
    for label, langs in doc.get("lexicon", {}).items():
        if label not in LABELS:
            errors.append(f"lexicon.{label}: unknown label")
            continue
        for lang, modes in langs.items():
            for mode in ("block", "signal"):
                terms = [t for t in modes.get(mode, []) if isinstance(t, str) and t.strip()]
                if not terms:
                    continue
                parts = []
                for t in terms:
                    try:
                        parts.append(_term_to_regex(t))
                    except ValueError as e:
                        errors.append(f"lexicon.{label}.{lang}.{mode}: '{t}' {e}")
                lexicons.append(CompiledLexicon(label, lang, mode, rx("|".join(parts), f"lexicon.{label}.{lang}.{mode}")))

    domains = doc.get("domains", {})
    email = doc.get("email", {})
    phone = doc.get("phone", {})
    payment = doc.get("payment", {})
    social = doc.get("social", {})
    pay_words = payment.get("context_words", [])
    pay_pattern = "|".join(re.escape(w).replace(r"\ ", r"\s*") for w in sorted(pay_words, key=len, reverse=True)) or r"(?!x)x"
    plat_words = social.get("platform_words", [])
    plat_pattern = "|".join(re.escape(w).replace(r"\ ", r"\s*") for w in sorted(plat_words, key=len, reverse=True)) or r"(?!x)x"
    invite = doc.get("offplatform_invite_patterns", [])

    for key in ("escalation", "spam"):
        if not isinstance(doc.get(key, {}), dict):
            errors.append(f"{key}: must be an object")
    esc = doc.get("escalation", {})
    for name, cfg in [("default", esc.get("default", {}))] + list(esc.get("per_category", {}).items()):
        for k in ("threshold", "window_minutes", "restriction_minutes"):
            if k in cfg and (not isinstance(cfg[k], (int, float)) or cfg[k] <= 0):
                errors.append(f"escalation.{name}.{k}: must be a positive number")
    if esc.get("scope", "global_send") not in ("global_send", "recipient"):
        errors.append("escalation.scope: must be global_send|recipient")
    if doc.get("service", {}).get("fail_mode", "closed") not in ("closed", "degraded"):
        errors.append("service.fail_mode: must be closed|degraded")

    rs = RuleSet(
        version=version,
        raw=doc,
        categories=categories,
        patterns=patterns,
        lexicons=lexicons,
        allowlist_phrases=[rx(p, "allowlist_phrases") for p in doc.get("allowlist_phrases", [])],
        allowlist_domains=[d.lower() for d in domains.get("allowlist", [])],
        allowlist_emails={e.lower() for e in email.get("allowlist", [])},
        social_domains={k.lower(): v for k, v in domains.get("social", {}).items()},
        music_domains=[d.lower() for d in domains.get("music", [])],
        shortener_domains=[d.lower() for d in domains.get("shorteners", [])],
        weak_tld_known_domains=[d.lower() for d in domains.get("weak_tld_known", [])],
        email_providers=[p.lower() for p in email.get("providers", [])],
        email_tlds={t.lower() for t in email.get("tlds", [])},
        phone_min_confidence=float(phone.get("min_confidence", 0.85)),
        contact_context_re=_words_regex(phone.get("contact_context_words", [])),
        non_phone_context_re=_words_regex(phone.get("non_phone_context_words", [])),
        payment_context_re=_words_regex(pay_words),
        payment_context_pattern=pay_pattern,
        social_platform_words_re=plat_pattern,
        handle_stopwords={w.lower() for w in social.get("handle_stopwords", [])},
        offplatform_invite_re=rx("|".join(f"(?:{p})" for p in invite) or r"(?!x)x", "offplatform_invite_patterns"),
        spam=doc.get("spam", {}),
        escalation=esc,
        content_types=doc.get("content_types", {}),
        service=doc.get("service", {}),
        release_gate=doc.get("release_gate", {"max_false_positive_rate": 0.02, "min_recall": 0.9}),
    )
    if errors:
        raise RuleValidationError(errors)
    return rs
