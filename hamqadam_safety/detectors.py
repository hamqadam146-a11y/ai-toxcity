"""Deterministic validators: e-mail, phone numbers, URLs / social links, social handles and payment details.

These are strict, format-based checks (spec 3, 4.1). They are written to *avoid* false positives: digits alone,
dates, times, prices, order numbers or the words "email"/"gmail" are never enough on their own.
"""
from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .normalize import TextViews

if TYPE_CHECKING:  # pragma: no cover
    from .rules import RuleSet


@dataclass
class Finding:
    violation_type: str
    confidence: float
    source: str                      # "validator:email", "pattern:<id>", "ml", "lexicon:<lang>" ...
    evidence: str = ""               # masked evidence safe to store / show to moderators
    detail: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------------------------
# masking helpers (privacy, spec 10)
# ----------------------------------------------------------------------------------------------------------------
def mask_email(e: str) -> str:
    local, _, domain = e.partition("@")
    dom, _, tld = domain.rpartition(".")
    return f"{local[:1]}***@{dom[:1]}***.{tld}" if dom else f"{local[:1]}***@***"


def mask_digits(d: str) -> str:
    digits = re.sub(r"\D", "", d)
    if len(digits) <= 4:
        return "*" * len(digits)
    return digits[:3] + "*" * (len(digits) - 5) + digits[-2:]


def mask_url(domain: str) -> str:
    return domain  # domains are not personal data; keep for moderator context


# ----------------------------------------------------------------------------------------------------------------
# E-mail
# ----------------------------------------------------------------------------------------------------------------
_EMAIL = re.compile(
    r"(?<![\w.+\-])([a-z0-9](?:[a-z0-9._%+\-]{0,63}[a-z0-9])?)@"
    r"((?:[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?\.)+([a-z]{2,24}))(?![\w\-])"
)
_FILE_EXT = {"png", "jpg", "jpeg", "gif", "svg", "webp", "pdf", "txt", "doc", "docx", "mp3", "mp4", "zip", "js", "css"}
_OBF_AT = re.compile(
    r"\s*(?:[\(\[\{<]\s*(?:at|@)\s*[\)\]\}>]|\bat\s*the\s*rate\s*(?:of\s*)?|\bat-the-rate\b|\barroba\b)\s*"
)
_OBF_DOT = re.compile(r"\s*(?:[\(\[\{<]\s*(?:dot|\.)\s*[\)\]\}>]|\s+dot\s+|\bdot(?=\s*(?:com|net|org|pk|co)\b))\s*")
_SPACED_AT = re.compile(r"\s*@\s*")
_SPACED_DOT_BEFORE_TLD = re.compile(r"\s*\.\s*(?=(?:com|net|org|pk|co|edu|gov|info|io|me|live|uk|us)\b)")


def _plain_at_before_provider(providers: list[str]) -> re.Pattern:
    alt = "|".join(re.escape(p) for p in providers)
    return re.compile(rf"\s+at\s+(?=(?:{alt})\b)")


def detect_emails(v: TextViews, rules: "RuleSet") -> list[Finding]:
    found: dict[str, Finding] = {}

    def add(addr: str, tld: str, obfuscated: bool):
        if tld in _FILE_EXT:
            return
        if obfuscated and tld not in rules.email_tlds:
            return
        if addr in rules.allowlist_emails or addr.split("@", 1)[1] in rules.allowlist_domains:
            return
        found.setdefault(addr, Finding("email_address", 0.99 if not obfuscated else 0.97,
                                       "validator:email" + (":obfuscated" if obfuscated else ""), mask_email(addr)))

    for m in _EMAIL.finditer(v.norm):
        add(m.group(0), m.group(3), False)

    # de-obfuscated view: "ali (at) gmail (dot) com", "ali @ gmail . com", "ali at gmail dot com"
    t = _OBF_AT.sub("@", v.norm)
    t = _plain_at_before_provider(rules.email_providers).sub("@", t)
    t = _OBF_DOT.sub(".", t)
    t = _SPACED_AT.sub("@", t)
    t = _SPACED_DOT_BEFORE_TLD.sub(".", t)
    for m in _EMAIL.finditer(t):
        add(m.group(0), m.group(3), m.group(0) not in v.norm)

    # provider without '@': "ali.khan92 gmail com", "alikhan gmail.com", "ali_88 hotmail"
    prov = "|".join(re.escape(p) for p in rules.email_providers)
    for m in re.finditer(rf"(?<![\w.@])([a-z0-9][a-z0-9._\-]{{2,40}})\s+({prov})\s*(?:\.|\bdot\b)?\s*(com|net|pk|co)?\b", v.norm):
        local, provider, tld = m.group(1), m.group(2), m.group(3)
        if local in _COMMON_WORDS:
            continue
        has_marker = bool(re.search(r"[\d._]", local))
        if tld or has_marker:
            addr = f"{local}@{provider}.{tld or 'com'}"
            add(addr, tld or "com", True)
    return list(found.values())


_COMMON_WORDS = {
    "use", "using", "my", "your", "his", "her", "the", "a", "an", "on", "in", "at", "via", "by", "through", "with",
    "have", "has", "open", "check", "mera", "meri", "apna", "apni", "aap", "ka", "ki", "ke", "pe", "par", "per",
    "is", "was", "and", "or", "not", "no", "new", "old", "login", "account", "id", "email", "mail",
}


# ----------------------------------------------------------------------------------------------------------------
# Phone numbers
# ----------------------------------------------------------------------------------------------------------------
_DATE_PATTERNS = [
    re.compile(r"(?<!\d)\d{1,2}[/\-.]\d{1,2}[/\-.](?:\d{4}|\d{2})(?!\d)"),
    re.compile(r"(?<!\d)\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}(?!\d)"),
    re.compile(r"(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:am|pm))?"),
    re.compile(r"(?<!\d)\d{1,2}\s*(?:am|pm|baje|bjy|bje|o'?clock)\b"),
]
_MONEY_PATTERNS = [
    re.compile(r"(?:rs\.?|pkr|usd|aed|sar|inr|\$|€|£|روپے)\s*\d[\d,.]*\s*(?:k|m|lac|lakh|crore|million|hazar|hazaar)?\b"),
    re.compile(r"(?<![\d,.])\d[\d,.]*\s*(?:rs|pkr|rupees?|rupay|rupaye|rupe|dollars?|usd|aed|sar|riyals?|dirhams?|k|lac|lakh|crore|million|hazar|hazaar|percent|%|روپے|ہزار|لاکھ)\b"),
    re.compile(r"(?<!\d)\d+(?:st|nd|rd|th)\b"),
    re.compile(r"(?<![\d,.])\d[\d,.]*\s*(?:kg|km|cm|mm|ft|feet|inch|inches|gb|mb|tb|years?|yrs?|saal|sal|days?|din|months?|mahine?|minutes?|mins?|hours?|ghante?)\b"),
]
_CNIC = re.compile(r"(?<!\d)\d{5}[\s\-]?\d{7}[\s\-]?\d(?!\d)")
_PHONE_CANDIDATE = re.compile(r"(?<![\d])(\+\s*|00)?(\d(?:[\s\-.()/_*|~]{0,3}\d){6,17})(?!\d)")
_PK_MOBILE = re.compile(r"^(?:0092|92|0)?(3[0-4]\d)(\d{7})$")
_PK_LANDLINE = re.compile(r"^(?:0092|92|0)([2-9]\d{1,3})(\d{6,8})$")


def _strip_non_phone_numbers(text: str) -> str:
    t = _CNIC.sub(" § ", text)
    for p in _DATE_PATTERNS + _MONEY_PATTERNS:
        t = p.sub(" § ", t)
    return t


def _window(text: str, start: int, end: int, size: int = 40) -> str:
    return text[max(0, start - size): min(len(text), end + size)]


def detect_phones(v: TextViews, rules: "RuleSet", *, context_text: str | None = None) -> list[Finding]:
    """Detect validated phone numbers.

    * Pakistani mobile (03XX / +923XX / 923XX), and any ``+`` / ``00`` international number of 8-15 digits -> block.
    * PK landline or generic 7-15 digit runs -> only with contact context ("number", "call", "whatsapp", "نمبر"...)
      and never with non-phone context ("order", "invoice", "cnic", "ref"...).
    """
    findings: list[Finding] = []
    text = _strip_non_phone_numbers(v.numeric)
    full_ctx = context_text if context_text is not None else v.deob
    has_contact_ctx = bool(rules.contact_context_re.search(full_ctx))
    for m in _PHONE_CANDIDATE.finditer(text):
        prefix, body = m.group(1), m.group(2)
        digits = re.sub(r"\D", "", body)
        local_ctx = _window(text, m.start(), m.end())
        if rules.non_phone_context_re.search(local_ctx) and not rules.contact_context_re.search(local_ctx):
            continue
        if rules.payment_context_re.search(local_ctx):
            # wallet / account numbers are reported by detect_payment_details as money solicitation
            continue
        conf = 0.0
        kind = ""
        if prefix and prefix.strip() in ("+", "00") and 8 <= len(digits) <= 15:
            conf, kind = 0.98, "international"
        elif _PK_MOBILE.match(digits):
            if len(digits) == 10 and not has_contact_ctx:
                # "3001234567" without leading 0 or country code: weaker evidence
                conf, kind = 0.85, "pk_mobile_bare"
            else:
                conf, kind = 0.99, "pk_mobile"
        elif _PK_LANDLINE.match(digits) and has_contact_ctx:
            conf, kind = 0.93, "pk_landline"
        elif 7 <= len(digits) <= 15 and has_contact_ctx:
            conf, kind = 0.9, "generic_with_context"
        if conf >= rules.phone_min_confidence:
            findings.append(Finding("phone_number", conf, f"validator:phone:{kind}", mask_digits(digits)))
    return findings


# ----------------------------------------------------------------------------------------------------------------
# URLs and social links
# ----------------------------------------------------------------------------------------------------------------
_STRONG_TLDS = (
    "com|net|org|pk|io|xyz|info|biz|online|site|store|shop|app|link|live|tv|gg|club|top|vip|icu|buzz|fun|"
    "website|space|tech|dev|page|blog|news|cc|ws|ru|cn|uk|ae|sa|ca|au|de|fr|tk|ml|ga|cf|gq|win|bid|loan|click"
)
_URL_SCHEME = re.compile(r"\b(?:h[tx]{2}ps?|ftp)\s*:\s*/\s*/\s*([^\s/?#<>\"']+)[^\s<>\"']*")
_URL_WWW = re.compile(r"\bwww\s*\.\s*([a-z0-9\-]+(?:\s*\.\s*[a-z0-9\-]+)+)")
_URL_BARE = re.compile(rf"(?<![@\w.\-])((?:[a-z0-9](?:[a-z0-9\-]{{0,61}}[a-z0-9])?\.)+(?:{_STRONG_TLDS}))(?![a-z0-9\-])(/[^\s]*)?")
_OBF_DOT_URL = re.compile(r"\s*(?:[\(\[\{]\s*(?:dot|\.)\s*[\)\]\}]|\s+dot\s+|\s+\.\s+)\s*")
_IP_URL = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?::\d+)?/")


def classify_domain(domain: str, rules: "RuleSet") -> tuple[str | None, str]:
    """Return (violation_type or None if allowlisted, kind)."""
    d = domain.lower().strip(".").replace(" ", "")
    d = d[4:] if d.startswith("www.") else d
    d = d.split(":")[0]

    def matches(dom_list) -> str | None:
        for item in dom_list:
            if d == item or d.endswith("." + item):
                return item
        return None

    if matches(rules.allowlist_domains):
        return None, "allowlisted"
    if (hit := matches(rules.music_domains)):
        return "music_link", f"music:{hit}"
    if (hit := matches(rules.social_domains)):
        return "social_media_link", f"social:{rules.social_domains[hit]}"
    if matches(rules.shortener_domains):
        return "external_link", "shortener"
    try:
        ipaddress.ip_address(d)
        return "external_link", "ip_address"
    except ValueError:
        pass
    if d.startswith("xn--") or ".xn--" in d:
        return "external_link", "punycode"
    return "external_link", "external"


def detect_links(v: TextViews, rules: "RuleSet") -> list[Finding]:
    found: dict[str, Finding] = {}
    views = [v.norm, _OBF_DOT_URL.sub(".", v.norm)]

    def add(domain: str, conf: float, how: str):
        domain = domain.replace(" ", "").strip(".,;:!?)('\"").lower()
        if not domain or "." not in domain:
            return
        vt, kind = classify_domain(domain, rules)
        if vt is None:
            return
        found.setdefault(domain, Finding(vt, conf, f"validator:url:{how}", domain, {"kind": kind}))

    for t in views:
        email_spans = [m.span() for m in _EMAIL.finditer(t)]

        def in_email(pos: int) -> bool:
            return any(s <= pos < e for s, e in email_spans)

        for m in _URL_SCHEME.finditer(t):
            add(m.group(1), 0.99, "scheme")
        for m in _URL_WWW.finditer(t):
            add(m.group(1), 0.98, "www")
        for m in _URL_BARE.finditer(t):
            if in_email(m.start()):
                continue
            add(m.group(1), 0.95, "bare")
        for m in _IP_URL.finditer(t):
            add(m.group(1), 0.95, "ip")
        # known short social/redirect domains with "weak" TLDs: wa.me, t.me, bit.ly, youtu.be, fb.me, goo.gl ...
        for dom in rules.weak_tld_known_domains:
            if re.search(rf"(?<![\w.]){re.escape(dom)}(?![\w])", t):
                add(dom, 0.97, "known")
    return list(found.values())


# ----------------------------------------------------------------------------------------------------------------
# Social handles  ("insta id: ali_khan92", "add me on snap @ali.k", "@ali_123 follow karo")
# ----------------------------------------------------------------------------------------------------------------
_HANDLE = r"@?([a-z0-9][a-z0-9._]{2,29})"


_ID_WORD = r"(?:user\s*id|user\s*name|username|i\.?d|handle|account|acc|profile|gmail|g\s*mail|email|e-mail|mail|yahoo|hotmail|outlook)"
_ID_EMAILISH = re.compile(r"gmail|g\s*mail|email|e-mail|mail|yahoo|hotmail|outlook")
_ID_POSSESSIVE = r"(?:meri|mera|mere|my|apni|apna|apne|ye|yeh|this|is\s+meri)"
_ID_BUSINESS = re.compile(r"\b(?:order|booking|ticket|transaction|txn|tracking|invoice|cnic|nic|employee|emp|student|roll|"
                          r"reference|ref|request|complaint|case|session|device|product|item|customer|payment|card|"
                          r"property|listing|proposal|application|registration|reg|member|membership|flight|seat|pnr|parcel|courier|"
                          r"bank|branch|exam|batch|class|room|unit|plot|flat|house)\b")
_ID_HANDLE = r"@?([a-z][a-z0-9._]{2,29}|[a-z0-9][a-z0-9._]*[a-z][a-z0-9._]*)"
_ID_FWD = re.compile(rf"(?:\b{_ID_POSSESSIVE}\s+(?:\w+\s+)?{_ID_WORD}|\b{_ID_WORD})\s*(?:is|hai|he|h|:|-|=|->|ye|yeh|hy)?\s*{_ID_HANDLE}")
_ID_REV = re.compile(rf"(?<![\w@.])@?([a-z][a-z0-9._]{{2,29}})\s+(?:{_ID_POSSESSIVE}\s+)(?:\w+\s+)?{_ID_WORD}\b")
_ID_STOP = {"is", "hai", "he", "hy", "the", "my", "meri", "mera", "ye", "yeh", "card", "number", "no", "nahi", "nahin", "not",
            "kya", "kia", "kaise", "kaisay", "batao", "bata", "do", "de", "send", "bhejo", "share", "chahiye", "address",
            "password", "pass", "verify", "verified", "block", "blocked", "band", "delete", "deleted", "hack", "hacked",
            "banao", "banani", "bana", "banai", "create", "open", "login", "check", "nai", "new", "purani", "old", "par",
            "pe", "per", "se", "ka", "ki", "ke", "me", "mein", "main", "bhi", "to", "toh", "hi", "ho", "hain", "tha", "thi"}


_ID_STRONG_WORD = re.compile(r"user\s*id|user\s*name|username|\bi\.?d\b|handle|gmail|g\s*mail|email|e-mail|\bmail|yahoo|hotmail|outlook")
_ID_END = re.compile(r"\s*(?:$|[.!?,]|\b(?:hai|he|h|hy|hain|is|ha)\b)")


def _plausible_handle(h: str) -> bool:
    h = h.strip("._")
    return len(h) >= 4 and h not in _ID_STOP and not h.isdigit()


def _detect_generic_ids(t: str) -> list[Finding]:
    for rx in (_ID_FWD, _ID_REV):
        for m in rx.finditer(t):
            handle = m.group(1)
            if not _plausible_handle(handle):
                continue
            core = handle.strip("._")
            if not (any(c.isdigit() for c in core) or "." in core or "_" in core):
                # plain words ("settings", "description") count only as "meri id sanaahmedpk hai"
                after = t[m.end(1):] if rx is _ID_FWD else t[m.end():]
                if len(core) < 8 or not _ID_STRONG_WORD.search(m.group(0)) or not _ID_END.match(after):
                    continue
            before = t[max(0, m.start() - 25): m.start(1)] if rx is _ID_FWD else t[m.end(1): m.end()]
            if _ID_BUSINESS.search(before):
                continue
            vt = "email_address" if _ID_EMAILISH.search(m.group(0)) else "account_id"
            return [Finding(vt, 0.93, "validator:account_id", core[:2] + "***")]
    return []


def detect_social_handles(v: TextViews, rules: "RuleSet") -> list[Finding]:
    findings: list[Finding] = []
    t = v.norm
    plat = rules.social_platform_words_re
    # platform word + (id|handle|username|account|:|pe|par) + handle
    pat = re.compile(
        rf"(?<![a-z/.])(?:{plat})(?![a-z0-9])(?:\s+(?:ki|ka|ke|pe|par|per|on|my|meri|mera))?\s*(?:id|i\.d|handle|user\s*name|username|account|acc|profile)?"
        rf"(?:\s*(?:is|hai|he|h|:|-|=|->|pe|par|per))?\s*{_HANDLE}"
    )
    for m in pat.finditer(t):
        handle = m.group(1)
        if handle in rules.handle_stopwords or handle.isdigit() and len(handle) < 6:
            continue
        explicit = "@" in m.group(0) or bool(re.search(r"[\d._]", handle))
        has_id_word = bool(re.search(r"\b(?:id|handle|username|user name|account|acc|profile)\b|[:=]", m.group(0)))
        if explicit or has_id_word:
            findings.append(Finding("social_handle", 0.95 if explicit else 0.9, "validator:social_handle", "@" + handle[:2] + "***"))
    # generic account ids without a platform name: "meri id sanaahmed5077 hai", "my username: ali_92",
    # "gmail id ali.khan77", "ali5077 meri id hai". Order/booking/ticket/CNIC ids are excluded.
    if not findings:
        findings += _detect_generic_ids(t)
    # bare @handle combined with an off-platform invitation
    if not findings and rules.offplatform_invite_re.search(v.deob):
        for m in re.finditer(r"(?<![\w.])@([a-z0-9][a-z0-9._]{2,29})\b", t):
            if not _EMAIL.search(t[max(0, m.start() - 40): m.end() + 40]):
                findings.append(Finding("social_handle", 0.92, "validator:social_handle:mention", "@" + m.group(1)[:2] + "***"))
    return findings


# ----------------------------------------------------------------------------------------------------------------
# Payment details (IBAN / account / wallet numbers shared to solicit money)
# ----------------------------------------------------------------------------------------------------------------
_IBAN_PK = re.compile(r"\bpk\s?\d{2}\s?[a-z]{4}(?:\s?\d){16}\b")
_IBAN_GENERIC = re.compile(r"\b[a-z]{2}\d{2}(?:\s?[a-z0-9]{4}){3,7}(?:\s?[a-z0-9]{1,3})?\b")


def detect_payment_details(v: TextViews, rules: "RuleSet") -> list[Finding]:
    findings: list[Finding] = []
    t = v.numeric
    if _IBAN_PK.search(t):
        findings.append(Finding("payment_details", 0.98, "validator:iban", "PK** **** ****"))
        return findings
    for m in re.finditer(rf"(?:{rules.payment_context_pattern})[^\d+]{{0,40}}(\+?\d(?:[\s\-.]{{0,2}}\d){{6,23}})", t):
        digits = re.sub(r"\D", "", m.group(1))
        if len(digits) >= 8:
            findings.append(Finding("payment_details", 0.96, "validator:payment_account", mask_digits(digits)))
            break
    else:
        # number first, wallet name after: "03001234567 easypaisa"
        for m in re.finditer(rf"(\+?\d(?:[\s\-.]{{0,2}}\d){{9,23}})[^\d]{{0,25}}(?:{rules.payment_context_pattern})", t):
            digits = re.sub(r"\D", "", m.group(1))
            findings.append(Finding("payment_details", 0.95, "validator:payment_account", mask_digits(digits)))
            break
    if not findings and _IBAN_GENERIC.search(t) and re.search(r"\biban\b", t):
        findings.append(Finding("payment_details", 0.95, "validator:iban", "****"))
    return findings
