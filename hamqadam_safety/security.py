"""Encryption at rest and PII masking (spec 10)."""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

log = logging.getLogger("hamqadam.security")


class ContentCipher:
    def __init__(self, key: str | None, dev_key_path: str | None = None):
        if not key:
            if not dev_key_path:
                raise RuntimeError("encryption key missing")
            p = Path(dev_key_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.exists():
                key = p.read_text().strip()
            else:
                key = Fernet.generate_key().decode()
                p.write_text(key)
                try:
                    os.chmod(p, 0o600)
                except OSError:
                    pass
            log.warning("Using development encryption key at %s - set HQ_ENCRYPTION_KEY in production", p)
        self._f = Fernet(key.encode() if isinstance(key, str) else key)

    def encrypt(self, text: str | None) -> bytes | None:
        if text is None:
            return None
        return self._f.encrypt(text.encode("utf-8"))

    def decrypt(self, blob: bytes | None) -> str | None:
        if blob is None:
            return None
        try:
            return self._f.decrypt(blob).decode("utf-8")
        except InvalidToken:
            return None


_EMAIL = re.compile(r"(?<![\w.+\-])[\w.+\-]{1,64}\s*(?:@|\(at\)|\[at\])\s*[\w\-]+(?:\s*(?:\.|\(dot\)|\[dot\]|\bdot\b)\s*[\w\-]+)+", re.I)
_URL = re.compile(r"\b(?:https?://|www\.)\S+|(?<![\w\-])[\w\-]+\.(?:com|net|org|pk|io|me|ly|be|gg|co)\b(?:/\S*)?", re.I)
_DIGITS = re.compile(r"\+?\d(?:[\s\-.()]{0,2}\d){6,}")
_IBAN = re.compile(r"\bPK\s?\d{2}\s?[A-Z]{4}(?:\s?\d){16}\b", re.I)


def mask_text(text: str, limit: int = 280) -> str:
    """Mask contact details for moderator lists and analytics. Full content is only visible via audited access."""
    t = _IBAN.sub("[ACCOUNT]", text)
    t = _EMAIL.sub("[EMAIL]", t)
    t = _URL.sub("[LINK]", t)
    t = _DIGITS.sub(lambda m: m.group(0)[:2] + "*" * max(0, len(re.sub(r"\D", "", m.group(0))) - 4) + "[NUM]", t)
    return t[:limit] + ("…" if len(t) > limit else "")
