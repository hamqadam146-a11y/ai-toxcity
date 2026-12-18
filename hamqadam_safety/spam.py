"""Behavioural spam detection and cross-message phone-number reconstruction (spec 2.5, 2.3).

Only content-free fingerprints (hash + 64-bit simhash + length) are stored, plus the digits of *digit-only*
messages for a few minutes so that numbers split over several messages ("0300", "123", "4567") are caught.
"""
from __future__ import annotations

import hashlib
import re
import time

from .db import Database
from .detectors import Finding, mask_digits
from .normalize import TextViews, fingerprint

_PK_MOBILE = re.compile(r"(?:0092|92|0)?3[0-4]\d{8}$")
_TOKEN = re.compile(r"[a-z0-9؀-ۿ]+")


def simhash64(text: str) -> int:
    tokens = _TOKEN.findall(text)
    feats = tokens + [a + " " + b for a, b in zip(tokens, tokens[1:])]
    if not feats:
        feats = [text]
    v = [0] * 64
    for f in feats:
        h = int.from_bytes(hashlib.blake2b(f.encode("utf-8"), digest_size=8).digest(), "big")
        for i in range(64):
            v[i] += 1 if (h >> i) & 1 else -1
    out = 0
    for i in range(64):
        if v[i] > 0:
            out |= 1 << i
    # sqlite INTEGER is signed 64-bit
    return out - (1 << 64) if out >= (1 << 63) else out


def _hamming(a: int, b: int) -> int:
    return bin((a ^ b) & ((1 << 64) - 1)).count("1")


def _digit_only(v: TextViews) -> str | None:
    """Digits of a message that is essentially just a number fragment ("0300", "123-45", "aur 4567")."""
    digits = re.sub(r"\D", "", v.numeric)
    letters = re.sub(r"[^a-z؀-ۿ]", "", v.numeric)
    if 2 <= len(digits) <= 13 and len(letters) <= 6:
        return digits
    return None


class SpamDetector:
    def __init__(self, db: Database):
        self.db = db

    def check(self, *, sender_id: str, recipient_id: str | None, conversation_id: str | None, views: TextViews,
              cfg: dict, check_duplicates: bool = True, now: float | None = None) -> tuple[list[Finding], tuple]:
        """Read-only behavioural check. Returns the findings and the fingerprint row to pass to ``record`` once the
        message has a final decision (failed / timed-out attempts must not count as sent messages)."""
        now = now or time.time()
        fp = fingerprint(views.raw)
        fp_hash = hashlib.sha256(fp.encode("utf-8")).hexdigest()
        sh = simhash64(fp)
        digits = _digit_only(views)
        findings: list[Finding] = []

        window = max(cfg.get("duplicate_window_minutes", 10) * 60, cfg.get("multi_recipient_window_minutes", 60) * 60,
                     cfg.get("rate_window_seconds", 60), cfg.get("split_number_window_seconds", 300))
        rows = self.db.query(
            "SELECT recipient_id, conversation_id, fp_hash, simhash, length, digits, created_at FROM message_log "
            "WHERE sender_id=? AND created_at>=? ORDER BY created_at DESC LIMIT 500",
            (sender_id, now - window),
        )

        # ---- excessive frequency (bot-like)
        rate_window = cfg.get("rate_window_seconds", 60)
        recent = sum(1 for r in rows if r["created_at"] >= now - rate_window)
        if recent + 1 > cfg.get("rate_threshold", 25):
            findings.append(Finding("spam", 0.95, "behaviour:rate", f"{recent + 1} msgs/{rate_window}s"))

        greeting = fp in {g.lower() for g in cfg.get("greeting_allowlist", [])}
        if check_duplicates and fp and not greeting:
            sim_needed = cfg.get("near_duplicate_similarity", 0.9)
            max_dist = int(round((1 - sim_needed) * 64))

            def similar(r) -> bool:
                return r["fp_hash"] == fp_hash or (len(fp) >= 20 and _hamming(r["simhash"], sh) <= max_dist)

            # ---- repeated identical / near-identical messages
            dup_window = cfg.get("duplicate_window_minutes", 10) * 60
            dups = sum(1 for r in rows if r["created_at"] >= now - dup_window and similar(r))
            short = len(fp) <= cfg.get("short_message_chars", 15)
            threshold = cfg.get("duplicate_short_threshold", 6) if short else cfg.get("duplicate_threshold", 3)
            if dups + 1 >= threshold:
                findings.append(Finding("spam", 0.95, "behaviour:duplicate", f"{dups + 1} copies"))

            # ---- same text to many recipients (copy-paste campaigns)
            if len(fp) >= cfg.get("multi_recipient_min_chars", 30):
                mr_window = cfg.get("multi_recipient_window_minutes", 60) * 60
                recips = {r["recipient_id"] or r["conversation_id"] for r in rows
                          if r["created_at"] >= now - mr_window and similar(r)}
                recips.add(recipient_id or conversation_id)
                if len(recips) >= cfg.get("multi_recipient_threshold", 5):
                    findings.append(Finding("spam", 0.96, "behaviour:multi_recipient", f"{len(recips)} recipients"))

        # ---- phone number split across consecutive messages in the same conversation
        if digits:
            split_window = cfg.get("split_number_window_seconds", 300)
            max_msgs = cfg.get("split_number_max_messages", 4)
            prev: list[str] = []
            for r in rows:  # newest first
                if r["created_at"] < now - split_window or len(prev) >= max_msgs - 1:
                    break
                if (r["conversation_id"] or r["recipient_id"]) != (conversation_id or recipient_id):
                    continue
                if not r["digits"]:
                    break  # a normal message breaks the sequence
                prev.insert(0, r["digits"])
            for k in range(1, len(prev) + 1):
                combined = "".join(prev[-k:]) + digits
                if len(digits) < 11 and _PK_MOBILE.fullmatch(combined):
                    findings.append(Finding("phone_number", 0.95, "behaviour:split_number", mask_digits(combined)))
                    break

        return findings, (sender_id, recipient_id, conversation_id, fp_hash, sh, len(fp), digits, now)

    def record(self, row: tuple) -> None:
        self.db.execute(
            "INSERT INTO message_log (sender_id, recipient_id, conversation_id, fp_hash, simhash, length, digits, created_at) "
            "VALUES (?,?,?,?,?,?,?,?)", row)

    def check_and_record(self, **kw) -> list[Finding]:
        findings, row = self.check(**kw)
        self.record(row)
        return findings
