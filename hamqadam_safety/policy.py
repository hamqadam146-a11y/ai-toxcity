"""Repeat-offender escalation and chat restrictions (spec 5). The backend is the only authority."""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass

from .db import Database, new_id


@dataclass
class Restriction:
    restriction_id: str
    user_id: str
    scope: str                 # global_send | recipient
    recipient_id: str | None
    kind: str                  # temporary | suspension | ban
    reason: str | None
    category: str | None
    starts_at: float
    expires_at: float | None   # None = until lifted by an admin
    requires_admin_review: bool = False

    @classmethod
    def from_row(cls, r: dict) -> "Restriction":
        return cls(r["restriction_id"], r["user_id"], r["scope"], r["recipient_id"], r["kind"], r["reason"], r["category"],
                   r["starts_at"], r["expires_at"], bool(r.get("requires_admin_review")))


class PolicyEngine:
    def __init__(self, db: Database):
        self.db = db

    # ------------------------------------------------------------------------------------------ lookup / auto-release
    def expire_due(self, now: float | None = None) -> int:
        """Automatically release temporary restrictions whose expiry passed (spec 5.4)."""
        now = now or time.time()
        with self.db.tx(immediate=True) as c:  # write lock up front: avoids "database is locked" with several workers
            due = c.execute("SELECT restriction_id, user_id FROM restrictions WHERE status='active' AND expires_at IS NOT NULL "
                            "AND expires_at<=?", (now,)).fetchall()
            for r in due:
                c.execute("UPDATE restrictions SET status='expired', ended_at=?, ended_by='system', end_reason='expired' "
                          "WHERE restriction_id=? AND status='active'", (now, r["restriction_id"]))
                self.db.audit("system", "system", "restriction.expired", "restriction", r["restriction_id"],
                              {"user_id": r["user_id"]}, conn=c)
        return len(due)

    def active_restriction(self, user_id: str, recipient_id: str | None, now: float | None = None) -> Restriction | None:
        now = now or time.time()
        rows = self.db.query(
            "SELECT * FROM restrictions WHERE user_id=? AND status='active' AND (expires_at IS NULL OR expires_at>?) "
            "ORDER BY CASE kind WHEN 'ban' THEN 0 WHEN 'suspension' THEN 1 ELSE 2 END, COALESCE(expires_at, 1e18) DESC",
            (user_id, now),
        )
        for r in rows:
            if r["scope"] == "global_send" or (r["scope"] == "recipient" and recipient_id and r["recipient_id"] == recipient_id):
                return Restriction.from_row(r)
        return None

    # ------------------------------------------------------------------------------------------ escalation
    def evaluate(self, conn: sqlite3.Connection, *, user_id: str, recipient_id: str | None, category: str,
                 violation_type: str, event_id: str, esc: dict, now: float) -> Restriction | None:
        """Called inside the same IMMEDIATE transaction that inserted the counted event, so concurrent sends from one
        user cannot both slip under the threshold."""
        if not esc.get("enabled", True):
            return None

        last = conn.execute("SELECT MAX(starts_at) AS t FROM restrictions WHERE user_id=? AND created_by='system'",
                            (user_id,)).fetchone()["t"] or 0.0

        def weighted_count(window_min: float, cat: str | None) -> float:
            since = max(now - window_min * 60, last)
            sql = ("SELECT COALESCE(SUM(weight),0) AS w FROM events WHERE sender_id=? AND counted=1 AND created_at>=? "
                   "AND review_status!='false_positive' AND restriction_id IS NULL")
            params: list = [user_id, since]
            if cat:
                sql += " AND category=?"
                params.append(cat)
            return conn.execute(sql, params).fetchone()["w"]

        trigger = None
        immediate = esc.get("immediate_restriction", {}) or {}
        if violation_type in immediate:
            trigger = ("immediate", float(immediate[violation_type]))
        else:
            cat_cfg = {**esc.get("default", {}), **esc.get("per_category", {}).get(category, {})}
            if weighted_count(cat_cfg.get("window_minutes", 1440), category) >= cat_cfg.get("threshold", 3):
                trigger = (f"category:{category}", float(cat_cfg.get("restriction_minutes", 60)))
            else:
                tot = esc.get("total", {})
                if tot and weighted_count(tot.get("window_minutes", 1440), None) >= tot.get("threshold", 5):
                    trigger = ("total", float(tot.get("restriction_minutes", 240)))
        if trigger is None:
            return None

        lookback = now - esc.get("repeat_lookback_days", 30) * 86400
        prior = conn.execute("SELECT COUNT(*) AS n FROM restrictions WHERE user_id=? AND created_by='system' AND starts_at>=?",
                             (user_id, lookback)).fetchone()["n"]
        minutes = min(trigger[1] * (esc.get("repeat_multiplier", 2.0) ** prior), esc.get("max_restriction_minutes", 10080))
        needs_review = prior + 1 >= esc.get("admin_review_after_restrictions", 3) or trigger[0] == "immediate"

        scope = esc.get("scope", "global_send")
        if category in esc.get("recipient_scoped_categories", []) and recipient_id:
            scope = "recipient"

        trig_events = [r["event_id"] for r in conn.execute(
            "SELECT event_id FROM events WHERE sender_id=? AND counted=1 AND created_at>=? ORDER BY created_at DESC LIMIT 20",
            (user_id, max(last, now - 86400 * 7))).fetchall()]
        r = Restriction(new_id("rst"), user_id, scope, recipient_id if scope == "recipient" else None, "temporary",
                        f"repeated_violations:{trigger[0]}", category, now, now + minutes * 60, needs_review)
        conn.execute(
            "INSERT INTO restrictions (restriction_id,user_id,scope,recipient_id,kind,status,reason,category,triggering_event_ids,"
            "created_by,starts_at,expires_at,requires_admin_review,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r.restriction_id, user_id, r.scope, r.recipient_id, r.kind, "active", r.reason, category, json.dumps(trig_events),
             "system", now, r.expires_at, int(needs_review), now),
        )
        self.db.audit("system", "system", "restriction.created", "restriction", r.restriction_id,
                      {"user_id": user_id, "minutes": minutes, "trigger": trigger[0], "event_id": event_id}, conn=conn)
        return r

    # ------------------------------------------------------------------------------------------ admin actions
    def admin_create(self, *, actor: str, role: str, user_id: str, kind: str, scope: str, recipient_id: str | None,
                     minutes: float | None, reason: str) -> Restriction:
        now = time.time()
        expires = None if kind in ("suspension", "ban") or not minutes else now + minutes * 60
        r = Restriction(new_id("rst"), user_id, scope, recipient_id, kind, reason, None, now, expires, False)
        with self.db.tx() as c:
            c.execute(
                "INSERT INTO restrictions (restriction_id,user_id,scope,recipient_id,kind,status,reason,category,triggering_event_ids,"
                "created_by,starts_at,expires_at,requires_admin_review,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (r.restriction_id, user_id, scope, recipient_id, kind, "active", reason, None, "[]", actor, now, expires, 0, now))
            self.db.audit(actor, role, f"restriction.{kind}", "restriction", r.restriction_id,
                          {"user_id": user_id, "minutes": minutes, "reason": reason, "scope": scope}, conn=c)
        return r

    def admin_lift(self, *, actor: str, role: str, restriction_id: str, reason: str) -> bool:
        now = time.time()
        with self.db.tx() as c:
            n = c.execute("UPDATE restrictions SET status='lifted', ended_at=?, ended_by=?, end_reason=? "
                          "WHERE restriction_id=? AND status='active'", (now, actor, reason, restriction_id)).rowcount
            if n:
                self.db.audit(actor, role, "restriction.lifted", "restriction", restriction_id, {"reason": reason}, conn=c)
        return bool(n)

    def admin_extend(self, *, actor: str, role: str, restriction_id: str, minutes: float | None, reason: str) -> bool:
        """Extend (or shorten) an active restriction. ``minutes=None`` makes it indefinite until lifted."""
        now = time.time()
        expires = None if minutes is None else now + minutes * 60
        with self.db.tx() as c:
            n = c.execute("UPDATE restrictions SET expires_at=?, requires_admin_review=0 WHERE restriction_id=? AND status='active'",
                          (expires, restriction_id)).rowcount
            if n:
                self.db.audit(actor, role, "restriction.changed", "restriction", restriction_id,
                              {"minutes_from_now": minutes, "reason": reason}, conn=c)
        return bool(n)
