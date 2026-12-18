"""Versioned rule-set store: draft -> validate (release gate) -> publish -> rollback (spec 8)."""
from __future__ import annotations

import copy
import json
import logging
import threading
import time

from .db import Database
from .default_rules import default_rules
from .rules import RuleSet, RuleValidationError, compile_rules

log = logging.getLogger("hamqadam.rules")


class RuleStoreError(ValueError):
    pass


class RuleStore:
    def __init__(self, db: Database, refresh_seconds: float = 5.0):
        self.db = db
        self.refresh_seconds = refresh_seconds
        self._lock = threading.Lock()
        self._active: RuleSet | None = None
        self._last_check = 0.0
        self._seed()

    # ------------------------------------------------------------------------------------------ bootstrap
    def _seed(self) -> None:
        doc = default_rules()
        compile_rules(doc)
        now = time.time()
        active = self.db.query_one("SELECT version, published_by FROM rule_versions WHERE status='published'")
        if active:
            # Upgrade to newer factory defaults only while nobody has published their own rules.
            known = self.db.query_one("SELECT 1 AS x FROM rule_versions WHERE version=?", (doc["version"],))
            if active["published_by"] == "system" and not known:
                try:
                    with self.db.tx(immediate=True) as c:
                        c.execute("UPDATE rule_versions SET status='archived' WHERE status='published'")
                        c.execute(
                            "INSERT INTO rule_versions (version,status,rules_json,created_by,created_at,published_at,published_by,"
                            "effective_from,notes) VALUES (?,?,?,?,?,?,?,?,?)",
                            (doc["version"], "published", json.dumps(doc, ensure_ascii=False), "system", now, now, "system", now,
                             f"factory defaults (upgraded from {active['version']})"))
                        self.db.audit("system", "system", "rules.factory_upgrade", "rule_version", doc["version"],
                                      {"previous": active["version"]}, conn=c)
                    log.info("upgraded factory rules %s -> %s", active["version"], doc["version"])
                except Exception:  # another worker upgraded concurrently
                    pass
            return
        try:
            self.db.execute(
                "INSERT INTO rule_versions (version,status,rules_json,created_by,created_at,published_at,published_by,effective_from,notes) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (doc["version"], "published", json.dumps(doc, ensure_ascii=False), "system", now, now, "system", now,
                 "factory defaults"))
            self.db.audit("system", "system", "rules.seeded", "rule_version", doc["version"])
        except Exception:  # another worker seeded concurrently
            pass

    # ------------------------------------------------------------------------------------------ active rules
    def active_row(self) -> dict:
        row = self.db.query_one("SELECT * FROM rule_versions WHERE status='published' ORDER BY published_at DESC LIMIT 1")
        if not row:
            raise RuleStoreError("no published rule-set")
        return row

    def active(self) -> RuleSet:
        """Return the compiled active rule-set; re-checks the DB every few seconds so all workers converge."""
        now = time.time()
        if self._active is not None and now - self._last_check < self.refresh_seconds:
            return self._active
        with self._lock:
            self._last_check = now
            row = self.active_row()
            if self._active is None or self._active.version != row["version"]:
                self._active = compile_rules(json.loads(row["rules_json"]))
                log.info("loaded rule-set %s", row["version"])
            return self._active

    # ------------------------------------------------------------------------------------------ versions
    def list_versions(self) -> list[dict]:
        rows = self.db.query("SELECT version,status,created_by,created_at,published_at,published_by,notes,validation_report "
                             "FROM rule_versions ORDER BY created_at DESC")
        for r in rows:
            rep = json.loads(r.pop("validation_report") or "null")
            r["validation_passed"] = rep.get("passed") if rep else None
        return rows

    def get(self, version: str) -> dict:
        row = self.db.query_one("SELECT * FROM rule_versions WHERE version=?", (version,))
        if not row:
            raise RuleStoreError(f"rule version {version} not found")
        row["rules"] = json.loads(row.pop("rules_json"))
        row["validation_report"] = json.loads(row["validation_report"] or "null")
        return row

    def create_draft(self, doc: dict, actor: str, role: str, notes: str = "") -> dict:
        doc = copy.deepcopy(doc)
        version = str(doc.get("version", "")).strip()
        if not version:
            raise RuleStoreError("rules.version is required")
        if self.db.query_one("SELECT 1 FROM rule_versions WHERE version=?", (version,)):
            raise RuleStoreError(f"version {version} already exists - use a new version number")
        try:
            compile_rules(doc)
        except RuleValidationError as e:
            raise RuleStoreError("invalid rule-set: " + "; ".join(e.errors)) from e
        with self.db.tx() as c:
            c.execute("INSERT INTO rule_versions (version,status,rules_json,created_by,created_at,notes) VALUES (?,?,?,?,?,?)",
                      (version, "draft", json.dumps(doc, ensure_ascii=False), actor, time.time(), notes))
            self.db.audit(actor, role, "rules.draft_created", "rule_version", version, {"notes": notes}, conn=c)
        return {"version": version, "status": "draft"}

    def derive_draft(self, new_version: str, mutate, actor: str, role: str, notes: str = "") -> dict:
        """Copy the active rule-set, apply ``mutate(doc)`` and store it as a new draft."""
        doc = json.loads(self.active_row()["rules_json"])
        mutate(doc)
        doc["version"] = new_version
        return self.create_draft(doc, actor, role, notes)

    def validate(self, version: str, actor: str, role: str, gate_runner) -> dict:
        """Run the release gate (golden false-positive / recall test) and store the report."""
        row = self.get(version)
        rules = compile_rules(row["rules"])
        report = gate_runner(rules)
        gate = rules.release_gate
        report["thresholds"] = gate
        report["passed"] = (report["false_positive_rate"] <= gate.get("max_false_positive_rate", 0.02)
                            and report["recall"] >= gate.get("min_recall", 0.9))
        report["validated_at"] = time.time()
        with self.db.tx() as c:
            c.execute("UPDATE rule_versions SET validation_report=? WHERE version=?", (json.dumps(report, ensure_ascii=False), version))
            self.db.audit(actor, role, "rules.validated", "rule_version", version,
                          {"passed": report["passed"], "fp_rate": report["false_positive_rate"], "recall": report["recall"]}, conn=c)
        return report

    def publish(self, version: str, actor: str, role: str, force: bool = False) -> dict:
        row = self.get(version)
        if row["status"] == "published":
            raise RuleStoreError(f"{version} is already published")
        rep = row["validation_report"]
        if not force and not (rep and rep.get("passed")):
            raise RuleStoreError("rule-set has not passed validation - run validate first (or force as admin)")
        compile_rules(row["rules"])
        now = time.time()
        with self.db.tx(immediate=True) as c:
            prev = c.execute("SELECT version FROM rule_versions WHERE status='published'").fetchall()
            c.execute("UPDATE rule_versions SET status='archived' WHERE status='published'")
            c.execute("UPDATE rule_versions SET status='published', published_at=?, published_by=?, effective_from=? WHERE version=?",
                      (now, actor, now, version))
            self.db.audit(actor, role, "rules.published", "rule_version", version,
                          {"previous": [p["version"] for p in prev], "forced": force}, conn=c)
        self._last_check = 0
        return {"version": version, "status": "published", "previous": [p["version"] for p in prev]}

    def rollback(self, version: str, actor: str, role: str) -> dict:
        row = self.get(version)
        if row["status"] == "draft":
            raise RuleStoreError("cannot roll back to a draft that was never published - publish it instead")
        res = self.publish(version, actor, role, force=True)
        self.db.audit(actor, role, "rules.rolled_back", "rule_version", version)
        return res
