"""FastAPI application: moderation gate (service), admin moderation API (moderator/admin), dashboard and demo.

HQ_API_MODE=core (default) serves only POST /v1/moderation/check and GET /health; HQ_API_MODE=full serves everything.

Run:  uvicorn hamqadam_safety.api.app:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from prometheus_client import generate_latest

from .. import __version__
from ..classifier import IntentClassifier, ModelUnavailable
from ..constants import DEFAULT_MESSAGES, LABELS, MSG_KEY_RATE_LIMITED, POPUP_TITLES, RATE_LIMITED, VIOLATIONS
from ..db import Database
from ..engine import ModerationEngine, ModerationRequest, ModerationUnavailableError, text_hash
from ..policy import PolicyEngine
from ..rules_store import RuleStore, RuleStoreError
from ..security import ContentCipher
from ..settings import Settings, load_settings
from .schemas import (AnalyzeIn, DemoSendIn, DomainChangeIn, KeywordChangeIn, ModerationCheckIn, PublishIn,
                      RestrictionChangeIn, RestrictionCreateIn, ReviewIn, RulesDraftIn, WarnIn)
from .support import Metrics, Principal, RateLimiter, require

log = logging.getLogger("hamqadam.api")
STATIC = Path(__file__).resolve().parent.parent / "static"

# violation_type -> ML label, for exporting reviewed events as training data
VIOLATION_TO_LABEL = {"toxicity": "toxicity", "threat": "threat", "sexual_content": "sexual", "money_request": "money_request",
                      "payment_details": "money_request", "financial_fraud": "fraud", "contact_request": "contact_request",
                      "spam": "spam_promo"}


def _iso(ts):
    return None if ts is None else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


class Services:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.db = Database(settings.db_path)
        self.cipher = ContentCipher(settings.encryption_key,
                                    None if settings.is_production else str(Path(settings.db_path).parent / "dev_encryption.key"))
        self.rule_store = RuleStore(self.db)
        try:
            self.classifier: IntentClassifier | None = IntentClassifier(settings.model_path)
        except ModelUnavailable as e:
            log.error("Intent model unavailable: %s (fail-closed mode active)", e)
            self.classifier = None
        self.engine = ModerationEngine(self.db, self.cipher, self.classifier, self.rule_store.active)
        self.policy = PolicyEngine(self.db)
        self.metrics = Metrics()
        self.metrics.model_ready.set(1 if self.classifier else 0)
        self.api_limiter = RateLimiter(settings.api_rate_limit_per_min)
        self.sender_limiter = RateLimiter(settings.sender_rate_limit_per_min)
        self.executor = cf.ThreadPoolExecutor(max_workers=16, thread_name_prefix="moderate")
        self._stop = threading.Event()
        self._maint = threading.Thread(target=self._maintenance, daemon=True, name="maintenance")

    def start(self):
        self._maint.start()

    def stop(self):
        self._stop.set()
        self.executor.shutdown(wait=False, cancel_futures=True)

    def _maintenance(self):
        last_purge = 0.0
        while not self._stop.wait(30):
            try:
                self.policy.expire_due()
                if time.time() - last_purge > 3600:
                    res = self.db.purge(self.settings.retention_days, self.settings.message_log_retention_hours)
                    log.info("retention purge: %s", res)
                    last_purge = time.time()
            except Exception:  # noqa: BLE001
                log.exception("maintenance failed")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services.start()
        yield
        app.state.services.stop()

    app = FastAPI(title="Hamqadam AI Safety & Protection Model", version=__version__, lifespan=lifespan,
                  docs_url=None if settings.is_production else "/docs", redoc_url=None)
    app.state.settings = settings
    app.state.services = Services(settings)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                           allow_headers=["X-API-Key", "Content-Type"])

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cache-Control"] = "no-store"
        if request.url.path in ("/admin", "/demo"):
            resp.headers["Content-Security-Policy"] = ("default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                                       "style-src 'self' 'unsafe-inline'; img-src 'self' data:")
        return resp

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        errs = [{"field": ".".join(str(x) for x in e.get("loc", [])[1:]), "message": e.get("msg")} for e in exc.errors()]
        return JSONResponse(status_code=400, content={"success": False, "error_code": "INVALID_REQUEST", "retryable": False,
                                                      "errors": errs})

    @app.exception_handler(HTTPException)
    async def http_handler(request: Request, exc: HTTPException):
        detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
        return JSONResponse(status_code=exc.status_code, content={"success": False, **detail}, headers=exc.headers)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled error on %s", request.url.path)
        return JSONResponse(status_code=500, content={"success": False, "error_code": "INTERNAL_ERROR", "retryable": True})

    def svc() -> Services:
        return app.state.services

    # =========================================================================================================
    # health / metrics
    # =========================================================================================================
    @app.get("/health", tags=["ops"])
    def health():
        return {"status": "ok", "version": __version__}

    @app.get("/ready", tags=["ops"])
    def ready():
        s = svc()
        rules = s.rule_store.active()
        ok = s.classifier is not None or rules.service.get("fail_mode") == "degraded"
        body = {"ready": ok, "model_version": s.engine.model_version, "rules_version": rules.version}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/metrics", tags=["ops"])
    def metrics(_: Principal = Depends(require("moderator", "service"))):
        return PlainTextResponse(generate_latest(svc().metrics.registry).decode(), media_type="text/plain; version=0.0.4")

    # =========================================================================================================
    # moderation gate (spec 7)
    # =========================================================================================================
    # a claim older than this belongs to a worker that died; normal and late (post-timeout) runs finish well before it
    stale_claim_seconds = max(30.0, settings.moderation_timeout_ms / 1000 * 10)

    def run_moderation(s: Services, req: ModerationRequest, response_headers: dict | None = None) -> JSONResponse:
        t0 = time.perf_counter()
        th = text_hash(req.text, req.content_type, req.recipient_id)

        existing = s.db.get_idempotent(req.request_id)
        if existing and existing["status_code"] == 0 and existing["created_at"] < time.time() - stale_claim_seconds:
            # the worker that claimed this request died (crash / OOM) - let the retry take over
            s.db.execute("DELETE FROM idempotency WHERE request_id=? AND status_code=0 AND created_at<?",
                         (req.request_id, time.time() - stale_claim_seconds))
            existing = None
        if existing:
            if existing["sender_id"] != req.sender_id or existing["text_hash"] != th:
                return JSONResponse({"success": False, "error_code": "IDEMPOTENCY_KEY_REUSED", "retryable": False,
                                     "message": "request_id was already used for a different message"}, status_code=409)
            if existing["status_code"] == 0:
                return JSONResponse({"success": False, "error_code": "REQUEST_IN_PROGRESS", "retryable": True},
                                    status_code=409, headers={"Retry-After": "1"})
            s.metrics.replays.inc()
            return JSONResponse(json.loads(existing["response_json"]), status_code=existing["status_code"],
                                headers={"Idempotent-Replay": "true"})

        ok, retry_after = s.sender_limiter.allow(req.sender_id)
        if not ok:
            s.metrics.rate_limited.labels(scope="sender").inc()
            return JSONResponse({"success": False, "decision": "REJECT_MESSAGE", "message_status": "rejected",
                                 "error_code": RATE_LIMITED, "user_message_key": MSG_KEY_RATE_LIMITED,
                                 "user_message": DEFAULT_MESSAGES[MSG_KEY_RATE_LIMITED], "message_delivered": False,
                                 "retryable": True, "event_id": None},
                                status_code=429, headers={"Retry-After": str(max(1, int(retry_after + 0.999)))})

        # claim the request id (prevents concurrent duplicate processing across workers)
        if not s.db.save_idempotent(req.request_id, req.sender_id, th, 0, {}):
            return JSONResponse({"success": False, "error_code": "REQUEST_IN_PROGRESS", "retryable": True},
                                status_code=409, headers={"Retry-After": "1"})

        def finish(fut: cf.Future):
            """Store the outcome against the claim, or release the claim if moderation failed. Runs inline for normal
            requests and as a done-callback when the request already answered 503 because of a timeout, so a late
            result is still recorded once (a retry then replays it instead of counting the violation twice)."""
            try:
                result = fut.result()
            except Exception as e:  # noqa: BLE001
                if not isinstance(e, (ModerationUnavailableError, ModelUnavailable)):
                    log.error("moderation failed: %s", e, exc_info=e)
                s.metrics.failures.labels(reason=type(e).__name__).inc()
                try:
                    s.db.execute("DELETE FROM idempotency WHERE request_id=? AND status_code=0", (req.request_id,))
                except Exception:  # noqa: BLE001 - claim becomes stale and is taken over by a later retry
                    log.exception("could not release idempotency claim %s", req.request_id)
                return None
            try:
                s.db.execute("UPDATE idempotency SET status_code=?, response_json=? WHERE request_id=?",
                             (result.http_status, json.dumps(result.body), req.request_id))
            except Exception:  # noqa: BLE001 - the decision is still returned; the claim goes stale and is taken over
                log.exception("could not store idempotent result %s", req.request_id)
            s.metrics.decisions.labels(result.decision.value, result.body.get("error_code") or "", req.content_type).inc()
            return result

        fut = s.executor.submit(s.engine.moderate, req)
        try:
            fut.result(timeout=s.settings.moderation_timeout_ms / 1000)
        except cf.TimeoutError:
            fut.add_done_callback(finish)  # keep the claim until the worker really finishes
            s.metrics.failures.labels(reason="TimeoutError").inc()
            return JSONResponse(ModerationEngine.unavailable_response(), status_code=503, headers={"Retry-After": "2"})
        except Exception:  # noqa: BLE001 - handled by finish()
            pass
        result = finish(fut)
        if result is None:
            return JSONResponse(ModerationEngine.unavailable_response(), status_code=503, headers={"Retry-After": "2"})
        s.metrics.latency.observe(time.perf_counter() - t0)
        return JSONResponse(result.body, status_code=result.http_status, headers=response_headers)

    @app.post("/v1/moderation/check", tags=["moderation"])
    def moderation_check(body: ModerationCheckIn, principal: Principal = Depends(require("service"))):
        """Call BEFORE delivering any user text. Deliver only when ``decision`` is ALLOW / FLAG_FOR_REVIEW with
        ``message_delivered: true``. Retries must reuse the same ``request_id``."""
        s = svc()
        ok, retry_after = s.api_limiter.allow(principal.name)
        if not ok:
            s.metrics.rate_limited.labels(scope="api_key").inc()
            raise HTTPException(429, detail={"error_code": RATE_LIMITED, "retryable": True},
                                headers={"Retry-After": str(max(1, int(retry_after + 0.999)))})
        req = ModerationRequest(request_id=body.request_id, sender_id=body.sender_id, text=body.text,
                                recipient_id=body.recipient_id, conversation_id=body.conversation_id,
                                message_id=body.message_id, content_type=body.content_type, platform=body.platform)
        return run_moderation(s, req)

    @app.get("/v1/moderation/messages", tags=["moderation"])
    def message_catalogue():
        """Popup copy keyed by ``user_message_key`` (clients may localise; decisions always come from the backend)."""
        return {"titles": POPUP_TITLES, "messages": DEFAULT_MESSAGES, "button": "OK"}

    @app.post("/v1/moderation/analyze", tags=["admin"])
    def analyze_text(body: AnalyzeIn, principal: Principal = Depends(require("moderator"))):
        """Dry-run analysis (no events, no escalation) - for testing rule changes."""
        s = svc()
        rules = None
        if body.rules_version:
            from ..rules import compile_rules
            try:
                rules = compile_rules(s.rule_store.get(body.rules_version)["rules"])
            except RuleStoreError as e:
                raise HTTPException(404, detail={"error_code": "NOT_FOUND", "message": str(e)})
        a = s.engine.analyze_text(body.text, rules)
        top = a.violations[0] if a.violations else None
        return {
            "decision": "REJECT_MESSAGE" if top else ("FLAG_FOR_REVIEW" if a.reviews else "ALLOW"),
            "error_code": VIOLATIONS[top.violation_type].error_code if top else None,
            "violations": [{"violation_type": f.violation_type, "confidence": round(f.confidence, 4), "source": f.source,
                            "evidence": f.evidence} for f in a.violations],
            "review": [{"violation_type": f.violation_type, "confidence": round(f.confidence, 4), "source": f.source}
                       for f in a.reviews],
            "scores": a.scores,
            "ml": {k: round(v, 4) for k, v in (a.ml or {}).items()} if a.ml else None,
            "reason_codes": a.reason_codes[:30],
            "rules_version": (rules or s.rule_store.active()).version,
            "model_version": s.engine.model_version,
        }

    # =========================================================================================================
    # admin: events & reviews (spec 9)
    # =========================================================================================================
    def event_out(r: dict) -> dict:
        return {
            "event_id": r["event_id"], "created_at": _iso(r["created_at"]), "sender_id": r["sender_id"],
            "recipient_id": r["recipient_id"], "conversation_id": r["conversation_id"], "content_type": r["content_type"],
            "platform": r["platform"], "decision": r["decision"], "error_code": r["error_code"], "category": r["category"],
            "violation_type": r["violation_type"], "severity": r["severity"],
            "confidence": None if r["confidence"] is None else round(r["confidence"], 4),
            "reason_codes": json.loads(r["reason_codes"] or "[]"), "all_violations": json.loads(r["all_violations"] or "[]"),
            "content_masked": r["content_masked"], "content_available": r["content_enc"] is not None,
            "requires_admin_review": bool(r["requires_admin_review"]), "review_status": r["review_status"],
            "reviewed_by": r["reviewed_by"], "reviewed_at": _iso(r["reviewed_at"]), "review_note": r["review_note"],
            "restriction_id": r["restriction_id"], "rules_version": r["rules_version"], "model_version": r["model_version"],
        }

    @app.get("/v1/admin/events", tags=["admin"])
    def list_events(principal: Principal = Depends(require("moderator")),
                    category: str | None = None, decision: str | None = None, sender_id: str | None = None,
                    severity: str | None = None, review_status: str | None = None, pending_review: bool | None = None,
                    since_hours: float | None = Query(None, gt=0), limit: int = Query(50, ge=1, le=500),
                    offset: int = Query(0, ge=0)):
        sql, params = "SELECT * FROM events WHERE 1=1", []
        for col, val in (("category", category), ("decision", decision), ("sender_id", sender_id), ("severity", severity),
                         ("review_status", review_status)):
            if val:
                sql += f" AND {col}=?"
                params.append(val)
        if pending_review:
            sql += " AND requires_admin_review=1 AND review_status='pending'"
        if since_hours:
            sql += " AND created_at>=?"
            params.append(time.time() - since_hours * 3600)
        total = svc().db.query_one(sql.replace("SELECT *", "SELECT COUNT(*) AS n", 1), params)["n"]
        order = (" ORDER BY CASE severity WHEN 'critical' THEN 0 WHEN 'high' THEN 1 ELSE 2 END, created_at DESC"
                 if pending_review else " ORDER BY created_at DESC")  # priority queue for serious threats / fraud
        rows = svc().db.query(sql + order + " LIMIT ? OFFSET ?", params + [limit, offset])
        return {"total": total, "items": [event_out(r) for r in rows]}

    def get_event(event_id: str) -> dict:
        r = svc().db.query_one("SELECT * FROM events WHERE event_id=?", (event_id,))
        if not r:
            raise HTTPException(404, detail={"error_code": "NOT_FOUND", "message": "event not found"})
        return r

    @app.get("/v1/admin/events/{event_id}", tags=["admin"])
    def event_detail(event_id: str, principal: Principal = Depends(require("moderator"))):
        return event_out(get_event(event_id))

    @app.post("/v1/admin/events/{event_id}/content", tags=["admin"])
    def reveal_content(event_id: str, principal: Principal = Depends(require("moderator"))):
        """Reveal the original (decrypted) message. Every access is written to the audit log (spec 10)."""
        r = get_event(event_id)
        text = svc().cipher.decrypt(r["content_enc"])
        svc().db.audit(principal.name, principal.role, "event.content_viewed", "event", event_id,
                       {"available": text is not None})
        if text is None:
            raise HTTPException(410, detail={"error_code": "CONTENT_PURGED", "message": "content removed by retention policy"})
        return {"event_id": event_id, "content": text}

    @app.post("/v1/admin/events/{event_id}/review", tags=["admin"])
    def review_event(event_id: str, body: ReviewIn, principal: Principal = Depends(require("moderator"))):
        r = get_event(event_id)
        bad = set(body.correct_labels or []) - set(LABELS)
        if bad:
            raise HTTPException(400, detail={"error_code": "INVALID_REQUEST", "message": f"unknown labels {sorted(bad)}"})
        s = svc()
        now = time.time()
        with s.db.tx() as c:
            c.execute("UPDATE events SET review_status=?, reviewed_by=?, reviewed_at=?, review_note=?, review_labels=? WHERE event_id=?",
                      (body.outcome, principal.name, now, body.note,
                       json.dumps(body.correct_labels) if body.correct_labels is not None else None, event_id))
            s.db.audit(principal.name, principal.role, f"event.review.{body.outcome}", "event", event_id, {"note": body.note}, conn=c)
        lifted = False
        if body.outcome == "false_positive" and r["restriction_id"]:
            lifted = s.policy.admin_lift(actor=principal.name, role=principal.role, restriction_id=r["restriction_id"],
                                         reason=f"false positive on {event_id}")
        s.metrics.reviews.labels(body.outcome, r["category"] or "").inc()
        return {"event_id": event_id, "review_status": body.outcome, "restriction_lifted": lifted}

    @app.get("/v1/admin/users/{user_id}/history", tags=["admin"])
    def user_history(user_id: str, principal: Principal = Depends(require("moderator")), limit: int = Query(100, le=500)):
        s = svc()
        events = s.db.query("SELECT * FROM events WHERE sender_id=? ORDER BY created_at DESC LIMIT ?", (user_id, limit))
        restr = s.db.query("SELECT * FROM restrictions WHERE user_id=? ORDER BY created_at DESC", (user_id,))
        summary = s.db.query("SELECT category, COUNT(*) AS n FROM events WHERE sender_id=? AND counted=1 "
                             "AND review_status!='false_positive' GROUP BY category", (user_id,))
        active = s.policy.active_restriction(user_id, None)
        s.db.audit(principal.name, principal.role, "user.history_viewed", "user", user_id)
        return {
            "user_id": user_id,
            "violation_counts": {r["category"]: r["n"] for r in summary},
            "active_restriction": restriction_out_obj(active) if active else None,
            "restrictions": [restriction_out(r) for r in restr],
            "events": [event_out(e) for e in events],
        }

    # =========================================================================================================
    # admin: restrictions (spec 5.2 - 5.4)
    # =========================================================================================================
    def restriction_out(r: dict) -> dict:
        return {"restriction_id": r["restriction_id"], "user_id": r["user_id"], "scope": r["scope"],
                "recipient_id": r["recipient_id"], "kind": r["kind"], "status": r["status"], "reason": r["reason"],
                "category": r["category"], "created_by": r["created_by"], "starts_at": _iso(r["starts_at"]),
                "expires_at": _iso(r["expires_at"]), "ended_at": _iso(r["ended_at"]), "ended_by": r["ended_by"],
                "end_reason": r["end_reason"], "requires_admin_review": bool(r["requires_admin_review"]),
                "triggering_event_ids": json.loads(r["triggering_event_ids"] or "[]")}

    def restriction_out_obj(r) -> dict:
        return {"restriction_id": r.restriction_id, "scope": r.scope, "recipient_id": r.recipient_id, "kind": r.kind,
                "reason": r.reason, "starts_at": _iso(r.starts_at), "expires_at": _iso(r.expires_at)}

    @app.get("/v1/admin/restrictions", tags=["admin"])
    def list_restrictions(principal: Principal = Depends(require("moderator")), status: str | None = "active",
                          user_id: str | None = None, limit: int = Query(100, le=500), offset: int = Query(0, ge=0)):
        svc().policy.expire_due()
        sql, params = "SELECT * FROM restrictions WHERE 1=1", []
        if status:
            sql += " AND status=?"
            params.append(status)
        if user_id:
            sql += " AND user_id=?"
            params.append(user_id)
        rows = svc().db.query(sql + " ORDER BY created_at DESC LIMIT ? OFFSET ?", params + [limit, offset])
        return {"items": [restriction_out(r) for r in rows]}

    @app.post("/v1/admin/restrictions", tags=["admin"])
    def create_restriction(body: RestrictionCreateIn, principal: Principal = Depends(require("moderator"))):
        if body.kind == "ban" and principal.role != "admin":
            raise HTTPException(403, detail={"error_code": "FORBIDDEN", "message": "only admins can ban"})
        if body.kind == "temporary" and not body.minutes:
            raise HTTPException(400, detail={"error_code": "INVALID_REQUEST", "message": "minutes required for temporary"})
        if body.scope == "recipient" and not body.recipient_id:
            raise HTTPException(400, detail={"error_code": "INVALID_REQUEST", "message": "recipient_id required for recipient scope"})
        r = svc().policy.admin_create(actor=principal.name, role=principal.role, user_id=body.user_id, kind=body.kind,
                                      scope=body.scope, recipient_id=body.recipient_id, minutes=body.minutes, reason=body.reason)
        return restriction_out_obj(r)

    @app.post("/v1/admin/restrictions/{restriction_id}/lift", tags=["admin"])
    def lift_restriction(restriction_id: str, body: RestrictionChangeIn, principal: Principal = Depends(require("moderator"))):
        if not svc().policy.admin_lift(actor=principal.name, role=principal.role, restriction_id=restriction_id, reason=body.reason):
            raise HTTPException(404, detail={"error_code": "NOT_FOUND", "message": "no active restriction with this id"})
        return {"restriction_id": restriction_id, "status": "lifted"}

    @app.post("/v1/admin/restrictions/{restriction_id}/change", tags=["admin"])
    def change_restriction(restriction_id: str, body: RestrictionChangeIn, principal: Principal = Depends(require("moderator"))):
        if not svc().policy.admin_extend(actor=principal.name, role=principal.role, restriction_id=restriction_id,
                                         minutes=body.minutes, reason=body.reason):
            raise HTTPException(404, detail={"error_code": "NOT_FOUND", "message": "no active restriction with this id"})
        return {"restriction_id": restriction_id, "expires_in_minutes": body.minutes}

    @app.post("/v1/admin/users/warn", tags=["admin"])
    def warn_user(body: WarnIn, principal: Principal = Depends(require("moderator"))):
        """Records a formal warning; the chat backend is responsible for notifying the user."""
        svc().db.audit(principal.name, principal.role, "user.warned", "user", body.user_id, {"reason": body.reason})
        return {"user_id": body.user_id, "warned": True}

    # =========================================================================================================
    # admin: stats, audit, training export
    # =========================================================================================================
    @app.get("/v1/admin/stats", tags=["admin"])
    def stats(principal: Principal = Depends(require("moderator")), days: int = Query(7, ge=1, le=90)):
        s = svc()
        since = time.time() - days * 86400
        by_cat = s.db.query("SELECT category, decision, COUNT(*) AS n FROM events WHERE created_at>=? GROUP BY category, decision",
                            (since,))
        by_day = s.db.query("SELECT strftime('%Y-%m-%d', created_at, 'unixepoch') AS day, decision, COUNT(*) AS n FROM events "
                            "WHERE created_at>=? GROUP BY day, decision ORDER BY day", (since,))
        reviews = s.db.query("SELECT review_status, COUNT(*) AS n FROM events WHERE reviewed_at>=? GROUP BY review_status", (since,))
        rv = {r["review_status"]: r["n"] for r in reviews}
        judged = rv.get("confirmed", 0) + rv.get("false_positive", 0)
        return {
            "days": days,
            "by_category": by_cat,
            "by_day": by_day,
            "reviews": rv,
            "reviewed_false_positive_rate": round(rv.get("false_positive", 0) / judged, 4) if judged else None,
            "pending_reviews": s.db.query_one("SELECT COUNT(*) AS n FROM events WHERE requires_admin_review=1 AND review_status='pending'")["n"],
            "active_restrictions": s.db.query_one("SELECT COUNT(*) AS n FROM restrictions WHERE status='active' AND "
                                                  "(expires_at IS NULL OR expires_at>?)", (time.time(),))["n"],
            "model_version": s.engine.model_version,
            "rules_version": s.rule_store.active().version,
        }

    @app.get("/v1/admin/audit", tags=["admin"])
    def audit_log(principal: Principal = Depends(require()), action: str | None = None, actor: str | None = None,
                  limit: int = Query(100, le=1000), offset: int = Query(0, ge=0)):
        sql, params = "SELECT * FROM audit_log WHERE 1=1", []
        if action:
            sql += " AND action LIKE ?"
            params.append(action + "%")
        if actor:
            sql += " AND actor=?"
            params.append(actor)
        rows = svc().db.query(sql + " ORDER BY created_at DESC LIMIT ? OFFSET ?", params + [limit, offset])
        for r in rows:
            r["created_at"] = _iso(r["created_at"])
            r["details"] = json.loads(r["details"] or "{}")
        return {"items": rows}

    @app.get("/v1/admin/training-export", tags=["admin"])
    def training_export(principal: Principal = Depends(require())):
        """Reviewed events as labelled JSONL for `python -m training.train --extra <file>` (admin only, audited)."""
        s = svc()
        rows = s.db.query("SELECT event_id, violation_type, review_status, review_labels, content_enc FROM events "
                          "WHERE review_status IN ('confirmed','false_positive') AND content_enc IS NOT NULL")
        lines = []
        for r in rows:
            text = s.cipher.decrypt(r["content_enc"])
            if not text:
                continue
            if r["review_labels"] is not None:
                labels = json.loads(r["review_labels"])
            elif r["review_status"] == "false_positive":
                labels = []
            else:
                lab = VIOLATION_TO_LABEL.get(r["violation_type"])
                if not lab:
                    continue  # deterministic categories (email/phone/link) are handled by validators, not the model
                labels = [lab]
            lines.append(json.dumps({"text": text, "labels": labels}, ensure_ascii=False))
        s.db.audit(principal.name, principal.role, "training.exported", "events", None, {"rows": len(lines)})
        return PlainTextResponse("\n".join(lines), media_type="application/x-ndjson")

    # =========================================================================================================
    # admin: rules (spec 8)
    # =========================================================================================================
    def gate_runner(rules):
        from training.evaluate import run_golden
        rep = run_golden(rules, svc().classifier)
        rep["mismatches"] = rep["mismatches"][:50]
        return rep

    def rules_error(e: Exception):
        raise HTTPException(400, detail={"error_code": "RULES_ERROR", "message": str(e)})

    @app.get("/v1/admin/rules/active", tags=["rules"])
    def rules_active(principal: Principal = Depends(require("moderator"))):
        row = svc().rule_store.active_row()
        return {"version": row["version"], "published_at": _iso(row["published_at"]), "published_by": row["published_by"],
                "rules": json.loads(row["rules_json"])}

    @app.get("/v1/admin/rules/versions", tags=["rules"])
    def rules_versions(principal: Principal = Depends(require("moderator"))):
        rows = svc().rule_store.list_versions()
        for r in rows:
            for k in ("created_at", "published_at"):
                r[k] = _iso(r[k])
        return {"items": rows}

    @app.get("/v1/admin/rules/versions/{version}", tags=["rules"])
    def rules_get(version: str, principal: Principal = Depends(require("moderator"))):
        try:
            return svc().rule_store.get(version)
        except RuleStoreError as e:
            raise HTTPException(404, detail={"error_code": "NOT_FOUND", "message": str(e)})

    @app.post("/v1/admin/rules/drafts", tags=["rules"])
    def rules_draft(body: RulesDraftIn, principal: Principal = Depends(require())):
        try:
            return svc().rule_store.create_draft(body.rules, principal.name, principal.role, body.notes)
        except RuleStoreError as e:
            rules_error(e)

    @app.post("/v1/admin/rules/drafts/keywords", tags=["rules"])
    def rules_keywords(body: KeywordChangeIn, principal: Principal = Depends(require())):
        def mutate(doc):
            bucket = doc.setdefault("lexicon", {}).setdefault(body.label, {}).setdefault(body.lang, {}).setdefault(body.mode, [])
            for t in body.add:
                if t.strip() and t.strip().lower() not in [x.lower() for x in bucket]:
                    bucket.append(t.strip())
            rm = {t.strip().lower() for t in body.remove}
            bucket[:] = [x for x in bucket if x.lower() not in rm]
        try:
            return svc().rule_store.derive_draft(body.new_version, mutate, principal.name, principal.role, body.notes)
        except RuleStoreError as e:
            rules_error(e)

    @app.post("/v1/admin/rules/drafts/domains", tags=["rules"])
    def rules_domains(body: DomainChangeIn, principal: Principal = Depends(require())):
        def mutate(doc):
            bucket = doc.setdefault("domains", {}).setdefault(body.list, [])
            for d in body.add:
                d = d.strip().lower()
                if d and d not in bucket:
                    bucket.append(d)
            rm = {d.strip().lower() for d in body.remove}
            bucket[:] = [x for x in bucket if x not in rm]
        try:
            return svc().rule_store.derive_draft(body.new_version, mutate, principal.name, principal.role, body.notes)
        except RuleStoreError as e:
            rules_error(e)

    @app.post("/v1/admin/rules/versions/{version}/validate", tags=["rules"])
    def rules_validate(version: str, principal: Principal = Depends(require())):
        try:
            return svc().rule_store.validate(version, principal.name, principal.role, gate_runner)
        except RuleStoreError as e:
            rules_error(e)

    @app.post("/v1/admin/rules/versions/{version}/publish", tags=["rules"])
    def rules_publish(version: str, body: PublishIn, principal: Principal = Depends(require())):
        try:
            return svc().rule_store.publish(version, principal.name, principal.role, force=body.force)
        except RuleStoreError as e:
            rules_error(e)

    @app.post("/v1/admin/rules/versions/{version}/rollback", tags=["rules"])
    def rules_rollback(version: str, principal: Principal = Depends(require())):
        try:
            return svc().rule_store.rollback(version, principal.name, principal.role)
        except RuleStoreError as e:
            rules_error(e)

    # =========================================================================================================
    # dashboard + demo
    # =========================================================================================================
    @app.get("/admin", include_in_schema=False)
    def admin_page():
        return FileResponse(STATIC / "admin.html")

    if settings.enable_demo:
        @app.get("/demo", include_in_schema=False)
        def demo_page():
            return FileResponse(STATIC / "chat_demo.html")

        @app.post("/demo/send", include_in_schema=False)
        def demo_send(body: DemoSendIn):
            req = ModerationRequest(request_id=body.request_id, sender_id=body.sender_id, text=body.text,
                                    recipient_id=body.recipient_id, conversation_id=f"demo:{body.sender_id}:{body.recipient_id}",
                                    content_type="chat", platform="web")
            return run_moderation(svc(), req)

    if settings.api_mode != "full":
        # Core mode: expose only the moderation gate the chat backend needs (plus /health for the load balancer).
        # Escalation, restrictions, idempotency and fail-closed behaviour all still run inside this one API.
        keep = {"/v1/moderation/check", "/health", "/openapi.json", "/docs", "/docs/oauth2-redirect"}
        app.router.routes = [r for r in app.router.routes if getattr(r, "path", None) in keep]
        app.openapi_schema = None

    return app
