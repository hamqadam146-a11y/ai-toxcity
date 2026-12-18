"""Spec section 12 (QA & Acceptance) and section 14 (Final acceptance criteria) as automated tests."""
import json

import pytest

from conftest import ADMIN, MOD, SERVICE, rid
from hamqadam_safety.default_rules import DEFAULT_RULES

ALLOW_CASES = [
    "I paid 5,000 for groceries today", "my salary is 80k", "The event is on 21/04/2025 at 6:30pm", "I like music",
    "what is your job?", "this is a good website", "my phone number changed recently, so annoying",
    "I don't use social media much", "meri salary 60 hazar hai", "bijli ka bill 12000 aya", "میری تنخواہ اچھی ہے",
]


@pytest.mark.parametrize("text", ALLOW_CASES)
def test_normal_messages_allowed_without_popup(send, text):
    r = send(text)
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["decision"] == "ALLOW"
    assert b["message_delivered"] is True
    assert b["user_message_key"] is None and b["error_code"] is None   # nothing for the client to pop up


@pytest.mark.parametrize("text,code,key", [
    ("my email is ali.khan@gmail.com", "EMAIL_NOT_ALLOWED", "moderation.email_not_allowed"),
    ("call me on 0300-1234567", "PHONE_NUMBER_NOT_ALLOWED", "moderation.phone_not_allowed"),
    ("+92 321 7654321", "PHONE_NUMBER_NOT_ALLOWED", "moderation.phone_not_allowed"),
    ("apna whatsapp number do", "CONTACT_REQUEST_NOT_ALLOWED", "moderation.contact_request"),
    ("send me 5000 on easypaisa", "MONEY_REQUEST_DETECTED", "moderation.money_request"),
    ("visit https://scam.example.com", "EXTERNAL_LINK_NOT_ALLOWED", "moderation.link_not_allowed"),
    ("instagram.com/someone", "SOCIAL_MEDIA_LINK_NOT_ALLOWED", "moderation.social_not_allowed"),
    ("you are a fucking idiot", "TOXIC_CONTENT_DETECTED", "moderation.toxicity"),
])
def test_violation_rejected_with_contract(send, text, code, key):
    r = send(text)
    assert r.status_code in (422, 403), r.text
    b = r.json()
    assert b["error_code"] == code
    assert b["decision"] == "REJECT_MESSAGE"
    assert b["message_status"] == "rejected"
    assert b["message_delivered"] is False
    assert b["user_message_key"] == key
    assert b["restriction"] == {"active": False, "scope": None, "expires_at": None}
    assert b["event_id"].startswith("evt_")
    for field in ("success", "moderation_category", "violation_type", "requires_admin_review"):
        assert field in b


def test_threat_requires_admin_review_and_immediate_restriction(send):
    b = send("I will kill you", sender="u_threat").json()
    assert b["requires_admin_review"] is True
    assert b["decision"] == "RESTRICT_CHAT"  # immediate restriction is configured for threats by default
    assert b["error_code"] == "CHAT_RESTRICTED"
    assert b["triggering_error_code"] == "THREAT_DETECTED"


def test_first_violation_keeps_chat_usable(send):
    assert send("my number is 03001234567", sender="u1").json()["decision"] == "REJECT_MESSAGE"
    r = send("sorry, what do you do for work?", sender="u1")
    assert r.json()["decision"] == "ALLOW"    # allowed message after a rejection: no lingering lock / popup


def test_repeat_violations_restrict_sender_only(send):
    sender, other = "u_repeat", "u_victim"
    codes = [send(f"email me at test{i}@gmail.com", sender=sender, recipient=other).json() for i in range(3)]
    assert [c["decision"] for c in codes] == ["REJECT_MESSAGE", "REJECT_MESSAGE", "RESTRICT_CHAT"]
    restricted = codes[-1]
    assert restricted["error_code"] == "CHAT_RESTRICTED"
    assert restricted["restriction"]["active"] is True
    assert restricted["restriction"]["scope"] == "global_send"
    assert restricted["restriction"]["expires_at"]
    assert restricted["user_message_key"] == "moderation.chat_restricted"

    # restricted user cannot send even a normal message
    r = send("hello how are you", sender=sender, recipient=other)
    assert r.status_code == 403 and r.json()["error_code"] == "CHAT_RESTRICTED"

    # the recipient is NOT restricted
    r = send("hello, are you there?", sender=other, recipient=sender)
    assert r.json()["decision"] == "ALLOW"

    # profile bio is not chat - restriction applies to chat sending only
    r = send("I love reading and travelling", sender=sender, content_type="profile_bio")
    assert r.json()["decision"] == "ALLOW"


def test_admin_can_lift_restriction_with_audit(client, send):
    sender = "u_lift"
    for i in range(3):
        last = send(f"mail me abc{i}@yahoo.com", sender=sender).json()
    rid_ = last["restriction"]["restriction_id"]
    r = client.post(f"/v1/admin/restrictions/{rid_}/lift", json={"reason": "appeal accepted"}, headers=MOD)
    assert r.status_code == 200
    assert send("thanks for understanding", sender=sender).json()["decision"] == "ALLOW"
    audit = client.get("/v1/admin/audit?action=restriction", headers=ADMIN).json()["items"]
    assert any(a["action"] == "restriction.lifted" and a["target_id"] == rid_ for a in audit)


def test_restriction_auto_expires(client, send):
    sender = "u_expire"
    for i in range(3):
        last = send(f"contact me xyz{i}@gmail.com", sender=sender).json()
    rid_ = last["restriction"]["restriction_id"]
    svc = client.app.state.services
    svc.db.execute("UPDATE restrictions SET expires_at=? WHERE restriction_id=?", (1.0, rid_))
    assert send("hello again", sender=sender).json()["decision"] == "ALLOW"
    svc.policy.expire_due()
    row = svc.db.query_one("SELECT status FROM restrictions WHERE restriction_id=?", (rid_,))
    assert row["status"] == "expired"


def test_idempotent_retry_no_duplicate_event(client, send):
    req_id = rid()
    a = send("my email is dup@gmail.com", sender="u_idem", request_id=req_id)
    b = send("my email is dup@gmail.com", sender="u_idem", request_id=req_id)
    assert a.json() == b.json()
    assert b.headers.get("Idempotent-Replay") == "true"
    n = client.app.state.services.db.query_one("SELECT COUNT(*) AS n FROM events WHERE request_id=?", (req_id,))["n"]
    assert n == 1
    # reusing the id for another message is refused
    c = send("different text", sender="u_idem", request_id=req_id)
    assert c.status_code == 409 and c.json()["error_code"] == "IDEMPOTENCY_KEY_REUSED"


def test_allowed_retry_is_silent(send):
    req_id = rid()
    a = send("good morning", request_id=req_id).json()
    b = send("good morning", request_id=req_id).json()
    assert a == b and b["decision"] == "ALLOW" and b["user_message_key"] is None


def test_moderation_outage_fails_closed(client, send):
    client.app.state.services.engine.classifier = None
    r = send("hello there, nice to meet you")
    assert r.status_code == 503
    b = r.json()
    assert b["error_code"] == "MODERATION_UNAVAILABLE" and b["message_delivered"] is False and b["retryable"] is True
    # deterministic validators still reject during an outage
    r = send("my email is outage@gmail.com")
    assert r.json()["error_code"] == "EMAIL_NOT_ALLOWED"


def test_repeated_promotional_messages_flagged_as_spam(send):
    msg = "Amazing offer for everyone, get premium membership at half price today only"
    results = [send(msg, sender="u_spam", recipient=f"r{i}").json()["error_code"] for i in range(5)]
    assert "SPAM_DETECTED" in results


def test_split_phone_number_detected(send):
    assert send("0300", sender="u_split").json()["decision"] == "ALLOW"
    assert send("1234", sender="u_split").json()["decision"] == "ALLOW"
    assert send("567", sender="u_split").json()["error_code"] == "PHONE_NUMBER_NOT_ALLOWED"


def test_edited_message_is_rescanned(send):
    r = send("my number is 0345 7654321", content_type="chat_edit")
    assert r.json()["error_code"] == "PHONE_NUMBER_NOT_ALLOWED"


def test_auth_and_rbac(client, send):
    assert send("hi", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/v1/admin/events", headers=SERVICE).status_code == 403
    assert client.get("/v1/admin/events", headers=MOD).status_code == 200
    assert client.post("/v1/admin/rules/drafts", json={"rules": {}}, headers=MOD).status_code == 403


def test_input_validation(client):
    r = client.post("/v1/moderation/check", json={"request_id": "x", "sender_id": "a", "text": ""}, headers=SERVICE)
    assert r.status_code == 400 and r.json()["error_code"] == "INVALID_REQUEST"


def test_admin_events_are_masked_and_content_access_audited(client, send):
    b = send("reach me at private.person@gmail.com", sender="u_mask").json()
    ev = client.get(f"/v1/admin/events/{b['event_id']}", headers=MOD).json()
    assert "private.person" not in json.dumps(ev)
    assert "[EMAIL]" in ev["content_masked"]
    full = client.post(f"/v1/admin/events/{b['event_id']}/content", headers=MOD).json()
    assert "private.person@gmail.com" in full["content"]
    audit = client.get("/v1/admin/audit?action=event.content_viewed", headers=ADMIN).json()["items"]
    assert audit and audit[0]["target_id"] == b["event_id"]


def test_false_positive_review_lifts_restriction_and_feeds_training(client, send):
    sender = "u_fp"
    for i in range(3):
        last = send(f"email: fp{i}@gmail.com", sender=sender).json()
    r = client.post(f"/v1/admin/events/{last['event_id']}/review", json={"outcome": "false_positive", "note": "test"}, headers=MOD)
    assert r.json()["restriction_lifted"] is True
    export = client.get("/v1/admin/training-export", headers=ADMIN).text
    assert "fp2@gmail.com" in export


def test_rules_lifecycle_keyword_validate_publish_rollback(client, send):
    assert send("this is a blorptastic message").json()["decision"] == "ALLOW"
    r = client.post("/v1/admin/rules/drafts/keywords", headers=ADMIN, json={
        "new_version": "1.0.1", "label": "toxicity", "lang": "en", "mode": "block", "add": ["blorptastic"], "notes": "test"})
    assert r.status_code == 200, r.text
    # cannot publish before validation
    assert client.post("/v1/admin/rules/versions/1.0.1/publish", json={}, headers=ADMIN).status_code == 400
    rep = client.post("/v1/admin/rules/versions/1.0.1/validate", headers=ADMIN).json()
    assert rep["passed"] is True, rep
    assert client.post("/v1/admin/rules/versions/1.0.1/publish", json={}, headers=ADMIN).status_code == 200
    svc = client.app.state.services
    svc.rule_store._last_check = 0
    assert send("this is a blorptastic message").json()["error_code"] == "TOXIC_CONTENT_DETECTED"
    assert client.post(f"/v1/admin/rules/versions/{DEFAULT_RULES['version']}/rollback", headers=ADMIN).status_code == 200
    svc.rule_store._last_check = 0
    r = send("blorptastic, said differently", sender="user_rb").json()
    assert r["decision"] == "ALLOW", r


def test_invalid_rules_rejected(client):
    r = client.post("/v1/admin/rules/drafts", headers=ADMIN, json={"rules": {"version": "9.9.9", "patterns": [
        {"id": "bad", "label": "toxicity", "regex": "([unclosed"}]}})
    assert r.status_code == 400 and "invalid regex" in r.json()["message"]


def test_dry_run_analyze(client):
    r = client.post("/v1/moderation/analyze", json={"text": "apna number do"}, headers=MOD).json()
    assert r["error_code"] == "CONTACT_REQUEST_NOT_ALLOWED"


def test_health_ready_metrics(client, send):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/ready").json()["ready"] is True
    send("hello")
    m = client.get("/metrics", headers=MOD).text
    assert "hq_moderation_decisions_total" in m


def test_core_mode_exposes_only_check(settings):
    from fastapi.testclient import TestClient
    from hamqadam_safety.api.app import create_app
    settings.api_mode = "core"
    with TestClient(create_app(settings)) as c:
        paths = {r.path for r in c.app.router.routes}
        assert "/v1/moderation/check" in paths and "/health" in paths
        assert not any(p.startswith(("/v1/admin", "/admin", "/demo", "/metrics", "/ready")) for p in paths)
        ok = c.post("/v1/moderation/check", headers={"X-API-Key": "dev-service-key"},
                    json={"request_id": "core-req-0001", "sender_id": "u1", "recipient_id": "u2", "text": "hello, how are you?"})
        assert ok.status_code == 200 and ok.json()["decision"] == "ALLOW"
        bad = c.post("/v1/moderation/check", headers={"X-API-Key": "dev-service-key"},
                     json={"request_id": "core-req-0002", "sender_id": "u1", "recipient_id": "u2", "text": "mera number 03001234567"})
        assert bad.status_code == 422 and bad.json()["error_code"] == "PHONE_NUMBER_NOT_ALLOWED"
        assert c.get("/v1/admin/events", headers={"X-API-Key": "dev-admin-key"}).status_code == 404


def test_factory_rules_upgrade_existing_db(settings):
    """A DB seeded with older factory rules picks up newer factory rules on restart (unless an admin published rules)."""
    import json as _json
    from hamqadam_safety.db import Database
    from hamqadam_safety.default_rules import default_rules
    from hamqadam_safety.rules_store import RuleStore
    db = Database(settings.db_path)
    old = default_rules()
    old["version"] = "0.9.0"
    db.execute("INSERT INTO rule_versions (version,status,rules_json,created_by,created_at,published_at,published_by,effective_from,notes) "
               "VALUES ('0.9.0','published',?,'system',0,0,'system',0,'old')", (_json.dumps(old),))
    store = RuleStore(db)
    assert store.active().version == default_rules()["version"]
