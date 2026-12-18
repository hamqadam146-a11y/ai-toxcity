"""Regression tests for bugs found in code review (retries, timeouts, escalation counting, review queue, slow regexes)."""
import time

from fastapi.testclient import TestClient

from conftest import MOD, SERVICE, rid
from hamqadam_safety.api.app import create_app


def test_retrying_503_is_not_counted_as_spam(client, send):
    svc = client.app.state.services
    model = svc.engine.classifier
    svc.engine.classifier = None
    req = rid()
    for _ in range(4):
        assert send("hello, how is your day going?", sender="retry_u", request_id=req).status_code == 503
    svc.engine.classifier = model
    r = send("hello, how is your day going?", sender="retry_u", request_id=req)
    assert r.status_code == 200 and r.json()["decision"] == "ALLOW", r.text
    assert svc.db.query_one("SELECT COUNT(*) n FROM message_log WHERE sender_id='retry_u'")["n"] == 1


def test_timeout_keeps_claim_and_late_result_is_replayed(settings):
    settings.moderation_timeout_ms = 1
    with TestClient(create_app(settings)) as c:
        body = {"request_id": rid(), "sender_id": "slow_u", "recipient_id": "r", "text": "tu kutta hai"}
        first = c.post("/v1/moderation/check", json=body, headers=SERVICE)
        assert first.status_code == 503
        svc = c.app.state.services
        deadline = time.time() + 20
        while time.time() < deadline:
            row = svc.db.get_idempotent(body["request_id"])
            if row and row["status_code"]:
                break
            time.sleep(0.05)
        again = c.post("/v1/moderation/check", json=body, headers=SERVICE)
        assert again.headers.get("Idempotent-Replay") == "true" and again.json()["error_code"] == "TOXIC_CONTENT_DETECTED"
        assert svc.db.query_one("SELECT COUNT(*) n FROM events WHERE sender_id='slow_u'")["n"] == 1


def test_stale_claim_is_taken_over(client, send):
    svc = client.app.state.services
    req = rid()
    svc.db.save_idempotent(req, "stale_u", "x", 0, {})
    svc.db.execute("UPDATE idempotency SET created_at=? WHERE request_id=?", (time.time() - 3600, req))
    r = send("assalam o alaikum", sender="stale_u", request_id=req)
    assert r.status_code == 200, r.text


def test_violation_that_triggered_restriction_is_not_counted_again(client, send):
    svc = client.app.state.services
    codes = [send(f"mera number 0301 765432{k} hai", sender="esc_u").status_code for k in range(3)]
    assert codes == [422, 422, 403]
    svc.db.execute("UPDATE restrictions SET expires_at=? WHERE user_id='esc_u'", (time.time() - 1,))
    svc.policy.expire_due()
    # threshold is 3 new violations; the 1st and 2nd after release must not restrict again
    assert send("mera number 0302 7654321 hai", sender="esc_u").status_code == 422
    assert send("mera number 0303 7654321 hai", sender="esc_u").status_code == 422


def test_admin_review_restriction_reaches_review_queue(client, send):
    r = send("main tujhe jaan se maar dunga", sender="thr_u")
    assert r.status_code == 403 and r.json()["requires_admin_review"] is True
    q = client.get("/v1/admin/events?pending_review=true&sender_id=thr_u", headers=MOD).json()
    assert q["total"] >= 1


def test_expire_due_is_idempotent(client):
    svc = client.app.state.services
    assert svc.policy.expire_due() >= 0
    assert svc.policy.expire_due() == 0


def test_long_adversarial_input_is_fast(client):
    from training.evaluate import predict_code
    svc = client.app.state.services
    rules = svc.rule_store.active()
    for text in ("1" * 5000, "1," * 2500, "1-" * 2500, "a" * 5000):
        t0 = time.perf_counter()
        predict_code(text, rules, svc.classifier)
        assert time.perf_counter() - t0 < 1.0, text[:10]


# ---------------------------------------------------------------------------------------------- bio & proposal
import pytest  # noqa: E402

BIO_BAD = {
    "I am 28, engineer in Lahore. For more details contact me on 0300-1234567.": "PHONE_NUMBER_NOT_ALLOWED",
    "Email me at ali.raza92@gmail.com for proposal": "EMAIL_NOT_ALLOWED",
    "Mera insta sana.k_22 hai wahan msg karo": "SOCIAL_MEDIA_LINK_NOT_ALLOWED",
    "Main 26 saal ki hoon. Meri id sanaahmed5077 hai, wahan add karo.": "CONTACT_INFO_NOT_ALLOWED",
    "Serious proposals only, rest of you kutte stay away": "TOXIC_CONTENT_DETECTED",
    "I am looking for fun, send nudes first": "INAPPROPRIATE_CONTENT",
}


@pytest.mark.parametrize("content_type", ["profile_bio", "proposal", "chat"])
@pytest.mark.parametrize("text,code", list(BIO_BAD.items()))
def test_every_text_type_blocks_violations(send, content_type, text, code):
    r = send(text, sender=f"ct_{content_type}_{abs(hash(text)) % 10**6}", content_type=content_type)
    b = r.json()
    assert r.status_code == 422 and b["error_code"] == code and b["message_delivered"] is False, r.text


@pytest.mark.parametrize("content_type", ["profile_bio", "proposal"])
def test_clean_bio_and_proposal_allowed(send, content_type):
    text = ("Assalam o Alaikum. I am 28 years old, height 5'6\", working as a software engineer in Lahore. Salary 2.5 lac. "
            "Own house 10 marla in DHA phase 5. Please contact my parents through Hamqadam only.")
    r = send(text, sender=f"clean_{content_type}", content_type=content_type)
    assert r.status_code == 200 and r.json()["decision"] == "ALLOW", r.text


def test_same_proposal_template_to_many_people_is_not_spam(send):
    text = "Respected family, I came across your profile and found it suitable for our son. He is 31 and works in Dubai."
    for k in range(8):
        r = send(text, sender="proposer", recipient=f"family_{k}", content_type="proposal")
        assert r.json()["decision"] == "ALLOW", (k, r.text)


def test_bio_violations_count_toward_escalation(send):
    codes = [send(f"Contact me on 0301 765432{k}", sender="bio_esc", content_type="profile_bio").status_code for k in range(3)]
    assert codes == [422, 422, 403], codes
