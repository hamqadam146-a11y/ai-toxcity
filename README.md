# Hamqadam AI Safety & Protection Model (v3.0)

Backend moderation service built from *Hamqadam_AI_Safety_Protection_Developer_Requirements_V3*.
It checks every outgoing message **before delivery**. It rejects only the violating message, escalates repeat
offenders with chat restrictions controlled by the backend, and is built to avoid blocking normal conversations.

> **Roman Urdu summary:** Yeh service har message deliver hone se pehle check karti hai. Phone, email, links,
> contact requests, paise maangna, fraud, gaali, dhamki, gande messages aur spam ko block karti hai, English, Urdu
> aur Roman Urdu teeno mein. Normal messages (salary, price, date, music waghera) block nahi hote. Bar bar violation
> par backend user ki chat restrict karta hai. Admin dashboard se keywords aur rules badle ja sakte hain, aur
> apps ko dobara build karne ki zaroorat nahi parti.

---

## 1. Quick start

```powershell
pip install -r requirements-dev.txt   # runtime + test tools
python -m training.generate_dataset          # bootstrap EN/UR/Roman-UR training data
python -m training.train                     # trains + promotes models/current
python -m training.evaluate                  # golden-set report (false-positive rate, recall, per language)
python -m pytest -q tests                    # 44 QA / acceptance tests
python -m uvicorn hamqadam_safety.api.main:app --port 8080
```

* Chat demo with the spec popups: http://localhost:8080/demo
* Admin console: http://localhost:8080/admin (dev keys: `dev-admin-key`, `dev-moderator-key`)
* OpenAPI docs (dev only): http://localhost:8080/docs

Development mode uses insecure built-in keys and a local encryption key. Production (`HQ_ENV=production`) refuses
to start without real keys. See `.env.example`.

## 2. Architecture

```
chat backend ──► POST /v1/moderation/check ──► ModerationEngine
                                              1. restriction gate (CHAT_RESTRICTED)
                                              2. normalise (NFKC, Urdu letters, ۰-۹ digits, leetspeak, "zero three", "teen")
                                              3. validators: email · phone (PK/intl) · URL/social/music/shortener · handles · IBAN/wallet
                                              4. intent patterns + EN/UR/Roman-UR lexicons + ML intent model, fused per category
                                              5. behaviour: duplicates, multi-recipient copy-paste, bot rate, numbers split across messages
                                              6. decision + repeat-offender escalation (same DB transaction)
             ◄── ALLOW / REJECT_MESSAGE / FLAG_FOR_REVIEW / RESTRICT_CHAT
```

| Module | Purpose |
|---|---|
| `hamqadam_safety/normalize.py` | Text views for the three languages, de-obfuscation |
| `hamqadam_safety/detectors.py` | Strict format validation (no blocking on digits/keywords alone) |
| `hamqadam_safety/default_rules.py` | Factory rule-set: thresholds, lexicons, intent regexes, domains, escalation |
| `hamqadam_safety/classifier.py` | Multi-label intent model (char + word TF-IDF → logistic regression), checksum-verified |
| `hamqadam_safety/engine.py` | Evidence fusion, decisions, API response contract |
| `hamqadam_safety/policy.py` | Violation counting, restrictions, auto-expiry, admin lift/extend/suspend/ban |
| `hamqadam_safety/spam.py` | Content-free fingerprints (hash + simhash) for spam and split numbers |
| `hamqadam_safety/rules_store.py` | Versioned rules: draft → validate (release gate) → publish → rollback |
| `hamqadam_safety/api/` | FastAPI app, API-key RBAC, rate limits, Prometheus metrics, admin API |
| `training/` | Dataset generator, trainer, golden evaluation set, evaluator |

## 3. API contract (spec 7.2)

> **API mode.** By default (`HQ_API_MODE=core`) the server exposes only `POST /v1/moderation/check` and
> `GET /health`. Escalation, restrictions, idempotency and fail-closed handling all still run inside the check call.
> Set `HQ_API_MODE=full` to also serve the admin API, rules management, `/metrics`, `/admin` and `/demo`
> (sections 4 and 5 need full mode).

`POST /v1/moderation/check`, header `X-API-Key: <service key>`

```json
{ "request_id": "msg_7f3a...", "sender_id": "u_123", "recipient_id": "u_456", "conversation_id": "c_9",
  "text": "apna number do", "content_type": "chat", "platform": "android" }
```

Rejected response (HTTP 422):

```json
{ "success": false, "decision": "REJECT_MESSAGE", "message_status": "rejected",
  "error_code": "CONTACT_REQUEST_NOT_ALLOWED", "moderation_category": "personal_information",
  "violation_type": "contact_request", "severity": "medium",
  "user_message_key": "moderation.contact_request",
  "user_message": "Requesting personal contact information is not allowed on Hamqadam.",
  "message_delivered": false, "retryable": false,
  "restriction": { "active": false, "scope": null, "expires_at": null },
  "requires_admin_review": false, "event_id": "evt_..." }
```

| HTTP | decision / error_code | Backend action | Frontend action |
|---|---|---|---|
| 200 | `ALLOW` | deliver | no popup |
| 200 | `FLAG_FOR_REVIEW` (`message_delivered: true`) | deliver; it is queued for admin review | no popup |
| 422 | `REJECT_MESSAGE` + category code | do **not** persist or deliver | one "Message Not Allowed" popup |
| 403 | `RESTRICT_CHAT` / `CHAT_RESTRICTED` | reject; restriction includes scope, reason, expiry | "Chat Temporarily Restricted" notice; disable sending until `expires_at` |
| 429 | `RATE_LIMITED` (retryable) | do not deliver | wait for `Retry-After` |
| 503 | `MODERATION_UNAVAILABLE` (retryable) | **do not deliver** (fail-closed) | show "not sent, retry" and retry with the **same** `request_id` |
| 409 | `IDEMPOTENCY_KEY_REUSED` / `REQUEST_IN_PROGRESS` | bug / concurrent retry | none |

Error codes: `PHONE_NUMBER_NOT_ALLOWED, EMAIL_NOT_ALLOWED, CONTACT_REQUEST_NOT_ALLOWED, CONTACT_INFO_NOT_ALLOWED (account IDs / usernames), EXTERNAL_LINK_NOT_ALLOWED,
SOCIAL_MEDIA_LINK_NOT_ALLOWED, MONEY_REQUEST_DETECTED, FINANCIAL_FRAUD_SUSPECTED, TOXIC_CONTENT_DETECTED,
THREAT_DETECTED, SPAM_DETECTED, INAPPROPRIATE_CONTENT, CHAT_RESTRICTED, MODERATION_UNAVAILABLE`.

`GET /v1/moderation/messages` returns the popup copy keyed by `user_message_key` (spec 6.1 and 6.2).

### Backend integration (mandatory pipeline, spec 7.1)

```python
# inside the chat backend's send handler, AFTER authenticating the sender and checking conversation membership
resp = moderation.check(request_id=client_msg_id, sender_id=user.id, recipient_id=peer.id,
                        conversation_id=conv.id, text=text, content_type="chat", platform=client_platform)
if resp.status in (200,) and resp.json["message_delivered"]:
    store_and_deliver(message)                 # only now – never deliver first and scan later
else:
    return resp.json                           # forward decision/error_code/user_message_key/restriction to the app
```

* Use the client's message id as `request_id`. Retries reuse it, so you get no duplicate events and no duplicate popups.
* Edits: call again with `content_type="chat_edit"` and `message_id`.
* **Every user-written text goes through the same check**: chat messages, edits, profile bios / descriptions and
  proposals. Send `content_type` = `"chat"`, `"chat_edit"`, `"profile_bio"` or `"proposal"`. All detection
  categories apply to all of them, and the backend must save / deliver the text **only** when the response says
  `message_delivered: true` (otherwise show the popup and keep the old bio / don't send the proposal).
  * For a bio, `sender_id` is the profile owner and `recipient_id` can be omitted.
  * Bio and proposal violations count towards repeat-offender restrictions, like chat violations.
  * Sending the same proposal text to many families is **not** treated as spam (duplicate / multi-recipient checks
    run on chat only); each content type's behaviour is configurable under `content_types` in the rules.

### Frontend rules (spec 6)
Show a popup **only** for `REJECT_MESSAGE` or `RESTRICT_CHAT`, once per `event_id`. Keep the typed text so the user can
edit it, and keep the chat open. `chat_demo.html` is a working reference implementation that removes duplicate popups.

## 4. Configuration without rebuilding apps (spec 8)

Everything in `default_rules.py` (thresholds per category, severities, keywords per language, intent regexes, domains,
allowlists, spam limits, escalation thresholds, windows and durations) is stored as a **versioned JSON rule-set** in
the database:

1. Create a draft from the console's Rules tab, or with `POST /v1/admin/rules/drafts`, `/drafts/keywords` or `/drafts/domains`.
2. **Validate**: runs the golden test set (spec 4.1) and blocks publishing if the false-positive rate is above 2% or
   recall is below 90% (configurable in `release_gate`).
3. **Publish**: every worker picks it up within about 5 s. You can **roll back** to any earlier version.

Escalation defaults: 3 personal-information or link violations within 24 h → 2 h restriction. 2 financial violations → 4 h.
Threats → immediate 24 h restriction and admin review. Each new restriction within 30 days doubles in length (7-day cap).
After 3 automatic restrictions the user is flagged for review. Scope can be `global_send` or `recipient`.

## 5. Admin and moderation (spec 9)
Review queue (threats and fraud first), event search, masked content with **audited** reveal, user history,
restriction lift/extend/suspend/ban, warnings, stats with the reviewed false-positive rate, and the audit log.
Roles: `service` < `moderator` < `admin`. Only admins can ban, change rules, read the audit log or export training data.

## 6. Improving the model with real data (important)
The bundled model is trained on a **synthetic bootstrap dataset** (templates plus many hard negatives) and a
hand-written golden set. It is a strong starting point, but production accuracy depends on real Hamqadam data:

1. Moderators mark events as `confirmed` or `false_positive`. They can optionally add the correct labels.
2. `GET /v1/admin/training-export` → `reviewed.jsonl`
3. `python -m training.train --extra reviewed.jsonl` (real data is weighted 3× and 15% is held out)
4. `python -m training.evaluate`, then deploy the new `models/current`.

Also add every real false positive or false negative to `training/golden_set.py` so the release gate checks it from then on.

## 7. Security and privacy (spec 10)
* Message content is encrypted at rest (Fernet). Lists show masked previews. Every reveal is audited.
* `HQ_RETENTION_DAYS` purges stored content automatically. Spam fingerprints hold no content and are deleted after 48 h.
* API keys are stored only as SHA-256 hashes. Access is role-based. There are rate limits per API key and per sender,
  input validation, and security headers.
* The model artifact is loaded only if its SHA-256 matches the manifest.
* Responses never include rules, prompts or other users' data.
* Run the service behind TLS (reverse proxy or API gateway). `docker-compose.yml` binds to localhost only.

## 8. Deployment
**Step-by-step guide for a CyberPanel / OpenLiteSpeed server with a subdomain: [DEPLOY_CYBERPANEL.md](DEPLOY_CYBERPANEL.md).**

```powershell
python -m hamqadam_safety.cli create-encryption-key
python -m hamqadam_safety.cli create-api-key --name chat-backend --role service
python -m hamqadam_safety.cli create-api-key --name admin-1 --role admin
copy .env.example .env      # fill in the values above
docker compose up -d --build
```
Monitoring: `/health`; in full mode also `/ready` (returns 503 while the model is unavailable) and `/metrics` (Prometheus: decisions by
code, latency, fail-closed count, replays, rate limits, review outcomes).

**Scaling:** one host with multiple workers works out of the box (SQLite WAL). For several hosts, replace `db.py`
with PostgreSQL (same methods) and move the in-process rate limiter to the gateway or Redis.

## 9. Measured results (this build)
* Golden set (200 hand-written EN/UR/Roman-UR cases, including the spec's false-positive examples, compliments,
  account-ID sharing and stand-alone insults): **100% exact code, 0% false positives**. Average latency is a few ms
  per message on CPU; worst-case 5000-character adversarial input stays well under 1 s.
* 53 automated tests cover every row of spec section 12 and section 14, plus regression tests for retries after a 503,
  timeouts, stale idempotency claims, repeat-offender counting and the admin review queue.
* These numbers come from test sets that partly overlap with how the rules were written. Expect lower accuracy on
  real traffic until step 6 has been done with real data.

## 10. Out of scope (spec 2.6, 11)
Voice notes and audio need a separate speech-to-text service, and images or documents need OCR or image moderation.
Once they produce text, send it through `/v1/moderation/check` with `content_type="other"`.
