# Deploying on a CyberPanel server (zip upload, no Docker)

The moderation service is a Python program that keeps running on the server. The subdomain (for example
`safety.yourdomain.com`) forwards requests to it. The chat backend then calls
`https://safety.yourdomain.com/v1/moderation/check`.

```
chat backend ──HTTPS──▶ safety.yourdomain.com (OpenLiteSpeed + SSL) ──▶ 127.0.0.1:8080 (Python service)
```

> Uploading the files alone is not enough, unlike a PHP site. The Python packages have to be installed once and the
> service has to be started. CyberPanel's **Web Terminal** (*Server → Terminal*, or any SSH client) is enough for
> that. Every command below runs there, as root.

## 0. What you need

* A VPS with CyberPanel and **root access** (Web Terminal or SSH). Shared hosting without root cannot run this.
* **Python 3.10 or newer** on the server (`python3 --version`). Ubuntu 22.04+ already has it. See *Troubleshooting* if
  your server is older.
* At least **2 GB RAM** (each worker uses about 250 MB).
* The subdomain already created in CyberPanel, with its DNS A record pointing to the server.
* The zip file `hamqadam-safety.zip` (the project without the local database, keys or `.env`).

In the steps below, replace `safety.yourdomain.com` with your subdomain. CyberPanel keeps every site in
`/home/<site name>/`. The app goes **next to** `public_html`, never inside it, because `.env` holds secrets:

```
/home/safety.yourdomain.com/
├── public_html/          <- website files (leave empty / untouched)
└── hamqadam-safety/      <- the moderation service goes here
```

## 1. Upload and extract the zip

1. CyberPanel → **Websites → List Websites → Manage** (the subdomain) → **File Manager**.
2. Go **up one level** from `public_html` (to `/home/safety.yourdomain.com/`).
3. **Upload** `hamqadam-safety.zip`, right-click → **Extract**. You get a folder `hamqadam-safety`.

Check in the Web Terminal:

```bash
cd /home/safety.yourdomain.com/hamqadam-safety
ls          # you should see: hamqadam_safety  models  training  requirements.txt  deploy  ...
```

## 2. Install Python packages (once)

```bash
cd /home/safety.yourdomain.com/hamqadam-safety
apt-get install -y python3-venv 2>/dev/null || dnf install -y python3 2>/dev/null   # makes sure venv is available
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

This takes a few minutes. It must finish without a red `ERROR` line.

## 3. Create the keys and `.env`

```bash
cp .env.example .env
.venv/bin/python -m hamqadam_safety.cli create-encryption-key
.venv/bin/python -m hamqadam_safety.cli create-api-key --name chat-backend --role service
```

Open `.env` (File Manager → right-click → Edit, or `nano .env`) and set:

| Setting | Value |
|---|---|
| `HQ_ENV` | `production` |
| `HQ_ENCRYPTION_KEY` | the output of `create-encryption-key` |
| `HQ_API_KEYS` | the `HQ_API_KEYS entry` line from `create-api-key`, inside `[ ]`: `[{"name":"chat-backend","role":"service","sha256":"3f9a..."}]` |
| `HQ_DB_PATH`, `HQ_MODEL_PATH` | delete these two lines (the defaults use the project folder) |
| `HQ_WORKERS` | `2` for a 2 GB server, `4` for 4 GB+ |
| `HQ_HOST_PORT` | `8080`, or another free port if 8080 is taken (`ss -ltnp \| grep 8080` shows whether it is) |

The plain API key (`API key (give to the client, shown once)`) goes to the backend developer. **Keep a copy of `.env`
somewhere safe.** If the encryption key is lost, stored moderation content can't be decrypted.

Quick test (Ctrl+C to stop it):

```bash
.venv/bin/python -m hamqadam_safety.serve
# wait for "Application startup complete", then in a second terminal:  curl http://127.0.0.1:8080/health
```

## 4. Run it permanently (starts again after a crash or reboot)

```bash
cd /home/safety.yourdomain.com/hamqadam-safety
useradd --system --no-create-home hqsafety 2>/dev/null; chown -R hqsafety:hqsafety .
sed "s#/home/APP_DIR#$PWD#g" deploy/hamqadam-safety.service > /etc/systemd/system/hamqadam-safety.service
systemctl daemon-reload
systemctl enable --now hamqadam-safety
systemctl status hamqadam-safety --no-pager      # should say "active (running)"
sleep 20; curl http://127.0.0.1:8080/health      # {"status":"ok","version":"3.0.0"}
```

The service listens on `127.0.0.1` only, so the internet can't reach it directly. Only the subdomain exposes it.

## 5. Point the subdomain at the service

1. CyberPanel → **Websites → List Websites → Manage** (the subdomain) → **vHost Conf**. Add this block at the end
   and **Save** (use your `HQ_HOST_PORT` if you changed it):

   ```
   extprocessor hamqadam_safety {
     type                    proxy
     address                 127.0.0.1:8080
     maxConns                200
     pcKeepAliveTimeout      60
     initTimeout             60
     retryTimeout            0
     respBuffer              0
   }
   ```

2. **Rewrite Rules** → add these two lines → **Save**:

   ```
   RewriteEngine On
   RewriteRule ^(.*)$ HTTP://hamqadam_safety/$1 [P,L]
   ```

3. **SSL → Manage SSL** → select the subdomain → **Issue SSL**.
4. Restart the web server: `systemctl restart lsws`

## 6. Test from outside

```bash
curl https://safety.yourdomain.com/health

curl -X POST https://safety.yourdomain.com/v1/moderation/check \
  -H "X-API-Key: <the chat-backend key>" -H "Content-Type: application/json" \
  -d '{"request_id":"deploy-test-0001","sender_id":"test_user","text":"mera number 03001234567 hai"}'
# -> HTTP 422 with "error_code":"PHONE_NUMBER_NOT_ALLOWED"
```

In production, Swagger (`/docs`) is switched off on purpose. Test with `curl` or Postman.

## 7. What to give the backend developer

* URL `https://safety.yourdomain.com/v1/moderation/check` and header `X-API-Key: <the chat-backend key>`.
* Call it before saving or delivering **any** chat message, edit, profile bio or proposal (`content_type` =
  `chat`, `chat_edit`, `profile_bio`, `proposal`). Save or deliver the text only when the response has
  `"message_delivered": true`. Request and response format: README section 3.
* If the backend runs on the same server, it can call `http://127.0.0.1:8080/v1/moderation/check` directly.

## 8. Day-to-day

| Task | Command |
|---|---|
| Logs | `journalctl -u hamqadam-safety -f` |
| Restart (e.g. after editing `.env`) | `systemctl restart hamqadam-safety` |
| Stop / start | `systemctl stop hamqadam-safety` / `systemctl start hamqadam-safety` |
| Update to a new version | upload and extract the new zip **over** the folder (keep `.env` and `data/`), then `.venv/bin/pip install -r requirements.txt && chown -R hqsafety:hqsafety . && systemctl restart hamqadam-safety` |
| Back up | copy `.env` and the `data/` folder |

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Refusing to start: ...` in the logs | `.env` is missing `HQ_ENCRYPTION_KEY` or `HQ_API_KEYS`, or `HQ_ENABLE_DEMO` is not `false`. |
| `pip install` says `Requires-Python >=3.10` / no matching version | The server's Python is too old. Ubuntu 20.04: `add-apt-repository ppa:deadsnakes/ppa && apt install python3.11 python3.11-venv`, then repeat step 2 with `python3.11 -m venv .venv`. AlmaLinux 8/9: `dnf install python3.11`, then the same. |
| Service keeps restarting, logs say `Killed` | Not enough RAM. Set `HQ_WORKERS=1` in `.env`, then `systemctl restart hamqadam-safety`. |
| `503` / `502` on the subdomain | Service not running (`systemctl status hamqadam-safety`), or the port in vHost `address` doesn't match `HQ_HOST_PORT`. |
| `401` | Wrong or missing `X-API-Key`. |
| `503` with `MODERATION_UNAVAILABLE` | Model still loading (first ~15 s after start) or failed to load. Check `journalctl -u hamqadam-safety`. |
| `Address already in use` | Another program uses the port. Change `HQ_HOST_PORT` and the vHost `address`, then restart both. |

## Alternative: Docker

If the server has Docker, `docker compose up -d --build` (after creating `.env` as in step 3) replaces steps 2 and 4.
The container listens on `127.0.0.1:${HQ_HOST_PORT:-8080}`. Step 5 stays the same.
