"""Production entry point without Docker (CyberPanel / any Linux server with Python 3.10+).

    python -m hamqadam_safety.serve                  # reads <project>/.env
    python -m hamqadam_safety.serve --env-file /path/to/.env

Loads the env file (values already set in the real environment win), then starts uvicorn on
127.0.0.1:HQ_HOST_PORT with HQ_WORKERS worker processes. The web server (OpenLiteSpeed) proxies the subdomain to it.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env_file(path: Path) -> int:
    """Minimal .env reader: KEY=VALUE lines, # comments, optional surrounding quotes. Returns how many keys were set."""
    if not path.is_file():
        return 0
    n = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the Hamqadam AI Safety service")
    ap.add_argument("--env-file", default=os.getenv("HQ_ENV_FILE", str(ROOT / ".env")))
    args = ap.parse_args()
    env_file = Path(args.env_file)
    loaded = load_env_file(env_file)
    os.chdir(ROOT)  # relative paths in .env (data/, models/) resolve against the project folder
    # Docker paths from .env.example do not exist on a plain server: fall back to the project folders
    for key, default in (("HQ_DB_PATH", ROOT / "data" / "hamqadam_safety.db"), ("HQ_MODEL_PATH", ROOT / "models" / "current")):
        if os.environ.get(key, "").startswith("/app/"):
            os.environ[key] = str(default)
    (ROOT / "data").mkdir(exist_ok=True)

    import uvicorn

    host = os.getenv("HQ_BIND", "127.0.0.1")
    port = int(os.getenv("HQ_HOST_PORT", "8080"))
    workers = int(os.getenv("HQ_WORKERS", "2"))
    print(f"env file: {env_file} ({loaded} values) | listening on {host}:{port} | workers: {workers}", flush=True)
    uvicorn.run("hamqadam_safety.api.main:app", host=host, port=port, workers=workers,
                proxy_headers=True, forwarded_allow_ips="*", log_level=os.getenv("HQ_LOG_LEVEL", "info").lower())


if __name__ == "__main__":
    main()
