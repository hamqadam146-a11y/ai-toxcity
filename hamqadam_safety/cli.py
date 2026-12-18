"""Operational CLI.

    python -m hamqadam_safety.cli create-api-key --name chat-backend --role service
    python -m hamqadam_safety.cli create-encryption-key
    python -m hamqadam_safety.cli purge
    python -m hamqadam_safety.cli check "apna number do"
"""
from __future__ import annotations

import argparse
import json
import secrets

from cryptography.fernet import Fernet

from .settings import ROLES, hash_key, load_settings


def main():
    ap = argparse.ArgumentParser(prog="hamqadam-safety")
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("create-api-key", help="generate an API key and the HQ_API_KEYS entry (store only the hash)")
    k.add_argument("--name", required=True)
    k.add_argument("--role", required=True, choices=ROLES)
    sub.add_parser("create-encryption-key", help="generate a Fernet key for HQ_ENCRYPTION_KEY")
    sub.add_parser("purge", help="apply data-retention policy now")
    c = sub.add_parser("check", help="dry-run analysis of a message with the active rules + model")
    c.add_argument("text")
    args = ap.parse_args()

    if args.cmd == "create-api-key":
        key = "hq_" + secrets.token_urlsafe(32)
        print("API key (give to the client, shown once):\n  " + key)
        print("HQ_API_KEYS entry:\n  " + json.dumps({"name": args.name, "role": args.role, "sha256": hash_key(key)}))
    elif args.cmd == "create-encryption-key":
        print(Fernet.generate_key().decode())
    elif args.cmd == "purge":
        from .db import Database
        s = load_settings()
        print(Database(s.db_path).purge(s.retention_days, s.message_log_retention_hours))
    elif args.cmd == "check":
        from .api.app import Services
        s = Services(load_settings())
        a = s.engine.analyze_text(args.text)
        print(json.dumps({"violations": [(f.violation_type, round(f.confidence, 3), f.source) for f in a.violations],
                          "review": [(f.violation_type, round(f.confidence, 3)) for f in a.reviews],
                          "ml": a.ml}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
