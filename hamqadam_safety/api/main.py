"""ASGI entry point:  uvicorn hamqadam_safety.api.main:app --host 0.0.0.0 --port 8080"""
from .app import create_app

app = create_app()
