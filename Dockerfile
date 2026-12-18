FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY hamqadam_safety ./hamqadam_safety
COPY training ./training
COPY models/current ./models/current

RUN useradd --uid 10001 --create-home appuser && mkdir -p /app/data && chown -R appuser /app/data
USER appuser

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=60s --retries=3 CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health').status==200 else 1)"
# Workers share the SQLite DB in WAL mode; rule changes propagate to all workers within ~5 s.
# Each worker needs ~250 MB RAM: set HQ_WORKERS in .env (2 for a 2 GB server, 4 for 4 GB+).
ENV HQ_WORKERS=2
CMD ["sh", "-c", "exec uvicorn hamqadam_safety.api.main:app --host 0.0.0.0 --port 8080 --workers ${HQ_WORKERS} --proxy-headers --forwarded-allow-ips='*'"]
