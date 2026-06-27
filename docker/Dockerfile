# ─────────────────────────────────────────────────────────────────────────────
# DAEG PURE — Multi-stage Dockerfile
#
# Build:
#   docker build -f docker/Dockerfile --target runtime -t daeg-pure-api:1.0.0 ..
#
# Run standalone:
#   docker run -p 8000:8000 --env-file docker/.env daeg-pure-api:1.0.0
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim AS builder
WORKDIR /build

COPY requirements/server.txt requirements/server.txt
COPY requirements/client.txt  requirements/client.txt
RUN pip install --no-cache-dir --prefix=/install \
    --default-timeout=120 --retries 10 \
    -r requirements/server.txt \
    -r requirements/client.txt \
    fastapi-pagination httpx


FROM python:3.11-slim AS runtime

LABEL maintainer="DAEG PURE Team"
LABEL version="1.0.0"
LABEL description="DAEG PURE — bio-mimetic gradient modulation, served via FastAPI"

WORKDIR /app

# Non-root user for security
RUN useradd -m -u 1000 daeg

COPY --from=builder /install /usr/local
COPY daeg/   daeg/
COPY api/    api/
COPY web/    web/
COPY client/ client/

RUN chown -R daeg:daeg /app
USER daeg

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
