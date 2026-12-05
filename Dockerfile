# Optional container for the online scoring service.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    ARTIFACT_DIR=/app/artifacts ACCESS_LOG=1 WEB_CONCURRENCY=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY artifacts ./artifacts
RUN useradd --uid 10001 --create-home app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=2s --retries=3 CMD curl -fs http://localhost:8000/ready || exit 1
CMD ["sh", "-c", "uvicorn src.serving.app:app --host 0.0.0.0 --port 8000 --workers ${WEB_CONCURRENCY}"]
