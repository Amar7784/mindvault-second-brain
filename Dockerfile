FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8000 MALLOC_ARENA_MAX=2
WORKDIR /app

# OpenCV (used by the OCR engine) needs these shared libraries even in headless mode
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-providers.txt ./
ARG WITH_PROVIDERS=true
RUN pip install -r requirements.txt && if [ "$WITH_PROVIDERS" = "true" ]; then pip install -r requirements-providers.txt; fi

COPY app ./app
COPY data/vaults ./data/vaults
COPY data/eval ./data/eval

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

# Index the sample vaults at build time so the first request is fast
RUN python -c "from app.brain import SecondBrain; from app.config import get_settings; SecondBrain(get_settings()).vaults.load_all()"

# Anyone who can reach a container's port can use the API, so the app refuses to start without a token of 32+
# characters (API_TOKEN), unless DEMO_MODE=true. docker-compose.yml turns this off because it only listens on localhost.
ENV REQUIRE_AUTH=true
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\", 8000)}/api/health')"
# Cloud Run and Render set $PORT
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
