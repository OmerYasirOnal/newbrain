# ── Bagimliliklar ─────────────────────────────────────────
FROM python:3.12-slim AS deps
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Uretim ──────────────────────────────────────────────────
FROM deps AS runtime
WORKDIR /app
COPY config.py run.py train_v2.py ui.py ./
COPY model/ model/
COPY tokenizer/ tokenizer/
COPY dataprep/ dataprep/
COPY training/ training/
COPY inference/ inference/
COPY finetune/ finetune/
COPY workspace/ workspace/

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=8s --start-period=90s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["python", "-m", "uvicorn", "workspace.server:app", "--host", "0.0.0.0", "--port", "8000"]
