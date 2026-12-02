FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch transformers

COPY src/ ./src/
COPY backend/ ./backend/
COPY outputs/ ./outputs/
COPY models/baseline_raw.joblib models/baseline_precursor.joblib ./models/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN useradd -m -u 1000 user && \
    mkdir -p /app/.cache/huggingface && \
    chown -R user:user /app

USER user
EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
