FROM python:3.10-slim

ARG PORT=8000
ENV PORT=${PORT} \
    MODEL_BUNDLE_PATH=artifacts/model_bundle.joblib \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN if [ ! -f "$MODEL_BUNDLE_PATH" ]; then python -m src.imdx.train; fi

EXPOSE ${PORT}
CMD ["sh", "-c", "exec uvicorn src.imdx.api:app --host 0.0.0.0 --port \"${PORT:-8000}\" --log-level \"$(printf '%s' \"${LOG_LEVEL:-INFO}\" | tr '[:upper:]' '[:lower:]')\""]
