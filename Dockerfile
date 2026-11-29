FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PORT=8000 DATA_DIR=/app/data FEEDBACK_DB=/app/data/feedback.db \
    DEMO_STREAM=1 STREAM_PER_SECOND=3 WARM_UNTIL_DAY=50

# serving-only dependencies: no MLflow / scikit-learn / matplotlib, CPU-only XGBoost
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY fraudshield ./fraudshield
COPY models ./models

# Generate the demo world at BUILD time (fixed seed = identical every build), so the
# container only has to replay history at startup (seconds) instead of simulating it.
RUN python -m fraudshield.simulator --users 2000 --out data

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"

CMD ["sh", "-c", "uvicorn fraudshield.api:create_app --factory --host 0.0.0.0 --port ${PORT}"]
