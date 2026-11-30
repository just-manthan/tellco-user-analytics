# TellCo User Analytics – dashboard + pipeline image
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    TELLCO_ARTIFACTS=/app/artifacts \
    TELLCO_FEATURE_STORE=/app/feature_store/features.db

WORKDIR /app

# Install dependencies first for better layer caching
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install ".[dashboard,tracking]"

COPY dashboard ./dashboard
COPY .streamlit ./.streamlit
COPY artifacts ./artifacts
COPY feature_store ./feature_store

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# Default: serve the dashboard.  Override to run the pipeline, e.g.
#   docker run -v $PWD/data:/app/data tellco tellco run --data /app/data/raw/telcom_data.xlsx
CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
