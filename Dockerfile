# GitaEmotionRecommender — CPU-only Streamlit image
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache \
    TRANSFORMERS_VERBOSITY=error

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Application code and data (verse corpus + embedding index are ~4 MB)
COPY src ./src
COPY scripts ./scripts
COPY data ./data
COPY assets ./assets
COPY .streamlit ./.streamlit
COPY app.py gita_search_app.py ./

# Bake the pinned models into the image so containers start without network access.
# Build with --build-arg PRELOAD_MODELS=0 to download them on first run instead.
ARG PRELOAD_MODELS=1
RUN mkdir -p /opt/hf-cache \
    && if [ "$PRELOAD_MODELS" = "1" ]; then python scripts/download_models.py; fi \
    && useradd --create-home appuser && chown -R appuser /app /opt/hf-cache 2>/dev/null || true
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
