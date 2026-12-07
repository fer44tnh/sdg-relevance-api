# SDG relevance API: /classify (LLM judge, needs OPENAI_API_KEY) and /predict (SDG classifier, no key).
#
#   docker build -t sdg-relevance-api .
#   docker run -p 8000:8000 --env-file .env -v "$PWD/models:/app/models:ro" sdg-relevance-api
#
# The classifier is not baked into the image: mount models/ (as above) or serve a version from the MLflow
# Model Registry (see docker-compose.yml). Without either, /predict answers 503 and /classify still works.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so code changes do not reinstall them
# mlflow-skinny (not the full mlflow) is enough to load a model from the registry and keeps the image small;
# skops reads the scikit-learn format MLflow 3 saves models in (safer than pickle)
COPY requirements.txt ./
RUN pip install -r requirements.txt "mlflow-skinny>=3.0,<4" skops

COPY sdg_api/ sdg_api/
COPY sdg_classifier/ sdg_classifier/
COPY mlops/ mlops/
COPY prompts/ prompts/

RUN useradd --create-home --uid 1000 app && mkdir -p models && chown app models
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "sdg_api.api:app", "--host", "0.0.0.0", "--port", "8000"]
