# Images du palier 1, construites par docker compose :
#
#   api        API FastAPI qui sert @champion (dépendances de base seulement)
#   dashboard  dashboard Streamlit (+ streamlit, plotly ; ni Evidently ni DVC)
#
# Les dépendances viennent de uv.lock : mêmes versions qu'en local et dans la CI.

FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.9.24 /uv /bin/uv
# LightGBM a besoin d'OpenMP.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# Aucune adresse dans l'image : tout passe par les variables d'environnement (mlops/config.py).
RUN useradd --create-home --uid 1000 app


FROM base AS api
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project
COPY params.yaml ./
COPY mlops ./mlops
COPY app ./app
USER app
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=6 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]


FROM base AS dashboard
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --extra dashboard
COPY params.yaml ./
COPY dashboard ./dashboard
# Résultats des rejeux : montés depuis ./reports (lecture seule).
ENV REPORTS_DIR=/app/reports
USER app
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=6 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", \
     "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
