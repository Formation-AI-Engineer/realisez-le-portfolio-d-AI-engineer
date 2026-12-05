# Space Hugging Face (palier 2) : le dashboard de la boucle MLOps sur des résultats exportés.
# Contexte de construction : le dossier assemblé par scripts/deploy_space.py.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    REPORTS_DIR=/app/data \
    VITRINE=1
WORKDIR /app

# Versions alignées sur uv.lock (mêmes que l'image dashboard du palier 1).
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 1000 app
COPY --chown=app params.yaml ./
COPY --chown=app dashboard ./dashboard
COPY --chown=app data ./data
USER app

EXPOSE 7860
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", \
     "--server.port=7860", "--server.headless=true", "--browser.gatherUsageStats=false"]
