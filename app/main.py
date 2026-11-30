"""API de scoring crédit : sert le modèle ``@champion`` du MLflow Model Registry.

- ``POST /predict``        : une demande -> probabilité de défaut et décision ;
- ``POST /predict/batch``  : un lot de demandes (rejeu du scénario) ;
- ``GET  /model/info``     : la version servie, son seuil et ses données ;
- ``POST /admin/reload``   : recharge ``@champion`` après une promotion, sans redémarrage ;
- ``GET  /health``         : état de l'API.

Lancement ::

    uv run uvicorn app.main:app --port 8080
"""

from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import RedirectResponse

from app.model_service import ChampionService, NoChampionError, ServedModel
from app.schemas import (
    BatchRequest,
    BatchResponse,
    ClientFeatures,
    ModelInfo,
    Prediction,
    PredictionResponse,
    ReloadResponse,
)
from mlops.config import settings

logger = logging.getLogger("app")
service = ChampionService()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Au démarrage : charge ``@champion``. Sans modèle, l'API démarre quand même (503)."""
    try:
        _, served = service.refresh()
        logger.info("Modèle servi : version %s", served.version)
    except NoChampionError:
        logger.warning("Aucun @champion : entraîner le modèle initial puis POST /admin/reload")
    except Exception:
        logger.exception("MLflow injoignable au démarrage : POST /admin/reload pour réessayer")
    yield


app = FastAPI(
    title="Scoring crédit — boucle MLOps",
    description=(
        "Sert la version du modèle qui porte l'alias **@champion** dans le MLflow Model "
        "Registry. Après une promotion, `POST /admin/reload` charge la nouvelle version sans "
        "redémarrer l'API. Le seuil de décision est celui de la version servie."
    ),
    version="0.2.0",
    lifespan=lifespan,
)


def _decide(proba: np.ndarray, threshold: float) -> list[str]:
    return np.where(proba >= threshold, "refusé", "accordé").tolist()


def _score(clients: list[ClientFeatures]) -> tuple[pd.DataFrame, np.ndarray, ServedModel]:
    df = pd.DataFrame([c.model_dump() for c in clients])
    try:
        proba, served = service.predict(df)
    except NoChampionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return df, proba, served


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["Santé"])
def health() -> dict:
    served = service.served
    return {
        "status": "ok" if served else "no_model",
        "model_version": served.version if served else None,
    }


@app.get("/model/info", response_model=ModelInfo, tags=["Modèle"])
def model_info() -> ModelInfo:
    served = service.served
    if served is None:
        raise HTTPException(status_code=503, detail="aucun modèle chargé")
    return ModelInfo(
        model_name=settings.model_name,
        alias=settings.model_alias,
        version=served.version,
        run_id=served.run_id,
        threshold=served.threshold,
        data_version=served.data_version,
        loaded_at=served.loaded_at,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prédiction"])
def predict(client: ClientFeatures) -> PredictionResponse:
    _, proba, served = _score([client])
    return PredictionResponse(
        SK_ID_CURR=client.SK_ID_CURR,
        probability=round(float(proba[0]), 6),
        decision=_decide(proba, served.threshold)[0],
        threshold=served.threshold,
        model_version=served.version,
    )


@app.post("/predict/batch", response_model=BatchResponse, tags=["Prédiction"])
def predict_batch(request: BatchRequest) -> BatchResponse:
    df, proba, served = _score(request.clients)
    decisions = _decide(proba, served.threshold)
    return BatchResponse(
        model_version=served.version,
        threshold=served.threshold,
        n_clients=len(df),
        n_refused=decisions.count("refusé"),
        predictions=[
            Prediction(SK_ID_CURR=c.SK_ID_CURR, probability=round(float(p), 6), decision=d)
            for c, p, d in zip(request.clients, proba, decisions, strict=True)
        ],
    )


@app.post("/admin/reload", response_model=ReloadResponse, tags=["Administration"])
def reload_model(x_admin_token: str | None = Header(default=None)) -> ReloadResponse:
    """Recharge la version ``@champion`` (appelé par la boucle après une promotion)."""
    if settings.admin_token and not secrets.compare_digest(
        x_admin_token or "", settings.admin_token
    ):
        raise HTTPException(status_code=403, detail="jeton d'administration invalide")
    try:
        previous, served = service.refresh()
    except NoChampionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Échec du rechargement")
        raise HTTPException(status_code=502, detail=f"registre MLflow injoignable : {exc}") from exc
    return ReloadResponse(
        previous_version=previous,
        version=served.version,
        reloaded=previous != served.version,
    )
