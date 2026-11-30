"""Schémas Pydantic des entrées et sorties de l'API.

L'API reçoit les **17 colonnes brutes** déjà numériques (14 colonnes de ``application_train``
et 3 colonnes texte encodées). Les 4 ratios métier sont recalculés par l'API avec la même
fonction qu'à l'entraînement (``add_domain_features``) : s'ils sont envoyés, ils sont ignorés.
Une valeur absente (``null``) est traitée comme manquante, ce que LightGBM gère.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ClientFeatures(BaseModel):
    """Une demande de crédit."""

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "examples": [
                {
                    "SK_ID_CURR": 100002,
                    "EXT_SOURCE_1": 0.5,
                    "EXT_SOURCE_2": 0.6,
                    "EXT_SOURCE_3": 0.5,
                    "AMT_INCOME_TOTAL": 180000.0,
                    "AMT_CREDIT": 500000.0,
                    "AMT_ANNUITY": 25000.0,
                    "AMT_GOODS_PRICE": 450000.0,
                    "DAYS_BIRTH": -12000,
                    "DAYS_EMPLOYED": -2000,
                    "CODE_GENDER_F": 1,
                    "EDUCATION_LEVEL": 3,
                    "NAME_FAMILY_STATUS_Married": 1,
                }
            ]
        },
    )

    # Traçabilité (journal) : identifiant de la demande et lot simulé.
    SK_ID_CURR: int | None = None
    batch: int | None = Field(None, ge=1, description="Lot simulé (scénario)")

    # Scores externes (0 à 1, plus haut = moins risqué).
    EXT_SOURCE_1: float | None = Field(None, ge=0, le=1)
    EXT_SOURCE_2: float | None = Field(None, ge=0, le=1)
    EXT_SOURCE_3: float | None = Field(None, ge=0, le=1)
    # Montants.
    AMT_INCOME_TOTAL: float | None = Field(None, gt=0)
    AMT_CREDIT: float | None = Field(None, gt=0)
    AMT_ANNUITY: float | None = Field(None, gt=0)
    AMT_GOODS_PRICE: float | None = Field(None, gt=0)
    # Durées en jours, comptées négativement avant la demande.
    DAYS_BIRTH: float | None = Field(None, le=0)
    DAYS_EMPLOYED: float | None = Field(None, le=0, description="Sans emploi : null")
    DAYS_ID_PUBLISH: float | None = Field(None, le=0)
    DAYS_REGISTRATION: float | None = Field(None, le=0)
    DAYS_LAST_PHONE_CHANGE: float | None = Field(None, le=0)
    # Divers.
    OWN_CAR_AGE: float | None = Field(None, ge=0)
    REGION_RATING_CLIENT_W_CITY: float | None = Field(None, ge=1, le=3)
    # Colonnes texte encodées.
    CODE_GENDER_F: float | None = Field(None, ge=0, le=1, description="1 = femme, 0 = homme")
    EDUCATION_LEVEL: float | None = Field(None, ge=0, le=4, description="0 à 4, du plus bas")
    NAME_FAMILY_STATUS_Married: float | None = Field(None, ge=0, le=1, description="1 = marié")


class BatchRequest(BaseModel):
    clients: list[ClientFeatures] = Field(..., min_length=1, max_length=50_000)


class Prediction(BaseModel):
    SK_ID_CURR: int | None
    probability: float = Field(..., ge=0, le=1, description="Probabilité de défaut")
    decision: Literal["accordé", "refusé"]


class PredictionResponse(Prediction):
    threshold: float
    model_version: str


class BatchResponse(BaseModel):
    model_version: str
    threshold: float
    n_clients: int
    n_refused: int
    journaled: bool = Field(..., description="True si le lot est écrit dans le journal")
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    alias: str
    version: str
    run_id: str
    threshold: float
    data_version: str
    loaded_at: datetime


class ReloadResponse(BaseModel):
    previous_version: str | None
    version: str
    reloaded: bool = Field(..., description="False si l'alias pointait déjà sur cette version")
