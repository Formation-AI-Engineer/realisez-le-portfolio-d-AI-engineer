"""Journal des prédictions dans Postgres (repris du Projet 8, adapté à la boucle).

Chaque demande notée par l'API devient une ligne de la table ``predictions`` :
identifiant de la demande, lot simulé, **version du modèle** qui a répondu, probabilité,
seuil, décision, et les 21 features **telles que le modèle les a vues** (ratios compris).

Ce journal sert à l'étape 3 : y raccorder les labels arrivés en retard (par ``sk_id_curr``)
pour mesurer la performance réelle de chaque version, lot par lot, et la dérive.

Différences avec le P8 :
- la version du modèle est journalisée (plusieurs versions se succèdent) ;
- un lot de 25 000 demandes est écrit en une fois avec ``COPY`` (rapide) ;
- si la base est injoignable, la connexion est retentée à l'appel suivant (le P8 coupait le
  journal pour toute la session).

Le journal reste *best-effort* : une erreur d'écriture ne fait jamais échouer une prédiction.
"""

from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Sequence

import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from mlops.config import settings

logger = logging.getLogger("app.journal")

TABLE = "predictions"
COLUMNS = (
    "request_id",
    "sk_id_curr",
    "batch",
    "model_version",
    "probability",
    "threshold",
    "decision",
    "latency_ms",
    "features",
)


def _schema() -> str:
    return f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    id            BIGSERIAL PRIMARY KEY,
    ts            TIMESTAMPTZ      NOT NULL DEFAULT now(),  -- horodatage (UTC)
    request_id    UUID             NOT NULL,  -- regroupe les lignes d'un même appel
    sk_id_curr    BIGINT,                     -- identifiant de la demande (jointure labels)
    batch         INTEGER,                    -- lot simulé
    model_version TEXT             NOT NULL,  -- version du modèle qui a répondu
    probability   DOUBLE PRECISION NOT NULL,  -- probabilité de défaut
    threshold     DOUBLE PRECISION NOT NULL,  -- seuil de la version servie
    decision      TEXT             NOT NULL,  -- accordé / refusé
    latency_ms    DOUBLE PRECISION NOT NULL,  -- durée de notation de l'appel
    features      JSONB            NOT NULL   -- les 21 features vues par le modèle
);
CREATE INDEX IF NOT EXISTS {TABLE}_batch_idx ON {TABLE} (batch, model_version);
CREATE INDEX IF NOT EXISTS {TABLE}_client_idx ON {TABLE} (sk_id_curr);
"""


_pool: ConnectionPool | None = None
_ready = False  # table créée ?


def _get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            settings.database_url,
            min_size=1,
            max_size=4,
            kwargs={"autocommit": True, "connect_timeout": 3},
            timeout=3,  # attente max d'une connexion : base absente -> échec rapide
            open=True,
        )
    return _pool


def init() -> bool:
    """Crée la table si besoin (idempotent). Renvoie False si la base est injoignable."""
    global _ready
    if not settings.journal_enabled:
        return False
    try:
        with _get_pool().connection() as conn:
            conn.execute(_schema())
        _ready = True
    except Exception as exc:
        logger.warning("Journal indisponible (%s) : nouvel essai au prochain appel", exc)
        _ready = False
    return _ready


def close() -> None:
    """Ferme le pool (arrêt de l'API, tests)."""
    global _pool, _ready
    if _pool is not None:
        _pool.close()
    _pool, _ready = None, False


def _clean(record: dict) -> dict:
    """NaN -> null : JSON (et donc Postgres) n'accepte pas NaN."""
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in record.items()}


def log_predictions(
    *,
    ids: Sequence[int | None],
    batches: Sequence[int | None],
    features: pd.DataFrame,
    proba: np.ndarray,
    decisions: Sequence[str],
    model_version: str,
    threshold: float,
    latency_ms: float,
) -> bool:
    """Écrit une ligne par demande. Renvoie True si le journal a été écrit, sans jamais lever."""
    if not settings.journal_enabled or (not _ready and not init()):
        return False
    request_id = uuid.uuid4()
    rows = zip(ids, batches, features.to_dict(orient="records"), proba, decisions, strict=True)
    sql = f"COPY {TABLE} ({', '.join(COLUMNS)}) FROM STDIN"
    try:
        with (
            _get_pool().connection() as conn,
            conn.cursor() as cur,
            cur.copy(sql) as copy,
        ):
            for i, b, f, p, d in rows:
                copy.write_row(
                    (request_id, i, b, model_version, float(p), threshold, d,
                     latency_ms, Jsonb(_clean(f)))
                )
        return True
    except Exception as exc:
        logger.warning("Écriture du journal impossible : %s", exc)
        return False


# ------------------------------------------------------------------------- lecture


def read_batch(batch: int) -> pd.DataFrame:
    """Prédictions journalisées d'un lot : une ligne par demande, features dépliées.

    Colonnes : ``SK_ID_CURR``, ``model_version``, ``probability``, ``threshold``, puis les
    21 features telles que le modèle les a vues. Si une demande a été notée plusieurs fois
    (lot rejoué), seule la dernière notation est gardée.
    """
    sql = f"""
        SELECT DISTINCT ON (sk_id_curr)
               sk_id_curr, model_version, probability, threshold, features
        FROM {TABLE}
        WHERE batch = %s
        ORDER BY sk_id_curr, id DESC
    """
    with _get_pool().connection() as conn:
        rows = conn.execute(sql, (batch,)).fetchall()
    if not rows:
        raise LookupError(f"aucune prédiction journalisée pour le lot {batch}")
    head = pd.DataFrame(
        [r[:4] for r in rows], columns=["SK_ID_CURR", "model_version", "probability", "threshold"]
    )
    features = pd.DataFrame([r[4] for r in rows], dtype="float64")
    return pd.concat([head, features], axis=1)


def reset() -> None:
    """Vide le journal (rejeu complet du scénario)."""
    if init():
        with _get_pool().connection() as conn:
            conn.execute(f"TRUNCATE {TABLE}")
