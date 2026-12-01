"""Référence de dérive du champion, versionnée avec DVC (étape 3).

La dérive d'un lot se mesure par rapport à des demandes que le **champion actuel** n'a pas vues
à l'entraînement, avec le score qu'il leur donne (``drift.drift_reference``). Elle change donc
à chaque changement de champion :

- modèle initial : les 20 % de la référence gardés pour la calibration ;
- après une promotion : le jeu de test commun (moitié du dernier lot labellisé), noté par le
  nouveau champion. Sans ce rafraîchissement, la boucle verrait encore une « dérive » que le
  nouveau modèle a déjà prise en compte.

Le fichier ``data/drift_reference.parquet`` est suivi par DVC (``dvc add``) : chaque version
est gardée dans le cache DVC et poussée sur le stockage distant. Son empreinte md5 est notée
sur la version du modèle (tag ``drift_reference_md5``) : on sait toujours quelle référence va
avec quel champion, et un retour arrière retrouve la bonne référence dans le cache.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from mlflow.entities.model_registry import ModelVersion

from mlops import registry
from mlops.config import ROOT, settings

logger = logging.getLogger("mlops.drift_reference")

TAG = "drift_reference_md5"
DVC_CACHE = ROOT / ".dvc" / "cache" / "files" / "md5"  # disposition du cache DVC 3


def file_md5(path: Path) -> str:
    """Empreinte md5 du fichier : la même que celle calculée par DVC."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def cache_path(md5: str) -> Path:
    return DVC_CACHE / md5[:2] / md5[2:]


def _dvc_track(path: Path) -> None:
    """``dvc add`` puis ``dvc push`` : la version entre dans le cache et sur le stockage distant.

    Best-effort : si DVC échoue, le fichier reste écrit et la boucle continue.
    """
    for args in (["add", str(path)], ["push", f"{path}.dvc"]):
        result = subprocess.run(
            [sys.executable, "-m", "dvc", *args], cwd=ROOT, capture_output=True, text=True
        )
        if result.returncode != 0:
            logger.warning("dvc %s a échoué : %s", args[0], result.stderr.strip()[-300:])
            return


def save(reference: pd.DataFrame, version: str | int) -> str:
    """Écrit la référence du champion ``version``, la versionne, et note son empreinte."""
    path = settings.paths.drift_reference
    path.parent.mkdir(parents=True, exist_ok=True)
    reference.to_parquet(path, index=False)
    md5 = file_md5(path)
    _dvc_track(path)
    registry.tag_version(version, {TAG: md5})
    return md5


def load(version: ModelVersion) -> pd.DataFrame:
    """Référence de dérive d'une version : le fichier courant, sinon le cache DVC."""
    md5 = version.tags.get(TAG)
    if md5 is None:
        raise LookupError(f"la version {version.version} n'a pas de référence de dérive")
    path = settings.paths.drift_reference
    if path.exists() and file_md5(path) == md5:
        return pd.read_parquet(path)
    if cache_path(md5).exists():
        return pd.read_parquet(cache_path(md5))
    raise LookupError(f"référence {md5} absente du cache DVC (essayer `uv run dvc pull`)")


def restore(version: ModelVersion) -> None:
    """Remet le fichier de la référence de ``version`` en place (après un retour arrière)."""
    path = settings.paths.drift_reference
    md5 = version.tags.get(TAG)
    if md5 is None or (path.exists() and file_md5(path) == md5):
        return
    source = cache_path(md5)
    if not source.exists():
        raise LookupError(f"référence {md5} absente du cache DVC (essayer `uv run dvc pull`)")
    path.unlink(missing_ok=True)  # le fichier suivi peut être un lien vers le cache
    shutil.copyfile(source, path)
    _dvc_track(path)
