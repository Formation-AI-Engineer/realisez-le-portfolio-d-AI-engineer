"""Assemble et publie la vitrine Hugging Face (palier 2).

Le Space reçoit seulement : ``space/`` (README, Dockerfile, requirements.txt), le code du
dashboard, ``params.yaml`` et les résultats exportés ``space/data/`` (voir
``scripts/export_space.py``). Rien d'autre du dépôt : ni données, ni modèles, ni rapports.

Avant l'envoi, chaque ``cycles.jsonl`` repasse par la liste blanche de l'export.

Usage ::

    uv run python scripts/deploy_space.py --build /tmp/space    # assemble seulement
    HF_TOKEN=... uv run --with huggingface_hub python scripts/deploy_space.py

Le Space visé se règle avec ``HF_SPACE_ID`` (défaut : ``lcamara/boucle-mlops-scoring``).
Le jeton n'est jamais écrit dans un fichier : il vient de ``HF_TOKEN`` ou de
``huggingface-cli login``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_space import UnsafeExport, clean_record  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SPACE_ID = os.environ.get("HF_SPACE_ID", "lcamara/boucle-mlops-scoring")
SPACE_FILES = ["README.md", "Dockerfile", "requirements.txt"]
DASHBOARD_FILES = ["__init__.py", "app.py", "data.py"]


def build(dest: Path, docker: bool = True) -> list[str]:
    """Copie le contenu du Space dans ``dest`` et renvoie la liste des fichiers.

    Avec ``docker=False`` (vitrine du portfolio, ``scripts/build_vitrine.py``), seulement le
    dashboard, ``params.yaml`` et les exports, sans les fichiers propres au Space Docker.
    """
    data = ROOT / "space" / "data"
    exports = sorted(data.glob("*/cycles.jsonl"))
    if not exports:
        raise UnsafeExport("aucun rejeu exporté : lancer scripts/export_space.py")
    for path in exports:  # contrôle à nouveau ce qui part
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and clean_record(json.loads(line)) != json.loads(line):
                raise UnsafeExport(f"{path} : export à refaire")

    dest.mkdir(parents=True, exist_ok=True)
    for name in SPACE_FILES if docker else []:
        shutil.copy2(ROOT / "space" / name, dest / name)
    shutil.copy2(ROOT / "params.yaml", dest / "params.yaml")
    (dest / "dashboard").mkdir(exist_ok=True)
    for name in DASHBOARD_FILES:
        shutil.copy2(ROOT / "dashboard" / name, dest / "dashboard" / name)
    for path in exports:
        target = dest / "data" / path.parent.name / "cycles.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    return sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())


def upload(folder: Path) -> None:
    from huggingface_hub import HfApi  # seulement pour l'envoi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(SPACE_ID, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(repo_id=SPACE_ID, repo_type="space", folder_path=folder,
                      commit_message="Vitrine : dashboard et résultats exportés",
                      delete_patterns=["data/**", "dashboard/**"])
    print(f"Publié : https://huggingface.co/spaces/{SPACE_ID}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", type=Path, help="assembler dans ce dossier, sans publier")
    args = parser.parse_args(argv)
    try:
        if args.build:
            files = build(args.build)
            print("\n".join(files))
            return 0
        with tempfile.TemporaryDirectory() as tmp:
            files = build(Path(tmp))
            print(f"{len(files)} fichiers : {', '.join(files)}")
            upload(Path(tmp))
    except UnsafeExport as exc:
        print(f"Publication refusée : {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
