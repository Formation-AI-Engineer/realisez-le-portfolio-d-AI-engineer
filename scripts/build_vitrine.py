"""Génère la vitrine du portfolio (palier 2) : le dashboard exécuté dans le navigateur.

Hugging Face réserve maintenant les Spaces Docker et Streamlit à l'offre payante (décision
D10). La vitrine devient donc une page statique du portfolio GitHub Pages : stlite
(Streamlit compilé pour le navigateur, via Pyodide) exécute ``dashboard/app.py`` tel quel,
sur les résultats exportés ``space/data/``. Aucun serveur, aucun coût.

Sortie : ``portfolio/docs/vitrine/`` (non versionnée, régénérée par le workflow Pages) ::

    index.html                          page stlite
    dashboard/{__init__,app,data}.py    code du dashboard, copié sans changement
    params.yaml                         seuils de la boucle
    data/<rejeu>/cycles.jsonl           métriques agrégées (liste blanche de l'export)

Usage ::

    python3 scripts/build_vitrine.py
    python3 -m http.server -d portfolio/docs/vitrine 8765   # aperçu sur http://localhost:8765
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deploy_space import build  # noqa: E402
from export_space import UnsafeExport  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "portfolio" / "docs" / "vitrine"
STLITE = "https://cdn.jsdelivr.net/npm/@stlite/browser@1.13.0/build"
# Paquets absents de Pyodide ou à figer ; pandas, numpy et pyyaml viennent de Pyodide.
REQUIREMENTS = ["plotly==5.24.1", "pyyaml"]

# Point d'entrée : règle l'environnement comme le Dockerfile du Space, puis lance le dashboard.
ENTRYPOINT = """\
import os
import runpy

os.environ["REPORTS_DIR"] = os.path.abspath("data")
os.environ["VITRINE"] = "1"
runpy.run_path("dashboard/app.py", run_name="__main__")
"""

PAGE = """\
<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Boucle MLOps — dashboard en ligne · Lamine CAMARA</title>
  <meta name="description" content="Dashboard de la boucle MLOps du Projet 15 (dérive,
    réentraînement, champion/challenger), exécuté dans le navigateur.">
  <link rel="stylesheet" href="{stlite}/stlite.css">
  <style>
    body {{ margin: 0; font-family: system-ui, sans-serif; }}
    #chargement {{ padding: 2rem 1rem; max-width: 40rem; line-height: 1.5; }}
  </style>
</head>
<body>
  <div id="root">
    <div id="chargement" role="status">
      <p><strong>Chargement du dashboard…</strong></p>
      <p>Python et Streamlit s'exécutent dans votre navigateur (stlite) : la première visite
      prend de 10 à 30 secondes, les suivantes sont plus rapides.</p>
      <p><a href="../projet-personnel/">Retour au portfolio</a></p>
      <noscript><p>Cette page a besoin de JavaScript.</p></noscript>
    </div>
  </div>
  <script type="module">
    import {{ mount }} from "{stlite}/stlite.js";
    mount({config}, document.getElementById("root"));
  </script>
</body>
</html>
"""


def generate(out: Path = OUT) -> list[str]:
    """Écrit la vitrine dans ``out`` et renvoie la liste des fichiers servis."""
    if out.exists():
        shutil.rmtree(out)
    files = build(out, docker=False)
    mounted = {"vitrine.py": ENTRYPOINT}
    mounted |= {f: {"url": f"./{f}"} for f in files}
    config = {"requirements": REQUIREMENTS, "entrypoint": "vitrine.py", "files": mounted}
    page = PAGE.format(stlite=STLITE, config=json.dumps(config, ensure_ascii=False, indent=2))
    (out / "index.html").write_text(page, encoding="utf-8")
    return ["index.html", *files]


def main() -> int:
    try:
        files = generate()
    except UnsafeExport as exc:
        print(f"Vitrine refusée : {exc}", file=sys.stderr)
        return 2
    print(f"Vitrine générée dans {OUT.relative_to(ROOT)} : {', '.join(files)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
