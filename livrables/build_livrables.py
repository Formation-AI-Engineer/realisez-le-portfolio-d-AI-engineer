"""Construit le livrable du dépôt OpenClassrooms et son zip.

    uv run --with playwright python livrables/build_livrables.py

Livrable n° 1 : ``CAMARA_Lamine_1_portfolio_102026.pdf``, une page avec les liens cliquables vers le
portfolio en ligne, le rapport de conduite de projet et le projet technique (le projet a démarré en
octobre 2026). Zip à déposer : ``Realisez_le_portfolio_d_AI_Engineer_CAMARA_Lamine.zip``.

Le PDF est imprimé par Chromium (Playwright) à partir de la page HTML ci-dessous.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
PDF = HERE / "CAMARA_Lamine_1_portfolio_102026.pdf"
ZIP = HERE / "Realisez_le_portfolio_d_AI_Engineer_CAMARA_Lamine.zip"

SITE = "https://formation-ai-engineer.github.io/realisez-le-portfolio-d-AI-engineer/"
REPO = "https://github.com/Formation-AI-Engineer/realisez-le-portfolio-d-AI-engineer"

LINKS = [
    ("Portfolio en ligne", SITE,
     "Profil, compétences et niveaux, 13 projets du parcours, projet personnel, carte mentale, "
     "réflexivité."),
    ("Rapport de conduite de projet data", SITE + "rapport/",
     "Besoins et contexte, audit de l'existant, solution technique, appui à la décision, contrôle "
     "des délais, des coûts et de la performance."),
    ("Projet technique (code source)", REPO,
     "Boucle MLOps fermée sur le scoring crédit : dérive, réentraînement, "
     "champion/challenger, MLflow Model Registry, DVC, API, dashboard, tests et CI."),
    ("Projet personnel, présenté dans le portfolio", SITE + "projet-personnel/",
     "Le besoin, le résultat chiffré, l'audit, la solution, les critères de succès "
     "et les limites."),
    ("Dashboard en ligne", SITE + "vitrine/",
     "Le dashboard de la boucle, exécuté dans le navigateur sur les résultats d'un rejeu "
     "(premier chargement de 10 à 30 s)."),
]

PAGE = """<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8">
<title>CAMARA Lamine — Portfolio d'AI Engineer</title>
<style>
  @page {{ size: A4; margin: 22mm 20mm; }}
  body {{ font-family: "DejaVu Sans", Arial, sans-serif; color: #1d1d1f;
         font-size: 11pt; line-height: 1.45; }}
  h1 {{ font-size: 20pt; margin: 0 0 2mm; color: #1f2a5c; }}
  .sous-titre {{ margin: 0 0 8mm; color: #555; }}
  .lien {{ border-left: 3px solid #3f51b5; padding: 1mm 0 1mm 5mm; margin: 0 0 6mm; }}
  .lien h2 {{ font-size: 12.5pt; margin: 0 0 1mm; }}
  .lien a {{ color: #1a4fd6; word-break: break-all; }}
  .lien p {{ margin: 1mm 0 0; color: #444; }}
  footer {{ margin-top: 12mm; font-size: 9.5pt; color: #666; }}
</style></head><body>
<h1>Lamine CAMARA — Portfolio d'AI Engineer</h1>
<p class="sous-titre">Projet 15 du parcours AI Engineer (OpenClassrooms) ·
« Réalisez le portfolio d'AI Engineer » · projet démarré en octobre 2026</p>
{liens}
<footer>Livrable n° 1 : CAMARA_Lamine_1_portfolio_102026.
Les liens ci-dessus sont cliquables.</footer>
</body></html>
"""


def html() -> str:
    blocs = "\n".join(
        f'<div class="lien"><h2>{titre}</h2><a href="{url}">{url}</a><p>{texte}</p></div>'
        for titre, url, texte in LINKS
    )
    return PAGE.format(liens=blocs)


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content(html())
        page.pdf(path=str(PDF), format="A4", print_background=True)
        browser.close()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(PDF, PDF.name)
    print(f"{PDF.name} ({PDF.stat().st_size // 1024} Ko) -> {ZIP.name}")


if __name__ == "__main__":
    main()
