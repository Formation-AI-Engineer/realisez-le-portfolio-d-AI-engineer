"""Recopie le rapport de conduite de projet dans le portfolio : docs/rapport.md.

Source unique : ``docs/rapport_conduite_projet15.md`` (à la racine du dépôt). Ce script adapte
seulement ce qui change d'un site à l'autre : les liens vers les fiches (qui ne sont pas publiées
dans le portfolio) deviennent des liens GitHub, et les images sont copiées dans ``assets/``.

Après une modification du rapport : ``python3 portfolio/sync_rapport.py``, puis commiter.
"""

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "docs" / "rapport_conduite_projet15.md"
TARGET = Path(__file__).parent / "docs" / "rapport.md"
ASSETS = Path(__file__).parent / "docs" / "assets"
REPO = "https://github.com/Formation-AI-Engineer/realisez-le-portfolio-d-AI-engineer/blob/main/docs/"

HEADER = (
    "<!-- Généré par portfolio/sync_rapport.py depuis docs/rapport_conduite_projet15.md : "
    "ne pas modifier ici. -->\n\n"
)


def convert(text: str) -> str:
    # Liens vers les autres fiches du dossier docs/ -> GitHub.
    text = re.sub(r"\]\(((?:fiche|rapport|etape)[\w-]*\.md(?:#[^)]*)?)\)", rf"]({REPO}\1)", text)
    # Images : docs/img/x.png -> assets/x.png (copiées à côté).
    for name in re.findall(r"\]\(img/([^)]+)\)", text):
        shutil.copy2(ROOT / "docs" / "img" / name, ASSETS / name)
    text = re.sub(r"\]\(img/([^)]+)\)", r"](assets/\1)", text)
    # Bloc d'en-tête (citation) -> encadré Material.
    lines = text.splitlines()
    title, rest = lines[0], lines[1:]
    quote = []
    while rest and (rest[0].startswith(">") or not rest[0].strip()) and not (
        quote and not rest[0].strip()
    ):
        if rest[0].startswith(">"):
            quote.append(rest[0].lstrip("> ").rstrip())
        rest = rest[1:]
    box = '!!! abstract "À propos de ce rapport"\n' + "\n".join(
        f"    {line}  " for line in quote
    )
    return "\n".join([title, "", box, *rest]) + "\n"


if __name__ == "__main__":
    TARGET.write_text(HEADER + convert(SOURCE.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"{TARGET.relative_to(ROOT)} mis à jour depuis {SOURCE.relative_to(ROOT)}")
