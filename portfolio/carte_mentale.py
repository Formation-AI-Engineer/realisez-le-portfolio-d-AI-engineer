"""Génère la carte mentale du portfolio : docs/assets/carte-mentale.svg.

Mise en page fixe (pas de placement automatique) : le nœud central au milieu,
les branches en deux colonnes de cartes, les liens dans l'espace vide du centre.
Aucun texte ne peut donc être chevauché par un autre texte ou par un lien.

Pour modifier la carte : éditer BRANCHES, puis `python3 portfolio/carte_mentale.py`.
"""

from pathlib import Path
from xml.sax.saxutils import escape

# (titre, couleur, [(élément, projets)]) — colonne gauche puis colonne droite
LEFT = [
    ("Socle de développeur", "#3f51b5", [
        ("15 ans full stack", ""),
        ("Java, PHP, Angular", ""),
        ("API, tests, CI/CD", ""),
        ("Grands comptes", ""),
    ]),
    ("Machine learning", "#00897b", [
        ("Régression", "P3"),
        ("Classification déséquilibrée", "P4 · P6"),
        ("Vision et semi-supervisé", "P2 · P10"),
        ("Apprentissage par renforcement", "P11"),
    ]),
    ("MLOps", "#e65100", [
        ("API et Docker", "P5 · P8"),
        ("Suivi d'expériences MLflow", "P6"),
        ("Monitoring et dérive", "P8"),
        ("Orchestration Airflow", "P12"),
        ("Boucle fermée", "P15"),
    ]),
]
RIGHT = [
    ("LLM et agents", "#8e24aa", [
        ("RAG", "P7"),
        ("Agent LangGraph", "P13"),
        ("Fine-tuning LoRA, DPO", "P14"),
    ]),
    ("Conduite de projet", "#1e88e5", [
        ("Cadrage et ROI", "P9"),
        ("Audit de l'existant", "P15"),
        ("Planning et coûts", ""),
        ("Présentation au COMEX", ""),
    ]),
    ("Soft skills", "#c2185b", [
        ("Rigueur", ""),
        ("Autonomie", ""),
        ("Pédagogie", ""),
        ("Esprit critique", ""),
    ]),
    ("Réflexivité", "#5d4037", [
        ("Mesurer sur un jeu indépendant", ""),
        ("Savoir dire non", ""),
        ("Réduire le périmètre pour tenir le délai", ""),
    ]),
]

W = 1300
CARD_W = 400
MARGIN = 30
HEADER_H = 40
ROW_H = 30
PAD = 12
GAP = 22
RX, RY = 120, 58  # demi-axes du nœud central
FONT = "Inter, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
TEXT = "#1f2937"


def card_height(items):
    return HEADER_H + PAD + len(items) * ROW_H + PAD // 2


def column_height(branches):
    return sum(card_height(b[2]) for b in branches) + GAP * (len(branches) - 1)


H = max(column_height(LEFT), column_height(RIGHT)) + 2 * MARGIN
CX, CY = W / 2, H / 2


def card(x, y, title, color, items):
    h = card_height(items)
    out = [
        f'<g><rect x="{x}" y="{y}" width="{CARD_W}" height="{h}" rx="12" '
        f'fill="#ffffff" stroke="{color}" stroke-width="2"/>',
        f'<path d="M{x},{y + 12} a12,12 0 0 1 12,-12 h{CARD_W - 24} a12,12 0 0 1 12,12 '
        f'v{HEADER_H - 12} h-{CARD_W} z" fill="{color}"/>',
        f'<text x="{x + 16}" y="{y + 26}" font-size="17" font-weight="700" '
        f'fill="#ffffff">{escape(title)}</text>',
    ]
    for i, (label, refs) in enumerate(items):
        ty = y + HEADER_H + PAD + i * ROW_H + 19
        out.append(f'<circle cx="{x + 20}" cy="{ty - 5}" r="3.5" fill="{color}"/>')
        out.append(f'<text x="{x + 32}" y="{ty}" font-size="15" fill="{TEXT}">'
                   f'{escape(label)}</text>')
        if refs:
            pw = 12 + 8 * len(refs)
            px = x + CARD_W - 14 - pw
            out.append(f'<rect x="{px}" y="{ty - 16}" width="{pw}" height="21" rx="10.5" '
                       f'fill="{color}" fill-opacity="0.12"/>')
            out.append(f'<text x="{px + pw / 2}" y="{ty - 1}" font-size="12.5" '
                       f'font-weight="600" text-anchor="middle" fill="{color}">'
                       f'{escape(refs)}</text>')
    out.append("</g>")
    return out, h


def column(branches, x, side):
    """Cartes d'une colonne, centrées verticalement, et leurs liens vers le centre."""
    y = (H - column_height(branches)) / 2
    shapes, links = [], []
    n = len(branches)
    for i, (title, color, items) in enumerate(branches):
        svg, h = card(x, y, title, color, items)
        shapes += svg
        # lien : d'un point du bord du nœud central (réparti en hauteur pour que les
        # liens ne partent pas tous du même endroit) au milieu de l'en-tête de la carte
        ex = x + CARD_W if side == "left" else x
        ey = y + HEADER_H / 2
        sy = CY + (i - (n - 1) / 2) * 22
        dx = RX * (1 - ((sy - CY) / RY) ** 2) ** 0.5
        sx = CX - dx if side == "left" else CX + dx
        mx = (sx + ex) / 2
        links.append(f'<path d="M{sx:.1f},{sy:.1f} C{mx:.1f},{sy:.1f} {mx:.1f},{ey} {ex},{ey}" '
                     f'fill="none" '
                     f'stroke="{color}" stroke-width="3" stroke-linecap="round"/>')
        y += h + GAP
    return shapes, links


def build():
    left_shapes, left_links = column(LEFT, MARGIN, "left")
    right_shapes, right_links = column(RIGHT, W - MARGIN - CARD_W, "right")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H:.0f}" '
        f'width="{W}" height="{H:.0f}" font-family="{FONT}" role="img" '
        f'aria-labelledby="titre desc">',
        '<title id="titre">Carte mentale — Lamine CAMARA, AI Engineer</title>',
        '<desc id="desc">Sept branches : socle de développeur, machine learning, MLOps, '
        'LLM et agents, conduite de projet, soft skills, réflexivité. '
        'Chaque élément renvoie aux projets du parcours (P2 à P15).</desc>',
        f'<rect width="{W}" height="{H:.0f}" rx="16" fill="#f8fafc"/>',
        *left_links, *right_links,          # liens d'abord : ils passent sous les cartes
        f'<ellipse cx="{CX}" cy="{CY}" rx="{RX}" ry="{RY}" fill="#1a237e"/>',
        f'<text x="{CX}" y="{CY - 4}" font-size="21" font-weight="700" fill="#ffffff" '
        f'text-anchor="middle">Lamine CAMARA</text>',
        f'<text x="{CX}" y="{CY + 22}" font-size="16" fill="#c5cae9" '
        f'text-anchor="middle">AI Engineer</text>',
        *left_shapes, *right_shapes,
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    out = Path(__file__).parent / "docs" / "assets" / "carte-mentale.svg"
    out.write_text(build(), encoding="utf-8")
    print(f"{out} ({W}×{H:.0f})")
