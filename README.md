# Boucle MLOps fermée — scoring crédit Prêt à Dépenser

Projet 15 du parcours **AI Engineer** (OpenClassrooms) — *« Réalisez le portfolio d'AI Engineer »*.

Le monitoring du Projet 8 détecte la dérive du modèle de scoring, mais ne réagit pas. Ce projet ferme la boucle :
la dérive et la baisse de performance déclenchent un **réentraînement**. Le nouveau modèle (challenger) est comparé
au modèle en place (champion). S'il fait mieux, il est **promu dans le MLflow Model Registry** et l'API le recharge
sans redéploiement. Les données sont versionnées avec **DVC**.

> Cadrage : [`docs/fiche_cadrage_projet15.md`](docs/fiche_cadrage_projet15.md)
> · Suivi : [`docs/fiche_taches_projet15.md`](docs/fiche_taches_projet15.md)
> · Étape 1 expliquée : [`docs/etape1_explication.md`](docs/etape1_explication.md)
> · Portfolio : <https://formation-ai-engineer.github.io/realisez-le-portfolio-d-AI-engineer/> (sources dans `portfolio/`)

## Architecture

```
lot k ──► API FastAPI (@champion) ──► journal Postgres (+ labels du lot k-1)
                ▲                              │
                │                              ▼
     rechargement à chaud           Evidently : dérive, AUC, coût métier
                │                              │
   MLflow Model Registry ◄── promotion ◄── réentraînement (challenger) si dérive et baisse
   (alias @champion)        si meilleur
```

## Structure du dépôt

```
.
├── docs/        # Fiche de cadrage, suivi des tâches, rapport de conduite de projet
├── mlops/       # Boucle MLOps : données et lots, dérive, entraînement, registre
├── app/         # API FastAPI qui sert le modèle @champion
├── dashboard/   # Dashboard Streamlit (versions, performance, dérive, décisions)
├── scripts/     # Scripts CLI (rejouer un lot ou tout le scénario)
├── tests/       # Tests unitaires
├── data/        # Référence et lots — versionnés par DVC, pas par Git
└── livrables/   # Fichiers nommés pour le dépôt OpenClassrooms
```

## Installation

Prérequis : **Python 3.10–3.12**, [`uv`](https://docs.astral.sh/uv/) et Docker.

```bash
uv sync --extra dev --extra monitoring --extra dashboard
cp .env.example .env.local
uv run pytest
```

## Données et scénario simulé

Les données Home Credit (Kaggle) restent privées : elles sont versionnées par **DVC**, jamais par Git.

```bash
# 1. Déposer application_train.csv dans data/raw/ (ou le récupérer : uv run dvc pull)
# 2. Construire la référence et les 8 lots (dérive injectée à partir du lot 3)
uv run dvc repro
```

| Fichier | Contenu |
|---|---|
| `data/reference.parquet` | 100 000 demandes labellisées : premier entraînement et référence de dérive |
| `data/batches/batch_XX.parquet` | Lot XX de 25 000 demandes, sans labels (ce que reçoit l'API) |
| `data/batches/labels_XX.parquet` | Labels du lot XX, disponibles seulement au lot suivant |

Les paramètres du scénario (tailles, graine, lot de début de dérive) sont dans `params.yaml`.
Le scénario de dérive et sa calibration sont décrits dans la
[fiche de suivi](docs/fiche_taches_projet15.md#étape-1--données-et-versionnage-semaine-1-6-h).

## Lancement

```bash
docker compose up -d --build   # MLflow, Postgres, API et dashboard
uv run python scripts/run_cycle.py --all        # rejoue tout le scénario de zéro (~5 min)
uv run python scripts/run_cycle.py --batch 4    # un seul cycle du rejeu en cours
uv run python scripts/run_cycle.py --rollback   # rend @champion à la version précédente
```

| Service | Adresse | Rôle |
|---|---|---|
| MLflow | <http://localhost:5000> | suivi des entraînements, Model Registry (alias `@champion`) |
| API | <http://localhost:8080/docs> | sert `@champion`, journalise chaque demande, rechargement à chaud |
| Dashboard | <http://localhost:8501> | versions, performance avec et sans boucle, dérive, décisions |
| Postgres | `localhost:5432` | journal des prédictions |

La boucle (`run_cycle.py`) tourne sur la machine : elle lit les données DVC, écrit les rapports
dans `reports/` (lus par le dashboard) et prévient l'API après une promotion. Le port du
dashboard se change avec `DASHBOARD_PORT` ; sans Docker, `--local` lance l'API dans le
processus et `uv run streamlit run dashboard/app.py` ouvre le dashboard.
