# Boucle MLOps fermée — scoring crédit Prêt à Dépenser

[![CI](https://github.com/Formation-AI-Engineer/realisez-le-portfolio-d-AI-engineer/actions/workflows/ci.yml/badge.svg)](https://github.com/Formation-AI-Engineer/realisez-le-portfolio-d-AI-engineer/actions/workflows/ci.yml)

Projet 15 du parcours **AI Engineer** (OpenClassrooms) — *« Réalisez le portfolio d'AI Engineer »*.

Le monitoring du Projet 8 détecte la dérive du modèle de scoring, mais ne réagit pas. Ce projet ferme la boucle :
la dérive et la baisse de performance déclenchent un **réentraînement**. Le nouveau modèle (challenger) est comparé
au modèle en place (champion) sur le même jeu de test. S'il fait mieux, il est **promu dans le MLflow Model
Registry** et l'API le recharge sans redéploiement. Les données sont versionnées avec **DVC**.

> Cadrage : [`docs/fiche_cadrage_projet15.md`](docs/fiche_cadrage_projet15.md)
> · Suivi et décisions : [`docs/fiche_taches_projet15.md`](docs/fiche_taches_projet15.md)
> · Étape 1 expliquée : [`docs/etape1_explication.md`](docs/etape1_explication.md)
> · Portfolio : <https://formation-ai-engineer.github.io/realisez-le-portfolio-d-AI-engineer/> (sources dans `portfolio/`)
> · **Dashboard en ligne** : <https://formation-ai-engineer.github.io/realisez-le-portfolio-d-AI-engineer/vitrine/>
> (exécuté dans le navigateur sur les résultats agrégés d'un rejeu, premier chargement de 10 à 30 s)

## Résultat

Scénario simulé : 8 lots hebdomadaires de 25 000 demandes. À partir du lot 3, le bureau de crédit change le calcul
de `EXT_SOURCE_2` et `EXT_SOURCE_3`, et les montants suivent l'inflation. Sans réaction, le modèle se dégrade de
lot en lot ; avec la boucle, il est réentraîné et remplacé quatre fois.

![Coût métier et AUC par lot, avec et sans la boucle](docs/img/boucle_avec_sans.png)

| Au lot 8 | Sans boucle (modèle initial) | Avec la boucle |
|---|---|---|
| Coût métier par demande (FN = 10, FP = 1) | 0,766 | **0,604** (−0,162) |
| AUC | 0,693 | **0,737** |

| Lot évalué | Dérive du score (KS) | Décision |
|---|---|---|
| 1–2 | non (p ≈ 0,5) | aucune action |
| 3 | oui (p ≈ 10⁻¹⁷³), coût +0,040 | réentraînement, challenger **promu** (coût 0,548 contre 0,562) |
| 4 | oui, coût +0,059 | réentraînement, challenger **promu** (0,507 contre 0,591) |
| 5 | oui, AUC −0,025, coût +0,084 | réentraînement, challenger **promu** (0,546 contre 0,580) |
| 6–7 | oui, mais performance dans la tolérance | aucune action : la dérive est sans conséquence |
| 8 | oui, coût +0,058 | réentraînement, challenger **promu** (0,561 contre 0,607) |

Le scénario est reproductible : trois rejeux complets (deux en local, un contre l'API conteneurisée) donnent les
mêmes décisions et les mêmes chiffres.

## Architecture

```
            lot k                                   labels du lot k−1 (arrivent un lot plus tard)
              │                                                │
              ▼                                                ▼
   API FastAPI (@champion) ──► journal Postgres ──► évaluation : AUC, coût métier, dérive (Evidently)
              ▲                                                │
              │ POST /admin/reload                             ▼
              │                                    règle de déclenchement
   MLflow Model Registry ◄── promotion si meilleur ◄── challenger réentraîné
   (alias @champion)          sinon refus tracé          (référence + lots récents, données DVC)
              │
              └──► dashboard Streamlit (versions, performance avec et sans boucle, dérive, décisions)
```

## Règles de décision

Seuils dans `params.yaml` (section `loop`), calibrés sur les lots 1 et 2 sans dérive
([décision D6](docs/fiche_taches_projet15.md)) : 95e centile de 1 000 lots tirés par bootstrap.

- **Réentraîner** si la dérive du score prédit est significative (test KS, p < 0,05) **et** la performance s'est
  dégradée par rapport à la base du champion : baisse d'AUC > 0,013 **ou** hausse du coût > 0,035.
- **Promouvoir** le challenger si, sur le même jeu de test (la moitié du dernier lot labellisé, jamais vue à
  l'entraînement) et chacun à son propre seuil : son coût est plus bas **et** son AUC ≥ celle du champion − 0,005.
  Sinon, refus tracé dans le registre.
- **Retour arrière** : `@champion` revient à la version remplacée, sans réentraîner ni redéployer ; la référence de
  dérive suit (cache DVC).

Chaque décision est traçable : tags de la version dans le registre (`decision`, `decision_reason`,
`compared_with`), métriques des deux modèles sur le jeu de test, empreintes DVC des données d'entraînement, run
MLflow de suivi par cycle et ligne de `reports/<rejeu>/cycles.jsonl`.

## Lancement

Prérequis : **Python 3.10–3.12**, [`uv`](https://docs.astral.sh/uv/) et Docker.

```bash
uv sync --extra dev --extra monitoring --extra dashboard
cp .env.example .env.local
uv run dvc pull                  # données (stockage DVC privé), ou déposer application_train.csv dans data/raw/
uv run dvc repro                 # référence + 8 lots (dérive injectée à partir du lot 3)

docker compose up -d --build     # MLflow, Postgres, API et dashboard
uv run python scripts/run_cycle.py --all        # rejoue tout le scénario de zéro (~3 à 5 min)
```

| Service | Adresse | Rôle |
|---|---|---|
| MLflow | <http://localhost:5000> | suivi des entraînements, Model Registry (alias `@champion`) |
| API | <http://localhost:8080/docs> | sert `@champion`, journalise chaque demande, rechargement à chaud |
| Dashboard | <http://localhost:8501> | versions, performance avec et sans boucle, dérive, décisions |
| Postgres | `localhost:5432` | journal des prédictions |

Autres commandes :

```bash
uv run python scripts/run_cycle.py --batch 4    # un seul cycle du rejeu en cours
uv run python scripts/run_cycle.py --rollback   # rend @champion à la version précédente
uv run python scripts/run_cycle.py --all --local   # sans Docker pour l'API (API dans le processus)
uv run streamlit run dashboard/app.py           # dashboard sans Docker
docker compose down                             # arrêt (volumes conservés)
```

La boucle (`run_cycle.py`) tourne sur la machine : elle lit les données DVC, écrit les rapports dans `reports/`
(lus par le dashboard) et prévient l'API après une promotion. Le port du dashboard se change avec
`DASHBOARD_PORT`. Toutes les adresses passent par l'environnement (`.env.example`) : passer en ligne ne demande
que de changer ces variables.

### Un cycle, pas à pas

Au lot k (une « semaine ») :

1. **Évaluer le lot k − 1** : ses prédictions sont relues dans le journal Postgres et jointes aux labels qui
   viennent d'arriver. AUC et coût au seuil de la version qui a servi, dérive par rapport à **sa** référence,
   rapport Evidently HTML. Le même lot est aussi noté par le modèle initial (comparaison « sans boucle »).
2. **Décider** avec la règle de déclenchement.
3. Si besoin, **réentraîner** le challenger, le **comparer** au champion, le **promouvoir ou le refuser**, puis
   demander à l'API de recharger `@champion`.
4. **Servir le lot k** : ses demandes sont envoyées à l'API (`POST /predict/batch`), notées et journalisées.

## API

| Route | Rôle |
|---|---|
| `POST /predict` | une demande → probabilité de défaut, décision, version du modèle |
| `POST /predict/batch` | un lot de demandes (rejeu du scénario) |
| `GET /model/info` | version servie, seuil, version des données |
| `POST /admin/reload` | recharge `@champion` sans coupure (jeton `X-Admin-Token` si `ADMIN_TOKEN` est défini) |
| `GET /health` | état de l'API et version servie |

## Données

Les données Home Credit (Kaggle) restent privées : elles sont versionnées par **DVC**, jamais par Git.

| Fichier | Contenu |
|---|---|
| `data/reference.parquet` | 100 000 demandes labellisées : premier entraînement et référence de dérive |
| `data/batches/batch_XX.parquet` | Lot XX de 25 000 demandes, sans labels (ce que reçoit l'API) |
| `data/batches/labels_XX.parquet` | Labels du lot XX, disponibles seulement au lot suivant |
| `data/drift_reference.parquet` | Référence de dérive du champion actuel, versionnée à chaque promotion |

Les paramètres du scénario (tailles, graine, lot de début de dérive) sont dans `params.yaml`. Le scénario de
dérive et sa calibration sont décrits dans la
[fiche de suivi](docs/fiche_taches_projet15.md#étape-1--données-et-versionnage-semaine-1-6-h).

## Tests et CI

```bash
docker compose up -d db    # Postgres, pour les tests d'intégration du journal et du rejeu
uv run ruff check . && uv run pytest
```

72 tests : préparation des données et dérive injectée, règles de déclenchement et de promotion (y compris les cas
limites aux seuils), promotion, refus et retours arrière successifs, API qui sert l'alias et non la dernière
version, rechargement à chaud, rejeu complet sur un petit scénario, dashboard. La CI GitHub Actions lance ruff et
pytest avec un vrai Postgres, et construit les deux images Docker.

## Vitrine en ligne (palier 2)

Le même dashboard est publié dans le portfolio, sans serveur : stlite (Streamlit compilé pour le navigateur) exécute
`dashboard/app.py` sur un rejeu exporté. Seules des métriques agrégées par lot sont publiées ; les rapports
Evidently, qui contiennent des valeurs individuelles de clients, restent en local.

```bash
uv run python scripts/export_space.py            # exporte le dernier rejeu (liste blanche) dans space/data/
python3 scripts/build_vitrine.py                 # génère portfolio/docs/vitrine/ (fait aussi par le workflow Pages)
python3 -m http.server -d portfolio/docs/vitrine 8765   # aperçu sur http://localhost:8765
```

Commiter `space/data/` publie le nouveau rejeu au prochain déploiement du portfolio. `space/` contient aussi un Space
Hugging Face Docker prêt (`scripts/deploy_space.py`), non publié : ces Spaces sont devenus payants.

## Structure du dépôt

```
.
├── mlops/       # Boucle : données et lots, dérive, entraînement, réentraînement, promotion, registre, cycle
├── app/         # API FastAPI qui sert le modèle @champion, journal Postgres
├── dashboard/   # Dashboard Streamlit (lit reports/<rejeu>/cycles.jsonl)
├── scripts/     # run_cycle.py (rejeu), calibration de la dérive et des seuils, export et vitrine en ligne
├── space/       # Vitrine : résultats exportés (data/) et Space Hugging Face Docker
├── tests/       # Tests pytest
├── docs/        # Fiche de cadrage, suivi des tâches et décisions, rapport de conduite de projet
├── portfolio/   # Portfolio MkDocs, publié sur GitHub Pages
├── data/        # Référence et lots — versionnés par DVC, pas par Git
├── Dockerfile   # Images api et dashboard
└── docker-compose.yml
```

## Limites

- **Scénario simulé** : la dérive est injectée dans les données Home Credit ; le délai des labels (un lot) est
  idéalisé. En production, les défauts de paiement se constatent des mois plus tard.
- **21 features** issues de `application_train` seulement (le modèle du Projet 8 en utilisait 804, dont des tables
  jointes) : le modèle initial est donc nouveau, et l'AUC plus basse qu'au Projet 8.
- **Cycle orchestré par un script**, pas par un ordonnanceur : suffisant pour rejouer le scénario, à confier à un
  ordonnanceur (Airflow, GitHub Actions) en production.
- **Seuils calibrés sur deux lots** : au lot 3, le déclenchement se fait avec une marge faible (coût +0,040 pour un
  seuil de 0,035) et le gain du challenger y est faible aussi.
