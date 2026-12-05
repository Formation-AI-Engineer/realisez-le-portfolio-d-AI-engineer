# Étapes 2, 3 et 4 — déroulé de la démo pour la session de mentorat

> 03/12/2026 · Lamine CAMARA · support pour la session de mentorat
> Détail des tâches et des décisions : [fiche de suivi](fiche_taches_projet15.md) · Résultats : [README](../README.md)

**Principe :** pour chaque partie, j'ouvre **un fichier**, je montre **la fonction principale** (quelques lignes),
puis je montre **l'écran** où l'on voit le résultat. Dix séquences, environ 15 min.

| # | Étape | Fichier ouvert | Écran montré | Durée |
|---|---|---|---|---|
| 1 | 2 | `docker-compose.yml` | Docker Desktop / `docker compose ps` | 1 min |
| 2 | 2 | `mlops/training.py` | MLflow : modèle `credit-scoring`, alias `@champion` | 1 min 30 |
| 3 | 2 | `app/model_service.py` + `app/main.py` | API : Swagger `/docs` | 2 min |
| 4 | 2 | `app/journal.py` | Postgres : table `predictions` | 1 min |
| 5 | 3 | `scripts/run_cycle.py` + `mlops/cycle.py` | Terminal : rejeu en cours | 2 min |
| 6 | 3 | `mlops/retraining.py` | Rapport Evidently d'un lot | 2 min |
| 7 | 3 | `mlops/promotion.py` | MLflow : tags de décision d'une version | 2 min |
| 8 | 3 | `params.yaml` | (pas d'écran : tableau de calibration ci-dessous) | 1 min |
| 9 | 4 | `dashboard/app.py` | Dashboard Streamlit | 2 min |
| 10 | 4 | `mlops/metrics.py` + `tests/test_retraining.py` | Terminal : `pytest` / CI GitHub | 1 min |

---

## Avant la session (15 min avant)

```bash
docker compose up -d --build                     # MLflow, Postgres, API, dashboard
docker compose ps                                # les 4 services « healthy »
curl -s localhost:8080/model/info                # l'API répond et donne la version servie
```

MLflow peut mettre **jusqu'à 5 à 6 min** à démarrer (beaucoup de runs enregistrés). L'API attend qu'il soit prêt.
Si `docker compose up` affiche `dependency mlflow failed to start`, relancer simplement `docker compose up -d` :
MLflow est en général prêt entre-temps et l'API démarre.

Onglets du navigateur à ouvrir à l'avance :

- MLflow : <http://localhost:5000>, basculer en haut à gauche de **GenAI** à **Model training**, puis *Model registry* →
  `credit-scoring` (les tags sont ceux des **versions du modèle**, pas des expériences de l'accueil)
- API : <http://localhost:8080/docs>
- Dashboard : <http://localhost:8501>
- Un rapport Evidently : `reports/rejeu-20261202-123526/drift_lot_05.html`
- La CI : onglet *Actions* du dépôt GitHub

Dans l'éditeur, ouvrir les fichiers des séquences dans l'ordre (un onglet par fichier), plus `mlops/data.py`
en dernier onglet pour la question sur l'injection de la dérive (section « En réserve »).

**Secours :** si un service ne démarre pas, le dashboard fonctionne aussi sans Docker
(`uv run streamlit run dashboard/app.py`) sur les rejeux déjà enregistrés dans `reports/`, et la capture
`docs/img/boucle_avec_sans.png` résume le résultat.

---

# Étape 2 — Registre MLflow et API (≈ 5 min)

**Phrase d'introduction :** « Au Projet 8, le modèle était un fichier `.joblib` figé dans l'API. Ici, il devient
une version dans un registre, et l'API sert toujours celle qui porte l'alias `@champion`. »

## Séquence 1 — L'infrastructure

📂 **`docker-compose.yml`** (survoler les 4 services)

- `db` (Postgres) : le journal des prédictions.
- `mlflow` (l. 36–57) : suivi des entraînements + **Model Registry**. Même version que le client (3.18.0).
- `api` (l. 60–76) : notez les variables `MLFLOW_TRACKING_URI`, `DATABASE_URL`. **Aucune adresse dans le code** :
  tout passe par l'environnement (`mlops/config.py`), ce qui prépare la mise en ligne.
- `dashboard` : lit `./reports` en lecture seule.

🖥 **Écran :** `docker compose ps` → les 4 conteneurs `p15-*` en état *healthy*.

## Séquence 2 — Le modèle initial dans le registre

📂 **`mlops/training.py`**, fonction `train_initial()` (l. 154)

```python
trained = train(train_df, calib_df)              # LightGBM + seuil métier choisi sur 20 %
version = log_and_register(trained, ...)         # run MLflow + nouvelle version du modèle
drift_reference.save(...)                        # référence de dérive (voir étape 3)
registry.set_champion(version, reason="modèle initial (référence)")
```

- `log_and_register()` (l. 107) : chaque version porte **son seuil**, **l'empreinte DVC de ses données**, sa
  performance de base et le commit Git. On sait toujours sur quoi un modèle a été entraîné.
- Enregistrer une version et la promouvoir sont **deux actions séparées** : c'est ce qui permettra le
  champion/challenger.

🖥 **Écran MLflow** → bouton **Model training** (en haut à gauche) → *Model registry* → `credit-scoring` : la liste des versions, l'alias **`@champion`** sur l'une
d'elles. Cliquer sur une version → onglet *Tags* : `threshold`, `data_version`, `baseline_auc`, `baseline_cost`.

> Modèle initial : AUC 0,759, coût 0,518, seuil 0,47.

## Séquence 3 — L'API qui suit l'alias

📂 **`app/model_service.py`**, méthode `refresh()` (l. 47)

- Lit la version qui porte `@champion` ; si elle n'a pas changé, ne fait rien.
- Charge la nouvelle version **entièrement**, puis remplace l'ancienne en une seule affectation : une requête en
  cours garde son modèle, la suivante prend le nouveau. **Pas de coupure, pas de redémarrage.**

📂 **`app/main.py`** : `_score()` (l. 85) puis `reload_model()` (l. 166)

- `_score()` : note les demandes avec le modèle servi, décide au **seuil de la version servie**, journalise.
- `POST /admin/reload` : appelé par la boucle après une promotion, protégé par un jeton (`X-Admin-Token`).

🖥 **Écran Swagger** <http://localhost:8080/docs>

1. `GET /model/info` → *Try it out* : version servie, seuil, version des données, heure de chargement.
2. `POST /predict` avec l'exemple pré-rempli → probabilité, décision, `model_version`.
3. `POST /admin/reload` → `reloaded: false` (le champion n'a pas changé).

## Séquence 4 — Le journal des prédictions

📂 **`app/journal.py`**, fonction `log_predictions()` (l. 115)

- Une ligne par demande, avec **la version du modèle qui a répondu**. C'est indispensable à l'étape 3 : on évalue
  le modèle qui a réellement servi le lot.
- Écriture par `COPY` (rapide : 25 000 demandes en 4 à 8 s) et *best-effort* : si Postgres tombe, l'API continue de
  répondre.

🖥 **Écran Postgres :**

```bash
docker exec -it p15-postgres psql -U scoring -c \
  "SELECT batch, model_version, count(*) FROM predictions GROUP BY 1, 2 ORDER BY 1;"
```

→ chaque lot et la version qui l'a servi : on voit déjà les changements de version d'un lot à l'autre.

> **À retenir (étape 2) :** changer de modèle, c'est déplacer une étiquette dans le registre, pas redéployer.

---

# Étape 3 — Boucle de réentraînement (≈ 7 min)

**Phrase d'introduction :** « Au Projet 8, le monitoring détectait la dérive mais personne ne réagissait. Ici,
la boucle mesure, décide et agit seule, et chaque décision est tracée. »

## Séquence 5 — Le cycle, vu d'en haut (et lancement du rejeu)

📂 **`scripts/run_cycle.py`**, fonction `main()` (l. 60) : trois modes, `--all` (tout le scénario),
`--batch k` (un cycle), `--rollback` (retour arrière).

📂 **`mlops/cycle.py`**, fonction `run_cycle()` (l. 219) : **c'est le cœur, à montrer en entier.**

```
1. evaluate_batch(k − 1)        → journal Postgres + labels arrivés : AUC, coût, dérive
2. should_retrain(...)  (l. 242) → règle de déclenchement
3. if trigger.retrain:  (l. 249) → train_challenger → decide → apply → reload_api
4. score_batch(client, k) (l. 261) → le lot k est envoyé à l'API
5. cycles.jsonl           (l. 268) → une ligne par cycle, lue par le dashboard
```

- Les labels arrivent **un lot plus tard** : au lot k, on évalue le lot k − 1.
- `counterfactual_performance()` : le lot est aussi noté par le modèle initial, pour comparer « avec / sans
  boucle ».

🖥 **Terminal — lancer le rejeu maintenant** (il tourne ≈ 3 min pendant les séquences 6 à 8) :

```bash
uv run python scripts/run_cycle.py --all
```

Chaque ligne affichée = un cycle : lot évalué, AUC, coût, p-value du KS, décision. On y reviendra à la fin.

## Séquence 6 — Quand réentraîner ?

📂 **`mlops/retraining.py`**, fonction `should_retrain()` (l. 48)

```python
retrain = drift.score_drift and bool(degraded)
```

- **Dérive du score** (test KS, p < 0,05) **et** (baisse d'AUC > 0,013 **ou** hausse du coût > 0,035).
- Pourquoi les deux : avec 25 000 lignes, le KS est hypersensible ; la dérive seule déclencherait à chaque lot.
- La raison est écrite en clair (`reason`), elle remonte jusqu'au dashboard.

📂 Même fichier, `challenger_data()` (l. 98) — **décision D4** : le dernier lot labellisé est coupé en deux. Une
moitié devient le **jeu de test commun**, jamais vu à l'entraînement ; l'autre moitié et le lot précédent
s'ajoutent à la référence.

🖥 **Écran : rapport Evidently** `drift_lot_05.html` → la dérive du score et de `EXT_SOURCE_2/3` (le scénario :
le bureau de crédit change sa méthode), les montants (inflation), mais jamais les ratios (témoin).

## Séquence 7 — Promouvoir ou refuser

📂 **`mlops/promotion.py`**, fonction `compare()` (l. 49) puis `apply()` (l. 89)

- **Règle :** coût du challenger < coût du champion **et** AUC ≥ AUC du champion − 0,005, chacun à son seuil,
  sur le même jeu de test.
- `apply()` écrit **toujours** la décision (tags `decision`, `decision_reason`, `compared_with`), puis, si
  promu : nouvelle référence de dérive versionnée par DVC, **puis** déplacement de l'alias.
- `rollback()` (l. 144) : rend `@champion` à la version remplacée. Rien n'est réentraîné, seul l'alias bouge.

🖥 **Écran MLflow** → **Model training** → *Model registry* → `credit-scoring` → une version challenger promue → *Tags* :
`decision = promu`, `decision_reason = coût en baisse de …`, `compared_with = <version remplacée>`.
Puis *Experiments* → le rejeu en cours : un run `challenger-lot-XX` et un run de suivi `cycle-lot-XX` par cycle.

## Séquence 8 — D'où viennent les seuils ?

📂 **`params.yaml`**, section `loop`

- `max_auc_drop: 0.013`, `max_cost_increase: 0.035` : pas choisis au jugé. **Décision D6** : 95e centile de
  1 000 lots tirés par *bootstrap* sur les lots 1–2 (sans dérive), avec `scripts/calibrate_trigger.py`.
- Une alerte au-delà a moins de 5 % de chances d'être due au seul hasard d'un lot.

| Écart (lots 1–2, sans dérive) | moyenne | 95e centile → seuil |
|---|---|---|
| baisse d'AUC | +0,003 | **0,013** |
| hausse du coût | +0,019 | **0,035** |

🖥 **Retour au terminal :** le rejeu doit être terminé. Lire le résultat :

| Lot évalué | Dérive | Écart à la base | Décision |
|---|---|---|---|
| 1–2 | non | — | rien |
| 3 | oui | coût +0,040 | **promu** (0,548 contre 0,562) |
| 4 | oui | coût +0,059 | **promu** (0,507 contre 0,591) |
| 5 | oui | AUC −0,025, coût +0,084 | **promu** (0,546 contre 0,580) |
| 6–7 | oui | dans la tolérance | **rien** : dérive sans conséquence |
| 8 | oui | coût +0,058 | **promu** (0,561 contre 0,607) |

> **À retenir (étape 3) :** la boucle ne réagit pas à la dérive mais à ses **conséquences** (lots 6–7). Elle ne
> promeut que ce qui est meilleur sur un jeu de test commun, et chaque décision est tracée et réversible.

---

# Étape 4 — Dashboard, Docker, tests (≈ 3 min)

## Séquence 9 — Le dashboard

📂 **`dashboard/app.py`** : montrer le haut du fichier (l. 1–10, la docstring) et les indicateurs (l. 93–109).

- **Décision D7 :** une seule source, `reports/<rejeu>/cycles.jsonl`, sans appel à MLflow ni à Postgres. Le même
  dashboard pourra lire des résultats exportés (palier 2, Hugging Face).
- Le coût au dernier lot est comparé au modèle initial jamais remplacé (`delta`, l. 104).

🖥 **Écran dashboard** <http://localhost:8501>, choisir le rejeu qui vient de tourner dans la barre latérale, puis
descendre la page :

1. **Indicateurs** : version en service, réentraînements, promotions/refus, coût final contre modèle initial.
2. **Versions en service** : la frise des versions par lot.
3. **Performance par lot** : avec la boucle / sans la boucle / seuil. **Au lot 8 : coût 0,604 contre 0,766
   (−21 %), AUC 0,737 contre 0,693.**
4. **Dérive des données** : KS du score et carte de chaleur lot × feature.
5. **Champion contre challenger** à chaque réentraînement.
6. **Journal des décisions** (export CSV) et **rapport Evidently** intégré.

Mentionner : palette vérifiée pour le daltonisme, valeurs écrites sur les barres.

## Séquence 10 — Les tests ont trouvé un vrai bug

📂 **`mlops/metrics.py`**, fonction `exceeds()` (l. 20)

```python
EPS = 1e-9
def exceeds(value, limit):
    return value - limit > EPS
```

- En virgule flottante, `0.760 − 0.747 = 0.013000000000000012`. Une baisse **égale** au seuil déclenchait un
  réentraînement, alors que la règle dit « au-delà ».

📂 **`tests/test_retraining.py`**, `test_trigger_thresholds_are_strict()` (l. 40) : le test des cas limites qui
l'a révélé (écart exactement égal au seuil → pas de réentraînement).

🖥 **Écran :** `uv run pytest -q` → **72 tests verts** (ou l'onglet *Actions* de GitHub : ruff, pytest avec
Postgres, construction des deux images Docker).

> **À retenir (étape 4) :** le dashboard rend la boucle lisible pour un décideur, Docker la rend reproductible, et
> les tests ont prouvé leur utilité.

---

## En réserve — Comment la dérive est-elle injectée ?

À sortir si le mentor pose la question (souvent au moment du rapport Evidently, séquence 6). C'est le travail de
l'étape 1, mais toute la boucle en dépend.

**En bref :** il n'y a pas d'écran pour injecter la dérive. Elle est **écrite dans le code** et **déjà présente dans
les fichiers** des 8 lots, fabriqués tous en même temps et à l'avance. Ensuite, la boucle les envoie à l'API **un par
un**, comme 8 semaines qui se suivent.

### Temps 1 — Fabrication des lots (une fois, `uv run dvc repro`)

📂 **`mlops/data.py`**, fonction `build_scenario()` (l. 145)

1. Mélange des 307 511 demandes de `application_train.csv` (graine 42 : toujours le même mélange).
2. Les 100 000 premières lignes forment la **référence**, sans dérive.
3. La suite est découpée en **8 lots de 25 000** ; chaque lot reçoit sa dose de dérive :
   `inject_drift(chunk, drift_intensity(k))` (l. 161).
4. Écriture de `data/batches/batch_XX.parquet` (demandes, ce que reçoit l'API) et `labels_XX.parquet` (réponses,
   à part).

📂 Même fichier, `inject_drift()` (l. 122)

```python
exponent = 1.0 + 2.0 * intensity
for col in DRIFTED_SCORES:            # EXT_SOURCE_2, EXT_SOURCE_3
    df[col] = df[col] ** exponent     # le bureau de crédit change sa méthode de calcul
for col in AMOUNT_COLS:               # AMT_*
    df[col] = df[col] * (1.0 + 0.15 * intensity)   # inflation, jusqu'à +15 %
```

- La transformation de `EXT_SOURCE_2/3` est **monotone** : l'information est toujours là, seul le modèle en place
  ne sait plus la lire (les scores baissent, il voit les clients comme plus risqués). Un réentraînement peut donc
  la récupérer.
- Les **ratios** (`CREDIT_TERM`, etc.) ne bougent pas, puisque montants et revenus gonflent ensemble : ce sont des
  témoins, des features qui ne dérivent jamais.
- Les **labels ne sont jamais modifiés**.

📂 Même fichier, `drift_intensity()` (l. 113) : une **seule dérive qui s'aggrave** à partir du lot 3.

| Lot | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Intensité | 0 | 0 | 0,17 | 0,33 | 0,50 | 0,67 | 0,83 | 1 |
| Puissance sur `EXT_SOURCE_2/3` | — | — | 1,33 | 1,67 | 2 | 2,33 | 2,67 | 3 |
| Inflation des montants | — | — | +2,5 % | +5 % | +7,5 % | +10 % | +12,5 % | +15 % |

### Temps 2 — Rejeu, un lot à la fois (`run_cycle.py --all`)

📂 **`mlops/cycle.py`**, `run_all()` (l. 283) : les cycles 1 à 9 s'enchaînent **l'un après l'autre**, jamais en
parallèle. Au cycle k, la boucle évalue le lot k − 1, décide, puis envoie le lot k à l'API.

📂 **`mlops/data.py`**, `load_labels()` (l. 190) : lire les labels d'un lot avant le cycle suivant lève une
erreur. Le retard des labels est garanti par le code, pas seulement par convention.

### État actuel

Le scénario a déjà été joué **quatre fois en entier** (dossiers de `reports/`, expériences
`credit-scoring-rejeu-…` dans MLflow). Chaque rejeu produit 5 versions : le modèle initial et 4 promotions
(dernier rejeu : v17 initiale, v18 à v21 promues, v21 = `@champion`). Relancer `--all` crée un rejeu de plus,
repart d'un journal vide et d'un nouveau modèle initial, sans toucher aux anciens.

### Pour changer la dérive

- Lot de début, nombre et taille des lots : `params.yaml`, section `scenario`, puis `uv run dvc repro` (DVC voit
  que les paramètres ont changé et reconstruit les lots).
- Force de la dérive (le `2` de la puissance, le `0,15` de l'inflation) : dans `inject_drift()`. Calibrée avec
  `scripts/calibrate_drift.py` (décision D2) : aucune fausse alerte aux lots 1–2, dérive détectée dès le lot 3, et
  sans boucle le modèle initial perd 0,06 d'AUC et 43 % de coût en plus au lot 8.

🖥 **Écran :** le rapport Evidently `drift_lot_05.html` : `EXT_SOURCE_2/3` et les montants dérivent, les ratios
non. Ce que l'on a injecté est bien ce que l'on détecte.

---

## En réserve — Simulation et passage en production

Trois questions probables, qui s'enchaînent souvent. Fil conducteur : **les règles, le registre, l'API et le
journal sont réels ; l'arrivée des données (lots et labels) est simulée.**

### « Un lot par semaine : qu'est-ce qui lance un cycle chaque semaine ? »

**Rien d'automatique.** La « semaine » est une image du scénario : un lot = une semaine de demandes.
`run_cycle.py --all` enchaîne les 9 cycles en 3 à 5 min, sans attente ; `--batch k` joue un cycle à la main. Il
n'y a ni planificateur (cron, Airflow) ni workflow programmé.

- Choix du cadrage : orchestration **par script**, Airflow étant déjà démontré au Projet 12 (limite écrite dans le
  README).
- En production, un ordonnanceur (Airflow, GitHub Actions planifié) lancerait un cycle par semaine. Le code du cycle
  ne change pas, seul le déclenchement change.
- Le palier 3 prévoyait un workflow GitHub Actions, mais à bouton manuel ; il n'a pas été fait, faute de temps.

> « Le rejeu compresse 9 semaines en quelques minutes pour la démonstration. En production, un ordonnanceur
> lancerait un cycle par semaine. »

*Au passage :* 8 lots, mais 9 cycles. Le cycle k évalue le lot k − 1 et sert le lot k ; le cycle 9 évalue le lot 8
(ses labels arrivent la « semaine 9 ») et ne sert rien. Les tags « lot 4, 5, 6, 9 » des versions promues sont des
numéros de **cycle**, qui correspondent aux évaluations des lots 3, 4, 5 et 8.

### « Les lots sont-ils construits à partir des demandes reçues par l'API ? »

**Non, mais l'évaluation l'est déjà.** Les lots sont les 8 fichiers `batch_XX.parquet` préparés à l'avance, que le
script envoie à l'API (`score_batch()`, `mlops/cycle.py:127`).

- **Déjà réel :** pour évaluer un lot, la boucle relit **le journal Postgres**, c'est-à-dire ce que l'API a reçu
  et répondu (`evaluate_batch()`, `mlops/cycle.py:154`). Performance et dérive portent sur ce que le modèle a
  réellement vu.
- **Encore simulé :**
  - le numéro de lot est fourni par l'appelant (champ `batch`, `app/schemas.py:45`) et le journal est lu par
    numéro (`read_batch()`, `app/journal.py:152`). En production, on découperait par date, sur l'horodatage `ts`
    que le journal enregistre déjà ;
  - les labels viennent de fichiers (`labels_XX.parquet`). En production, ils viendraient du recouvrement, raccordés
    par `sk_id_curr` comme aujourd'hui ;
  - le réentraînement lit les fichiers (`challenger_data()`, `mlops/retraining.py:98`), pas le journal.

### « Si une vraie demande dérive, le modèle se corrige-t-il ? »

**Non, en l'état.** Une demande envoyée directement à l'API (Swagger, `POST /predict`) est notée et journalisée,
mais avec un lot vide : la boucle ne la lit jamais. Avec un numéro de lot, elle serait écartée à la jointure avec
les labels. Et le challenger s'entraîne sur les fichiers. Réentraîner sur de nouvelles données demande donc,
aujourd'hui, de nouveaux fichiers de lots **et leurs labels**.

- **Le vrai point bloquant, ce sont les labels**, pas les fichiers. Sans savoir quels clients ont fait défaut, on ne
  peut pas réentraîner, en production non plus (les défauts se constatent après plusieurs mois).
- Sans labels, on peut **détecter** la dérive (features et scores suffisent, c'était le Projet 8), mais pas mesurer
  la perte de performance, que la règle de déclenchement exige.
- C'est le périmètre fixé au cadrage : le projet démontre la **logique de décision** de la boucle (quand
  réentraîner, quand promouvoir, tracer, revenir en arrière), pas l'**ingestion** des données de production.

> « La boucle tourne sur une production simulée : lots et labels sont des fichiers préparés. Les règles, le
> registre, l'API et le journal sont réels. Pour la brancher sur de vraies demandes, il faudrait trois choses :
> découper le journal par date, recevoir les labels du recouvrement, et faire lire le journal par le
> réentraînement. C'est de l'ingestion de données, hors du périmètre fixé au cadrage pour tenir le délai. »

---

## Bilan (1 min)

| Étape | Prévu | Réel | Écart |
|---|---|---|---|
| 2 — Registre et API | 6 h | ≈ 6 h | = (API et journal repris du P8) |
| 3 — Boucle | 10 h | ≈ 12 h | +2 h : incompatibilité Evidently / pandas, calibration des seuils, second rejeu |
| 4 — Dashboard, Docker, tests | 6 h | ≈ 7 h | +1 h : bug aux seuils, images Docker |

**Limites :** scénario simulé (délai des labels idéalisé) ; orchestration par script et non par Airflow ; seuils
calibrés sur deux lots (au lot 3, déclenchement avec une marge faible) ; aucun refus de promotion dans le rejeu
(le cas est codé et testé : `tests/test_promotion.py`, `test_worse_challenger_is_rejected`).

**En une phrase :** « J'ai fermé la boucle : un modèle versionné dans MLflow, servi par une API qui suit l'alias
`@champion`, et une boucle qui réentraîne quand la dérive dégrade vraiment la performance, ne promeut que ce qui
est meilleur, trace chaque décision et peut revenir en arrière. »

## Questions à poser au mentor

- Ce déroulé (code puis écran) convient-il aussi pour la démo de la soutenance, ou faut-il le raccourcir ?
- L'absence de refus de promotion dans le rejeu est-elle un manque, ou les tests suffisent-ils ?
- Palier 2 (Hugging Face) : utile pour la validation, ou mieux vaut consacrer le temps à la soutenance ?
