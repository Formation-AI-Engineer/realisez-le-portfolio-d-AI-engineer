# Fiche de suivi — Projet 15

**Sujet** : Réalisez le portfolio d'AI Engineer
**Projet technique** : boucle MLOps fermée sur le scoring crédit Prêt à Dépenser (suite des Projets 6 et 8)
**Cadrage** : [`fiche_cadrage_projet15.md`](fiche_cadrage_projet15.md)
**Charge** : environ 60 h sur 3 semaines pour le palier 1, + 4 à 5 h pour le palier 2 (contrainte de délai forte : le périmètre reste minimal)

## Paliers de livraison

| Palier | Contenu | Statut |
|--------|---------|--------|
| 1 — Local | Boucle complète avec `docker compose`, démo en direct en soutenance (pas de vidéo, décision du 02/12/2026) | Obligatoire — **terminé** (02/12/2026) |
| 2 — Vitrine en ligne | Le dashboard dans le navigateur, sur une page du portfolio (résultats exportés, sans données brutes) | Conseillé — **terminé** (05/12/2026) |

Règle : on n'attaque un palier que lorsque le précédent est terminé et présentable.

## Livrables (énoncé)

Un seul dépôt sur la plateforme : un zip `Titre_du_projet_CAMARA_Lamine` contenant `CAMARA_Lamine_1_portfolio_mmaaaa`. Ce livrable est un lien vers un portfolio en ligne ou un PDF. Il inclut :

- le rapport de conduite de projet data ;
- le lien vers le projet technique.

Soutenance de 30 min : 15 min de présentation (de 10 à 20 min), 10 min de discussion (l'évaluateur joue Charlotte), 5 min de débrief.

## Compétences évaluées (les 5 axes de Myriam)

| Axe | Où il est démontré |
|-----|--------------------|
| Collecter les besoins métier et analyser le contexte | Fiche de cadrage §Contexte, rapport §1 |
| Auditer la solution data existante | Audit du P8 (fiche de cadrage, rapport §2) |
| Identifier une solution technique | Architecture de la boucle, choix de la stack |
| Apporter un appui stratégique pour la décision | Règles champion/challenger, dashboard des décisions |
| Contrôler délais, coûts, livrables, performance | Ce suivi, planning réel vs prévu, critères de succès |

## Étape 0 — Cadrage (semaine 1, 5 h)

- [x] Lire les PDF de la mission et analyser les projets du parcours
- [x] Rédiger la fiche de cadrage
- [x] Faire valider le sujet par le mentor (validé le 24/11/2026)
- [x] Choisir le support du portfolio : **GitHub Pages** (24/11/2026)
- [x] Créer le dépôt GitHub (`Formation-AI-Engineer/realisez-le-portfolio-d-AI-engineer`)

## Étape 1 — Données et versionnage (semaine 1, 6 h)

- [x] Copier `application_train.csv` dans `data/raw/` (non versionné par Git, suivi par DVC)
- [x] Choisir les features : 21 features (voir décision D1)
- [x] Découper en référence + 8 lots, injecter une dérive progressive dès le lot 3 (`mlops/data.py`)
- [x] Calibrer l'amplitude de la dérive (voir décision D2)
- [x] Initialiser DVC (stockage distant local `../dvc-storage/projet15`), pipeline `dvc.yaml` (étape `prepare`) et paramètres dans `params.yaml`
- [x] Tests `tests/test_data.py` (13 tests au total, verts)

**D1 — Features (24/11/2026).** Sur les 30 features surveillées au P8, 13 viennent des tables jointes (`bureau`, `previous_application`, etc.) et n'existent pas dans `application_train`. Retenues : 14 colonnes numériques brutes (dont `EXT_SOURCE_1/2/3`, montants, `DAYS_*`), 3 colonnes catégorielles encodées en nombres (`CODE_GENDER_F`, `EDUCATION_LEVEL`, `NAME_FAMILY_STATUS_Married`) et 4 ratios métier du P6 (`CREDIT_TERM`, `ANNUITY_INCOME_PERCENT`, `CREDIT_INCOME_PERCENT`, `DAYS_EMPLOYED_PERCENT`). Toutes numériques : l'API n'a pas d'encodage à faire. Conséquence : le modèle du P8 (804 features) ne peut pas servir de champion initial, un nouveau modèle de départ est entraîné sur la référence.

**D2 — Scénario de dérive (24/11/2026).** Scénario métier : le bureau de crédit externe change sa méthode de calcul de `EXT_SOURCE_2` et `EXT_SOURCE_3` (transformation `x ** (1 + 2 × intensité)`), et les montants suivent une inflation de 15 % à intensité maximale. L'intensité croît de 1/6 au lot 3 à 1 au lot 8. Les labels ne sont pas modifiés. Découpage : référence de 100 000 lignes, 8 lots de 25 000.

Calibration (LightGBM entraîné sur la référence, challenger = référence + 2 derniers lots labellisés), reproductible avec `uv run python scripts/calibrate_drift.py` :

| Lot | AUC champion | Coût champion | KS du score (p) | AUC challenger | Coût challenger |
|---|---|---|---|---|---|
| 1 | 0,756 | 0,537 | 0,54 | — | — |
| 2 | 0,757 | 0,537 | 0,66 | — | — |
| 3 | 0,749 | 0,557 | < 10⁻¹⁷⁰ | 0,758 | 0,567 |
| 4 | 0,742 | 0,606 | ≈ 0 | 0,755 | 0,547 |
| 5 | 0,724 | 0,661 | ≈ 0 | 0,744 | 0,568 |
| 6 | 0,712 | 0,700 | ≈ 0 | 0,743 | 0,559 |
| 7 | 0,715 | 0,729 | ≈ 0 | 0,759 | 0,541 |
| 8 | 0,693 | 0,766 | ≈ 0 | 0,749 | 0,538 |

Coût = (10 × FN + FP) / nombre de demandes. Lecture : aucune fausse alerte sans dérive ; dérive détectée dès le lot 3 ; le champion perd 0,06 d'AUC et 43 % de coût en plus ; le réentraînement récupère presque tout. Au lot 3, le challenger est moins bon en coût : un refus de promotion à documenter. À noter pour l'étape 3 : avec 25 000 lignes, le test KS est très sensible, d'où l'intérêt d'exiger aussi une baisse de performance pour déclencher.

## Étape 2 — Registre et API (semaine 1, 6 h)

- [x] Lancer le serveur MLflow (backend SQLite, artefacts locaux) : `docker compose up -d`, image `mlflow:v3.18.0` (même version que le client), artefacts servis par le serveur (`--serve-artifacts`), accès limité à `localhost` et au nom `mlflow` (`--allowed-hosts`)
- [x] Faire passer toutes les adresses par la configuration (`MLFLOW_TRACKING_URI`, `DATABASE_URL`) pour préparer la mise en ligne : `mlops/config.py` + `.env.example` (ajout de `MLFLOW_EXPERIMENT`, `JOURNAL_ENABLED`, `ADMIN_TOKEN`)
- [x] Entraîner le modèle initial, l'enregistrer et lui poser l'alias `@champion` (`mlops/training.py`, `mlops/registry.py`) : version 1, AUC 0,759, coût 0,518, seuil 0,47 (calibration 20 % de la référence). Chaque version porte son seuil et l'empreinte DVC de ses données ; le run garde réglages, métriques et commit
- [x] Faire charger `models:/credit-scoring@champion` par l'API, avec un rechargement à chaud (`app/`) : `POST /predict`, `/predict/batch`, `GET /model/info`, `POST /admin/reload` (jeton optionnel). Vérifié sur les vrais lots : mêmes AUC et coûts que la calibration (lot 1 : 0,756 / 0,537 ; lot 8 : 0,693 / 0,766), 25 000 demandes en 4 à 8 s
- [x] Journaliser les prédictions dans Postgres (repris du P8) : `app/journal.py`, Postgres dans `docker-compose.yml`. Une ligne par demande (identifiant, lot, **version du modèle**, probabilité, seuil, décision, 21 features vues), écriture par `COPY`, *best-effort*. Vérifié : lots 1 et 8 journalisés, labels raccordés par `sk_id_curr`, AUC identiques (0,756 / 0,693) ; ~0,9 Ko par ligne (~180 Mo pour le scénario complet)

## Étape 3 — Boucle de réentraînement (semaine 2, 10 h)

- [x] Dérive (Evidently) et performance (AUC, coût métier) par lot (`mlops/drift.py`, lecture du journal dans `app/journal.py`)
    - **D3 — Deux mesures de dérive.** Score prédit : test KS, dérive si p < 0,05 (signal de déclenchement). Features : distance (Wasserstein pour les colonnes continues, Jensen-Shannon pour les 4 colonnes discrètes), dérive au-delà de 0,1 (diagnostic). Référence de dérive : demandes non vues à l'entraînement du champion, avec son score.
    - Contrainte technique : Evidently 0.7.23 est incompatible avec pandas 3.1 → `pandas<3.1` dans `pyproject.toml`.
    - Vérifié avec le champion v1 : aucune alerte aux lots 1–2 ; dès le lot 3, dérive du score (p ≈ 10⁻¹⁷³) et de `EXT_SOURCE_2/3` ; à partir du lot 4, les montants (inflation) mais jamais les ratios (témoin). ~2 s par lot.
- [x] Règle de déclenchement, puis réentraînement du challenger (`mlops/retraining.py`, seuils dans `params.yaml`, section `loop`)
    - Règle : au lot k, sur le lot k−1 dont les labels arrivent, réentraîner si dérive du score (p < 0,05) **et** (baisse d'AUC > 0,01 **ou** hausse du coût > 0,03) par rapport à la performance de base du champion (tags `baseline_auc` / `baseline_cost` de la version, sinon métriques de son run). Seuils provisoires, calibrés à la tâche 6.
    - **D4 — Données du challenger.** Le dernier lot labellisé est coupé en deux : une moitié devient le jeu de test commun (champion vs challenger, jamais vue à l'entraînement). Données récentes = lot k−2 + l'autre moitié ; 20 % servent à choisir le seuil, le reste s'ajoute à la référence. Choix comparé à deux variantes (seuil sur 20 % de tout le jeu, ou sur la moitié du dernier lot hors entraînement) : c'est le meilleur coût aux lots 6 et 8 (0,546 et 0,558, contre 0,584 / 0,591 et 0,566 / 0,564).
    - Le challenger est enregistré dans le Model Registry sans être promu (tags `cycle`, `role=challenger`, version des données = empreintes DVC de la référence et des lots).
    - Vérifié avec le champion v1 : pas de déclenchement aux lots 2–3, déclenchement du lot 4 au lot 8. Challenger au lot 4 : AUC 0,756 / coût 0,548 contre 0,748 / 0,562 pour le champion ; au lot 8 : 0,751 / 0,558 contre 0,706 / 0,734. ~10 s par entraînement.
- [x] Comparaison champion/challenger sur le même jeu de test, promotion ou refus (`mlops/promotion.py`)
    - Règle : promouvoir si coût du challenger < coût du champion **et** AUC du challenger ≥ AUC du champion − 0,005 (`auc_tolerance` dans `params.yaml`), chacun à son propre seuil, sur le jeu de test commun.
    - La décision est toujours tracée : tags de la version (`decision` promu / refusé / retirée, `decision_reason`, `compared_with`) et métriques `test_champion_*` / `test_challenger_*` dans le run du challenger. À la promotion, la performance de base du nouveau champion devient celle du jeu de test.
    - Après une promotion, `POST /admin/reload` (adresse `API_URL`) ; si l'API ne répond pas, la promotion reste valable.
    - Retour arrière : `promotion.rollback()` rend `@champion` à la version remplacée (tag `compared_with`).
    - Vérifié de bout en bout (MLflow jetable, API sur un port de test) : lot 4, v2 promue (coût 0,548 contre 0,562) ; lot 8, v3 promue (0,558 contre 0,742) ; l'API passe de v1 à v2 puis v3 sans redémarrer ; le retour arrière la ramène à v2.
- [x] Rafraîchir la référence de dérive après une promotion, versionnée avec DVC (`mlops/drift_reference.py`)
    - Fichier `data/drift_reference.parquet`, suivi par `dvc add` et poussé sur le stockage DVC à chaque changement ; son md5 est noté sur la version du modèle (tag `drift_reference_md5`).
    - Modèle initial : les 20 % de calibration notés par v1. Après une promotion : le jeu de test commun noté par le nouveau champion (écrit **avant** de déplacer l'alias). Après un retour arrière : la référence de la version rétablie est reprise dans le cache DVC.
    - Vérifié sur les vrais lots (MLflow jetable, vrai DVC) : au lot 4, avec la référence de v1, dérive du score + `EXT_SOURCE_2/3` + `AMT_ANNUITY` ; avec celle de v2 (moitié du lot 3), `AMT_ANNUITY` disparaît. La dérive du score reste détectée, car le scénario continue de dériver de lot en lot : c'est la condition de performance qui évite un réentraînement inutile. Le retour arrière remet le fichier de v1 (même md5). Le champion v1 du registre a reçu sa référence (md5 `f2eb0d7c`, identique : l'entraînement est reproductible).
- [x] `scripts/run_cycle.py` : rejouer un lot ou tout le scénario en une commande (orchestration dans `mlops/cycle.py`)
    - Cycle du lot k : évaluer le lot k−1 (journal Postgres + labels arrivés : performance au seuil de la version qui a servi, dérive par rapport à **sa** référence, rapport Evidently HTML) → règle de déclenchement → challenger, promotion ou refus, rechargement de l'API → envoi du lot k à l'API (`POST /predict/batch`, journalisé). Le cycle N + 1 évalue le dernier lot sans en servir de nouveau.
    - `--all` : journal vidé, nouveau modèle initial, cycles 1 à 9. `--batch k` : un cycle du rejeu en cours (lu sur le tag `replay` du champion). `--rollback`. `--local` : API dans le processus (sans uvicorn).
    - **D5 — Un rejeu = une expérience MLflow** (`credit-scoring-rejeu-<date>`), le nom du modèle ne change pas : l'API sert `credit-scoring@champion` et un autre nom l'obligerait à redémarrer. Les versions portent le tag `replay`. Chaque cycle est un run MLflow de suivi (`role=monitoring` : métriques, décision, rapport HTML) et une ligne de `reports/<rejeu>/cycles.jsonl` (sources du dashboard).
    - Premier rejeu complet (API réelle, MLflow, Postgres), 291 s, seuils provisoires :

    | Cycle | Lot évalué (version) | AUC | Coût | KS p | Décision |
    |---|---|---|---|---|---|
    | 2 | 1 (v2) | 0,756 | 0,537 | 0,54 | rien |
    | 3 | 2 (v2) | 0,757 | 0,537 | 0,66 | rien |
    | 4 | 3 (v2) | 0,749 | 0,557 | 2e-173 | v3 promue (coût 0,548 contre 0,562) |
    | 5 | 4 (v3) | 0,752 | 0,606 | 7e-99 | v4 promue (0,507 contre 0,591) |
    | 6 | 5 (v4) | 0,740 | 0,592 | 6e-88 | v5 promue (0,546 contre 0,580) |
    | 7 | 6 (v5) | 0,739 | 0,562 | 3e-53 | rien : dérive, mais performance dans la tolérance |
    | 8 | 7 (v5) | 0,750 | 0,575 | 5e-156 | rien : idem (coût +0,029, seuil 0,03) |
    | 9 | 8 (v5) | 0,737 | 0,604 | 4e-294 | v6 promue (0,561 contre 0,607) |

    - Lecture : sans boucle, le champion v1 finissait à AUC 0,693 / coût 0,766 sur le lot 8 ; avec la boucle, le modèle en service garde une AUC ≥ 0,737 et un coût ≤ 0,606. Pas de refus dans ce rejeu ; les cycles 7–8 montrent que la condition de performance évite des réentraînements quand la dérive est sans conséquence.
- [x] Calibrer les seuils sur les lots 1 et 2 (`scripts/calibrate_trigger.py`)
    - **D6 — Seuils de déclenchement = 95e centile du hasard.** Le modèle initial note les lots 1 et 2 (sans dérive) ; 1 000 lots fictifs de 25 000 demandes sont tirés avec remise (*bootstrap*) ; pour chacun, écart à la performance de base (AUC 0,759, coût 0,518). Une baisse au-delà du 95e centile a moins de 5 % de chances d'être due au seul hasard d'un lot.

    | Écart (lots 1–2) | moyenne | écart-type | 95e centile | max |
    |---|---|---|---|---|
    | baisse d'AUC | +0,003 | 0,006 | **0,013** | 0,019 |
    | hausse du coût | +0,019 | 0,010 | **0,035** | 0,053 |

    - Lecture : même sans dérive, le coût d'un lot dépasse en moyenne de 0,019 celui de la base, car le seuil métier a été choisi sur le jeu de calibration (base un peu optimiste). Le 95e centile en tient compte. Seuils retenus dans `params.yaml` : `max_auc_drop = 0,013` (au lieu de 0,01), `max_cost_increase = 0,035` (au lieu de 0,03).
    - Rejeu complet avec ces seuils (`--all --local`, 327 s) : mêmes décisions et mêmes chiffres qu'au premier rejeu (le scénario est reproductible). Écarts à la base de la version servie :

    | Cycle | Baisse d'AUC | Hausse du coût | Décision |
    |---|---|---|---|
    | 2–3 | 0,003–0,004 | 0,019–0,020 | rien (pas de dérive non plus) |
    | 4 | 0,011 | **0,040** | réentraînement (coût), promotion |
    | 5 | 0,004 | **0,059** | réentraînement (coût), promotion |
    | 6 | **0,025** | **0,084** | réentraînement, promotion |
    | 7 | 0,006 | 0,016 | rien |
    | 8 | −0,005 | 0,029 | rien |
    | 9 | 0,008 | **0,058** | réentraînement (coût), promotion |

    - Limite à noter pour le rapport : le cycle 4 déclenche avec une marge faible (0,040 contre 0,035), et le gain du challenger y est faible aussi (coût −0,015). Les écarts ensuite sont nets. Les écarts de chaque cycle sont maintenant tracés (`auc_drop`, `cost_increase` dans les runs de suivi et `cycles.jsonl`).

## Étape 4 — Dashboard, tests, documentation (semaine 2, 6 h)

- [x] Dashboard Streamlit : versions du modèle, performance par lot, dérive, réentraînements et promotions (`dashboard/app.py`, lancement : `uv run streamlit run dashboard/app.py`)
    - **D7 — Une seule source : `reports/<rejeu>/cycles.jsonl`** (lecture dans `dashboard/data.py`), sans appel à MLflow ni à Postgres. Le dashboard fonctionne donc aussi sur des résultats exportés (palier 2) ; le dossier se règle avec `REPORTS_DIR`. Lien vers l'interface MLflow pour le détail du registre.
    - Champs ajoutés à chaque cycle (`mlops/cycle.py`) : performance de base de la version servie, seuils appliqués, distance de dérive de chaque feature, coûts champion/challenger sur le jeu de test commun, et **contrefactuel « sans boucle »** : le lot évalué est aussi noté par le modèle initial du rejeu, comme s'il n'avait jamais été remplacé.
    - Contenu : version en service, réentraînements, promotions/refus, coût final comparé au modèle initial ; frise des versions par lot ; AUC et coût par lot (avec boucle, sans boucle, seuil de déclenchement) ; dérive du score (KS) et carte de chaleur lot × feature ; coûts champion contre challenger à chaque réentraînement ; journal des décisions (export CSV) ; rapport Evidently de chaque lot.
    - Palette de référence validée (daltonisme, contraste) ; texte sombre sur les barres, valeurs et tableau pour ne pas dépendre de la couleur seule.
    - Tests `tests/test_dashboard.py` (lecture d'un rejeu complet ou ancien, page rendue sans erreur avec `streamlit.testing`). 60 tests verts.
    - Rejeu `rejeu-20261202-120142` (317 s) : mêmes décisions qu'au rejeu précédent (4 promotions, champion final v16). **Au lot 8, coût 0,604 avec la boucle contre 0,766 sans (−0,162), AUC 0,737 contre 0,693.**
- [x] `docker-compose.yml` : MLflow, Postgres, API, dashboard (`docker compose up -d --build`)
    - Un `Dockerfile`, deux cibles : `api` (dépendances de base seulement, 1,0 Go) et `dashboard` (+ Streamlit et Plotly, ni Evidently ni DVC, 1,2 Go). Dépendances figées par `uv.lock`, utilisateur non root, contrôle de santé sur chaque service. Nouvelle option `dashboard` dans `pyproject.toml` (Streamlit et Plotly sortis de `monitoring`).
    - Entre conteneurs, adresses par nom de service (`mlflow`, `db`) ; aucune adresse dans les images. Le dashboard lit `./reports` en lecture seule. La boucle (`run_cycle.py`) reste sur la machine : elle lit les données DVC et prévient l'API par `localhost:8080`.
    - MLflow : délai de démarrage de 120 s dans son contrôle de santé (premier démarrage lent). Port du dashboard réglable (`DASHBOARD_PORT`).
    - CI : un job construit les deux images à chaque push.
    - Vérifié : `rejeu-20261202-123526` contre l'API conteneurisée, 178 s, mêmes décisions qu'en local, 5 rechargements à chaud (v17 → v21) sans redémarrage.
- [x] Tests pytest (règles de décision, chargement par alias, promotion et retour arrière) : 72 tests verts
    - Déjà couverts : règle de déclenchement, règle de promotion, promotion et refus tracés, retour arrière, API qui sert `@champion`, rechargement à chaud, jeton admin, rejeu complet, dashboard.
    - Ajoutés : cas limites des trois seuils (écart égal au seuil, p = 0,05), challenger enregistré mais non promu jamais servi par l'API (l'alias compte, pas la dernière version), retours arrière successifs v3 → v2 → v1 puis refus.
    - **Bug trouvé par les cas limites** : en virgule flottante, 0,760 − 0,747 = 0,013000000000000012 ; une baisse d'AUC égale au seuil déclenchait un réentraînement, et un challenger à exactement « AUC du champion − 0,005 » était refusé. Corrigé par une tolérance de 10⁻⁹ dans les comparaisons aux seuils (`mlops.metrics.exceeds`). Sans effet sur les rejeux (écarts réels loin des seuils à 10⁻⁹ près), mais les règles font maintenant exactement ce qu'elles disent.
- [x] CI GitHub Actions verte : ruff + pytest (avec Postgres) et construction des deux images Docker, verte sur tous les commits de l'étape 4
- [x] README final : résultat chiffré (graphique avec/sans boucle `docs/img/boucle_avec_sans.png`, tableau des décisions), architecture, règles de décision, lancement, cycle pas à pas, API, données, tests et CI, limites
- [x] **Palier 1 terminé** : le scénario complet se rejoue en local en une commande

## Palier 2 — Vitrine en ligne (semaine 2, + 4 à 5 h, conseillé)

- [x] Exporter les résultats du scénario (versions, performance par lot, dérive, décisions) en fichiers agrégés
    - `scripts/export_space.py` : copie le `cycles.jsonl` d'un rejeu dans `space/data/<rejeu>/` (17 Ko pour `rejeu-20261202-123526`). Chaque ligne passe une **liste blanche** : champs connus seulement, métriques numériques, listes de noms de features ; tout écart arrête l'export.
    - **D8 — Pas de rapport Evidently dans la vitrine.** Les rapports HTML (4 Mo par lot) contiennent des nuages de points avec des valeurs individuelles de clients Home Credit. Ils restent en local ; le dashboard masque déjà la section quand le rapport manque. Le chemin local du rapport est remplacé par `null`.
    - Tests `tests/test_export_space.py` : rapport retiré, champ inconnu ou valeurs individuelles refusés, export relu par `dashboard.data.load_replay`.
- [x] Space Streamlit qui lit ces exports (repris du `streamlit_space/` du P8, mais avec le dashboard du P15 tel quel)
    - Pas de copie du dashboard : `scripts/deploy_space.py` assemble le Space à partir de `space/` (README avec l'en-tête Hugging Face, `Dockerfile`, `requirements.txt` aux versions de `uv.lock`), de `dashboard/`, de `params.yaml` et de `space/data/`. Il revérifie chaque export par la liste blanche avant l'envoi, puis publie avec `huggingface_hub` (jeton par `HF_TOKEN`, jamais écrit dans un fichier).
    - Mode **vitrine** du dashboard (`VITRINE=1`, posé par le `Dockerfile` du Space) : bandeau qui explique ce qui est publié, lien vers le code au lieu du bouton MLflow local.
    - Vérifié en local : image construite, page servie sur le port 7860, aucune exception, v21 en service, coût 0,604 au lot 8. Tests : mode vitrine, contenu du Space assemblé (aucun `.html`, `.parquet`, `.csv`, modèle).
- [ ] ~~(Option) Space API servant le `@champion` final (repris de `deploy_hf.py` du P8)~~ — **non retenu** (05/12/2026)
    - **D9 — Pas d'API en ligne.** Elle publierait un modèle entraîné sur les données Home Credit et doublerait le travail de déploiement déjà fait au P8 (API sur Hugging Face). La soutenance montre l'API en direct, en local, avec son rechargement à chaud : c'est là qu'elle a un intérêt. Le temps restant va à la soutenance.
- [x] Vérifier qu'aucune donnée brute Home Credit n'est publiée
    - Contenu assemblé (8 fichiers, 42 Ko) : code du dashboard, `params.yaml`, README, `Dockerfile`, `requirements.txt` et un `cycles.jsonl` de 17 Ko. Aucun identifiant client (`SK_ID_CURR`), aucune colonne `TARGET`, aucun chemin local.
    - Dans `cycles.jsonl`, toutes les valeurs sont des agrégats : métriques calculées sur 25 000 demandes (12 500 pour le jeu de test commun), distances de dérive par feature, décisions. Les seules listes sont des noms de features.
    - Trois garde-fous : liste blanche à l'export, nouveau contrôle à l'assemblage, test qui refuse tout `.html`, `.parquet`, `.csv` ou modèle dans le Space.
- [x] **Publication : page du portfolio au lieu d'un Space** (05/12/2026)
    - Le 05/12, la création du Space Docker a été refusée (erreur 402) : Hugging Face réserve maintenant les Spaces Docker et Streamlit à l'offre PRO (≈ 9 $/mois) ; seuls les Spaces statiques restent gratuits. Rien n'a été publié.
    - **D10 — Le dashboard tourne dans le navigateur, sur le portfolio GitHub Pages.** stlite (Streamlit compilé pour le navigateur avec Pyodide) exécute `dashboard/app.py` sans changement. Coût nul, aucun nouveau compte, un seul lien pour le jury. Contrepartie : 25 à 30 s de chargement à la première visite. Les fichiers du Space Docker restent dans `space/`, prêts si l'offre change.
    - `scripts/build_vitrine.py` génère `portfolio/docs/vitrine/` (non versionné) avec les mêmes contrôles que le Space : dashboard, `params.yaml`, exports agrégés, et une page stlite 1.13.0 (Streamlit 1.65). Le workflow Pages lance le script avant `mkdocs build` et se déclenche aussi sur `dashboard/`, `space/data/` et le script.
    - Bouton « Ouvrir le dashboard en ligne » sur la page « Projet personnel » ; dans le dashboard, boutons « Portfolio » et « Code source ».
    - Vérifié dans Chromium sans interface, depuis le site construit servi sous un sous-chemin : rendu en 26 s, aucune exception, 6 graphiques, v21 en service, coût 0,604 au lot 8, export CSV des décisions téléchargé.
- [x] Ajouter les liens au README et au rapport
    - README : lien vers le dashboard en ligne, section « Vitrine en ligne » (commandes d'export et de génération).
    - Rapport (et page « Conduite de projet », régénérée par `sync_rapport.py`) : palier 2 livré, décisions D8 à D10, charge ≈ 6 h pour 4 à 5 h prévues (+1 h : passage du Space à la page du portfolio), coût 0 €.

## Étape 5 — Rapport de conduite de projet (semaine 2, 8 h)

- [x] Besoins et contexte, audit, solution, aide à la décision : [`rapport_conduite_projet15.md`](rapport_conduite_projet15.md)
- [x] Bilan : planning prévu vs réel (charges estimées a posteriori, ≈ 37 h pour 33 h prévues sur la partie technique), coûts, livrables, performance obtenue, critères de succès
- [x] Reporter le rapport dans le portfolio (page « Conduite de projet », générée par `portfolio/sync_rapport.py` depuis `docs/`) et compléter la page « Projet personnel » (résultats, règles, critères de succès, limites)

## Étape 6 — Carte mentale et portfolio (semaine 3, 14 h)

- [x] Carte mentale : projets, compétences et niveaux, réflexivité, soft skills (`portfolio/docs/carte-mentale.md`)
    - Le Mermaid `mindmap` d'origine superposait les nœuds et faisait passer des liens sur le texte : remplacé par un SVG à mise en page fixe, généré par `portfolio/carte_mentale.py` (sept branches en deux colonnes, liens dans l'espace central, numéros de projets en pastilles, version texte repliable pour l'accessibilité).
- [x] Faire valider la carte mentale par le mentor (idée acceptée, validée après la refonte pour la lisibilité, 02/12/2026)
- [x] Portfolio : profil, compétences, projets 2 à 14, projet personnel, rapport, réflexivité (relu et validé le 02/12/2026)
    - Relecture : nombre de projets corrigé sur l'accueil (13 + projet personnel), P15 dans la page Projets, résultats ajoutés pour P5, P8 et P14 (chiffres tirés des dépôts), projet personnel cité comme preuve dans les compétences, DVC passé en « Pratique ».
    - Ajouts demandés par l'énoncé : **jauge visuelle** du niveau de chaque compétence et de l'anglais (« technique »), page **Réflexivité** (apports, évolution de la perception du métier, erreurs et enseignements, ce que je ferais différemment, axes d'amélioration, apport du portfolio), **contact** (LinkedIn, e-mail).
    - Restent sans ligne « Résultat » : P2, P4, P7, P9, P13 (pas de chiffre fiable trouvé dans leurs README).
- [x] Soigner l'ergonomie, l'accessibilité et la qualité visuelle : carte mentale et frise des expériences à mise en page fixe (plus de Mermaid), visionneuse d'images, jauges de niveau, textes alternatifs et version texte de la carte, thème clair/sombre, frise adaptée au téléphone (validé le 02/12/2026)

## Étape 7 — Soutenance (semaine 3, 5 h)

- [x] Plan de présentation (15 min) : [`soutenance_plan.md`](soutenance_plan.md)
    - Ordre imposé par l'énoncé : méthodologie du portfolio, profil, compétences, projets, projet personnel (besoins, solution, bilan), apport de la rédaction et de la réflexivité. Dix parties minutées, avec l'écran à montrer et les phrases clés.
    - Support : le portfolio en ligne, sans diaporama. Démo de 2 min 30 au milieu du projet personnel. Repères de temps (6:00, 11:30) et parties à raccourcir en cas de retard.
- [x] Questions-réponses attendues : [`soutenance_questions.md`](soutenance_questions.md)
    - Les six thèmes de l'énoncé (gestion de projet, choix techniques, apport du portfolio, représentation du métier, objectif professionnel, compétences et axes d'amélioration), 34 questions avec une réponse courte et une preuve chacune, plus un tableau de questions pièges.
    - Chiffres repris du rapport (≈ 37 h pour 33 h, −21 % de coût, seuils au 95e centile) ; abandon de la mise en ligne complète présenté comme un arbitrage de conduite de projet.
- [x] Démo en direct (remplace la vidéo) : [`soutenance_demo.md`](soutenance_demo.md)
    - Le rejeu complet est lancé au début du projet personnel (≈ 6:00) et tourne pendant la présentation ; la démo (9:00 – 11:30) montre le résultat : terminal, `/model/info`, dashboard, tags MLflow, puis un **retour arrière en direct**.
    - Répétition à blanc (05/12) : pile démarrée en 20 s, rejeu `rejeu-20261205-201602` en **2 min 06** (4 promotions, coût 0,604 au lot 8, API rechargée à chaud v21 → v26), retour arrière en **13 s** (v26 → v25, v26 marquée « retirée »).
    - Piège repéré : dans MLflow 3.18, le tableau des tags d'une version n'affiche que 5 lignes et défile à l'intérieur ; `decision` et `decision_reason` sont en dessous. Noté dans le déroulé.
    - Captures de secours dans `docs/img/secours/` (dashboard, tags MLflow complets, Swagger) et plan de secours par type de panne (vitrine en ligne si Docker ne démarre pas).
- [x] Zip des livrables correctement nommé : `livrables/Realisez_le_portfolio_d_AI_Engineer_CAMARA_Lamine.zip`
    - Il contient `CAMARA_Lamine_1_portfolio_102026.pdf` (projet démarré en octobre 2026) : une page de liens cliquables vers le portfolio, le rapport, le projet technique, le projet personnel et le dashboard en ligne. Les 5 liens répondent (HTTP 200).
    - Généré par `livrables/build_livrables.py` (impression PDF par Chromium).
- [ ] Juste avant la soutenance : passer en public les dépôts privés liés dans le portfolio (P2, P3, P4, P6, P9 à P13), puis vérifier qu'aucun lien ne renvoie une 404
    - Vérifié le 05/12 : 9 dépôts encore privés (404) dans l'organisation `Formation-AI-Engineer` : `requetez-services-IA` (P2), `predisez-la-consommation-d-energie-des-batiments` (P3), `classifiez-automatiquement-des-informations` (P4), `initiez-vous-au-MLOps-1` (P6), `realisez-le-cadrage-d-un-projet-ia` (P9), `labellisez-et-appliquez-des-approches-semi-supervisees-en-traitement-d-images` (P10), `entrainez-votre-agent-RL` (P11), `extrayez-des-donnees-multimodales-de-sites-web` (P12), `mettez-en-place-un-agent-IA` (P13). Les autres liens répondent.
    - Pour chacun : *Settings → General → Danger Zone → Change visibility → Make public*. Avant, vérifier qu'aucun ne contient de secret (`.env`, jetons) ni de données sous licence.
- [ ] Répétition chronométrée (à faire soi-même, avec le [plan](soutenance_plan.md) et la [démo](soutenance_demo.md)) : viser 14 à 15 min, jamais moins de 10 ni plus de 20
