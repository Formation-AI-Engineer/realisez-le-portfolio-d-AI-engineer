---
title: Boucle MLOps — scoring crédit
emoji: 🔁
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Dérive, réentraînement, champion/challenger (Projet 15)
---

# Boucle MLOps fermée — scoring crédit Prêt à Dépenser

Vitrine du Projet 15 (parcours AI Engineer, OpenClassrooms) : le dashboard de la boucle
MLOps, sur les résultats d'un rejeu complet du scénario (8 lots de 25 000 demandes, dérive
à partir du lot 3).

À chaque lot, la boucle mesure la dérive (Evidently) et la performance, réentraîne un
challenger si la règle de déclenchement le demande, le compare au champion sur le même jeu
de test, puis le promeut (alias `@champion` du MLflow Model Registry) ou le refuse. L'API
recharge le nouveau champion sans redémarrer.

**Résultat** : au lot 8, coût métier 0,604 avec la boucle contre 0,766 pour le modèle
initial jamais remplacé, AUC 0,737 contre 0,693.

**Données publiées** : uniquement des métriques agrégées par lot (`data/<rejeu>/cycles.jsonl`).
Ni données Home Credit, ni rapports Evidently détaillés, qui contiennent des valeurs
individuelles. La boucle elle-même (MLflow, Postgres, API, DVC) tourne en local avec
`docker compose`.

Code source et rapport :
<https://github.com/Formation-AI-Engineer/realisez-le-portfolio-d-AI-engineer>

Lamine CAMARA
