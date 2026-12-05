# Soutenance — démo en direct (2 min 30)

> Projet 15 · Lamine CAMARA · support personnel pour la soutenance
> Place dans la présentation : partie 7 du [plan](soutenance_plan.md), de 9:00 à 11:30.
> Répétition à blanc le 05/12/2026 : pile démarrée en 20 s, rejeu complet en **2 min 06**, retour arrière en
> **13 s**, mêmes décisions que les rejeux de référence.

**Message à faire passer :** la boucle tourne, elle décide seule, chaque décision est expliquée, et on peut revenir
en arrière sans redéployer.

**Principe :** le rejeu complet (8 semaines simulées) est lancé **au début du projet personnel** (≈ 6:00) et tourne
pendant que je présente les besoins et la solution. Pendant la démo, je ne fais que **montrer le résultat**, puis un
retour arrière en direct (13 s). Aucune attente à l'écran.

---

## La veille

- [ ] `docker compose up -d --build` puis `docker compose ps` : les 4 services `p15-*` sont *healthy*.
- [ ] Un rejeu complet de contrôle : `uv run python scripts/run_cycle.py --all` (≈ 2 min, 4 promotions attendues).
- [ ] La vitrine en ligne s'ouvre :
      <https://formation-ai-engineer.github.io/realisez-le-portfolio-d-AI-engineer/vitrine/>
- [ ] Les captures de secours sont à jour dans `docs/img/secours/`.

## 30 minutes avant

```bash
cd ~/dev/formation-ai-engineer/Projet15
docker compose up -d                 # MLflow peut mettre jusqu'à 5 à 6 min à démarrer
docker compose ps                    # 4 services « healthy »
curl -s localhost:8080/model/info    # l'API répond et donne la version servie
```

Si `docker compose up` affiche `dependency mlflow failed to start` : relancer `docker compose up -d`, MLflow est en
général prêt entre-temps.

**Fenêtres à préparer**, dans cet ordre :

1. **Navigateur, onglet 1** : le portfolio en ligne (support de la présentation).
2. **Navigateur, onglet 2** : dashboard local <http://localhost:8501>.
3. **Navigateur, onglet 3** : MLflow <http://localhost:5000>, basculer en haut à gauche de **GenAI** à
   **Model training**, puis *Model registry* → `credit-scoring`. Fermer le panneau « MLflow Assistant » à droite.
4. **Terminal**, police agrandie (Ctrl + +), dans le dossier du projet, avec la commande du rejeu déjà tapée,
   **sans appuyer sur Entrée** :
   `uv run python scripts/run_cycle.py --all`
5. **Navigateur, onglet 4 (secours)** : la vitrine en ligne, déjà chargée (premier chargement de 10 à 30 s).

Couper les notifications. Zoom du navigateur à 110 % ou 125 % pour la lisibilité en partage d'écran.

---

## Pendant la présentation

### À 6:00 — lancer le rejeu (10 s)

Au début de la partie 5 (besoins et audit), passer au terminal et appuyer sur **Entrée** :

> « Je lance maintenant le scénario complet : un modèle initial puis huit semaines de demandes, avec une dérive à
> partir de la semaine 3. Il tourne pendant que je vous présente le besoin ; on regardera le résultat tout à
> l'heure. »

Revenir au portfolio. Le rejeu finit vers 8:15.

### À 9:00 — la démo (2 min 30)

**1. Le terminal : ce qui s'est passé (20 s)**

Montrer les dernières lignes : une ligne par semaine, avec la décision.

> « Semaines 1 et 2 : rien ne bouge. Dès la semaine 3, la dérive est détectée et le coût monte : réentraînement,
> le challenger fait mieux, il est promu. Aux semaines 6 et 7, la dérive est là mais la performance tient : la
> boucle ne fait rien, à juste titre. Au total, 4 réentraînements, 4 promotions. »

Puis taper :

```bash
curl -s localhost:8080/model/info
```

> « L'API sert la dernière version promue. Elle l'a chargée pendant le rejeu, **sans redémarrer**. »

**2. Le dashboard : ce que ça rapporte (1 min)**

Onglet 2, **recharger la page** (F5). Le rejeu le plus récent est sélectionné.

- Les **4 indicateurs** : version en service, réentraînements, promotions, **coût au lot 8 : 0,604, soit −0,162
  par rapport au modèle initial**.
- **Versions en service** : quatre changements de modèle, et à quel lot.
- **Performance par lot** : la courbe orange (modèle jamais remplacé) se dégrade, la bleue (avec la boucle) tient.
  > « C'est ce graphique qu'on montre au métier : pas ce que la boucle fait, mais ce qu'elle rapporte. »
- Descendre jusqu'au **journal des décisions** : la raison de chaque décision, en clair.

**3. MLflow : la traçabilité (30 s)**

Onglet 3, *Model registry* → `credit-scoring` → cliquer sur la version qui porte **@champion**.

Dans *Tags*, **faire défiler à l'intérieur du tableau** (il n'affiche que 5 lignes) jusqu'à :
`decision = promu`, `decision_reason` (coût et AUC des deux modèles), `compared_with` (la version remplacée),
`data_version` (l'empreinte DVC des données d'entraînement).

> « Pour chaque modèle, on sait pourquoi il a été mis en service, contre quel modèle, et sur quelles données. C'est
> ce que demande la conformité. »

**4. Le retour arrière (30 s)**

Terminal :

```bash
uv run python scripts/run_cycle.py --rollback
curl -s localhost:8080/model/info
```

> « Supposons un incident en production avec le nouveau modèle. Une commande : l'alias revient à la version
> précédente, l'API la recharge. Treize secondes, sans redéploiement. La version retirée est marquée « retirée »
> dans le registre. »

Retour au portfolio, partie 8 (bilan).

---

## Plan de secours

| Problème | Que faire | Ce que je dis |
|---|---|---|
| La pile Docker ne démarre pas | Onglet 4 : la **vitrine en ligne** (même dashboard, rejeu de référence), puis les captures de `docs/img/secours/` pour MLflow | « Je vous montre le même dashboard sur les résultats d'un rejeu enregistré. » |
| Le rejeu plante ou n'est pas fini à 9:00 | Dashboard local : sélectionner le rejeu précédent dans la liste à gauche (mêmes décisions) | « Voici le rejeu de contrôle d'hier, identique. » |
| MLflow ne répond pas | Capture `docs/img/secours/mlflow_version_tags.png` | |
| Le retour arrière échoue | Le sauter : il est testé (tests `test_promotion.py`), le dire en une phrase | « Le retour arrière est couvert par les tests. » |
| Retard sur le minutage | Garder 1 (terminal) et 2 (dashboard), sauter 3 et 4 | |

**Captures de secours** (`docs/img/secours/`) : `dashboard_haut.png`, `dashboard_complet.png`,
`mlflow_version_tags.png` (tous les tags, dont la décision et le retour arrière), `api_swagger.png`.

## Après la démo de répétition

Chaque rejeu crée une nouvelle expérience MLflow et environ 14 versions du modèle : sans effet en local. Le retour
arrière laisse en service l'avant-dernière version ; le rejeu suivant repart de zéro avec un nouveau modèle initial.
