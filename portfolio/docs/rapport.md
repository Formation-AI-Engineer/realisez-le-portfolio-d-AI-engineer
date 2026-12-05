<!-- Généré par portfolio/sync_rapport.py depuis docs/rapport_conduite_projet15.md : ne pas modifier ici. -->

# Rapport de conduite de projet — Boucle MLOps fermée

!!! abstract "À propos de ce rapport"
    Projet 15 · Lamine CAMARA · décembre 2026  
    Projet technique : <https://github.com/Formation-AI-Engineer/realisez-le-portfolio-d-AI-engineer>  
    Sources : [fiche de cadrage](https://github.com/Formation-AI-Engineer/realisez-le-portfolio-d-AI-engineer/blob/main/docs/fiche_cadrage_projet15.md) · [fiche de suivi et décisions D1 à D7](https://github.com/Formation-AI-Engineer/realisez-le-portfolio-d-AI-engineer/blob/main/docs/fiche_taches_projet15.md)  

## Synthèse

Le modèle de scoring crédit de **Prêt à Dépenser** est en production depuis le Projet 8, et sa dérive est
surveillée. Mais la chaîne s'arrête à l'alerte : personne ne réagit, et le modèle se dégrade. Ce projet **ferme la
boucle** : quand le score dérive **et** que la performance baisse, un nouveau modèle est entraîné, comparé au
modèle en place sur les mêmes données, et promu seulement s'il fait mieux. L'API le charge sans redéploiement, et
chaque décision est tracée.

Sur un scénario de 8 semaines avec une dérive progressive, la boucle a remplacé le modèle quatre fois. Au dernier
lot, le **coût métier est de 0,604 par demande, contre 0,766 si le modèle initial était resté en place (−21 %)**,
et l'AUC de 0,737 contre 0,693. Le palier 1 (tout en local) est livré dans les délais, pour un coût
d'infrastructure nul. Les cinq critères de succès fixés au cadrage sont atteints.

Le rapport suit les cinq axes de la conduite d'un projet data.

---

## 1. Besoins métier et contexte

### L'organisation et le problème

Prêt à Dépenser accorde des crédits à des clients qui ont peu ou pas d'historique bancaire. Un modèle évalue la
probabilité de défaut de chaque demande ; au-delà d'un seuil, la demande est refusée. Le modèle a été construit au
**Projet 6** (LightGBM, seuil choisi pour un coût métier où un mauvais client accepté coûte dix fois plus qu'un bon
client refusé), puis mis en production au **Projet 8** (API, journal des prédictions, surveillance de la dérive).

Or les données changent : un bureau de crédit modifie son calcul de score, l'inflation fait monter les montants. Un
modèle figé se dégrade alors silencieusement, et chaque point de coût métier perdu se traduit en crédits mal
accordés ou en bons clients refusés.

### Parties prenantes et besoins

| Partie prenante | Besoin | Ce qu'elle attend du projet |
|---|---|---|
| Direction des risques | Un modèle fiable dans le temps | Que la performance soit mesurée, et rétablie quand elle baisse |
| Métier (chargés de clientèle) | Des décisions stables et explicables | Qu'un changement de modèle soit justifié, et qu'on puisse revenir en arrière |
| Équipe data / MLOps | Ne pas intervenir à la main à chaque dérive | Une boucle automatique, rejouable, testée |
| Conformité | Savoir quel modèle a décidé quoi, avec quelles données | Une traçabilité complète des versions et des données |

Ces besoins se résument en deux exigences :

- **garder un modèle fiable dans le temps, sans intervention manuelle à chaque dérive** ;
- **pouvoir justifier chaque changement de modèle auprès du métier**.

### Contraintes

| Contrainte | Conséquence sur le projet |
|---|---|
| **Délai court** : environ 60 h sur 3 semaines, avec un démarrage technique tardif | Périmètre minimal, réutilisation du code des Projets 6 et 8, livraison par paliers |
| **Données privées** : Home Credit (Kaggle), redistribution limitée | Données versionnées par DVC dans un stockage privé, jamais dans Git ni en ligne |
| **Coût nul** | Outils open source, exécution locale, offres gratuites pour les paliers en ligne |
| **Pas de vrai trafic de production** | Temps simulé : une référence puis 8 lots « hebdomadaires », avec des labels qui arrivent un lot plus tard |

### Critères de succès (fixés au cadrage)

1. Sur le scénario simulé, la dérive est détectée et déclenche au moins un réentraînement.
2. Le modèle promu récupère une partie de la performance perdue, et le gain est mesuré et affiché.
3. Chaque version du modèle est traçable : données avec DVC, paramètres et métriques avec MLflow.
4. Le cycle complet se rejoue de zéro avec une seule commande.
5. Les tests passent en CI.

Leur bilan est au §5.

---

## 2. Audit de la solution existante (Projet 8)

### Ce qui fonctionne

La chaîne du Projet 8 fonctionne de bout en bout : une API FastAPI note les demandes, chaque prédiction est
journalisée dans Postgres, Evidently compare les données de production à une référence, et un dashboard affiche le
résultat. Sur le plan opérationnel (erreurs, latence), aucun problème n'a été relevé.

### Adéquation avec les besoins

L'audit confronte la chaîne aux deux exigences du §1. Les constats viennent du rapport de drift du Projet 8
(§4 « Points de vigilance » et §5 « Recommandations ») et de la fiche de tâches du Projet 6.

| Besoin | Constat sur l'existant | Conséquence | Adéquation |
|---|---|---|---|
| Réagir à la dérive | La dérive est détectée, mais **aucune action ne suit** ; les contrôles sont lancés à la main | Le modèle se dégrade sans réaction | **Non** |
| Mesurer la performance réelle | **Pas de labels** en production : on surveille un proxy (la distribution des entrées et du score) | On sait alerter, pas mesurer la dégradation | **Non** |
| Détection fiable | Référence de dérive de **100 lignes, jamais rafraîchie** | Détection peu sensible, et faussée après un changement de modèle | Partielle |
| Changer de modèle et revenir en arrière | Modèle servi depuis un **fichier `.joblib`** ; le Model Registry n'a jamais été finalisé au Projet 6 | Pas d'historique des versions, pas de retour arrière | **Non** |
| Traçabilité des données | Fichiers de modèle versionnés dans Git, mais **aucun versionnage des données** | Impossible de dire sur quelles données un modèle a été entraîné | **Non** |

**Conclusion de l'audit** : la solution est **adéquate pour alerter, inadéquate pour réagir**. Le projet ne
remplace pas la chaîne du Projet 8 ; il la **complète** là où elle s'arrête.

Fait notable : le rapport du Projet 8 recommandait déjà ce qu'il fallait faire. Le Projet 15 applique ses
recommandations :

| Recommandation du rapport du Projet 8 | Mise en œuvre dans le Projet 15 |
|---|---|
| Surveiller en priorité la dérive du **score prédit** (p < 0,05) | Le test KS sur le score est le signal de déclenchement |
| Déclencher une revue du modèle quand le score dérive | Règle de déclenchement automatique, puis réentraînement |
| **Conditionner le réentraînement à des labels**, pour mesurer la vraie performance | Labels simulés avec un lot de retard ; on déclenche seulement si l'AUC ou le coût se dégradent |
| Utiliser une **référence plus large, rafraîchie** après chaque réentraînement | Référence de 12 500 à 20 000 demandes (au lieu de 100), réécrite et versionnée (DVC) à chaque promotion |
| Collecter les issues réelles pour suivre la performance dans le temps | AUC et coût métier mesurés à chaque lot, affichés au dashboard |

---

## 3. Solution technique

### Architecture

À chaque lot (une « semaine »), la boucle évalue le lot précédent, dont les labels viennent d'arriver, décide,
puis sert le lot suivant.

```mermaid
flowchart TD
    A["Lot k de demandes"] --> B["API FastAPI<br/>sert le modèle @champion"]
    B --> C["Journal Postgres<br/>prédictions + labels du lot k−1"]
    C --> D["Évaluation : AUC, coût métier,<br/>dérive (Evidently)"]
    D --> E{"Dérive du score<br/>ET baisse de performance ?"}
    E -- non --> A
    E -- oui --> G["Réentraînement du challenger<br/>(données versionnées DVC)"]
    G --> H{"Meilleur que le champion<br/>sur le même jeu de test ?"}
    H -- oui --> I["MLflow Model Registry<br/>alias @champion déplacé"]
    H -- non --> J["Champion conservé<br/>refus tracé"]
    I -. "rechargement à chaud, sans redéploiement" .-> B
    D --> K["Dashboard Streamlit<br/>versions, performance, dérive, décisions"]
```

### Choix techniques et alternatives écartées

| Besoin | Choix | Alternative écartée | Raison |
|---|---|---|---|
| Versions du modèle, retour arrière | **MLflow Model Registry** et alias `@champion` | Fichier `.joblib` (Projet 8) | L'alias permet de changer de modèle ou de revenir en arrière sans toucher à l'API |
| Versionnage des données | **DVC** | Git LFS, ou aucun versionnage | Données hors de Git, empreinte de chaque fichier notée sur la version du modèle ; seul outil nouveau (≈ 2 h de prise en main) |
| Dérive | **Evidently** (repris du Projet 8) | Tests statistiques écrits à la main | Rapports HTML prêts à lire pour le diagnostic, code déjà maîtrisé |
| Orchestration | **Script Python** (`run_cycle.py`) | Airflow | Airflow est déjà démontré au Projet 12 ; un script suffit pour rejouer le scénario, Airflow reste la cible en production |
| Infrastructure | **`docker compose` en local**, puis paliers en ligne | Machine virtuelle cloud | Réseau et HTTPS trop longs à configurer pour le délai |
| Modèle | **LightGBM et seuil métier du Projet 6** | Nouveaux algorithmes | Le sujet est la boucle, pas la modélisation |
| Données | **`application_train` seul, 21 features** (décision D1) | Les 804 features et 3,5 Go de jointures du Projet 6 | Réentraînement en ≈ 10 s au lieu de plusieurs minutes |

Toutes les adresses (MLflow, base, API) passent par des variables d'environnement : passer d'un palier à l'autre
ne demande que de la configuration, pas de réécriture du code.

### Livraison par paliers

Le délai étant la contrainte principale, la solution est découpée en paliers. Chacun est présentable seul ; on ne
commence le suivant que lorsque le précédent est terminé.

| Palier | Contenu | Statut |
|---|---|---|
| 1 — Local | Boucle complète avec `docker compose` : MLflow, Postgres, API, dashboard | **Livré** (02/12/2026) |
| 2 — Vitrine en ligne | Le dashboard, exécuté dans le navigateur sur les résultats agrégés d'un rejeu : [dashboard en ligne](https://formation-ai-engineer.github.io/realisez-le-portfolio-d-AI-engineer/vitrine/) | **Livré** (05/12/2026) |
| 3 — Boucle en ligne | DagsHub, Neon, Hugging Face, GitHub Actions | Seulement s'il reste du temps |

### Principales décisions de conception

Chaque décision est datée et justifiée dans la fiche de suivi.

| Décision | Contenu |
|---|---|
| D1 — Features | 21 features disponibles dans `application_train` (13 des 30 features surveillées au Projet 8 venaient de tables jointes) ; conséquence : un nouveau modèle initial |
| D2 — Scénario de dérive | Le bureau de crédit change le calcul de `EXT_SOURCE_2/3`, les montants suivent 15 % d'inflation ; intensité croissante du lot 3 au lot 8 ; amplitude calibrée pour que la dérive soit détectée et dégrade nettement le modèle |
| D3 — Deux mesures de dérive | Score prédit (test KS) pour **déclencher** ; distance par feature pour **diagnostiquer** |
| D4 — Données du challenger | Le dernier lot labellisé est coupé en deux : une moitié sert de jeu de test commun, jamais vue à l'entraînement ; choix comparé à deux variantes, meilleur coût |
| D5 — Un rejeu = une expérience MLflow | Le nom du modèle ne change pas, sinon l'API devrait redémarrer |
| D6 — Seuils calibrés | Voir §4 |
| D7 — Dashboard sur fichiers | Une seule source (`cycles.jsonl`), sans appel à MLflow ni à la base : le même dashboard sert au palier 2 |
| D8 — Rien de brut en ligne | Seul `cycles.jsonl` est publié, filtré par liste blanche ; les rapports Evidently restent en local, car leurs nuages de points contiennent des valeurs individuelles de clients |
| D9 — Pas d'API en ligne | Elle publierait un modèle entraîné sur les données Home Credit et referait le déploiement du Projet 8 ; l'API est montrée en direct, en local |
| D10 — Vitrine dans le portfolio | Hugging Face réserve désormais les Spaces Docker à l'offre payante : le dashboard tourne dans le navigateur (stlite) sur GitHub Pages, sans serveur ni coût |

---

## 4. Appui à la décision

L'enjeu n'est pas seulement d'automatiser, mais de rendre chaque décision **explicable** à quelqu'un qui n'est
pas data scientist. Quatre mécanismes y contribuent.

### Des règles explicites, et des seuils justifiés

- **Réentraîner** si le score dérive (test KS, p < 0,05) **et** si l'AUC baisse de plus de 0,013 **ou** si le coût
  augmente de plus de 0,035, par rapport à la performance de référence du modèle en place.
- **Promouvoir** le challenger si, sur le même jeu de test et chacun à son propre seuil, son coût est plus bas
  **et** son AUC n'est pas inférieure de plus de 0,005 à celle du champion. Sinon, refus tracé.
- **Revenir en arrière** en une commande : l'alias `@champion` revient à la version remplacée.

Les seuils ne sont pas choisis au jugé (décision D6). Sur les lots 1 et 2, sans dérive, 1 000 lots fictifs ont été
tirés au hasard (bootstrap) pour mesurer la variation naturelle de la performance d'un lot à l'autre. Le seuil est
le 95e centile de cette variation : une baisse plus forte a moins de 5 % de chances d'être due au hasard. C'est un
argument qu'on peut présenter au métier : **« on ne réagit qu'à ce qui dépasse le bruit normal »**.

Pourquoi deux conditions ? Avec 25 000 demandes par lot, le test de dérive est extrêmement sensible : il détecte
la dérive à chaque lot dès le lot 3. S'il décidait seul, on réentraînerait à chaque lot. La condition de
performance évite les réentraînements inutiles : aux lots 6 et 7, la dérive est là mais sans effet sur la
performance, et la boucle **ne fait rien**, à juste titre.

### Une comparaison équitable

Le champion et le challenger sont notés sur **les mêmes demandes**, qu'aucun des deux n'a vues à l'entraînement.
La décision ne dépend donc pas d'un jeu de test plus favorable à l'un des deux.

### Une traçabilité complète

Pour chaque version du modèle, on retrouve dans MLflow : la décision (promu, refusé, retiré), sa raison en clair,
la version affrontée, les métriques des deux modèles sur le jeu de test, et l'empreinte DVC des données
d'entraînement. Chaque cycle laisse aussi un rapport de dérive Evidently et une ligne de journal.

### Un dashboard qui chiffre la valeur de la boucle

Le dashboard répond aux questions du métier : quel modèle est en service, comment évolue sa performance, quand la
dérive est apparue, pourquoi on a réentraîné ou non. Surtout, chaque lot est aussi noté par le **modèle initial,
comme s'il n'avait jamais été remplacé**. On voit donc ce que la boucle rapporte, et non seulement ce qu'elle fait :

![Coût métier et AUC par lot, avec et sans la boucle](assets/boucle_avec_sans.png)

| Lot évalué | Dérive du score | Écart à la référence | Décision |
|---|---|---|---|
| 1–2 | non | dans le bruit normal | aucune action |
| 3 | oui | coût +0,040 | réentraînement, promu (coût 0,548 contre 0,562) |
| 4 | oui | coût +0,059 | réentraînement, promu (0,507 contre 0,591) |
| 5 | oui | AUC −0,025, coût +0,084 | réentraînement, promu (0,546 contre 0,580) |
| 6–7 | oui | dans la tolérance | **aucune action** : dérive sans conséquence |
| 8 | oui | coût +0,058 | réentraînement, promu (0,561 contre 0,607) |

Aucun challenger n'a été refusé dans ce scénario. Le mécanisme de refus est pourtant prêt et testé : une
régression du challenger serait refusée et tracée, sans toucher au modèle en service.

---

## 5. Contrôle du projet : délais, coûts, livrables, performance

### Délais

Les heures n'ont pas été chronométrées : la charge réelle est **estimée** a posteriori, étape par étape, à partir
des sessions de travail et des difficultés rencontrées.

| Étape | Charge prévue | Réalisé (dates) | Charge réelle estimée | Écart |
|---|---|---|---|---|
| 0 — Cadrage, besoins, audit | 5 h | Fiche de cadrage le 12/10 ; sujet validé le 24/11 | ≈ 5 h | = |
| 1 — Données, lots simulés, DVC | 6 h | 24/11 – 30/11 | ≈ 7 h | +1 h : prise en main de DVC, calibration de la dérive |
| 2 — Registre MLflow et API | 6 h | 30/11 | ≈ 6 h | = : code de l'API et du journal repris du Projet 8 |
| 3 — Boucle : dérive, réentraînement, promotion | 10 h | 01/12 | ≈ 12 h | +2 h : incompatibilité Evidently / pandas, calibration des seuils et second rejeu complet |
| 4 — Dashboard, Docker, tests, README | 6 h | 02/12 | ≈ 7 h | +1 h : bug aux seuils révélé par les tests, images Docker |
| **Sous-total technique (palier 1)** | **33 h** | **24/11 – 02/12** | **≈ 37 h** | **+4 h (+12 %)** |
| 5 — Rapport de conduite de projet | 8 h | 02/12 – en cours | en cours | |
| 6 — Carte mentale et portfolio | 14 h | Squelette du portfolio le 24/11 ; carte validée le 02/12 | ≈ 4 h pour la carte (refaite pour la lisibilité), portfolio en cours | |
| Palier 2 — Vitrine en ligne | 4 à 5 h | 05/12 | ≈ 6 h | +1 h : création du Space refusée (offre devenue payante), passage à une page du portfolio |
| 7 — Soutenance | 5 h | À venir | — | |

*Le sous-total prévu inclut les 5 h de cadrage, comme dans la fiche de cadrage (33 h de partie technique).*

**Deux écarts :**

- **Retard au démarrage.** Le travail technique a démarré le 24/11, jour de la validation du sujet par le mentor,
  six semaines après la fiche de cadrage. Le retard a été absorbé en concentrant la partie technique sur neuf
  jours (24/11 – 02/12), grâce à trois leviers prévus au cadrage : un **périmètre réduit** (21 features,
  `application_train` seul, orchestration par script), la **réutilisation** du code des Projets 6 et 8 (modèle,
  API, journal, dérive) et la **livraison par paliers** (le palier 1 suffit à la validation).
- **Léger dépassement de charge (+12 %).** Il vient de trois imprévus : la prise en main de DVC, seul outil
  nouveau ; l'incompatibilité entre Evidently et pandas ; et la calibration des seuils, qui a demandé un second
  rejeu complet. La réutilisation du code existant a compensé une partie de ces dépassements.

### Coûts

| Poste | Coût |
|---|---|
| Infrastructure (MLflow, Postgres, API, dashboard en local) | **0 €** |
| Outils (MLflow, DVC, Evidently, FastAPI, Streamlit, Docker) | **0 €**, open source |
| Vitrine en ligne (palier 2) | **0 €** : page du portfolio GitHub Pages ; un Space Hugging Face Docker aurait coûté ≈ 9 $/mois |
| Palier 3 (DagsHub, Neon, GitHub Actions) | **0 €** avec les offres gratuites (conditions de DagsHub à vérifier) |
| Calcul | Un rejeu complet prend 3 à 5 min sur un ordinateur portable ; un réentraînement ≈ 10 s |

### Livrables

| Livrable | Statut |
|---|---|
| Boucle MLOps (données, dérive, réentraînement, promotion, retour arrière) | **Livré** |
| API qui sert `@champion` avec rechargement à chaud | **Livré** |
| Dashboard de suivi et d'aide à la décision | **Livré** |
| `docker compose` : tout le palier 1 en une commande | **Livré** |
| Tests (72) et CI GitHub Actions | **Livré**, CI verte |
| README et documentation (cadrage, suivi, décisions) | **Livré** |
| Démonstration | **En direct en soutenance** ; la vidéo prévue a été abandonnée (décision du 02/12) |
| Rapport de conduite de projet | Ce document |
| Carte mentale | **Validée** par le mentor (02/12) |
| Portfolio (GitHub Pages) | En ligne, en cours de finalisation |
| Palier 2 (vitrine en ligne) | **Livré** : [dashboard en ligne](https://formation-ai-engineer.github.io/realisez-le-portfolio-d-AI-engineer/vitrine/) |
| Palier 3 (boucle en ligne) | Non commencé, optionnel |

### Performance : bilan des critères de succès

| Critère | Résultat | Preuve |
|---|---|---|
| La dérive est détectée et déclenche au moins un réentraînement | **Atteint** : dérive détectée dès le lot 3, 4 réentraînements | Dashboard, runs MLflow de suivi |
| Le modèle promu récupère une partie de la performance perdue | **Atteint** : au lot 8, coût 0,604 contre 0,766 sans boucle (−21 %), AUC 0,737 contre 0,693 | Dashboard (comparaison avec et sans boucle) |
| Chaque version est traçable | **Atteint** : empreintes DVC, paramètres, métriques, décision et raison sur chaque version | MLflow Model Registry |
| Le cycle se rejoue de zéro en une commande | **Atteint** : `run_cycle.py --all`, 3 à 5 min ; trois rejeux donnent les mêmes décisions | `reports/` |
| Les tests passent en CI | **Atteint** : 72 tests, ruff, construction des images Docker | GitHub Actions |

### Risques : prévus et constatés

| Risque identifié au cadrage | Ce qui s'est passé |
|---|---|
| Réentraînement trop lent | Ne s'est pas produit : ≈ 10 s grâce au périmètre réduit |
| Dérive simulée trop faible pour être détectée | Évité par la calibration sur les lots 1 et 2 (décision D2) |
| Le challenger ne bat jamais le champion | Ne s'est pas produit ; le refus reste prêt et testé |
| Mise en ligne plus longue que prévu | Évité en s'arrêtant au palier 1, livré à temps |
| Le mentor refuse l'extension d'un projet passé | Ne s'est pas produit : sujet validé le 24/11 |

Deux problèmes non prévus ont été rencontrés et résolus :

- **Incompatibilité de versions** : Evidently ne fonctionne pas avec pandas 3.1. La version de pandas a été
  bornée dans les dépendances.
- **Bug aux seuils, trouvé par les tests** : en virgule flottante, 0,760 − 0,747 ne vaut pas exactement 0,013. Une
  baisse égale au seuil déclenchait donc un réentraînement, alors que la règle dit « au-delà ». Les tests des cas
  limites l'ont révélé ; les comparaisons tolèrent désormais 10⁻⁹. Sans effet sur les résultats, mais les règles
  font maintenant exactement ce qu'elles annoncent.

---

## 6. Bilan et enseignements

### Ce qui a bien fonctionné

- **Le cadrage par paliers** a protégé le projet du retard de démarrage : à tout moment, il y avait une version
  présentable, et la question n'était jamais « est-ce que ça marchera ? » mais « jusqu'où va-t-on ? ».
- **Partir de l'audit** a donné une direction claire : les limites du Projet 8, et ses propres recommandations, ont
  directement défini ce qu'il fallait construire.
- **Mesurer la valeur, pas seulement l'activité** : la comparaison avec le modèle jamais remplacé transforme
  « quatre modèles ont été promus » en « le coût a baissé de 21 % ». C'est cet argument qui parle au métier.
- **Noter chaque décision au moment où elle est prise** (D1 à D7, avec la raison et les alternatives) : ce rapport
  s'est écrit en grande partie à partir de la fiche de suivi.

### Ce que je ferais différemment

- **Suivre les heures passées dès le premier jour**, et pas seulement les dates : les charges réelles de ce
  rapport sont des estimations, et le contrôle des délais serait plus précis avec un relevé.
- **Prévoir une marge pour les outils nouveaux et les mises à jour de versions** : DVC et l'incompatibilité
  Evidently / pandas expliquent l'essentiel du dépassement.
- **Calibrer les seuils avant le premier rejeu complet**, et non après : le premier rejeu a tourné avec des seuils
  provisoires.
- **Écrire les tests des cas limites dès l'écriture des règles** : le bug des seuils aurait été évité d'emblée.

### Limites de la solution

- Le **scénario est simulé** : la dérive est injectée, et le délai d'arrivée des labels (un lot) est idéalisé. En
  production, un défaut de paiement se constate des mois plus tard ; il faudrait alors s'appuyer davantage sur la
  dérive et sur des indicateurs avancés.
- Les **seuils sont calibrés sur deux lots** seulement : au lot 3, le déclenchement se fait avec une marge faible
  (coût +0,040 pour un seuil de 0,035), et le gain du challenger y est faible aussi.
- Le **modèle utilise 21 features** au lieu de 804 : son AUC est plus basse qu'au Projet 8. Le sujet était la
  boucle, pas la performance absolue.
- La boucle est **lancée par un script**, pas par un ordonnanceur. En production, elle serait confiée à Airflow ou
  à GitHub Actions (palier 3).

### Suites possibles

1. **Palier 3** : faire tourner la même boucle en ligne (DagsHub, Neon, GitHub Actions), sans changer le code.
2. Ajouter une **validation humaine** avant promotion, pour les changements de modèle à fort enjeu.
