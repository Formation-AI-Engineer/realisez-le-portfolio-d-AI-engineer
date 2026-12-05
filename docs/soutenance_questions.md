# Soutenance — questions-réponses attendues (10 min de discussion)

> Projet 15 · Lamine CAMARA · support personnel pour la soutenance
> L'évaluateur joue **Charlotte**, ma manager. Les six thèmes viennent de l'énoncé : gestion de projet, choix
> techniques, apport du portfolio, évolution de la représentation du métier, objectif professionnel, compétences
> acquises et axes d'amélioration.
> Sources des chiffres : [rapport](rapport_conduite_projet15.md), [fiche de suivi](fiche_taches_projet15.md).

**Règle pour répondre :** une phrase de réponse directe, puis **une** preuve (un chiffre, une décision, un projet),
puis s'arrêter. Si je ne sais pas : le dire, puis dire comment je le vérifierais.

---

## 1. Gestion de projet

**« Tu as démarré avec six semaines de retard. Comment as-tu tenu le délai ? »**
Avec trois leviers prévus dès le cadrage : un **périmètre réduit** (21 features, `application_train` seul,
orchestration par script), la **réutilisation** du code des Projets 6 et 8, et une **livraison par paliers**, où
chaque palier est présentable seul. La partie technique a tenu en neuf jours (24/11 – 02/12).

**« Ta charge réelle par rapport à l'estimation ? »**
≈ 37 h pour 33 h prévues sur la partie technique, soit **+12 %**. Trois causes : la prise en main de DVC, seul outil
nouveau ; l'incompatibilité entre Evidently et pandas 3.1 ; un second rejeu complet pour calibrer les seuils. La
vitrine en ligne a pris ≈ 6 h pour 4 à 5 h prévues. Limite honnête : les heures sont **estimées a posteriori**,
je ne les ai pas relevées au jour le jour. C'est la première chose que je changerais.

**« Comment as-tu identifié les besoins ? »**
En partant des parties prenantes : direction des risques, métier, équipe data, conformité. Leurs besoins se
résument en deux exigences : un modèle fiable **sans intervention manuelle**, et **pouvoir justifier chaque
changement** de modèle. Puis l'audit du P8 a montré ce qui manquait pour y répondre.

**« Qu'est-ce que l'audit de l'existant t'a apporté ? »**
La direction du projet. Le P8 détectait la dérive, mais **rien ne suivait l'alerte**. Il n'avait pas de labels, une
référence de 100 lignes jamais rafraîchie, un modèle figé dans un fichier. Chaque ligne de l'audit est devenue une
fonctionnalité du P15.

**« Comment savais-tu que le projet était réussi ? »**
Par **cinq critères fixés au cadrage**, avant de coder : dérive détectée et réentraînement déclenché ; performance
récupérée ; versions traçables ; scénario rejouable en une commande ; tests verts en CI. Les cinq sont atteints.

**« Tu as abandonné une partie du plan. Pourquoi ? »**
La mise en ligne complète de la boucle était prévue en option, « s'il reste du temps ». Pendant le projet, les
offres gratuites ont changé : les Spaces Docker de Hugging Face sont devenus payants, DagsHub a fermé les
inscriptions. Refaire le plan aurait coûté une dizaine d'heures pour une compétence que l'énoncé n'évalue pas.
J'ai mis ce temps sur la soutenance. La vitrine, elle, est livrée autrement : le dashboard tourne dans le
navigateur, sur le portfolio, à 0 €.

**« Quels risques avais-tu prévus ? »**
Cinq, avec leur parade : réentraînement trop lent, dérive trop faible, challenger qui ne bat jamais le champion,
mise en ligne trop longue, sujet refusé par le mentor. Aucun ne s'est réalisé. Deux problèmes imprévus sont
arrivés, l'incompatibilité Evidently/pandas et un bug aux seuils, et ont été résolus.

---

## 2. Choix techniques

**« Pourquoi MLflow Model Registry plutôt qu'un fichier de modèle ? »**
Grâce à l'**alias `@champion`**, l'API charge toujours « le modèle en service » sans connaître sa version. Promouvoir
ou revenir en arrière revient à déplacer l'alias, **sans redéployer** l'API. Avec un fichier `.joblib` comme au P8,
chaque changement demandait un redéploiement.

**« Pourquoi deux conditions pour réentraîner ? La dérive ne suffit pas ? »**
Non. Avec 25 000 demandes par lot, le test KS détecte une dérive **à chaque lot** dès le lot 3. S'il décidait seul,
on réentraînerait à chaque lot. La condition de performance évite les réentraînements inutiles : aux lots 6 et 7,
la dérive est là mais sans effet, et la boucle ne fait rien. **Une dérive n'est un problème que si elle coûte.**

**« D'où viennent tes seuils, 0,013 et 0,035 ? »**
Ils ne sont pas choisis au jugé. Sur les lots 1 et 2, sans dérive, j'ai tiré 1 000 lots fictifs (bootstrap) pour
mesurer la variation naturelle d'un lot à l'autre. Le seuil est le **95e centile** : une baisse plus forte a moins
de 5 % de chances d'être due au hasard. Pour le métier : « on ne réagit qu'à ce qui dépasse le bruit normal ».

**« Comment es-tu sûr que le challenger est vraiment meilleur ? »**
Les deux modèles sont notés **sur les mêmes demandes**, qu'aucun des deux n'a vues à l'entraînement : la moitié du
dernier lot labellisé. Le challenger est promu si son coût est plus bas **et** si son AUC ne baisse pas de plus de
0,005. Sinon, le refus est tracé et le champion reste en place.

**« Aucun challenger n'a été refusé. Ton mécanisme de refus marche-t-il ? »**
Oui : il est **testé**, avec des retours arrière successifs v3 → v2 → v1, puis un refus. Dans ce scénario, la
dérive est forte et chaque réentraînement aide, d'où quatre promotions. C'est d'ailleurs un risque que j'avais
noté au cadrage, avec sa parade : un refus aurait été un résultat documenté, pas un échec.

**« Pourquoi des données simulées ? »**
Il n'y a pas de vrai trafic de production, et surtout pas de labels : en vrai, on sait qu'un crédit fait défaut
des mois plus tard. J'ai donc simulé 8 semaines : une référence, puis des lots où le bureau de crédit change le
calcul de deux scores externes et où les montants suivent l'inflation. La dérive est **injectée et calibrée**, ce
que je présente comme une limite.

**« Pourquoi seulement 21 features au lieu des 804 du P6 ? »**
Le sujet est la **boucle**, pas la performance absolue. 13 des 30 features surveillées au P8 venaient de tables
jointes. Avec `application_train` seul, un réentraînement prend ≈ 10 s au lieu de plusieurs minutes, ce qui rend
le scénario rejouable en 3 à 5 min. Contrepartie : l'AUC est plus basse qu'au P8.

**« Pourquoi pas Airflow ? »**
Je l'ai déjà mis en œuvre au P12. Pour rejouer un scénario, un script suffit (`run_cycle.py`), et il garde le code
du cycle indépendant de l'ordonnanceur. En production, Airflow ou un GitHub Actions planifié lancerait un cycle
par semaine **sans changer le code du cycle**, seulement son déclenchement.

**« À quoi sert DVC ici ? »**
À savoir **sur quelles données chaque modèle a été entraîné**. L'empreinte DVC des données est enregistrée sur
chaque version du modèle dans MLflow. Les données restent hors de Git : elles sont privées (compétition Kaggle).

**« Comment passerais-tu en production ? »**
Toutes les adresses passent par des variables d'environnement, donc le code ne change pas. Il faut un MLflow
hébergé, une base en ligne pour le journal, l'API sur un service web, et un ordonnanceur pour le cycle
hebdomadaire. J'ajouterais une **validation humaine** avant les promotions à fort enjeu, et des labels réels
arrivant avec leur vrai délai.

**« Et la conformité, les données personnelles ? »**
Les données Home Credit ne sortent jamais du poste : ni dans Git, ni en ligne. La vitrine ne publie que des
**métriques agrégées** par lot, contrôlées par une liste blanche. Les rapports Evidently restent en local, car ils
contiennent des valeurs individuelles. Pour l'audit, chaque décision de modèle est tracée avec ses données.

**« Ta démo est en ligne. Comment marche-t-elle sans serveur ? »**
Avec stlite, qui fait tourner Streamlit dans le navigateur grâce à Pyodide (Python compilé en WebAssembly). C'est
le **même code** que le dashboard local, sur les résultats exportés d'un rejeu. Coût nul, mais un premier
chargement de 10 à 30 s.

---

## 3. Ce que la réalisation du portfolio m'a apporté

**« Qu'est-ce que ce portfolio t'a apporté ? »**
Relire tout le parcours d'un coup m'a montré un fil que je ne voyais pas projet par projet : **mon expérience de
développeur n'est pas un passé à dépasser, c'est ce qui rend mes modèles exploitables**. Évaluer mon niveau
compétence par compétence, avec une preuve pour chacune, m'a aussi montré précisément ce qu'il me reste à
apprendre.

**« Et la rédaction du rapport ? »**
Elle m'a obligé à **justifier chaque décision**. J'ai noté les décisions au fil de l'eau (D1 à D10, datées, avec
les alternatives) et le rapport s'est écrit en grande partie à partir de ces notes. C'est une habitude que je garde.

**« Pourquoi GitHub Pages plutôt qu'un PDF ? »**
Il est en ligne et donc partageable avec un recruteur. Il est versionné avec le code, et le rapport y est généré
depuis la même source que dans le dépôt, donc il n'y a pas deux versions à tenir à jour. Et je peux y intégrer le
dashboard interactif.

**« Comment as-tu travaillé l'accessibilité ? »**
J'ai remplacé la carte mentale et la frise générées automatiquement, illisibles (nœuds superposés), par des mises
en page fixes. J'ai ajouté une version texte de la carte, des textes alternatifs, des niveaux écrits en toutes
lettres en plus des jauges (pour ne pas dépendre de la couleur), un thème clair et sombre, et une frise adaptée au
téléphone.

---

## 4. Évolution de ma représentation du métier

**« Comment vois-tu le métier d'AI Engineer aujourd'hui ? »**
Au départ, je le voyais comme un développeur qui sait entraîner des modèles. Aujourd'hui, **le modèle est la plus
petite partie du travail**. Ce qui décide du succès, c'est ce qu'il y a autour : les données, le contrat
d'interface, la surveillance, la conformité, et la capacité à expliquer une décision.

**« Un exemple concret de ce changement ? »**
Au P6, la performance est devenue un **coût** : un mauvais client accepté coûte dix fois plus qu'un bon client
refusé. À partir de là, la discussion technique et la discussion métier sont la même discussion. Le P15 en est la
suite : je ne dis pas « quatre modèles promus », je dis « **−21 % de coût** ».

**« Qu'est-ce qui t'a le plus surpris ? »**
Que **savoir dire non** fasse partie du métier. Au P14, l'agent de triage atteignait ses critères d'exactitude,
mais donnait 8 réponses dangereuses sur 29 cas neufs sans garde-fous. Mon verdict a été : oui pour la
démonstration, non pour de vrais patients.

---

## 5. Objectif professionnel

**« Que cherches-tu ? »**
Un poste d'**AI Engineer** ou d'**ingénieur MLOps**, là où l'on met des modèles en production et où on les fait
vivre. Mon expérience de développeur (API, tests, CI/CD, maintenance en production) y compte autant que mes
compétences en modélisation.

**« Pourquoi le MLOps plutôt que la data science ? »**
C'est là que mes 15 ans de développement sont un atout direct, et c'est là que beaucoup de projets d'IA échouent :
entre le notebook et la production. Le P15 montre exactement ce que je sais faire : un modèle qui reste fiable dans
le temps, et des décisions explicables.

**« Quel type d'entreprise ? »**
Une entreprise qui a déjà des modèles, ou qui veut en mettre en production, et qui a besoin de les fiabiliser :
banque, assurance, secteur public. Ce sont des secteurs que je connais par mes missions (URSSAF, EDF, La Poste,
BNP Paribas).

---

## 6. Compétences acquises et axes d'amélioration

**« Quelles compétences as-tu acquises ? »**
Le machine learning supervisé et la métrique métier (P3, P4, P6), la mise en production et la surveillance (P5,
P8), le cycle de vie des modèles avec MLflow et DVC (P6, P15), les LLM (RAG, agents) au niveau Pratique, et le
cadrage d'un projet IA (P9). Chaque niveau du portfolio renvoie à une preuve.

**« Quels sont tes axes d'amélioration ? »**
- **Le cloud pour l'IA** (SageMaker, Vertex AI, Azure ML) : mes déploiements sont restés sur Hugging Face et Modal.
- **L'orchestration à grande échelle** (Kubernetes) : mes projets tiennent dans `docker compose`.
- **Le fine-tuning et le service de LLM** : je n'en ai que des notions (P14).
- **Les statistiques appliquées** : tests et intervalles de confiance, pour justifier un seuil avec plus de rigueur.

**« Comment vas-tu progresser ? »**
Un projet concret par axe plutôt que de la théorie. Par exemple, faire tourner la boucle du P15 sur un cloud
managé, avec un ordonnanceur : c'est la suite naturelle du projet.

**« Avec du recul, que ferais-tu différemment ? »**
Fixer le critère de succès avant de commencer (je le faisais trop tard sur mes premiers projets), chercher la
fuite d'information dès l'exploration (P3), écrire les tests des cas limites en même temps que les règles (P15),
et relever mes heures dès le premier jour.

**« Tes soft skills ? »**
La **rigueur** (chaque décision justifiée et tracée), l'**autonomie** (projet mené seul, avec arbitrages), la
**pédagogie** (traduire un résultat technique en conséquence métier), et l'**esprit critique** (un score trop
bon est une alerte avant d'être un résultat).

---

## Questions pièges à préparer

| Question | Réponse courte |
|---|---|
| « Ton modèle a une AUC de 0,74 seulement. » | 21 features au lieu de 804 : le sujet est la boucle. L'important est l'écart : 0,737 avec la boucle, 0,693 sans. |
| « Les labels arrivent une semaine après, c'est irréaliste. » | Oui, c'est idéalisé ; je le présente comme une limite. En crédit, il faudrait des indicateurs avancés (retards de paiement) en attendant les défauts. |
| « Si le nouveau modèle est pire en production ? » | Retour arrière en une commande : l'alias revient à la version précédente, l'API la recharge sans redémarrer. |
| « Pourquoi ne pas réentraîner toutes les semaines, tout simplement ? » | Chaque changement de modèle doit être justifié auprès du métier et de la conformité. Ne changer que si ça coûte, c'est moins de changements à expliquer. |
| « Qui valide une promotion ? » | Aujourd'hui, la règle. En production, j'ajouterais une validation humaine pour les changements à fort enjeu ; c'est noté dans les suites. |
| « Tu as fait ce projet seul ? » | Oui, avec mon mentor pour la validation du sujet et de la carte mentale. |
