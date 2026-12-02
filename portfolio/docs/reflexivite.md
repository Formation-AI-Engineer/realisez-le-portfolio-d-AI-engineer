# Réflexivité

Ce que ce parcours m'a appris, ce que je ferais autrement, et ce qu'il me reste à travailler.

## Ce que la formation m'a apporté

J'ai commencé ce parcours avec quinze ans de développement logiciel. Je savais livrer une
application testée, déployée, maintenue. Il me manquait tout ce qui rend un modèle utile :
formuler un problème métier en problème d'apprentissage, choisir une métrique qui a du sens,
savoir quand un résultat est trop beau pour être vrai, et faire vivre un modèle après sa mise en
production.

Les projets ont couvert ce chemin dans l'ordre : consommer un modèle existant (P2),
construire et évaluer des modèles (P3, P4, P6, P10, P11), les mettre en production et les
surveiller (P5, P8, P12), puis passer aux LLM et aux agents (P7, P13, P14). Le cadrage du P9 et
le projet personnel (P15) m'ont fait travailler l'autre moitié du métier : décider quoi
construire, et le justifier.

## Comment ma perception du métier a évolué

**Au départ**, je voyais l'AI Engineer comme un développeur qui sait entraîner des modèles :
l'essentiel du travail, c'était le modèle.

**Aujourd'hui**, je pense l'inverse : **le modèle est la plus petite partie du travail**. Ce qui
décide du succès, c'est ce qu'il y a autour : l'accès aux données et leur réconciliation entre
systèmes, le contrat d'interface, la surveillance de la dérive, la conformité, et la capacité à
expliquer une décision au métier.

Trois idées ont changé ma façon de travailler :

- **La performance n'est pas un score, c'est un coût.** Tant qu'on compare des modèles sur une
  métrique abstraite, on ne parle pas encore du problème de l'entreprise. Au P6, le jour où l'on
  écrit qu'un mauvais client accepté coûte dix fois plus qu'un bon client refusé, la discussion
  technique et la discussion métier deviennent la même discussion.
- **La valeur de l'IA se situe là où elle change une décision.** Un modèle dont la probabilité
  ne sert à rien décider ne crée aucune valeur, quelle que soit sa performance.
- **Mon rôle est de traduire dans les deux sens** : traduire un objectif métier en critère
  mesurable, et traduire un résultat technique en conséquence pour l'entreprise.

## Ce que j'ai appris de mes erreurs

**Un score trop bon est une alerte avant d'être un résultat (P3).** Mes premiers modèles de
consommation énergétique étaient excellents, trop. Le jeu de données contenait la consommation
d'électricité, celle de gaz et les émissions de CO₂ : des composantes directes de la cible. Le
modèle ne prédisait rien, il recomposait. Depuis, devant une bonne performance, ma première
question n'est pas « peut-on faire mieux ? » mais « d'où vient l'information ? ».

**Une donnée manquante est souvent une information (P3).** 36 % des bâtiments n'avaient pas de
score ENERGY STAR. L'absence n'était pas due au hasard : certains types de bâtiments ne sont
jamais éligibles à ce programme. On ne traite pas une donnée manquante sans comprendre le
processus métier qui l'a rendue manquante, et ce n'est pas un data scientist seul qui peut le
savoir.

**Un bon score moyen peut cacher l'erreur la plus grave (P10).** Le semi-supervisé améliorait le
F1 de 0,906 à 0,929. Mais sur un jeu de test indépendant, le recall tombait à 0,62 : plus d'une
tumeur sur trois serait manquée. Je mesure désormais sur des données vraiment indépendantes, avec
la métrique de l'erreur qui coûte le plus cher.

**Savoir dire non fait partie du métier (P14).** L'agent de triage aux urgences atteignait ses
critères d'exactitude (86,5 % des niveaux justes, 1,2 % de sous-triage). Mais seul, le modèle
donnait 8 réponses dangereuses sur 29 cas neufs ; avec les garde-fous, il en restait une. J'ai
fixé les critères d'acceptation avant le test, puis rendu un verdict tranché : oui pour la
démonstration, non pour un usage avec de vrais patients (hébergement non certifié pour les
données de santé, pas de validation clinique). Un bon résultat moyen ne suffit pas quand une
seule erreur peut coûter cher.

## Ce que je ferais différemment

- **Écrire le critère de succès avant de commencer.** Le P9 m'a montré qu'un critère binaire,
  fixé à l'avance, évite le « POC infini » qu'on améliore sans fin parce que personne n'a dit ce
  qui serait suffisant. Sur mes premiers projets, je le fixais trop tard.
- **Chercher la fuite d'information dès l'exploration**, et pas quand les résultats semblent
  suspects.
- **Tester les cas limites en même temps que les règles.** Au P15, les tests aux seuils ont révélé
  un bug de comparaison en virgule flottante ; écrits plus tôt, ils l'auraient évité.
- **Relever mes heures dès le premier jour.** Au P15, j'ai dû estimer la charge réelle a
  posteriori.

## Progrès et axes d'amélioration

**Les progrès que je vois déjà :**

- je pense d'abord au coût de l'erreur, puis à la métrique ;
- je documente chaque décision avec sa raison et ses alternatives, ce qui rend mes projets
  explicables et reprenables ;
- je sais aller du besoin à un système en production, surveillé, et qui se corrige seul (P15).

**Ce que je veux approfondir :**

- **le cloud pour l'IA** (AWS SageMaker, Azure ML, Google Vertex AI) : mes déploiements sont
  restés sur Hugging Face Spaces et Modal ;
- **l'orchestration à grande échelle** (Kubernetes) : mes projets tiennent dans `docker compose` ;
- **le fine-tuning et le service de LLM** : je n'en ai que des notions (P14) ;
- **les statistiques appliquées** : tests, intervalles de confiance, plans d'expérience, pour
  justifier un seuil ou un résultat avec plus de rigueur.

## Ce que ce portfolio m'a apporté

Le construire m'a obligé à relire tout le parcours d'un coup. J'y ai vu un fil que je ne voyais
pas projet par projet : mon expérience de développeur (tests, CI/CD, maintenance en production)
n'est pas un passé à dépasser, c'est ce qui rend mes modèles exploitables. Évaluer honnêtement
mon niveau, compétence par compétence, m'a aussi montré précisément ce qu'il me reste à
apprendre.

## Mon objectif

Un poste d'**AI Engineer** ou d'**ingénieur MLOps**, où l'on met des modèles en production et où
on les fait vivre : là où mon expérience de développeur compte autant que mes compétences en
modélisation.
