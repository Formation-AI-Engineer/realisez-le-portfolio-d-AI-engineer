# Soutenance — plan de présentation (15 min)

> Projet 15 · Lamine CAMARA · support personnel pour la soutenance
> Format (énoncé) : 15 min de présentation (de 10 à 20 min, hors de ces bornes la soutenance peut être refusée),
> 10 min de discussion où l'évaluateur joue **Charlotte**, 5 min de débrief.

**Consigne de l'énoncé :** « Présentez votre portfolio. Rappelez rapidement la méthodologie que vous avez suivie pour
le construire puis déroulez votre profil, vos compétences, les projets que vous avez menés et le projet personnel.
Insistez sur la gestion de projet : la réflexion sur les besoins, l'élaboration de la solution, le bilan de cette
solution. Décrivez ce que ce travail de rédaction et de réflexivité vous a apporté. »

**Support :** le portfolio en ligne lui-même, pas de diaporama. Je parle à Charlotte, ma manager : je présente mon
dossier de candidature pour une mission.
<https://formation-ai-engineer.github.io/realisez-le-portfolio-d-AI-engineer/>

## Minutage

| # | Partie | Écran | Durée | Fin à |
|---|---|---|---|---|
| 1 | Introduction et méthodologie | Accueil, puis carte mentale | 1 min 30 | 1:30 |
| 2 | Profil | Parcours (frise) | 1 min | 2:30 |
| 3 | Compétences | Compétences (jauges) | 1 min 30 | 4:00 |
| 4 | Projets du parcours | Projets (P6, P8, P14) | 2 min | 6:00 |
| 5 | Projet personnel : besoins et audit | Projet personnel, Rapport §1–2 | 1 min 30 | 7:30 |
| 6 | Projet personnel : solution | Projet personnel (schéma, règles) | 1 min 30 | 9:00 |
| 7 | **Démo** | Dashboard, MLflow, API | 2 min 30 | 11:30 |
| 8 | Projet personnel : bilan | Rapport §5 (délais, coûts, critères) | 1 min 30 | 13:00 |
| 9 | Réflexivité et apport du portfolio | Réflexivité | 1 min 30 | 14:30 |
| 10 | Conclusion : objectif | Accueil, contact | 30 s | 15:00 |

**Repères de temps :** à **6:00** je dois ouvrir le projet personnel ; à **11:30** la démo doit être finie. Si je
suis en retard, je raccourcis la partie 4 (un seul projet, le P8) et la partie 9 (deux idées au lieu de trois).

---

## 1. Introduction et méthodologie (1 min 30)

🖥 Accueil du portfolio, puis page **Carte mentale**.

- « Bonjour Charlotte. Tu m'as proposé de préparer ma candidature pour une mission : voici mon portfolio. »
- Qui je suis, en une phrase : **15 ans de développement full stack**, reconverti en **AI Engineer**.
- **Méthodologie**, en trois temps, comme tu me l'avais conseillé :
  1. **Carte mentale d'abord** : projets, compétences et niveaux, soft skills, réflexivité. Elle a été validée par
     mon mentor, puis refaite pour être lisible (mise en page fixe, version texte pour l'accessibilité).
  2. **Choix du support** : un site **GitHub Pages** (MkDocs Material), parce qu'il est en ligne, versionné avec
     le code, et que le rapport y est **généré depuis la même source** que dans le dépôt.
  3. **Soin de l'ergonomie et de l'accessibilité** : jauges de niveau, frise, thème clair et sombre, textes
     alternatifs, adapté au téléphone.

## 2. Profil (1 min)

🖥 Page **Parcours**, la frise.

- Grands comptes : URSSAF, EDF, La Poste, BNP Paribas. Java, PHP, Angular, en mission longue.
- Ce que j'apporte à un projet d'IA : **le réflexe production** (API testée, conteneurisée, CI/CD),
  **la maintenance dans la durée**, **le dialogue avec le métier** (spécifications, recette).
- Langues, en bas de page : anglais **technique** (documentation, articles, rédaction technique).
- Transition : « Ce socle explique où je suis fort, et où je progresse : c'est ce que montrent les jauges. »

## 3. Compétences (1 min 30)

🖥 Page **Compétences**.

- Trois niveaux : Notions, Pratique, Maîtrise. **Chaque niveau renvoie à une preuve** (un projet, un livrable).
- **Maîtrise** : API, Docker, tests et CI/CD. C'est mon métier d'origine, appliqué aux modèles.
- **Pratique** : ML supervisé, MLflow, monitoring de dérive, RAG, agents, DVC (passé en Pratique grâce au P15).
- **Notions**, assumées : fine-tuning de LLM. Le cloud IA (SageMaker, Vertex AI) est mon prochain axe.

## 4. Projets du parcours (2 min)

🖥 Page **Projets** : faire défiler, puis s'arrêter sur trois projets.

« 13 projets, du premier appel d'API au fine-tuning d'un LLM. J'en retiens trois, qui mènent au projet personnel. »

- **P6, scoring crédit** : le jour où l'on écrit qu'un mauvais client accepté coûte **dix fois plus** qu'un bon
  client refusé, la performance devient un **coût**. Ce coût métier est la métrique de tout le P15.
- **P8, mise en production et monitoring** : API, journal des prédictions, détection de dérive avec Evidently.
  **Mais la chaîne s'arrête à l'alerte** : c'est le point de départ du P15.
- **P14, fine-tuning d'un LLM de triage** : critères fixés avant le test, verdict tranché, « oui pour la démo,
  non pour de vrais patients ». **Savoir dire non** fait partie du métier.

## 5. Projet personnel : besoins et audit (1 min 30)

🖥 Page **Projet personnel**, section « Le besoin », puis **Rapport** §1 et §2.

- **Le problème** : le modèle de Prêt à Dépenser se dégrade quand les données changent (un bureau de crédit modifie
  son score, l'inflation fait monter les montants). Au P8, on le voit, mais **personne n'agit**.
- **Les besoins** (4 parties prenantes) se résument en deux exigences :
  **un modèle fiable sans intervention manuelle**, et **pouvoir justifier chaque changement de modèle**.
- **L'audit du P8** (tableau) : dérive détectée sans action, pas de labels, référence de 100 lignes jamais
  rafraîchie, modèle figé dans un fichier `.joblib`, contrôles manuels.
- **Les contraintes** : 60 h en 3 semaines avec un démarrage tardif, données privées, coût nul. D'où un
  **périmètre réduit** (21 features), la **réutilisation** du code P6/P8 et une **livraison par paliers**.

## 6. Projet personnel : solution (1 min 30)

🖥 Page **Projet personnel**, schéma de la boucle et règles de décision.

- **La boucle** : un lot arrive, l'API le note avec le modèle `@champion`, on mesure la dérive et la performance
  sur le lot précédent ; si ça se dégrade, on entraîne un challenger ; s'il fait mieux, on le promeut.
- **Trois règles explicites**, pour qu'une décision soit explicable au métier :
  - *réentraîner* si le score dérive **et** si la performance baisse au-delà du bruit normal (seuils calibrés
    sur les lots sans dérive : 95e centile) ;
  - *promouvoir* seulement si le challenger fait mieux **sur le même jeu de test** ;
  - *revenir en arrière* en déplaçant un alias, sans redéployer.
- **Choix techniques** : MLflow Model Registry (alias `@champion`), DVC, Evidently, FastAPI, PostgreSQL,
  Streamlit, Docker Compose, tests et CI. Alternative écartée : machine virtuelle cloud, trop longue à configurer
  pour le délai.

## 7. Démo (2 min 30)

Déroulé détaillé, préparation et plan de secours : [`soutenance_demo.md`](soutenance_demo.md).

Message à faire passer : **la boucle tourne, elle décide seule, et chaque décision est expliquée.**

## 8. Projet personnel : bilan (1 min 30)

🖥 **Rapport** §5, puis retour sur le résultat chiffré.

- **Résultat** : au lot 8, coût métier **0,604 avec la boucle contre 0,766 sans (−21 %)**, AUC 0,737 contre
  0,693. 4 réentraînements, 4 promotions ; deux lots où la dérive est détectée sans effet sur la performance,
  et où la boucle **ne fait rien, à juste titre**.
- **Critères de succès** : les cinq fixés au cadrage sont atteints.
- **Délais** : démarrage six semaines après le cadrage (validation du sujet le 24/11), partie technique tenue
  en neuf jours. **≈ 37 h pour 33 h prévues (+12 %)**, à cause de DVC (outil nouveau), d'une incompatibilité
  Evidently/pandas et d'un second rejeu pour calibrer les seuils.
- **Coûts** : **0 €**. La vitrine en ligne tourne dans le navigateur, sur le portfolio.
- **Arbitrage** : la mise en ligne complète prévue en option a été abandonnée. Les offres gratuites ont changé
  pendant le projet (Spaces Docker de Hugging Face devenus payants, inscriptions DagsHub fermées). J'ai réévalué,
  et mis le temps sur la soutenance : **c'est la livraison par paliers qui joue son rôle**.

## 9. Réflexivité et apport du portfolio (1 min 30)

🖥 Page **Réflexivité**.

- **Ma vision du métier a changé** : je voyais l'AI Engineer comme un développeur qui entraîne des modèles.
  Aujourd'hui, **le modèle est la plus petite partie du travail** : données, contrat d'interface, surveillance,
  conformité, et capacité à expliquer une décision.
- **Ce que la rédaction m'a apporté** : écrire le rapport m'a forcé à **justifier chaque décision** (D1 à D10,
  datées, avec les alternatives). Relire tout le parcours d'un coup m'a montré un fil : mon passé de développeur
  n'est pas à dépasser, c'est **ce qui rend mes modèles exploitables**.
- **Ce que je ferais différemment** : écrire les tests aux cas limites en même temps que les règles (ils ont
  trouvé un vrai bug, mais tard), et relever mes heures dès le premier jour.

## 10. Conclusion : objectif (30 s)

🖥 Accueil, section « Ce que je cherche », puis contact.

- « Je cherche un poste d'**AI Engineer** ou d'**ingénieur MLOps**, là où l'on met des modèles en production et
  où on les fait vivre. Ce projet en est l'exemple : un modèle qui ne se contente pas d'être déployé, mais qui
  reste fiable dans le temps. »
- « Merci, je suis prêt pour tes questions. »
