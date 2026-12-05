# Projet personnel : boucle MLOps fermée

!!! success "Palier 1 livré (02/12/2026)"
    Toute la boucle tourne en local avec `docker compose`. La démonstration se fait en direct en
    soutenance. La conduite du projet est détaillée dans le [rapport](rapport.md).

## Le besoin

Au [Projet 8](projets.md#p8), le modèle de scoring crédit de **Prêt à Dépenser** est en
production et sa dérive est surveillée. Mais la chaîne s'arrête à l'alerte : personne ne réagit
automatiquement, et le modèle se dégrade.

Le métier attend deux choses :

- garder un modèle fiable dans le temps, sans intervention manuelle à chaque dérive ;
- pouvoir **justifier chaque changement de modèle**.

## Le résultat

Scénario simulé : 8 lots hebdomadaires de 25 000 demandes. À partir du lot 3, le bureau de crédit
change le calcul de deux scores externes et les montants suivent l'inflation. Sans réaction, le
modèle se dégrade de lot en lot ; avec la boucle, il est réentraîné et remplacé quatre fois.

![Coût métier et AUC par lot, avec et sans la boucle](assets/boucle_avec_sans.png)

[Ouvrir le dashboard en ligne](vitrine/index.html){ .md-button .md-button--primary }
Le dashboard de la boucle tourne directement dans le navigateur, sur les résultats de ce rejeu :
versions, performance et dérive par lot, décisions. Seules des métriques agrégées y sont publiées.
Le premier chargement prend de 10 à 30 s.

<div class="grid cards" markdown>

-   **−21 % de coût métier**

    ---

    Au lot 8 : 0,604 par demande avec la boucle, contre 0,766 si le modèle initial était resté
    en place.

-   **AUC maintenue**

    ---

    0,737 avec la boucle contre 0,693 sans, au lot 8.

-   **4 réentraînements, 4 promotions**

    ---

    Et deux lots où la dérive est détectée mais sans effet sur la performance : la boucle ne fait
    rien, à juste titre.

-   **0 € d'infrastructure**

    ---

    Outils open source, tout en local ; un rejeu complet prend 3 à 5 minutes.

</div>

## Audit de l'existant

| Limite constatée au P8 | Réponse de ce projet |
|---|---|
| La dérive est détectée, aucune action ne suit | Règle de décision, puis réentraînement automatique |
| Pas de labels réels : on surveille un proxy | Labels simulés avec un lot de retard : AUC et coût métier mesurés |
| Référence de dérive de 100 lignes, jamais rafraîchie | Référence de 12 500 à 20 000 demandes, versionnée avec DVC, rafraîchie à chaque promotion |
| Modèle servi depuis un fichier `.joblib` | MLflow Model Registry, alias `@champion`, retour arrière possible |
| Contrôles lancés à la main | Boucle rejouable lot par lot, ou en entier en une commande |

## La solution

```mermaid
flowchart TD
    A["Lot k de demandes"] --> B["API FastAPI<br/>sert le modèle @champion"]
    B --> C["Journal PostgreSQL<br/>prédictions + labels du lot k-1"]
    C --> D["Evidently + métriques<br/>dérive, AUC, coût métier"]
    D --> E{"Dérive et baisse ?"}
    E -- non --> A
    E -- oui --> G["Réentraînement<br/>du challenger"]
    G --> H{"Meilleur que<br/>le champion ?"}
    H -- oui --> I["Promotion :<br/>alias @champion déplacé"]
    H -- non --> J["Champion conservé,<br/>refus documenté"]
    I -. "rechargement à chaud" .-> B
```

**Règles de décision**

- *Réentraîner* si la dérive du score prédit est significative (test KS, p < 0,05) **et** si
  l'AUC baisse de plus de 0,013 ou si le coût métier augmente de plus de 0,035. Ces seuils sont
  le 95e centile de la variation naturelle d'un lot à l'autre, mesurée sur les lots sans dérive :
  on ne réagit qu'à ce qui dépasse le bruit normal.
- *Promouvoir* le challenger si, sur le même jeu de test que le champion, son coût métier est plus
  bas et son AUC n'est pas dégradée (tolérance 0,005).
- *Revenir en arrière* en déplaçant l'alias `@champion`, sans redéployer l'API.

Chaque décision est tracée dans le registre MLflow : la décision, sa raison, la version affrontée,
les métriques des deux modèles et l'empreinte DVC des données d'entraînement.

**Le dashboard** montre la version en service lot par lot, la performance avec et sans la boucle,
la dérive du score et de chaque feature, le duel champion/challenger à chaque réentraînement et le
journal des décisions.

<span class="tag">MLflow Model Registry</span><span class="tag">DVC</span><span class="tag">Evidently</span><span class="tag">FastAPI</span><span class="tag">PostgreSQL</span><span class="tag">Streamlit</span><span class="tag">Docker Compose</span><span class="tag">GitHub Actions</span>

## Critères de succès

- [x] La dérive simulée est détectée (dès le lot 3) et déclenche 4 réentraînements.
- [x] Le modèle promu récupère une partie de la performance perdue : −21 % de coût au lot 8.
- [x] Chaque version est traçable : données (DVC), paramètres et métriques (MLflow).
- [x] Le scénario complet se rejoue de zéro en une seule commande (`run_cycle.py --all`).
- [x] Les tests passent en CI (72 tests, construction des images Docker).

## Limites

- Le scénario est **simulé** : la dérive est injectée, et les labels arrivent un lot plus tard,
  ce qui est idéalisé (en production, un défaut de paiement se constate des mois plus tard).
- Le modèle utilise **21 features** au lieu de 804 : le sujet est la boucle, pas la performance
  absolue.
- La boucle est lancée par un script ; en production, elle serait confiée à un ordonnanceur.

[:fontawesome-brands-github: Code](https://github.com/Formation-AI-Engineer/realisez-le-portfolio-d-AI-engineer){ .md-button .md-button--primary }
[:material-file-document-outline: Rapport de conduite de projet](rapport.md){ .md-button }
