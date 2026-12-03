# Explication du travail du Membre 3 — FOOTMIND-AI

Ce document explique simplement le module Knowledge Graph, son fonctionnement et sa place dans le projet. Pour les détails de validation et l'inventaire complet, consulter le [rapport technique](../../reports/member3/technical_report.md).

## 1. Quel est mon rôle ?

Mon rôle est de relier les informations footballistiques pour permettre leur exploration et leur interprétation.

Le membre 1 prépare les données. Le membre 2 développe les modèles qui estiment le xG. Mon module organise les données historiques dans Neo4j et fournit des fonctions que le membre 4 peut utiliser dans Streamlit.

| Membre | Contribution | Lien avec mon module |
|---|---|---|
| 1 — Data Engineering | Nettoyage, échantillon, distance, angle, zones | Je réutilise son CSV et ses définitions. |
| 2 — Machine Learning | Modèles et prédiction du xG | Je conserve la référence historique ; ses prédictions restent séparées. |
| 3 — Knowledge Graph | Relations, requêtes, exploration, validation | C'est le module expliqué ici. |
| 4 — Application | Interface et intégration générale | Je fournis les services Python et une page d'intégration. |

## 2. Qu'est-ce qu'un graphe de connaissances ?

Un graphe représente des **entités** et les **relations** qui les relient.

Par exemple, un joueur effectue un tir ; ce tir a lieu dans un match, pour une équipe, dans une zone et une situation de jeu. Si les données permettent d'identifier l'assistant, le graphe relie également cet assistant au tir.

Un CSV contient ces informations sous forme de lignes et de colonnes. Le graphe les représente sous forme de nœuds et de liens pour faciliter leur exploration.

```mermaid
graph LR
    P[Player : joueur] -->|TAKES_SHOT| S[Shot : tir]
    P -->|PLAYS_FOR| T[Team : équipe]
    T -->|PARTICIPATES_IN| M[Match]
    S -->|OCCURS_IN| M
    S -->|FOR_TEAM| T
    S -->|LOCATED_IN| Z[Zone]
    S -->|HAS_SITUATION| C[Situation]
    A[Player : assistant identifié] -->|ASSISTS| S
```

Ce diagramme explique le schéma ; il ne représente pas un événement réel particulier.

## 3. Quelles données sont utilisées ?

Le module lit exactement le fichier partagé :

```text
data/processed/football_shots.csv
```

Il contient l'échantillon de **1 500 tirs** préparé par le membre 1. Aucun nouvel échantillon n'est créé.

Les champs importants sont :

- `shot_id` : identifiant du tir ;
- `player_id` et `player` : identifiant et nom du tireur ;
- `fixture_id` : identifiant du match ;
- `shooting_team`, `home`, `away`, `side` : informations permettant de vérifier l'équipe du tir ;
- `x`, `y`, `distance`, `angle` : position et géométrie ;
- `zone` et `situation` : contexte du tir ;
- `understat_xg` : xG historique fourni par Understat ;
- `assisted_by` : nom de l'assistant, lorsqu'il est renseigné.

**Attention au xG :** mon module agrège le xG historique Understat. Le modèle du membre 2 estime cette référence pour un tir donné. Une estimation ML ne remplace jamais la valeur historique dans le graphe.

## 4. Comment fonctionne l'import ?

### Étape 1 — Vérifier les données

`src/graph/validation.py` contrôle les identifiants, les doublons de tirs, les champs obligatoires, les valeurs numériques et les associations entre joueurs, équipes et matchs.

Il vérifie également que les zones correspondent à la fonction du membre 1. Il ne modifie pas son pipeline.

### Étape 2 — Résoudre les assistants

Le champ `assisted_by` contient un nom, pas un identifiant.

L'adaptateur cherche un joueur observé ayant ce nom dans l'équipe du tir. Il crée une relation seulement si la correspondance est unique et différente du tireur. Sinon, il enregistre le cas comme non résolu.

Cette règle évite d'inventer un joueur pour compléter artificiellement le graphe. Elle reste limitée par les joueurs présents dans l'échantillon.

### Étape 3 — Identifier la version du dataset

L'empreinte SHA-256 du CSV sert à construire un `namespace`, c'est-à-dire une clé de séparation entre les versions de données.

Chaque nœud et chaque requête utilise cette clé. Ainsi, deux fichiers différents peuvent coexister dans la base sans mélanger leurs statistiques.

### Étape 4 — Créer les contraintes et importer

`src/graph/schema.cypher` définit six contraintes d'unicité.

`src/graph/build_graph.py` importe d'abord les nœuds puis les relations, par lots de 250 objets. Les valeurs sont passées comme paramètres aux requêtes.

L'import utilise `MERGE` : Neo4j réutilise une entité existante lorsqu'elle correspond à la clé demandée. Une réimportation séquentielle du même CSV ne doit donc pas ajouter de doublons.

### Étape 5 — Valider la transaction

Toutes les écritures de données appartiennent à une transaction. Si une écriture échoue, la transaction est annulée.

Les tests vérifient ensuite les effectifs, les relations et les résultats des requêtes.

## 5. À quoi servent les six types de nœuds ?

| Type | Ce qu'il représente | Clé |
|---|---|---|
| Player | Un joueur identifié dans les données | player_id |
| Team | Une équipe documentée dans une fixture | Nom exact de l'équipe |
| Match | Un match documenté dans le CSV | fixture_id |
| Shot | Un tir de l'échantillon | shot_id |
| Situation | Un contexte de tir | Nom de la situation |
| Zone | Une zone définie par M1 | Nom de la zone |

Les clés sont toujours utilisées avec le namespace.

`PLAYS_FOR` signifie « affiliation observée dans cet échantillon ». Ce lien ne décrit pas nécessairement le club actuel du joueur.

`ASSISTS` pointe vers un tir. Il ne signifie pas que le tir a produit un but.

## 6. Quelles questions peut-on poser ?

Les cinq requêtes obligatoires sont dans `src/graph/queries.cypher`.

| Requête | Question | Calcul principal |
|---|---|---|
| Q1 | Quels joueurs tirent le plus ? | Nombre de tirs |
| Q2 | Quels joueurs cumulent le plus de xG ? | Somme des xG, avec nombre et moyenne |
| Q3 | Qui contribue le plus aux tirs assistés ? | Nombre de tirs assistés résolus et leur xG |
| Q4 | Quelles équipes créent les tirs les plus dangereux en moyenne ? | Moyenne de xG par tir |
| Q5 | Quelles zones sont associées aux meilleures occasions ? | Moyenne de xG par zone |

Pour interpréter les résultats :

- Le **nombre de tirs** mesure le volume.
- Le **xG total** dépend du volume et de la qualité des occasions.
- Le **xG moyen** décrit la qualité moyenne par tir ; il faut regarder aussi l'effectif.
- Une relation entre zone et xG ne démontre pas à elle seule une causalité.

Tous ces résultats concernent les 1 500 tirs sélectionnés, pas la saison complète.

## 7. Que signifie « intelligence cognitive » dans ce module ?

Le module relie les informations et les présente sous forme de questions compréhensibles, de résultats et d'explications.

Une carte cognitive contient la question, l'identifiant de requête, les données obtenues et une interprétation statistique. Les questions sont prédéfinies.

Il ne s'agit pas d'un chatbot capable de comprendre n'importe quelle question footballistique. Aucun texte libre n'est transformé en requête Cypher arbitraire.

## 8. Comment Streamlit utilise-t-il le module ?

`src/graph/graph_service.py` expose notamment :

```python
get_graph_statistics()
get_top_shooters(limit=10)
get_top_xg_players(limit=10)
get_assist_contributors(limit=10)
get_team_xg_rankings()
get_dangerous_zones()
get_player_network(player_id)
get_team_network(team_id)
get_match_network(fixture_id)
get_cognitive_insight(query_id)
```

Chaque réponse contient :

```text
ok        : indique si la requête a réussi
data      : résultats ou réseau
error     : message en cas d'échec
namespace : version de données interrogée
```

Exemple d'utilisation :

```python
from src.graph.graph_service import get_top_shooters

result = get_top_shooters(limit=10)

if result["ok"]:
    print(result["data"])
else:
    print(result["error"])
```

La page existante `app/pages/04_Knowledge_Explorer.py` a été complétée pour démontrer cette intégration. Les autres pages restent sous la responsabilité du membre 4.

## 9. Comment les réseaux sont-ils affichés ?

Le service renvoie des listes de nœuds et de liens avec leurs identifiants et leurs directions.

`src/graph/visualization.py` utilise NetworkX pour représenter le réseau dirigé et PyVis pour produire un HTML interactif.

Couleurs : joueurs bleus, équipes vertes, tirs orange, matchs gris, situations pourpres et zones violettes.

Une vue affiche au maximum 50 tirs. Quand elle est limitée, elle le signale. Ses statistiques portent uniquement sur les tirs affichés.

## 10. Quels résultats ont réellement été obtenus ?

| Élément importé | Effectif |
|---|---:|
| Tirs | 1 500 |
| Joueurs | 351 |
| Équipes | 20 |
| Matchs | 367 |
| Situations | 5 |
| Zones | 3 |
| Relations | 9 634 |

Sur 1 127 tirs avec un nom d'assistant renseigné, **1 046 relations ASSISTS** ont été créées et **81 cas** restent non résolus. Les 373 tirs sans nom d'assistant ne créent pas ce lien.

Les cinq requêtes Neo4j correspondent aux calculs Pandas indépendants. La réimportation conserve les effectifs et les relations.

La suite complète a passé 54 tests. Un test Streamlit réel ajouté ensuite a également réussi : **55 tests distincts ont été exécutés avec succès**. Ce total comprend les tests existants du projet, pas uniquement les tests du membre 3.

Les preuves sont dans [reports/member3](../../reports/member3), notamment les résultats JSON, les rapports pytest XML et les réseaux HTML.

## 11. Comment lancer une démonstration ?

Depuis la racine du dépôt, avec l'environnement installé et le fichier `.env` configuré :

```powershell
docker compose up -d neo4j
.venv/Scripts/python.exe -m src.graph.build_graph
.venv/Scripts/python.exe -m streamlit run app/pages/04_Knowledge_Explorer.py
```

Déroulement conseillé :

1. Montrer les compteurs du graphe.
2. Choisir une question cognitive et expliquer ses colonnes.
3. Sélectionner un joueur et suivre ses relations vers les tirs, matchs et zones.
4. Passer à une équipe.
5. Montrer la validation Cypher/Pandas.
6. Rappeler les limites de l'échantillon et des assistants non résolus.

Pour l'installation complète, consulter [setup.md](setup.md).

## 12. Que reste-t-il à faire ?

Les composants obligatoires du graphe sont implémentés et testés.

Les sources brutes absentes empêchent de reconstruire ici le CSV depuis le début du pipeline M1. Les cas d'assistants non résolus nécessitent des informations supplémentaires fiables.

Le reste de l'application M4, les captures manuelles de soutenance et une comparaison avancée entre deux joueurs restent à réaliser. Les importeurs concurrents et la purge automatique des anciennes versions ne sont pas pris en charge.

## 13. Explication courte pour la soutenance

> Ma contribution consiste à construire le graphe de connaissances du projet à partir du même dataset que mes coéquipiers. J'ai représenté les joueurs, équipes, matchs, tirs, situations et zones dans Neo4j, puis relié ces entités uniquement lorsque les données le permettent.
>
> J'ai développé un import validé et réexécutable, cinq requêtes d'analyse et des services Python pour Streamlit. J'ai aussi ajouté une page permettant d'explorer les réseaux et de consulter des questions cognitives prédéfinies.
>
> Pour vérifier la fiabilité du module, j'ai comparé les résultats Cypher aux agrégations Pandas et testé la réimportation ainsi que l'interface avec une vraie base Neo4j. Les résultats décrivent l'échantillon de 1 500 tirs ; les informations incertaines restent explicitement signalées.

## 14. Questions possibles du jury

**Pourquoi utiliser Neo4j ?**  
Parce que la contribution porte sur les relations entre entités et leur exploration. Neo4j permet de stocker ces liens explicitement et de les interroger avec Cypher. Les agrégations restent également vérifiables avec Pandas.

**Pourquoi ne pas créer tous les assistants ?**  
Parce qu'un nom seul ne garantit pas une identité. Je crée le lien uniquement lorsqu'un identifiant observé peut être résolu sans ambiguïté.

**Comment éviter les doublons ?**  
Avec les contraintes d'unicité, les clés stables et MERGE. La réimportation séquentielle est vérifiée par les tests.

**Est-ce que le module prédit le xG ?**  
La prédiction appartient au membre 2. Mon module conserve et analyse le xG historique Understat.

**Comment prouver que les résultats sont corrects ?**  
En comparant les cinq sorties Cypher à des agrégations Pandas, puis en vérifiant les effectifs, les identités des relations et l'idempotence de l'import.

**Peut-on conclure qu'un joueur est le meilleur de la saison ?**  
Les résultats portent sur un échantillon de tirs. Ils permettent de décrire cet échantillon, sans établir un classement exhaustif de la saison.
