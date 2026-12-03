# Rapport technique — Membre 3 : graphe de connaissances et intelligence cognitive

Livraison du 3 décembre 2026. Projet FOOTMIND-AI, Premier League 2024/2025.
Ce rapport décrit les fichiers et exécutions réels de cette branche, sans
assimiler l'échantillon à l'ensemble de la saison.

## 1. État initial vérifié

Dépôt : https://github.com/ijlal-sellak/FOOTMIND-AI ; branche principale main,
commit initial 399e4db. Le répertoire était propre. Après fetch, les branches
feature/data-engineering, feature/machine-learning et feature/ml-Optimization
ne contenaient aucune modification supplémentaire non fusionnée. Les commits
montrent les contributions data de Rida-El-Hajouli et ML de ijlal-sellak.
GitHub CLI est absent : aucune liste de PR ouvertes n'est revendiquée.

M1 avait livré la préparation, les calculs géométriques et zones, les notebooks
et cinq figures EDA, ainsi que data/processed/football_shots.csv. M2 avait livré
les trois familles de régression, les évaluations, le modèle Gradient Boosting V1,
ses métadonnées et predict_xg. M4 avait créé l'arborescence de l'application,
mais les fichiers Python étaient vides. Les quatre fichiers du graphe et son
fichier de tests étaient également vides. Aucun cahier des charges autonome
n'a été trouvé dans le dossier footmind ; le prompt fourni guide les exigences.

## 2. Objectif et architecture réalisée

Transformer le même échantillon de 1 500 tirs en un graphe explicable, interrogeable
par Cypher et consommable par la future application. Aucun pipeline concurrent,
aucun nouvel échantillon et aucune modification des modèles ou du code M1/M2.

Le flux est CSV → adaptateur validant → import transactionnel Neo4j Community →
services Python → page Knowledge Explorer. Les diagrammes détaillés figurent
dans docs/knowledge_graph/architecture.md et schema.md. NetworkX représente
les réseaux dirigés ; PyVis produit des visualisations HTML interactives locales.
Le driver Neo4j est partagé par le processus, et les sessions restent courtes.

## 3. Données et schéma

Six types : Player(player_id), Team(team_id), Match(fixture_id), Shot(shot_id),
Situation(name), Zone(name). Toutes les clés incluent un namespace fondé sur
SHA-256 du CSV et la version de l'adaptateur. Les équipes utilisent leur nom exact
de fixture comme clé documentée, faute d'identifiant fournisseur.

Huit relations : PLAYS_FOR, PARTICIPATES_IN, TAKES_SHOT, OCCURS_IN,
HAS_SITUATION, LOCATED_IN, ASSISTS et FOR_TEAM. Les sept obligatoires sont
implémentées ; FOR_TEAM fiabilise l'attribution des statistiques par équipe.
PLAYS_FOR exprime une affiliation observée et non un club actuel.
PARTICIPATES_IN inclut les deux équipes réellement documentées du match.

L'adaptateur vérifie les identifiants, les doublons, les valeurs finies, les bornes,
les associations joueur/nom et match/métadonnées. shooting_team est comparé à
side/home/away ; les zones sont comparées à la fonction M1, sans modifier le CSV.
understat_xg reste le xG historique ; xG est son alias sur Shot. Le modèle M2
estime cette référence pour un nouveau tir et n'écrit rien dans le graphe.

Les 373 valeurs assisted_by vides ne créent aucune relation. Parmi 1 127 noms
présents, 1 046 sont résolus vers un identifiant observé et non ambigu pour
l'équipe du tir. Les 81 autres sont enregistrés, sans créer de joueur fictif.
L'absence d'un assistant dans l'échantillon n'est pas une preuve de son absence
réelle sur le terrain.

## 4. Import réellement exécuté

Neo4j 5.15.0 Community a été démarré avec le Compose existant. Le mot de passe
codé en dur a été remplacé par la variable locale NEO4J_PASSWORD. Le secret
généré est dans .env ignoré par Git ; aucune valeur n'est incluse dans ce rapport.

Six contraintes d'unicité composites, puis une transaction de données : les
nœuds sont importés avant les relations, en lots UNWIND de 250. MERGE permet
la réimportation séquentielle sans duplication. Une erreur annule toute la
transaction de données. Aucun effacement n'est exécuté. Un nouveau CSV crée
un autre namespace dans la même base, compatible avec Community Edition.

Preuves : import.json, connection_and_counts.json et schema.json.

| Type de nœud | Effectif réel |
|---|---:|
| Player | 351 |
| Team | 20 |
| Match | 367 |
| Shot | 1 500 |
| Situation | 5 |
| Zone | 3 |

| Relation | Effectif réel |
|---|---:|
| PLAYS_FOR | 354 |
| PARTICIPATES_IN | 734 |
| TAKES_SHOT | 1 500 |
| OCCURS_IN | 1 500 |
| HAS_SITUATION | 1 500 |
| LOCATED_IN | 1 500 |
| ASSISTS | 1 046 |
| FOR_TEAM | 1 500 |
| **Total** | **9 634** |

La réimportation a conservé exactement ces effectifs. L'ensemble des relations,
y compris leurs identités source et cible, a été comparé aux données préparées.

## 5. Cinq requêtes et interprétation

Les requêtes exécutables sont dans src/graph/queries.cypher. Toutes sont
paramétrées, limitées au namespace, dédupliquées et triées de manière déterministe.
Le service n'accepte que les identifiants Q1–Q5 ; aucun texte libre vers Cypher.

| Requête | Premier résultat observé | Interprétation |
|---|---|---|
| Q1 volume | Mohamed Salah, 22 tirs | volume dans l'échantillon |
| Q2 cumul xG | Mohamed Salah, 5,557024 xG, moyenne 0,252592 | volume et qualité combinés |
| Q3 contributions assistées | Bruno Fernandes, 17 tirs, 1,070875 xG | occasions assistées résolues, pas buts assistés |
| Q4 moyenne par équipe | Liverpool, 102 tirs, moyenne 0,148236 | qualité moyenne par tir observé |
| Q5 moyenne par zone | Surface de réparation, 1 031 tirs, moyenne 0,158577 | association descriptive, non causale |

Comparaison complète Neo4j/Pandas réussie : Q1 351 lignes, Q2 351, Q3 271,
Q4 20 et Q5 3. Les comparaisons portent sur toutes les lignes et les valeurs
numériques, pas uniquement sur les premiers résultats. Tolérance numérique
pour les flottants ; identités et effectifs exacts.
Voir query_validation.json et les dix fichiers de query_results.

## 6. Fonctions cognitives et visualisation

Le service fournit les compteurs du graphe, classements, cartes de questions
prédéfinies, exploration joueur/équipe/match, et via network les vues tir et
aperçu. Un réseau renvoie des nœuds et liens sérialisables, les directions
réelles, un indicateur de troncature et les statistiques des tirs affichés.

Les vues acceptent au maximum 50 tirs ; les exemples enregistrés en utilisent
10. Couleurs : joueur bleu, équipe verte, tir orange, match gris, situation
pourpre et zone violette. Les ressources HTML sont embarquées, sans CDN requis.
Les tooltips sont échappés. Les limites de taille protègent l'usage sur laptop.

## 7. Intégration des membres

M1 : chemin, IDs, zones et échantillon conservés. Le code d'échantillonnage utilise
seed=42 ; sa reconstruction depuis les CSV bruts n'a pas été exécutée, car ils
ne sont pas présents. M2 : ni entraînement ni modification des artefacts ; les
tests ML existants passent. Une future carte M4 pourra afficher séparément
référence et prédiction, mais aucune substitution n'est introduite.

M4 : page app/pages/04_Knowledge_Explorer.py remplie au chemin existant, sans
modifier les autres pages ni app/app.py. Exécution autonome possible. Le contrat
public documente ok/data/error/namespace, les paramètres, les structures de
réseaux, les erreurs et les absences de résultats. Les tests Streamlit couvrent
l'indisponibilité de Neo4j, des services injectés puis la vraie base importée.

## 8. Validation exécutée

- Tests unitaires graphe et page : 17 réussis.
- Tests ciblés incluant Neo4j : 18 réussis.
- Suite complète existante et nouvelle : 54 réussis en 35,45 secondes.
- Vérification supplémentaire finale : 2 tests d'intégration réussis, dont un
  nouveau test Streamlit réel. Cela porte à 55 le nombre de tests distincts
  exécutés avec succès ; le test d'import a été exécuté dans plusieurs passes.
- pip check : aucune dépendance cassée.
- Ruff sur tous les fichiers Python ajoutés/modifiés : aucune erreur.
- git diff --check : aucune erreur de whitespace.

Les XML unit.xml, graph.xml, full_suite.xml et live_integration.xml attestent
les exécutions. La page réelle a été testée par Streamlit AppTest, avec affichage
des résultats et changement vers l'exploration équipe. Il ne s'agit pas d'une
capture de navigateur ni d'une évaluation manuelle de chaque interaction.

Incidents corrigés pendant le développement : accolade de f-string Cypher,
normalisation Pandas 3 des assistants absents en None, résolution du chemin
AppTest et organisation des imports. Une première connexion Bolt a échoué
pendant le démarrage du conteneur ; après readiness, les imports et tests réels
ont réussi. Ces échecs initiaux ne sont pas présentés comme des succès.

## 9. Inventaire des fichiers et preuves

Voir la section Inventaire détaillé ci-dessous pour chaque fichier livré.
Les quatre fichiers figures/*_network.html sont de vrais réseaux extraits de
Neo4j, accompagnés de leurs JSON. Aucune capture d'écran n'a été fabriquée.
screenshots/README.md précise cette limite.

## 10. Git

Branche de travail : feature/knowledge-graph, créée depuis main propre.
Aucune fusion, aucun reset, aucun rebase et aucun force-push. Le CSV et les
artefacts ML ne font pas partie des modifications. Les identifiants des commits
et l'état final de publication sont donnés dans la réponse de livraison ;
git log et git status permettent de les vérifier sans inscrire un hash
autoréférent dans le commit.

## 11. Reste à faire

Les composants obligatoires sont implémentés et validés contre Neo4j réel.
Restent hors livraison : le reste de l'application M4, la reconstruction du CSV
depuis les sources brutes absentes, les 81 assistants non résolus faute de
preuve, et les captures manuelles pour la soutenance. La comparaison avancée
de deux joueurs est une amélioration facultative, non implémentée.
L'import concurrent et la purge administrative des anciens namespaces ne sont
pas pris en charge. Les statistiques ne décrivent pas toute la saison.

## 12. Texte de présentation personnelle

« Ma contribution consiste à transformer le dataset commun de tirs en un graphe
de connaissances Neo4j. J'ai d'abord audité les livraisons de mes coéquipiers
pour conserver leurs identifiants, leurs zones et leur définition du xG.
J'ai modélisé six types d'entités et huit relations, puis développé un import
transactionnel et réexécutable. Les assistances sont reliées seulement lorsqu'un
identifiant peut être justifié ; les cas incertains restent documentés.

J'ai ensuite écrit cinq requêtes Cypher pour explorer le volume de tirs, le xG,
les contributions assistées, les équipes et les zones. J'ai vérifié leurs
résultats contre des agrégations Pandas indépendantes. Enfin, j'ai exposé ces
fonctions sous forme de services Python et intégré une page Streamlit avec des
réseaux interactifs. Le module exploite le même CSV que les autres membres,
préserve le modèle ML et permet à l'application de présenter des explications
fondées sur les relations réellement observées. »

## Inventaire détaillé

| Fichier | Rôle |
|---|---|
| src/graph/build_graph.py | Import atomique, lots MERGE, CLI et dry-run. |
| src/graph/connection.py | Driver partagé et configuration par environnement. |
| src/graph/graph_service.py | API sérialisable, cinq classements, compteurs, réseaux et cartes. |
| src/graph/queries.cypher | Source exécutable des cinq requêtes cognitives. |
| src/graph/schema.cypher | Six contraintes uniques composites. |
| src/graph/validation.py | Adaptateur strict, résolution d'assistants, graphe attendu et références Pandas. |
| src/graph/visualization.py | NetworkX dirigé et rendu PyVis local, couleurs et tooltips. |
| src/graph/evidence.py | Génération reproductible de preuves CSV et Neo4j distinctes. |
| app/pages/04_Knowledge_Explorer.py | Page M4 d'intégration réelle du service graphe. |
| tests/test_graph.py | Tests purs sur les données, contrats et visualisations. |
| tests/test_graph_app.py | Tests Streamlit avec services injectés. |
| tests/test_graph_integration.py | Import réel, réimportation, Cypher/Pandas, réseaux et page réelle. |
| pytest.ini | Marqueur explicite des tests Neo4j opt-in. |
| docker-compose.yml | Secret Neo4j fourni par environnement ; plugin APOC inutile retiré. |
| .env.example | Exemple de configuration sans mot de passe opérationnel. |
| README.md | Lien vers la livraison graphe et commande de démarrage. |
| docs/knowledge_graph/architecture.md | Architecture réelle et intégration |
| docs/knowledge_graph/audit.md | Audit préalable — 2 décembre 2026 |
| docs/knowledge_graph/cypher_queries.md | Cinq requêtes cognitives |
| docs/knowledge_graph/data_contract.md | Adaptation du contrat M1 |
| docs/knowledge_graph/import_pipeline.md | Import et réimport |
| docs/knowledge_graph/limitations.md | Limites et responsabilités |
| docs/knowledge_graph/schema.md | Schéma |
| docs/knowledge_graph/setup.md | Installation et commandes (PowerShell, racine du dépôt) |
| docs/knowledge_graph/streamlit_integration.md | Contrat Python pour M4 |
| docs/knowledge_graph/validation.md | Validation reproductible |
| reports/member3/connection_and_counts.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/data_validation.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/figures/overview_network.html | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/figures/overview_network.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/figures/player_network.html | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/figures/player_network.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/figures/shot_network.html | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/figures/shot_network.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/figures/team_network.html | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/figures/team_network.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/import.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/query_results/Q1_neo4j.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/query_results/Q1_pandas.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/query_results/Q2_neo4j.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/query_results/Q2_pandas.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/query_results/Q3_neo4j.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/query_results/Q3_pandas.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/query_results/Q4_neo4j.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/query_results/Q4_pandas.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/query_results/Q5_neo4j.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/query_results/Q5_pandas.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/query_validation.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/schema.json | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/screenshots/README.md | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/test_results/full_suite.xml | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/test_results/graph.xml | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/test_results/live_integration.xml | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/test_results/unit.xml | Preuve ou artefact documenté dans les sections ci-dessus. |
| reports/member3/technical_report.md | Rapport français et texte de soutenance. |
