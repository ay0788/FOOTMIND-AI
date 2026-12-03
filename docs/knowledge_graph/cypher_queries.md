# Cinq requêtes cognitives

Source exécutable unique : src/graph/queries.cypher. Paramètres Cypher :
namespace = valeur d'import.json, limit = entier positif. La couche Python
charge ce fichier ; elle n'accepte que Q1 à Q5.

| ID | Calcul | Colonnes |
|---|---|---|
| Q1 | nombre de tirs par identifiant joueur | player, shots |
| Q2 | somme et moyenne des xG des tirs du joueur | player, shots, total_xg, mean_xg |
| Q3 | tirs dont le joueur est assistant résolu | player, assisted_shots, assisted_xg |
| Q4 | agrégation FOR_TEAM, moyenne décroissante | team, shots, total_xg, mean_xg |
| Q5 | agrégation LOCATED_IN, moyenne décroissante | zone, shots, mean_xg, total_xg |

Les joueurs homonymes restent groupés par leur nœud, jamais seulement par le nom.
Les liens de club ne sont pas utilisés pour attribuer les tirs aux équipes.
DISTINCT élimine les duplications de jointure. Le tri se termine par nom puis
identifiant si nécessaire, pour rendre les égalités déterministes.

Q1 décrit le volume. Q2 combine volume et qualité. Q3 ne mesure ni les buts
assistés ni un réseau complet de passes. Q4/Q5 décrivent la qualité moyenne
des tirs observés ; petits effectifs et biais d'échantillonnage limitent la
comparaison. Tous les résultats concernent l'échantillon, pas toute la saison.
Une requête sans résultat renvoie une liste vide. Les fichiers *_pandas.json
et *_neo4j.json sont distincts pour ne pas confondre calcul local et Cypher.
