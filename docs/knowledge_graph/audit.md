# Audit préalable — 2 décembre 2026

Le dépôt `ijlal-sellak/FOOTMIND-AI` utilise `main` (399e4db). Le répertoire
de travail était propre. Après `git fetch origin --prune`, les trois branches
distantes data-engineering, machine-learning et ml-Optimization ne présentent
aucune modification non fusionnée par rapport à main. Aucun AGENTS.md ni cahier
des charges PDF trouvé dans le dossier footmind. GitHub CLI est absent : les PR
sont attestées par les commits de fusion, pas par une inspection des PR ouvertes.

## Contributions constatées

- M1 : `src/data/prepare_data.py`, `features.py`, `validate_data.py`, notebooks
  01/02, cinq figures et `data/processed/football_shots.csv`. Échantillonnage
  `sample(n=1500, random_state=42)`. Les trois CSV bruts ne sont pas présents :
  la reproductibilité du code est visible, sa réexécution complète est bloquée.
- M2 : entraînement Linear/Random Forest/Gradient Boosting, évaluation,
  inférence `src.ml.predict.predict_xg`, modèle V1 et métadonnées dans `models/`.
  Entrées : x, y, minute, situation, shot_type, last_action ; géométrie calculée.
  Sortie : float borné représentant une estimation du xG Understat.
- M4 : arborescence app/pages/components/admin présente, mais fichiers Python
  vides. Aucun service, navigation ou composant graphique opérationnel.
- M3 : `src/graph/{connection.py,build_graph.py,graph_service.py,queries.cypher}`
  et `tests/test_graph.py` vides. Neo4j Community prévu par docker-compose.

## Décisions avant implémentation

Compléter les chemins existants, ajouter adaptation/validation et visualisation,
tests unitaires/intégration, documentation et preuves sous reports/member3.
Remplir uniquement la page Knowledge Explorer pour démontrer le contrat M4 ;
elle sera exécutable directement, sans inventer une application complète.
Les bibliothèques requises figurent déjà dans requirements.txt.

Utiliser player_id (présent dans le CSV malgré le contrat abrégé), shot_id et
fixture_id. Les équipes n'ont pas d'ID fournisseur : leur nom exact sera la clé
documentée. Vérifier shooting_team contre side/home/away, conserver zone et
understat_xg. Résoudre assisted_by seulement vers un identifiant observé et
non ambigu pour cette équipe ; consigner les absences et ambiguïtés.
Le graphe est isolé par une empreinte du CSV sur les nœuds et requêtes, dans
la base Community unique. Aucun effacement automatique.

Docker est installé mais son moteur Linux ne répond pas lors de l'audit.
Python 3.12 est disponible ; pytest manque dans cet environnement.
