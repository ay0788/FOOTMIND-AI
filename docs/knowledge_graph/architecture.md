# Architecture réelle et intégration

Voir [audit préalable](audit.md). M1 fournit le CSV canonique ; M2 estime
understat_xg pour un nouveau tir ; M3 exploite uniquement la référence historique ;
M4 dispose actuellement de squelettes d'application. La page Knowledge Explorer
est l'exemple opérationnel ajouté au chemin prévu, exécutable seule.

```mermaid
flowchart LR
  M1[src/data/prepare_data.py] --> CSV[data/processed/football_shots.csv]
  CSV --> ML[src/ml/predict.py et modèle V1]
  CSV --> V[src/graph/validation.py]
  V --> I[build_graph.py]
  I --> DB[(Neo4j Community)]
  DB --> S[graph_service.py]
  S --> UI[app/pages/04_Knowledge_Explorer.py]
  S --> VIS[visualization.py : NetworkX et PyVis]
```

L'adaptateur ne télécharge ni ne rééchantillonne les données. L'empreinte SHA-256
du fichier et une version d'adaptateur forment le namespace. Chaque nœud et
chaque requête est limité à ce namespace. Plusieurs échantillons coexistent dans
la base Community unique. Le driver est partagé au niveau du processus, les
sessions sont courtes. Aucun modèle ML n'est chargé par le graphe.
