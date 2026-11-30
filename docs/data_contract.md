# Contrat de Données - Football Shots Dataset

Ce document définit le schéma et la signification des colonnes du fichier `data/processed/football_shots.csv`. Ce fichier est la source unique de vérité pour le Machine Learning, le Graphe de Connaissances et l'Application Streamlit.

## Métadonnées du Dataset
- **Taille de l'échantillon** : 1500 tirs
- **Source** : Understat (xGTables) - Premier League 2024/2025
- **Graine aléatoire (Seed)** : 42 (reproductibilité garantie)

## Description des Colonnes (Variables principales)

| Nom de la colonne | Type | Description |
| :--- | :--- | :--- |
| `shot_id` | Entier | Identifiant unique du tir |
| `fixture_id` | Entier | Identifiant unique du match (à utiliser pour le split train/test) |
| `player` | Texte | Nom du joueur qui effectue le tir |
| `shooting_team` | Texte | Nom de l'équipe du joueur qui tire |
| `x` | Décimal | Coordonnée X normalisée (0 à 1). Le but est à x=1. |
| `y` | Décimal | Coordonnée Y normalisée (0 à 1). Le centre est à y=0.5. |
| `distance` | Décimal | Distance entre le tir et le centre du but en mètres (calculée) |
| `angle` | Décimal | Angle de tir en degrés (calculé) |
| `zone` | Texte | Catégorie du terrain ("Surface de réparation", "Hors surface", "Loin du but") |
| `situation` | Texte | Contexte du tir (OpenPlay, FromCorner, SetPiece, etc.) |
| `shot_type` | Texte | Partie du corps (RightFoot, LeftFoot, Head) |
| `last_action` | Texte | Action précédant le tir (Pass, Cross, etc.) |
| `assisted_by` | Texte | Nom du joueur qui a fait la passe décisive (si disponible) |
| `understat_xg` | Décimal | **CIBLE (Target)**. Valeur du Expected Goals (xG) estimée par Understat |

## Règles d'utilisation pour les modules suivants
- **Machine Learning (M2)** : La cible est `understat_xg`. Le split doit être fait sur `fixture_id`. Ne jamais utiliser `understat_xg` en tant que feature.
- **Knowledge Graph (M3)** : Le nœud `Player` se base sur `player`, `Team` sur `shooting_team`, `Match` sur `fixture_id`, `Zone` sur `zone`. La relation `ASSISTS` se base sur `assisted_by`.
- **Application (M4)** : Utiliser les colonnes `x` et `y` pour placer les tirs sur le terrain.