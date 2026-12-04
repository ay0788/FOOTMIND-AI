# FCA Intelligence Studio

**Football Cognitive Analytics** · une plateforme d'intelligence footballistique qui réunit Data Science,
Machine Learning, Knowledge Graph et analyse cognitive dans une seule application Streamlit.

> ⚠️ Prototype fonctionnel livré avec un **échantillon synthétique** de 1 500 tirs (schéma Understat,
> 6 équipes de Premier League 2024/25). Les noms de joueurs servent de libellés : **les statistiques ne
> sont pas réelles**. Déposer les artefacts des membres 1, 2 et 3 bascule automatiquement l'application
> sur les vraies données (voir « Brancher les artefacts »).

## Lancer

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Direction artistique

- Identité « command center » : fond sombre avec halos émeraude et grille tactique, cartes en verre dépoli, logo animé.
- En-têtes animés : radar tactique avec balayage et tirs pulsants, ou réseau de connaissances vivant.
- KPI avec mini-courbes (évolution match après match) et animations d'apparition.
- Terrain retravaillé : bandes de tonte, filet, **cône d'angle de tir** entre le tireur et les poteaux.
- xG Lab : **jauge circulaire animée** (simulation vs origine).
- Knowledge Explorer : **graphe vivant** (simulation de forces en JavaScript, sans dépendance) : glisser les nœuds,
  survoler pour isoler le voisinage, molette pour zoomer ; schéma du graphe aux relations animées.
- Architecture : pipeline des 4 membres avec flux de données animés.

## Les 5 pages

| Page | Contenu | Effet wow |
|---|---|---|
| **01 · Intelligence Overview** | KPI avec mini-courbes, carte de tirs xG, **ADN offensif** de l'équipe (radar) et carte d'identité, distribution, équipes, joueurs, tendance cumulée, insights calculés | Filtres globaux (équipe, joueur, situations, minutes) qui mettent à jour toutes les pages |
| **02 · Tactical Shot Explorer** | Terrain interactif (tirs / densité / xG moyen par zone), filtres locaux, fiche du tir, profil de zones vs échantillon | Cliquer un tir → chemin cognitif dans le graphe → boutons vers xG Lab et Knowledge Explorer |
| **03 · xG Prediction Lab** | What-if Shot Simulator : position, situation, surface, dernière action, 3 modèles comparés, courbe de sensibilité | **Cliquer n'importe où sur le terrain** déplace le tir ; « paysage xG » du modèle en courbes de niveau |
| **04 · Cognitive Knowledge Explorer** | Niveau 1 : réseau d'entités (joueur, équipe, match, tir), profil et duos créateur → finisseur. Niveau 2 : 5 questions cognitives. Niveau 3 : Cypher et Pandas côte à côte | **Validation croisée automatique** : le graphe et Pandas doivent donner les mêmes chiffres |
| **05 · Architecture & validation** | Chaîne des 4 membres, état des artefacts branchés, métriques des modèles, limites | Conclusion de soutenance |

**Continuité** : la sélection (équipe, joueur, tir actif) est partagée par toutes les pages via `st.session_state`.

## Structure

```
app.py                    navigation + filtres globaux
core/data.py              chargement football_shots.csv ou échantillon, features (distance, angle, zone)
core/xg_model.py          predict_xg(), 3 modèles, métriques, paysage xG          ← interface Membre 2
core/graph_service.py     schéma, 5 requêtes Cypher + Pandas, back-end Neo4j / mémoire ← interface Membre 3
core/ui.py                thème, palette, terrain, composants, filtres globaux
core/force_graph.py       graphe interactif (SVG + JavaScript)
assets/                   logo et icône
views/*.py                les 5 pages
scripts/export_neo4j.py   génère shots.csv, matches.csv et import.cypher pour Neo4j
```

## Brancher les artefacts réels

| Membre | Artefact | Où le déposer | Contrat |
|---|---|---|---|
| 1 | `football_shots.csv` | `data/football_shots.csv` | colonnes Understat : `X, Y, xG, result, player, situation, shotType, match_id, date, h_a` (+ `team/opponent` ou `h_team/a_team`, `player_assisted`, `lastAction`, `minute`) |
| 2 | `best_xg_model.pkl` | `artifacts/best_xg_model.pkl` | pipeline scikit-learn avec `predict_proba`, qui accepte un DataFrame avec `distance, angle, is_header, situation, lastAction` |
| 3 | Neo4j | variables `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` + `pip install neo4j` | schéma de `core/graph_service.py` (importable avec `python scripts/export_neo4j.py --push`) |

Sans ces artefacts, l'application reste fonctionnelle : échantillon synthétique, 3 modèles de démonstration
entraînés au démarrage, graphe NetworkX en mémoire. Chaque page affiche clairement la source utilisée.

## Knowledge Graph

```
(:Player)-[:PLAYS_FOR]->(:Team)          (:Shot)-[:OCCURS_IN]->(:Match)
(:Player)-[:TAKES_SHOT]->(:Shot)         (:Shot)-[:LOCATED_IN]->(:Zone)
(:Player)-[:ASSISTS]->(:Shot)            (:Shot)-[:HAS_SITUATION]->(:Situation)
(:Team)-[:PLAYED_IN {side}]->(:Match)
```

Les 5 questions cognitives : meilleurs tireurs, meilleurs xG cumulés, contributions par passes décisives (xA),
équipes les plus dangereuses (xG par tir), zones de tir. Chacune a sa requête Cypher, son équivalent Pandas et
une explication. En mode mémoire, les requêtes sont résolues par **parcours du graphe** (pas par groupby) :
la comparaison avec Pandas est donc une vraie vérification de la construction du graphe.

## Scénario de soutenance (5 à 7 min)

1. **Overview** : présenter les KPI sur les 1 500 tirs, puis choisir *Liverpool* dans les filtres globaux.
2. **Shot Explorer** : passer en vue « Qualité », repérer la surface centrale, cliquer un tir lointain.
3. **xG Lab** : « Simuler ce tir » → cliquer au point de penalty, montrer la hausse du xG et les 3 modèles.
4. **Knowledge Explorer** : « Explorer le tireur dans le graphe » → réseau, duos créateur → finisseur,
   puis Niveau 2 (xG cumulé) et Niveau 3 (Cypher = Pandas ✅).
5. **Architecture** : chaîne des 4 membres, métriques, limites (pas de tracking, what-if non causal).

## Limites

- Pas de données de tracking : formations, pressing et déplacements ne sont pas analysés.
- Le what-if est une estimation du modèle, pas un effet causal.
- Les zones sont un découpage géométrique simple et reproductible.
