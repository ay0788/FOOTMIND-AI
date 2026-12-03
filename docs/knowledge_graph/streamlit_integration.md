# Contrat Python pour M4

Module : src.graph.graph_service. Fonctions publiques :
get_graph_statistics(), get_top_shooters(limit=10),
get_top_xg_players(limit=10), get_assist_contributors(limit=10),
get_team_xg_rankings(), get_dangerous_zones(), get_player_network(player_id),
get_team_network(team_id), get_match_network(fixture_id),
get_cognitive_insight(query_id).

Chaque appel renvoie {ok: bool, data: objet JSON, error: str|null, namespace: str}.
Une base indisponible produit ok=false, sans fuite d'identifiants de connexion.
Un argument invalide lève ValueError. Les erreurs locales de CSV restent explicites.
Le service ne remplace jamais un échec Neo4j par des résultats Pandas.

GraphService(namespace, driver=None) permet l'injection en test et propose
network(kind, entity_id=None, limit=25) pour Player, Team, Match, Shot, Overview.
Les identifiants numériques sont des chaînes ; team_id est le nom exact de la
fixture. limit est borné à 50 tirs pour une vue et 1000 lignes pour un classement.

Les réseaux renvoient nodes[{id,label,type,properties}],
edges[{id,source,target,type}], truncated, shot_limit, statistics et scope.
Les statistiques réseau portent uniquement sur les tirs affichés. Les liens
conservent leur direction source. Des assistants peuvent être affichés.
Les cartes renvoient question, query_id, rows, interpretation, has_results.
Les compteurs renvoient nodes, relationships et total_relationships.

```python
from src.graph.graph_service import get_player_network
from src.graph.visualization import network_html
result = get_player_network("5675")
if result["ok"]:
    html = network_html(result["data"])
else:
    print(result["error"])
```

Exemple complet et exécutable :
app/pages/04_Knowledge_Explorer.py. Utilise la structure pages existante ;
les autres pages et app/app.py restent sous la responsabilité M4.
La visualisation NetworkX/PyVis embarque ses ressources pour un usage local.
Le driver est partagé ; aucune connexion supplémentaire par widget.
