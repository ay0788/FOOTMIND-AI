# Schéma

| Nœud | Clé dans le namespace | Propriétés |
|---|---|---|
| Player | player_id, entier normalisé en chaîne | name |
| Team | team_id = nom exact dans les fixtures | name |
| Match | fixture_id | date, score |
| Shot | shot_id | minute, x, y, distance, angle, understat_xg, xG |
| Situation | name | nom du CSV |
| Zone | name | zone du membre 1 |

xG est un alias de compatibilité de understat_xg. Aucune estimation ML n'est
écrite dans ces propriétés. Les six contraintes uniques composites sont
dans src/graph/schema.cypher ; la présence des champs est validée en Python.
Cette stratégie utilise les [contraintes d'unicité de Neo4j 5](https://neo4j.com/docs/cypher-manual/5/constraints/create-constraints/).

```mermaid
graph LR
  Player -->|PLAYS_FOR| Team
  Team -->|PARTICIPATES_IN| Match
  Player -->|TAKES_SHOT| Shot
  Player -->|ASSISTS| Shot
  Shot -->|OCCURS_IN| Match
  Shot -->|HAS_SITUATION| Situation
  Shot -->|LOCATED_IN| Zone
  Shot -->|FOR_TEAM| Team
```

PLAYS_FOR signifie affiliation observée dans les tirs de cet échantillon, pas
club actuel. PARTICIPATES_IN inclut les deux équipes documentées du match.
ASSISTS pointe vers un tir, pas vers un joueur ; aucune relation de passe,
trajectoire ou formation n'est déduite. Les relations sont dirigées et dédupliquées.
