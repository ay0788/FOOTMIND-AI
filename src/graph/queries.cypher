// Q1
MATCH (p:Player {namespace: $namespace})-[:TAKES_SHOT]->(s:Shot {namespace: $namespace})
WITH p, count(DISTINCT s) AS shots
RETURN p.name AS player, shots ORDER BY shots DESC, player, p.player_id LIMIT $limit;
// Q2
MATCH (p:Player {namespace: $namespace})-[:TAKES_SHOT]->(s:Shot {namespace: $namespace})
WITH DISTINCT p, s
WITH p, count(s) AS shots, sum(s.understat_xg) AS total_xg, avg(s.understat_xg) AS mean_xg
RETURN p.name AS player, shots, total_xg, mean_xg ORDER BY total_xg DESC, player, p.player_id LIMIT $limit;
// Q3
MATCH (p:Player {namespace: $namespace})-[:ASSISTS]->(s:Shot {namespace: $namespace})
WITH DISTINCT p, s
WITH p, count(s) AS assisted_shots, sum(s.understat_xg) AS assisted_xg
RETURN p.name AS player, assisted_shots, assisted_xg ORDER BY assisted_shots DESC, player, p.player_id LIMIT $limit;
// Q4
MATCH (s:Shot {namespace: $namespace})-[:FOR_TEAM]->(t:Team {namespace: $namespace})
WITH DISTINCT t, s
WITH t, count(s) AS shots, sum(s.understat_xg) AS total_xg, avg(s.understat_xg) AS mean_xg
RETURN t.name AS team, shots, total_xg, mean_xg ORDER BY mean_xg DESC, team, t.team_id LIMIT $limit;
// Q5
MATCH (s:Shot {namespace: $namespace})-[:LOCATED_IN]->(z:Zone {namespace: $namespace})
WITH DISTINCT z, s
WITH z, count(s) AS shots, avg(s.understat_xg) AS mean_xg, sum(s.understat_xg) AS total_xg
RETURN z.name AS zone, shots, mean_xg, total_xg ORDER BY mean_xg DESC, zone LIMIT $limit;
