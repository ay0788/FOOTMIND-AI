CREATE CONSTRAINT footmind_player IF NOT EXISTS FOR (n:Player) REQUIRE (n.namespace, n.player_id) IS UNIQUE;
CREATE CONSTRAINT footmind_team IF NOT EXISTS FOR (n:Team) REQUIRE (n.namespace, n.team_id) IS UNIQUE;
CREATE CONSTRAINT footmind_match IF NOT EXISTS FOR (n:Match) REQUIRE (n.namespace, n.fixture_id) IS UNIQUE;
CREATE CONSTRAINT footmind_shot IF NOT EXISTS FOR (n:Shot) REQUIRE (n.namespace, n.shot_id) IS UNIQUE;
CREATE CONSTRAINT footmind_situation IF NOT EXISTS FOR (n:Situation) REQUIRE (n.namespace, n.name) IS UNIQUE;
CREATE CONSTRAINT footmind_zone IF NOT EXISTS FOR (n:Zone) REQUIRE (n.namespace, n.name) IS UNIQUE;
