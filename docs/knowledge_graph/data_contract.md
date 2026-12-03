# Adaptation du contrat M1

Source unique : data/processed/football_shots.csv. La liste réelle des colonnes,
valeurs vides, effectifs et relations non résolues est enregistrée dans
reports/member3/data_validation.json. Le CSV contient davantage de champs que
le contrat abrégé : notamment player_id, home, away, side, date et score.

L'adaptateur lit les identifiants comme chaînes, normalise les entiers sans
passage par float et refuse les doublons de shot_id. Il contrôle les champs
obligatoires, les nombres finis, les bornes x/y/xG, la minute entière, les
associations player_id/nom et fixture_id/métadonnées. shooting_team doit être
home si side=h et away si side=a. Le champ club, potentiellement annuel, n'est
pas utilisé. Les zones existantes sont comparées à determiner_zone de M1,
sans être recalculées dans le CSV ni remplacées.

assisted_by est un nom, pas un identifiant. Il est résolu uniquement si le
couple (nom exact, équipe du tir) correspond à un seul player_id observé dans
l'échantillon et différent du tireur. Une absence vide produit aucune relation.
Les noms inconnus ou ambigus sont consignés. Cette règle conservatrice ne prouve
pas à elle seule la présence physique de l'assistant pendant le match.

Les dates/scores restent les valeurs historiques du CSV. Les attributs annuels
des joueurs ne sont pas mélangés aux agrégations de tirs. Aucun xG prédit n'est
substitué à understat_xg. Aucun téléchargement ni nouveau tir.
