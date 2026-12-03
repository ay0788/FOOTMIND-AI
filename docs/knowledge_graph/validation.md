# Validation reproductible

```powershell
.venv/Scripts/python.exe -m pytest tests/test_graph.py tests/test_graph_app.py -q
$env:FOOTMIND_NEO4J_TEST='1'
.venv/Scripts/python.exe -m pytest tests/test_graph_integration.py -q
.venv/Scripts/python.exe -m src.graph.evidence --import-graph
.venv/Scripts/python.exe -m pytest -q
```

Les tests purs vérifient le CSV réel, les bornes, identités, équipes, zones,
assistants non résolus, cohérence des xG, paramètres, erreurs de connexion,
résultats vides et rendu dirigé. Streamlit AppTest vérifie la page avec des
services injectés : ces fixtures ne sont pas des résultats footballistiques.

Le test Neo4j est opt-in ; sans variable, il est explicitement ignoré.
Il importe réellement, compare les effectifs, réimporte, vérifie l'idempotence,
compare chaque ligne des cinq requêtes à Pandas avec tolérance numérique,
compare exactement l'ensemble des relations et vérifie les réseaux.

Les sorties d'exécution et XML pytest sont sous reports/member3/test_results.
Les agrégations de référence ne valent pas preuve d'exécution Neo4j.
Les erreurs initiales et corrections sont mentionnées dans le rapport technique.
