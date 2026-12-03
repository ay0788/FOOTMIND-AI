# Installation et commandes (PowerShell, racine du dépôt)

Utiliser Python 3.12 et les contraintes ML existantes.

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
# Modifier .env : NEO4J_PASSWORD doit être un secret local.
docker compose up -d neo4j
.venv/Scripts/python.exe -m src.graph.build_graph --dry-run
.venv/Scripts/python.exe -m src.graph.build_graph --output reports/member3/import.json
.venv/Scripts/python.exe -m src.graph.evidence
.venv/Scripts/python.exe -m streamlit run app/pages/04_Knowledge_Explorer.py
```

Ne pas écraser un .env existant. Une configuration locale a été générée pour
cette session ; son secret n'est pas versionné. Neo4j Browser est accessible
sur localhost:7474, Bolt sur localhost:7687. Le conteneur existant utilise
Neo4j 5.15.0 Community ; aucun plugin APOC n'est requis. La base est neo4j.

Compose lit NEO4J_PASSWORD depuis .env. Modifier ce fichier ne change pas le
mot de passe d'une base déjà initialisée : utiliser le secret de cette base.
Le lancement de Docker Desktop peut être nécessaire avant docker compose.
Les dépendances sont conservées dans requirements.txt, sans fichier concurrent.
