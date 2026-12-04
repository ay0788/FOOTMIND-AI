
<div align="center">

<img src="docs/readme-assets/hero.svg" alt="FootMind AI — football intelligence" width="100%" />

# ⚽ FootMind AI
### Football analytics, predictive xG & connected knowledge

**From shots to insights. From data to decisions.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interface-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Neo4j](https://img.shields.io/badge/Neo4j-Knowledge_Graph-008CC1?logo=neo4j&logoColor=white)](https://neo4j.com/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-xG_Regression-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![GitHub](https://img.shields.io/badge/Repository-FOOTMIND--AI-111827?logo=github)](https://github.com/ijlal-sellak/FOOTMIND-AI)

[Overview](#-the-idea) · [Features](#-explore-the-platform) · [Architecture](#-system-architecture) · [Getting started](#-getting-started) · [Knowledge Graph](#-connected-football-knowledge) · [Team](#-the-team)

</div>

---

##  The idea

A goal tells you **what happened**. An expected-goals model helps describe **the quality of the chance**. A knowledge graph helps uncover **how players, teams, matches and shots are connected**.

**FootMind AI** brings these perspectives together in a modular football intelligence project developed around English Premier League **2024/25** shot-event data. It combines reproducible data preparation, exploratory analysis, supervised regression, Neo4j/Cypher knowledge representation and interactive exploration.

> **Scope:** A research and engineering prototype—not an official Premier League product, a live match tracker, or a full tactical tracking system.

### At a glance

| Season | Target analysis sample | Predictive approach | Graph model | Application |
|:--:|:--:|:--:|:--:|:--:|
| EPL **2024/25** | **1,500 shots** (project target) | **3 regression algorithms** | **6 core node labels** | **Streamlit** |

*The sample size is a project specification, not a claim that the current local dataset has been freshly revalidated. Statistics and model scores should be reported from actual generated outputs.*

##  Explore the platform

<table>
<tr><td width="50%"><h3>📊 Football intelligence</h3>Analyze shooting volume, cumulative/average xG, individual and collective performance, temporal patterns and game situations.</td><td width="50%"><h3>🗺️ Shot intelligence</h3>Understand where shots originate on the pitch, which regions create higher-quality chances, and how position relates to xG.</td></tr>
<tr><td><h3>🧠 Predictive xG</h3>Compare Linear Regression, Random Forest and Gradient Boosting to approximate <code>understat_xg</code> from pre-shot features.</td><td><h3>🕸️ Knowledge Explorer</h3>Explore players, teams, matches, shots, situations and zones through Neo4j graph relationships and predefined Cypher questions.</td></tr>
</table>

### Shot exploration — visual concept

![Illustrative shot-map visualization](docs/readme-assets/shot-map-concept.svg)

*This original illustration shows the intended visual language. It is **not** a screenshot, observed dataset, or measured result.*

### The question behind the model

**Can the quality of a shooting opportunity be approximated from available information about the shot?** The supervised learning target is Understat's historical xG estimate, rather than the binary result of whether the shot became a goal.

- **Inputs:** shot coordinates, engineered distance and angle, match minute, shot situation, body part and available preceding action.
- **Methods:** Linear Regression, Random Forest Regressor and Gradient Boosting Regressor.
- **Validation:** a match-grouped train/test split to avoid mixing shots from the same fixture across sets.
- **Evaluation:** MAE, RMSE, R², residuals and feature importance.

> We intentionally do **not** publish guessed model scores. Insert measured results only after evaluating the trained models on the documented held-out fixtures.

##  System architecture

![FootMind AI architecture diagram](docs/readme-assets/architecture.svg)

The prepared dataset is the shared foundation: descriptive analysis examines it; the ML engine learns an xG mapping from it; the knowledge graph makes recorded relationships queryable; Streamlit is the intended presentation layer.

```mermaid
flowchart TB
    A[Understat / xGTables<br/>shots · fixtures · players] --> B[Cleaning, joins and validation]
    B --> C[Reproducible sample + geometric features]
    C --> D[EDA and visual analytics]
    C --> E[Scikit-learn xG regression]
    C --> F[Neo4j graph import]
    E --> G[Serialized prediction pipeline]
    F --> H[Cypher queries + graph services]
    D --> I[Streamlit interface]
    G --> I
    H --> I
```

##  Data & methodology

**Source:** [Understat historical data distributed by xGTables](https://www.xgtables.io/understat-archive/premier-league/2024-25/). xGTables is an independent archive distributor, not the official Understat service.

| Source | Purpose |
|---|---|
| `shots.csv` | Shot coordinates, xG, shooter, context, and any available assist information |
| `fixtures.csv` | Match identifiers, team participation and fixture context |
| `players.csv` | Player metadata where a reliable join is possible |

The academic specification targets a reproducible sample of **1,500 shots** (fixed random seed **42**), rather than all available event records. Important engineered features include the **distance to goal**, **shot angle**, and **shot zone**. The same geometry and categories must be used consistently in analysis, inference and graph loading.

<details>
<summary><strong>Data integrity rules</strong></summary>

- Validate shot IDs, fixture associations, xG values in [0,1] and normalized coordinates.
- Preserve match IDs to perform a grouped ML split.
- Resolve the shooting team from fixture and home/away information when possible.
- Do not fabricate missing assist relationships.
- Interpret aggregates as statistics of the **selected sample**, not automatically of the full Premier League season.

</details>

##  Connected football knowledge

![Conceptual football graph](docs/readme-assets/knowledge-graph-concept.svg)

The graph represents **Player**, **Team**, **Match**, **Shot**, **Situation**, and **Zone**, using relationships such as `PLAYS_FOR`, `PARTICIPATES_IN`, `TAKES_SHOT`, `OCCURS_IN`, `HAS_SITUATION`, `LOCATED_IN`, and data-supported `ASSISTS`. A shot-to-team relationship can support team aggregates where the input identifies the team reliably.

The cognitive query layer answers five central questions:

1. Who takes the most shots?
2. Which players accumulate the most reference xG?
3. Which players contribute the most recorded passes leading to shots?
4. Which teams have the highest average xG per shot?
5. Which zones contain the most dangerous opportunities?

**Important limitation:** these records do not provide every pass, off-ball movement or complete tracking data. This is a **shot-contribution graph**, not a full passing network.

### Try a graph query

```cypher
MATCH (p:Player)-[:TAKES_SHOT]->(s:Shot)
RETURN p.name AS player,
       count(s) AS shots,
       round(sum(s.xG), 3) AS total_xg
ORDER BY total_xg DESC
LIMIT 10;
```

The repository also contains a dedicated graph importer and a Knowledge Explorer page; graph-based results require a running Neo4j database populated with the project dataset.

##  Getting started

> These instructions distinguish the parts visible in the repository from the parts requiring local configuration. The root `app/app.py` on the inspected `main` revision is empty, so running it does **not** currently provide a verified full multi-page launcher. The graph explorer can be run directly as indicated below.

### Prerequisites

- Python **3.12** is recommended for consistency with the project's pinned ML environment and serialized models.
- Git and a local virtual environment.
- Optional: Docker Desktop for local Neo4j, or a Neo4j Aura instance.
- Football CSV data/artifacts required by the corresponding module.

### 1. Clone

```bash
git clone https://github.com/ijlal-sellak/FOOTMIND-AI.git
cd FOOTMIND-AI
```

### 2. Set up Python

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Linux / macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For knowledge graph access, install the Neo4j driver if it is not already present:

```bash
python -m pip install neo4j python-dotenv
```

Some ML workflows also rely on the project's [`constraints-ml.txt`](constraints-ml.txt); consult the model documentation when reproducing saved-model inference.

### 3. Configure Neo4j (optional for non-graph workflows)

Copy the example environment file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` with **your own values**; never commit it:

```dotenv
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_local_password
NEO4J_DATABASE=neo4j
```

For Aura, replace the URI with the `neo4j+s://...databases.neo4j.io` connection string and use Aura credentials. Check how the repository's [`src/graph/connection.py`](src/graph/connection.py) loads environment variables. Local Neo4j can alternatively be started using `docker compose up -d` after reviewing the Docker configuration.

### 4. Validate, then import the graph

Run **from the repository root**, not from `src/graph/`:

```bash
python -m src.graph.build_graph --dry-run
python -m src.graph.build_graph
```

The first command validates the dataset and prepares import summaries without connecting to the database. The second requires working Neo4j credentials and imports the graph. A connection error to `localhost:7687` means no local server is responding or the Aura connection settings have not been applied.

### 5. Launch the Knowledge Explorer

```bash
python -m streamlit run app/pages/04_Knowledge_Explorer.py
```

The dedicated page relies on a valid shared dataset and an imported, reachable graph. The intended unified Streamlit dashboard will require a populated launcher/entry point; check current application integration before using `app/app.py`.

### 6. Run tests

```bash
python -m pytest tests/ -v
```

Some Neo4j integration tests require a running database; do not interpret skipped tests as executed integration coverage.

##  Repository map

```text
FOOTMIND-AI/
├── app/                 # Streamlit pages and UI work
├── data/                # Raw, processed, and supporting data
├── docs/                # Architecture and implementation notes
├── models/              # Trained model artifacts and metadata
├── notebooks/           # Data exploration and ML experiments
├── reports/             # Figures, validation evidence, analyses
├── src/
│   ├── data/            # Preparation and feature engineering
│   ├── ml/              # xG training, evaluation, inference
│   └── graph/           # Neo4j import, Cypher, graph services
├── tests/               # Automated checks
├── .env.example
├── docker-compose.yml
├── requirements.txt
└── README.md
```

Selected technical references: [Knowledge Graph documentation](docs/knowledge_graph/) · [xG inference contract](docs/) · [Graph importer](src/graph/build_graph.py) · [Knowledge Explorer](app/pages/04_Knowledge_Explorer.py).

##  Evaluation & trust

**Prediction quality:** report MAE, RMSE, R² and diagnostic plots from genuine held-out fixtures. **Graph quality:** cross-check Neo4j aggregations against Pandas for the same sampled records. **Data quality:** document exclusions, unresolved assists, sample coverage, and reproducibility.

**No invented benchmarks.** Real screenshots and model charts can be added to this README only after being captured from an executed application or saved evaluation run; the three SVG illustrations above are designed showcase graphics, not evidence.

##  Enhancement directions

| Direction | Value | Reporting rule |
|---|---|---|
| What-if xG simulator | Move a shot and compare model estimates | Don't imply causality |
| Player comparison studio | Compare sampled shooting profiles | Report sample scope |
| Explainable xG | Show influential input factors | Distinguish global and local explanations |
| Cognitive insight cards | Present predefined Cypher questions accessibly | Don't fabricate interpretations |
| Unified dashboard experience | Connect all components in one navigation flow | Verify before marking complete |

These are improvement directions, not an assertion that each is deployed or verified.

##  The team

| Contributor | Focus |
|---|---|
| **Rida El Hajouli** | Data Engineering, Feature Engineering & EDA |
| **Ijlal Sellak** | Machine Learning, xG Regression & Evaluation |
| **Aya Sdour** | Neo4j Knowledge Graph, Cypher & Cognitive Insights |
| **Kawtar El Bay** | Streamlit UI, Dashboard & System Integration |

*Developed as an academic Cognitive Computing and Knowledge Graphs project.*

##  References & acknowledgments

- [Understat historical EPL 2024/25 archive — xGTables](https://www.xgtables.io/understat-archive/premier-league/2024-25/)
- [Scikit-learn documentation](https://scikit-learn.org/stable/)
- [Neo4j Cypher documentation](https://neo4j.com/docs/cypher-manual/current/)
- [Streamlit documentation](https://docs.streamlit.io/)

Historical football statistics are attributed to **Understat**, with **xGTables** identified as the independent archive distributor. This project is not affiliated with either provider or with the Premier League.

---

<div align="center"><strong>FOOTMIND AI - Made with LOVE by us</strong><br/><sub>Understand the chance · Explore the connection · Explain the insight</sub></div>
