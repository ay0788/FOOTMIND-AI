# Contrat d’inférence xG

## Modèle officiel

FootMind AI utilise le Gradient Boosting V1 dans `models/best_xg_model.pkl`, avec le vocabulaire de `models/metrics.json`. Il reproduit le score de référence `understat_xg`. La sortie n'est pas une probabilité de but calibrée sur les buts observés.

Le GAM fractionnaire est une expérience archivée sous `reports/performance_optimization/experimental_models/`. Le chargeur de production utilise uniquement la V1. Aucun fichier de l'archive GAM n'est nécessaire à Streamlit.

## Installation

Utiliser **Python 3.12**. La V1 et l’archive GAM ont été vérifiées dans l’environnement de référence avec Python 3.12.10 et les versions suivantes.

| Bibliothèque | Version |
|---|---:|
| scikit-learn | 1.9.1 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| pandas | 3.1.2 |
| joblib | 1.6.0 |
| Matplotlib | 3.11.2 |
| pytest | 9.2.0 |

Depuis la racine du dépôt, l’installation standard applique automatiquement `constraints-ml.txt` via `requirements.txt`. Elle conserve les dépendances des autres modules, notamment Streamlit et Neo4j.

Sous Windows PowerShell, dans un clone neuf ou avec un nom d’environnement encore libre :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider
```

Sous Linux, depuis la racine du dépôt :

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -B -m pytest -p no:cacheprovider
```

Pour une image Docker, conserver la même arborescence pour `src/` et `models/`, copier les deux fichiers de dépendances et garder le dépôt accessible à Python. Le Compose actuel fournit Neo4j. L'application Python s'exécute dans un environnement distinct.

## Appel et contrat

```python
from src.ml.predict import predict_xg

shot = {
    "x": 0.90,
    "y": 0.50,
    "minute": 60,
    "situation": "OpenPlay",
    "shot_type": "RightFoot",
}
print(f"{predict_xg(shot):.9f}")  # 0.288750442
```

| Paramètre | Valeurs autorisées |
|---|---|
| `x` | Nombre fini dans `[0, 1]`. Le but attaqué est à `x = 1`. |
| `y` | Nombre fini dans `[0, 1]`. L’axe du but est à `y = 0.5`. |
| `minute` | Valeur entière de `0` à `130`, hors booléens. |
| `situation` | Chaîne autorisée par `metrics.json`, par exemple `OpenPlay`. |
| `shot_type` | Chaîne autorisée par `metrics.json`, par exemple `RightFoot`. |
| `last_action` | Facultatif. Omettre le champ, passer `None` ou choisir une action du vocabulaire, dont `Unknown`. |

Le contrat accepte les nombres réels et les chaînes numériques convertibles avec le point décimal. Les booléens, NaN, infinis et structures non scalaires sont rejetés. Une position exactement sur un poteau peut rendre l’angle indéfini. Le pipeline calcule la distance et l’angle à partir des coordonnées. La sortie est un `float` borné à `[0, 1]`.

Les champs obligatoires manquants, valeurs invalides et catégories inconnues déclenchent un `ValueError`. Les catégories respectent la casse. Une dernière action omise, `None` ou historiquement recodée (`Goal`, `Save`, `FormationChange`, `OffsideProvoked`, `CornerAwarded`) est interprétée comme `Unknown`. Pour une ligne pandas, convertir une dernière action manquante (`NaN` ou `pd.NA`) en `None` à l’interface. Une chaîne vide ou une action inconnue est rejetée.

**Cas `BlockedPass`.** Cette action apparaît dans une ligne du CSV, mais elle est absente du vocabulaire appris. L’API signale donc une catégorie non prise en charge. Pour un tir historique, garder l’action originale et signaler son indisponibilité dans l’interface. Pour une simulation, l’utilisateur peut choisir explicitement `Unknown`. Ce choix produit une autre entrée. En évaluation historique, l’encodeur du pipeline traitait `BlockedPass` comme une catégorie inconnue, avec un bloc d’indicatrices nul. Ce traitement diffère de l’indicatrice apprise pour `Unknown`.

## Exemple Streamlit

Lancer l’application avec `python -m streamlit run chemin/vers_app.py` depuis la racine du dépôt. L’exemple lit les choix proposés par le modèle, distingue une erreur de formulaire d’un artefact manquant et laisse l’appel d’inférence calculer la géométrie.

```python
import streamlit as st

from src.ml.predict import load_model, predict_xg

try:
    _, metadata = load_model()
except FileNotFoundError:
    st.error("Le modèle xG ou ses métadonnées sont introuvables.")
    st.stop()

categories = metadata["categories"]
with st.form("shot"):
    x = st.number_input("X normalisé", min_value=0.0, max_value=1.0, value=0.90)
    y = st.number_input("Y normalisé", min_value=0.0, max_value=1.0, value=0.50)
    minute = st.number_input("Minute", min_value=0, max_value=130, value=60, step=1)
    situation = st.selectbox("Situation", categories["situation"])
    shot_type = st.selectbox("Type de tir", categories["shot_type"])
    last_action = st.selectbox("Dernière action", categories["last_action"],
                               index=categories["last_action"].index("Unknown"))
    submitted = st.form_submit_button("Estimer le xG")

if submitted:
    try:
        prediction = predict_xg(dict(x=x, y=y, minute=minute, situation=situation,
                                     shot_type=shot_type, last_action=last_action))
    except ValueError as exc:
        st.error(f"Paramètres du tir invalides — {exc}")
    except FileNotFoundError:
        st.error("Le modèle xG ou ses métadonnées sont introuvables.")
    else:
        st.metric("xG de style Understat", f"{prediction:.3f}")
```

## Préserver la V1

L’import de `predict_xg` ne déclenche aucun entraînement. Le chargement est différé et mis en cache dans le processus. Utiliser les artefacts du dépôt et conserver le modèle et son JSON ensemble. Exécuter `python -m src.ml.train_models` ou la cellule `train(ROOT)` du notebook historique réentraîne les modèles et peut écraser les artefacts V1. Réserver ces commandes à un environnement de travail isolé et à une décision explicite de réentraînement.
