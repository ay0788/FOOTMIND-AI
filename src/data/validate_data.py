import pandas as pd
import os

def validate_dataset(file_path: str) -> bool:
    """
    Vérifie la qualité et l'intégrité du dataset canonique.
    Retourne True si tout est valide, sinon lève une exception.
    """
    print(f"--- Validation du fichier : {file_path} ---")
    
    # 1. Vérifier que le fichier existe
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Le fichier {file_path} est introuvable.")
    
    df = pd.read_csv(file_path)
    
    # 2. Vérifier la taille de l'échantillon (1500 lignes exigées)
    if len(df) != 1500:
        raise ValueError(f"Le dataset doit contenir exactement 1500 lignes. Actuellement : {len(df)}")
    
    # 3. Vérifier que les colonnes requises sont présentes
    colonnes_requises = ['shot_id', 'fixture_id', 'player', 'shooting_team', 'x', 'y', 'distance', 'angle', 'zone', 'situation', 'understat_xg']
    for col in colonnes_requises:
        if col not in df.columns:
            raise ValueError(f"Colonne manquante : {col}")
            
    # 4. Vérifier que le xG est bien entre 0 et 1
    if not df['understat_xg'].between(0, 1).all():
        raise ValueError("Erreur : Certaines valeurs de xG sont en dehors de l'intervalle [0, 1].")
        
    # 5. Vérifier que les coordonnées x et y sont bien entre 0 et 1
    if not df['x'].between(0, 1).all() or not df['y'].between(0, 1).all():
        raise ValueError("Erreur : Les coordonnées x et y doivent être comprises entre 0 et 1.")
        
    # 6. Vérifier qu'il n'y a pas de valeurs manquantes cruciales
    if df['fixture_id'].isnull().any() or df['shot_id'].isnull().any():
        raise ValueError("Erreur : Il y a des valeurs manquantes dans les identifiants (fixture_id ou shot_id).")

    print("TOUTES LES VÉRIFICATIONS SONT PASSÉES AVEC SUCCÈS !")
    print(f"Le dataset est prêt pour le Machine Learning, le Graphe et Streamlit.")
    return True

if __name__ == "__main__":
    # Chemin relatif depuis la racine du projet
    dataset_path = "data/processed/football_shots.csv"
    try:
        validate_dataset(dataset_path)
    except Exception as e:
        print(f"ERREUR DE VALIDATION : {e}")