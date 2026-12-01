import pandas as pd
import numpy as np
import os

def calculer_angle(x, y):
    """Calcule l'angle de tir en degrés."""
    x_m = x * 105
    y_m = y * 68
    x_poteau = 105
    y_poteau_gauche = 34 - 3.66
    y_poteau_droit = 34 + 3.66
    vecteur_gauche = np.array([x_poteau - x_m, y_poteau_gauche - y_m])
    vecteur_droit = np.array([x_poteau - x_m, y_poteau_droit - y_m])
    produit_scalaire = np.dot(vecteur_gauche, vecteur_droit)
    norme_gauche = np.linalg.norm(vecteur_gauche)
    norme_droite = np.linalg.norm(vecteur_droit)
    cos_angle = np.clip(produit_scalaire / (norme_gauche * norme_droite), -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))

def determiner_zone(x, y):
    """Catégorise la zone du terrain."""
    if x > 0.83 and 0.21 <= y <= 0.79:
        return "Surface de réparation"
    elif x > 0.6:
        return "Hors surface (Zone dangereuse)"
    return "Loin du but"

def prepare_dataset():
    """Pipeline complet de préparation des données."""
    print("--- Démarrage de la préparation des données ---")
    
    # 1. Chargement
    df_shots = pd.read_csv("data/raw/shots.csv")
    df_fixtures = pd.read_csv("data/raw/fixtures.csv")
    df_players = pd.read_csv("data/raw/players.csv")
    
    # 2. Nettoyage et Jointures
    df_merged = pd.merge(df_shots, df_fixtures, on='fixture_id', how='left')
    df_merged = df_merged.drop(columns=['provider_y', 'competition_y', 'season_y', 'understat_id_y'])
    
    # Équipe qui tire
    df_merged['shooting_team'] = np.where(df_merged['side'] == 'h', df_merged['home'], df_merged['away'])
    
    # Jointure Joueurs (en renommant l'ID si nécessaire)
    if 'id' in df_players.columns:
        df_players = df_players.rename(columns={'id': 'player_id'})
    df_final = pd.merge(df_merged, df_players, on='player_id', how='left')
    
    if 'player_y' in df_final.columns:
        df_final = df_final.drop(columns=['player_y'])
    if 'player_x' in df_final.columns:
        df_final = df_final.rename(columns={'player_x': 'player'})

    # 3. Feature Engineering
    df_final['dX'] = 105 * (1 - df_final['x'])
    df_final['dY'] = 68 * (df_final['y'] - 0.5)
    df_final['distance'] = np.sqrt(df_final['dX']**2 + df_final['dY']**2)
    df_final['angle'] = df_final.apply(lambda row: calculer_angle(row['x'], row['y']), axis=1)
    df_final['zone'] = df_final.apply(lambda row: determiner_zone(row['x'], row['y']), axis=1)
    
    # 4. Échantillonnage (1500 tirs)
    df_sample = df_final.sample(n=1500, random_state=42).reset_index(drop=True)
    
    # 5. Sauvegarde
    os.makedirs("data/processed", exist_ok=True)
    df_sample.to_csv("data/processed/football_shots.csv", index=False)
    print(f" Dataset sauvegardé : {df_sample.shape[0]} lignes, {df_sample.shape[1]} colonnes.")

if __name__ == "__main__":
    prepare_dataset()