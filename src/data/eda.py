import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mplsoccer import Pitch
import os

def generate_eda_figures():
    """Génère et sauvegarde les 5 figures EDA obligatoires."""
    print("--- Démarrage de l'EDA ---")
    
    # Setup
    sns.set_theme(style="whitegrid")
    os.makedirs('reports/figures', exist_ok=True)
    
    # Chargement
    df = pd.read_csv('data/processed/football_shots.csv')
    
    # 1. Carte des tirs
    pitch = Pitch(pitch_type='custom', pitch_length=105, pitch_width=68, line_color='black', stripe=True)
    fig, ax = pitch.draw(figsize=(12, 8))
    x = df['x'] * 105
    y = df['y'] * 68
    sc = pitch.scatter(x, y, s=df['understat_xg']*1000, c=df['understat_xg'], 
                       cmap='YlOrRd', edgecolors='black', linewidth=0.5, alpha=0.8, ax=ax)
    fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.04).set_label('Expected Goals (xG)')
    ax.set_title('Carte des Tirs et de leur xG', fontsize=16)
    plt.savefig('reports/figures/01_shot_map.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Analyse Temporelle
    plt.figure(figsize=(12, 5))
    sns.histplot(data=df, x='minute', bins=18, kde=True, color='teal')
    plt.title('Distribution des tirs au cours du match')
    plt.savefig('reports/figures/02_temporal_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Top Joueurs
    top_players = df.groupby('player')['understat_xg'].sum().sort_values(ascending=False).head(10).reset_index()
    plt.figure(figsize=(10, 6))
    sns.barplot(data=top_players, x='understat_xg', y='player', palette='viridis')
    plt.title('Top 10 des joueurs par xG cumulé')
    plt.savefig('reports/figures/03_top_players_xg.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 4. Top Équipes
    top_teams = df.groupby('shooting_team')['understat_xg'].sum().sort_values(ascending=False).head(10).reset_index()
    plt.figure(figsize=(12, 6))
    sns.barplot(data=top_teams, x='shooting_team', y='understat_xg', palette='magma')
    plt.title('Top 10 des équipes par xG cumulé')
    plt.xticks(rotation=45)
    plt.savefig('reports/figures/04_top_teams_xg.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 5. Situations
    situation_xg = df.groupby('situation')['understat_xg'].mean().sort_values(ascending=False).reset_index()
    plt.figure(figsize=(10, 6))
    sns.barplot(data=situation_xg, x='situation', y='understat_xg', palette='Set2')
    plt.title('xG moyen par situation de jeu')
    plt.savefig('reports/figures/05_situational_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("Les 5 figures EDA ont été générées avec succès dans reports/figures/")

if __name__ == "__main__":
    generate_eda_figures()