import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ============================================================
#        M1PYML - JOUR 3 - TP COMPLET VISUALISATION
#    TP Matin  : Dashboard Financier (Matplotlib)
#    TP Après-midi : EDA Complète Immobilier (Seaborn)
# ============================================================


# ============================================================
#          TP MATIN - DASHBOARD FINANCIER
# ============================================================
# Contexte : Analyste financier dans une fintech.
# Créez un dashboard de suivi de portefeuille boursier
# avec 4 graphiques assemblés en grille 2x2.
# ============================================================

print("=" * 60)
print("   TP MATIN - Dashboard Financier")
print("=" * 60)

# ----------------------------------------------------------
# DONNÉES FOURNIES
# ----------------------------------------------------------
np.random.seed(42)
dates             = pd.date_range('2025-01-01', periods=180, freq='D')
apple_price       = 182 + np.cumsum(np.random.randn(180) * 2)
google_price      = 140 + np.cumsum(np.random.randn(180) * 1.5)
microsoft_price   = 378 + np.cumsum(np.random.randn(180) * 3)
volumes           = np.random.randint(1000000, 5000000, 180)
mois              = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
returns_monthly   = np.random.normal(2, 5, 6)

df = pd.DataFrame({
    'Date':      dates,
    'Apple':     apple_price,
    'Google':    google_price,
    'Microsoft': microsoft_price,
    'Volume':    volumes
})

print(f"\nDataset financier : {df.shape[0]} jours de cotation")
print(df.head())


# ============================================================
# TÂCHE 1 : Graphique linéaire multi-séries
# ============================================================
# ÉTAPES :
#   1. Créer fig, ax avec plt.subplots(figsize=(12, 6))
#   2. Tracer 3 lignes : Apple, Google, Microsoft
#      avec ax.plot(df['Date'], df['Apple'], ...)
#   3. Ajouter marker tous les 20 points (markevery=20)
#   4. Définir titre, labels des axes, légende, grille
# ============================================================

print("\n-- Tâche 1 : Graphique linéaire multi-séries --")

fig1, ax1 = plt.subplots(figsize=(12, 6))

# Étape 2 : tracer les 3 lignes avec couleurs et markers
ax1.plot(df['Date'], df['Apple'],
         label='Apple', color='#1F4E79',
         linewidth=2, marker='o', markevery=20, markersize=5)

ax1.plot(df['Date'], df['Google'],
         label='Google', color='#E91E63',
         linewidth=2, marker='s', markevery=20, markersize=5)

ax1.plot(df['Date'], df['Microsoft'],
         label='Microsoft', color='#2E7D32',
         linewidth=2, marker='^', markevery=20, markersize=5)

# Étape 4 : personnalisation
ax1.set_title('Évolution des cours boursiers — 180 jours', fontsize=16, fontweight='bold', pad=15)
ax1.set_xlabel('Date', fontsize=12)
ax1.set_ylabel('Prix ($)', fontsize=12)
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('tache1_lineaire.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Graphique sauvegardé : tache1_lineaire.png")


# ============================================================
# TÂCHE 2 : Barres avec couleurs conditionnelles
# ============================================================
# ÉTAPES :
#   1. Créer une liste de couleurs : vert si rendement > 0, rouge sinon
#   2. Créer le graphique en barres avec ax.bar()
#   3. Ajouter une ligne horizontale à y=0 avec ax.axhline()
#   4. Afficher les valeurs au-dessus/dessous de chaque barre
#      avec ax.text() en utilisant bar.get_height()
# ============================================================

print("\n-- Tâche 2 : Barres avec couleurs conditionnelles --")

fig2, ax2 = plt.subplots(figsize=(10, 6))

# Étape 1 : couleur conditionnelle selon le signe du rendement
colors = ['#2E7D32' if r > 0 else '#C62828' for r in returns_monthly]

# Étape 2 : graphique en barres
bars = ax2.bar(mois, returns_monthly, color=colors,
               edgecolor='black', linewidth=0.8, alpha=0.85)

# Étape 3 : ligne horizontale à zéro
ax2.axhline(y=0, color='black', linewidth=1.5, linestyle='-')

# Étape 4 : afficher les valeurs sur chaque barre
for bar in bars:
    height = bar.get_height()
    va     = 'bottom' if height >= 0 else 'top'
    offset = 0.1 if height >= 0 else -0.1
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        height + offset,
        f'{height:.1f}%',
        ha='center', va=va,
        fontsize=10, fontweight='bold'
    )

ax2.set_title('Rendements mensuels du portefeuille', fontsize=16, fontweight='bold', pad=15)
ax2.set_xlabel('Mois', fontsize=12)
ax2.set_ylabel('Rendement (%)', fontsize=12)
ax2.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('tache2_barres.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Graphique sauvegardé : tache2_barres.png")


# ============================================================
# TÂCHE 3 : Scatter plot avec corrélation Apple vs Google
# ============================================================
# ÉTAPES :
#   1. Créer le scatter plot avec ax.scatter()
#      colorier les points selon le volume (c=df['Volume'], cmap='viridis')
#   2. Calculer la ligne de tendance avec np.polyfit() degré 1
#      → retourne les coefficients [pente, intercept]
#   3. Créer la droite de régression avec np.poly1d()
#   4. Ajouter une colorbar pour expliquer la couleur des points
# ============================================================

print("\n-- Tâche 3 : Scatter corrélation Apple / Google --")

fig3, ax3 = plt.subplots(figsize=(10, 6))

# Étape 1 : scatter avec couleur selon le volume
scatter = ax3.scatter(
    df['Apple'], df['Google'],
    c=df['Volume'], cmap='viridis',
    alpha=0.6, s=40, edgecolors='none'
)

# Étape 2 : calcul de la ligne de tendance
z = np.polyfit(df['Apple'], df['Google'], 1)

# Étape 3 : tracer la droite de régression
p = np.poly1d(z)
x_range = np.linspace(df['Apple'].min(), df['Apple'].max(), 100)
ax3.plot(x_range, p(x_range), 'r--', linewidth=2, label='Tendance')

# Étape 4 : colorbar
cbar = plt.colorbar(scatter, ax=ax3)
cbar.set_label('Volume de transactions', fontsize=10)

# Corrélation
corr = np.corrcoef(df['Apple'], df['Google'])[0, 1]
ax3.set_title(f'Corrélation Apple vs Google (r={corr:.3f})', fontsize=16, fontweight='bold', pad=15)
ax3.set_xlabel('Prix Apple ($)', fontsize=12)
ax3.set_ylabel('Prix Google ($)', fontsize=12)
ax3.legend(fontsize=11)
ax3.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('tache3_scatter.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Graphique sauvegardé : tache3_scatter.png")


# ============================================================
# TÂCHE 4 : Dashboard final 2×2
# ============================================================
# ÉTAPES :
#   1. Créer une figure avec fig, axes = plt.subplots(2, 2, figsize=(16, 12))
#   2. Graphique [0,0] : évolution des 3 actions (ligne)
#   3. Graphique [0,1] : rendements mensuels (barres colorées)
#   4. Graphique [1,0] : scatter Apple vs Google
#   5. Graphique [1,1] : histogramme des volumes
#   6. Ajouter titre global avec fig.suptitle()
#   7. plt.tight_layout() pour espacement propre
# ============================================================

print("\n-- Tâche 4 : Dashboard final 2×2 --")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# ----- Graphique [0,0] : Évolution des cours -----
axes[0, 0].plot(df['Date'], df['Apple'],
                label='Apple', color='#1F4E79', linewidth=1.8, marker='o', markevery=25, markersize=4)
axes[0, 0].plot(df['Date'], df['Google'],
                label='Google', color='#E91E63', linewidth=1.8, marker='s', markevery=25, markersize=4)
axes[0, 0].plot(df['Date'], df['Microsoft'],
                label='Microsoft', color='#2E7D32', linewidth=1.8, marker='^', markevery=25, markersize=4)
axes[0, 0].set_title('Évolution des cours boursiers', fontsize=13, fontweight='bold')
axes[0, 0].set_xlabel('Date', fontsize=10)
axes[0, 0].set_ylabel('Prix ($)', fontsize=10)
axes[0, 0].legend(fontsize=9)
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].tick_params(axis='x', rotation=30)

# ----- Graphique [0,1] : Rendements mensuels -----
colors_bar = ['#2E7D32' if r > 0 else '#C62828' for r in returns_monthly]
bars2      = axes[0, 1].bar(mois, returns_monthly, color=colors_bar,
                            edgecolor='black', linewidth=0.7, alpha=0.85)
axes[0, 1].axhline(y=0, color='black', linewidth=1.2)
for bar in bars2:
    h  = bar.get_height()
    va = 'bottom' if h >= 0 else 'top'
    axes[0, 1].text(bar.get_x() + bar.get_width() / 2,
                    h + (0.1 if h >= 0 else -0.1),
                    f'{h:.1f}%', ha='center', va=va, fontsize=9, fontweight='bold')
axes[0, 1].set_title('Rendements mensuels', fontsize=13, fontweight='bold')
axes[0, 1].set_xlabel('Mois', fontsize=10)
axes[0, 1].set_ylabel('Rendement (%)', fontsize=10)
axes[0, 1].grid(axis='y', alpha=0.3)

# ----- Graphique [1,0] : Scatter Apple vs Google -----
sc = axes[1, 0].scatter(df['Apple'], df['Google'],
                        c=df['Volume'], cmap='viridis',
                        alpha=0.5, s=25, edgecolors='none')
z2 = np.polyfit(df['Apple'], df['Google'], 1)
p2 = np.poly1d(z2)
x2 = np.linspace(df['Apple'].min(), df['Apple'].max(), 100)
axes[1, 0].plot(x2, p2(x2), 'r--', linewidth=2, label='Tendance')
axes[1, 0].set_title('Corrélation Apple / Google', fontsize=13, fontweight='bold')
axes[1, 0].set_xlabel('Prix Apple ($)', fontsize=10)
axes[1, 0].set_ylabel('Prix Google ($)', fontsize=10)
axes[1, 0].legend(fontsize=9)
axes[1, 0].grid(True, alpha=0.3)
plt.colorbar(sc, ax=axes[1, 0]).set_label('Volume', fontsize=9)

# ----- Graphique [1,1] : Histogramme des volumes -----
axes[1, 1].hist(df['Volume'] / 1e6, bins=25,
                color='#2E75B6', edgecolor='black', alpha=0.8)
axes[1, 1].axvline(df['Volume'].mean() / 1e6, color='red',
                   linewidth=2, linestyle='--',
                   label=f"Moy: {df['Volume'].mean()/1e6:.1f}M")
axes[1, 1].set_title('Distribution des volumes', fontsize=13, fontweight='bold')
axes[1, 1].set_xlabel('Volume (millions)', fontsize=10)
axes[1, 1].set_ylabel('Fréquence', fontsize=10)
axes[1, 1].legend(fontsize=9)
axes[1, 1].grid(axis='y', alpha=0.3)

# Titre global du dashboard
fig.suptitle('Dashboard Financier — Suivi de Portefeuille',
             fontsize=18, fontweight='bold', y=1.01)

plt.tight_layout()
plt.savefig('tache4_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Dashboard sauvegardé : tache4_dashboard.png")


# ============================================================
#       TP APRÈS-MIDI - EDA COMPLÈTE IMMOBILIER
# ============================================================
# Contexte : Data scientist. Analysez un dataset immobilier
# (style Boston Housing) avant de construire un modèle ML.
# Objectif : identifier les patterns clés via visualisation.
# ============================================================

print("\n\n" + "=" * 60)
print("   TP APRÈS-MIDI - EDA Immobilier avec Seaborn")
print("=" * 60)

# ----------------------------------------------------------
# DONNÉES FOURNIES
# ----------------------------------------------------------
np.random.seed(42)
n = 500

df_h = pd.DataFrame({
    'Prix':            np.random.normal(300000, 80000, n),
    'Surface':         np.random.normal(120, 40, n),
    'Chambres':        np.random.randint(1, 6, n),
    'Age_Batiment':    np.random.randint(0, 100, n),
    'Distance_Centre': np.random.exponential(5, n),
    'Quartier':        np.random.choice(['Nord', 'Sud', 'Est', 'Ouest'], n),
    'Type':            np.random.choice(['Appartement', 'Maison'], n, p=[0.6, 0.4])
})

# Corrélations réalistes : le prix dépend vraiment des features
df_h['Prix'] = (
    df_h['Surface']         * 2000
    + df_h['Chambres']      * 20000
    - df_h['Age_Batiment']  * 500
    - df_h['Distance_Centre'] * 5000
    + np.random.normal(50000, 30000, n)
)

print(f"\nDataset immobilier : {df_h.shape[0]} biens")
print(df_h.describe().round(2))


# ============================================================
# TÂCHE 1 : Matrice de corrélation (Heatmap)
# ============================================================
# ÉTAPES :
#   1. Sélectionner les colonnes numériques avec select_dtypes()
#   2. Calculer la matrice de corrélation avec .corr()
#   3. Créer la heatmap avec sns.heatmap()
#      annot=True pour afficher les valeurs
#      cmap='coolwarm' pour rouge/bleu selon corrélation
#      center=0 pour centrer la colormap sur 0
#   4. Identifier les 2 features les plus corrélées au prix
# ============================================================

print("\n-- Tâche 1 : Matrice de corrélation --")

num_cols  = df_h.select_dtypes(include=[np.number])
corr_mat  = num_cols.corr()
prix_corr = corr_mat['Prix'].drop('Prix').sort_values(ascending=False)

print("\nCorrélations avec le Prix :")
print(prix_corr.round(3))
print(f"\nTop 2 features corrélées au prix :")
print(f"  1. {prix_corr.index[0]} : {prix_corr.iloc[0]:.3f}")
print(f"  2. {prix_corr.index[1]} : {prix_corr.iloc[1]:.3f}")

fig_t1, ax_t1 = plt.subplots(figsize=(9, 7))
sns.heatmap(
    corr_mat, annot=True, fmt='.2f',
    cmap='coolwarm', center=0,
    square=True, linewidths=0.5,
    cbar_kws={'label': 'Corrélation'},
    ax=ax_t1
)
ax_t1.set_title('Matrice de corrélation — Dataset Immobilier',
                fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('eda_t1_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Sauvegardé : eda_t1_heatmap.png")


# ============================================================
# TÂCHE 2 : Distributions des variables clés
# ============================================================
# ÉTAPES :
#   1. sns.histplot() + kde=True → distribution du Prix avec courbe
#   2. sns.violinplot() → Prix par Type (Appartement vs Maison)
#   3. sns.boxplot()    → Prix par Quartier
#   4. Identifier les outliers potentiels via l'IQR
# ============================================================

print("\n-- Tâche 2 : Distributions --")

fig_t2, axes_t2 = plt.subplots(1, 3, figsize=(18, 6))

# Histplot avec KDE
sns.histplot(data=df_h, x='Prix', bins=30, kde=True,
             color='#2E75B6', ax=axes_t2[0])
axes_t2[0].axvline(df_h['Prix'].mean(),   color='red',    linestyle='--', linewidth=2,
                   label=f"Moy: {df_h['Prix'].mean():.0f}€")
axes_t2[0].axvline(df_h['Prix'].median(), color='orange', linestyle='--', linewidth=2,
                   label=f"Med: {df_h['Prix'].median():.0f}€")
axes_t2[0].set_title('Distribution des prix', fontsize=13, fontweight='bold')
axes_t2[0].set_xlabel('Prix (€)')
axes_t2[0].legend(fontsize=9)

# Violinplot Prix par Type
sns.violinplot(data=df_h, x="Type", y="Prix", hue="Type", legend=False,
               palette=['#1F4E79', '#E91E63'], ax=axes_t2[1])
axes_t2[1].set_title('Prix par type de bien', fontsize=13, fontweight='bold')
axes_t2[1].set_xlabel('Type')
axes_t2[1].set_ylabel('Prix (€)')

# Boxplot Prix par Quartier
sns.boxplot(data=df_h, x='Quartier', y='Prix', hue='Quartier',
            palette='Set2', legend=False, ax=axes_t2[2])
axes_t2[2].set_title('Prix par quartier', fontsize=13, fontweight='bold')
axes_t2[2].set_xlabel('Quartier')
axes_t2[2].set_ylabel('Prix (€)')

# Détection outliers via IQR
Q1, Q3 = df_h['Prix'].quantile([0.25, 0.75])
IQR     = Q3 - Q1
n_out   = ((df_h['Prix'] < Q1 - 1.5*IQR) | (df_h['Prix'] > Q3 + 1.5*IQR)).sum()
print(f"  Outliers détectés (méthode IQR) : {n_out} biens")

plt.tight_layout()
plt.savefig('eda_t2_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Sauvegardé : eda_t2_distributions.png")


# ============================================================
# TÂCHE 3 : Relations bivariées (Prix vs features)
# ============================================================
# ÉTAPES :
#   1. sns.regplot() → scatter + droite de régression automatique
#      Prix vs Surface avec hue selon Type
#   2. sns.scatterplot() → Prix vs Distance_Centre
#      colorié par Type
#   3. Interpréter : quelle variable prédit le mieux le prix ?
# ============================================================

print("\n-- Tâche 3 : Relations bivariées --")

fig_t3, axes_t3 = plt.subplots(1, 2, figsize=(14, 6))

# Scatter Prix vs Surface avec régression par Type
for typ, color in zip(['Appartement', 'Maison'], ['#1F4E79', '#E91E63']):
    subset = df_h[df_h['Type'] == typ]
    axes_t3[0].scatter(subset['Surface'], subset['Prix'],
                       alpha=0.4, s=20, color=color, label=typ)
    z = np.polyfit(subset['Surface'], subset['Prix'], 1)
    p = np.poly1d(z)
    x = np.linspace(subset['Surface'].min(), subset['Surface'].max(), 100)
    axes_t3[0].plot(x, p(x), color=color, linewidth=2)

axes_t3[0].set_title('Prix vs Surface', fontsize=13, fontweight='bold')
axes_t3[0].set_xlabel('Surface (m²)')
axes_t3[0].set_ylabel('Prix (€)')
axes_t3[0].legend()
axes_t3[0].grid(True, alpha=0.3)

# Scatter Prix vs Distance_Centre
for typ, color in zip(['Appartement', 'Maison'], ['#1F4E79', '#E91E63']):
    subset = df_h[df_h['Type'] == typ]
    axes_t3[1].scatter(subset['Distance_Centre'], subset['Prix'],
                       alpha=0.4, s=20, color=color, label=typ)

axes_t3[1].set_title('Prix vs Distance Centre', fontsize=13, fontweight='bold')
axes_t3[1].set_xlabel('Distance au centre (km)')
axes_t3[1].set_ylabel('Prix (€)')
axes_t3[1].legend()
axes_t3[1].grid(True, alpha=0.3)

corr_surface  = df_h['Prix'].corr(df_h['Surface'])
corr_distance = df_h['Prix'].corr(df_h['Distance_Centre'])
print(f"  Corrélation Prix / Surface          : {corr_surface:.3f}")
print(f"  Corrélation Prix / Distance_Centre  : {corr_distance:.3f}")
print(f"  → Variable qui prédit le mieux le Prix : "
      f"{'Surface' if abs(corr_surface) > abs(corr_distance) else 'Distance_Centre'}")

plt.tight_layout()
plt.savefig('eda_t3_bivarie.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Sauvegardé : eda_t3_bivarie.png")


# ============================================================
# TÂCHE 4 : Analyse catégorielle
# ============================================================
# ÉTAPES :
#   1. sns.barplot() → Prix moyen par Quartier
#   2. sns.countplot() → distribution Type par Quartier
#   3. FacetGrid → scatter Prix vs Surface facetté par Quartier
# ============================================================

print("\n-- Tâche 4 : Analyse catégorielle --")

fig_t4, axes_t4 = plt.subplots(1, 2, figsize=(14, 6))

# Prix moyen par quartier
ordre_quartier = df_h.groupby('Quartier')['Prix'].mean().sort_values(ascending=False).index
sns.barplot(data=df_h, x='Quartier', y='Prix', hue='Quartier',
            order=ordre_quartier, palette='Blues_d', legend=False, ax=axes_t4[0])
axes_t4[0].set_title('Prix moyen par quartier', fontsize=13, fontweight='bold')
axes_t4[0].set_xlabel('Quartier')
axes_t4[0].set_ylabel('Prix moyen (€)')
axes_t4[0].grid(axis='y', alpha=0.3)

# Countplot Type par Quartier
sns.countplot(data=df_h, x='Quartier', hue='Type',
              palette=['#1F4E79', '#E91E63'], ax=axes_t4[1])
axes_t4[1].set_title('Distribution Type par quartier', fontsize=13, fontweight='bold')
axes_t4[1].set_xlabel('Quartier')
axes_t4[1].set_ylabel('Nombre de biens')
axes_t4[1].legend(title='Type')
axes_t4[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('eda_t4_categoriel.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Sauvegardé : eda_t4_categoriel.png")


# ============================================================
# TÂCHE 5 : Dashboard EDA final 3×2
# ============================================================
# ÉTAPES :
#   1. Créer fig avec plt.subplots(2, 3, figsize=(18, 11))
#   2. Subplot 1 : histplot Prix
#   3. Subplot 2 : heatmap corrélations
#   4. Subplot 3 : boxplot Prix par Quartier
#   5. Subplot 4 : scatter Prix vs Surface
#   6. Subplot 5 : violinplot Prix par Type
#   7. Subplot 6 : barplot Prix moyen par Quartier
#   8. Titre global + tight_layout()
# ============================================================

print("\n-- Tâche 5 : Dashboard EDA final 3×2 --")

fig_dash, axes_dash = plt.subplots(2, 3, figsize=(18, 11))

# [0,0] Distribution des prix
sns.histplot(data=df_h, x='Prix', bins=30, kde=True,
             color='#2E75B6', ax=axes_dash[0, 0])
axes_dash[0, 0].set_title('Distribution des prix', fontsize=12, fontweight='bold')
axes_dash[0, 0].set_xlabel('Prix (€)')

# [0,1] Heatmap corrélations
sns.heatmap(corr_mat, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, square=True, linewidths=0.5,
            cbar_kws={'shrink': 0.8}, ax=axes_dash[0, 1])
axes_dash[0, 1].set_title('Matrice de corrélation', fontsize=12, fontweight='bold')

# [0,2] Boxplot Prix par Quartier
sns.boxplot(data=df_h, x='Quartier', y='Prix', hue='Quartier',
            palette='Set2', legend=False, ax=axes_dash[0, 2])
axes_dash[0, 2].set_title('Prix par quartier', fontsize=12, fontweight='bold')
axes_dash[0, 2].set_xlabel('Quartier')
axes_dash[0, 2].set_ylabel('Prix (€)')

# [1,0] Scatter Prix vs Surface
axes_dash[1, 0].scatter(df_h['Surface'], df_h['Prix'],
                        c=df_h['Prix'], cmap='YlOrRd',
                        alpha=0.4, s=20)
z3 = np.polyfit(df_h['Surface'], df_h['Prix'], 1)
p3 = np.poly1d(z3)
x3 = np.linspace(df_h['Surface'].min(), df_h['Surface'].max(), 100)
axes_dash[1, 0].plot(x3, p3(x3), 'r--', linewidth=2)
axes_dash[1, 0].set_title('Prix vs Surface', fontsize=12, fontweight='bold')
axes_dash[1, 0].set_xlabel('Surface (m²)')
axes_dash[1, 0].set_ylabel('Prix (€)')
axes_dash[1, 0].grid(True, alpha=0.3)

# [1,1] Violinplot Prix par Type
sns.violinplot(data=df_h, x="Type", y="Prix", hue="Type", legend=False,
               palette=['#1F4E79', '#E91E63'], ax=axes_dash[1, 1])
axes_dash[1, 1].set_title('Prix par type de bien', fontsize=12, fontweight='bold')
axes_dash[1, 1].set_xlabel('Type')
axes_dash[1, 1].set_ylabel('Prix (€)')

# [1,2] Barplot Prix moyen par Quartier
sns.barplot(data=df_h, x='Quartier', y='Prix', hue='Quartier',
            order=ordre_quartier, palette='Blues_d', legend=False,
            ax=axes_dash[1, 2])
axes_dash[1, 2].set_title('Prix moyen / quartier', fontsize=12, fontweight='bold')
axes_dash[1, 2].set_xlabel('Quartier')
axes_dash[1, 2].set_ylabel('Prix moyen (€)')
axes_dash[1, 2].grid(axis='y', alpha=0.3)

fig_dash.suptitle('Dashboard EDA — Analyse Immobilière',
                  fontsize=18, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('eda_t5_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Dashboard EDA sauvegardé : eda_t5_dashboard.png")


# ============================================================
# TÂCHE 6 : Insights clés
# ============================================================
# ÉTAPES :
#   1. Récupérer les résultats des tâches précédentes
#   2. Rédiger 5 insights métier exploitables
# ============================================================

print("\n-- Tâche 6 : Insights clés --")

prix_moy_quartier = df_h.groupby('Quartier')['Prix'].mean().sort_values(ascending=False)
prix_moy_type     = df_h.groupby('Type')['Prix'].mean()

print(f"""
╔══════════════════════════════════════════════════════════╗
║              RAPPORT EDA — IMMOBILIER                   ║
╚══════════════════════════════════════════════════════════╝

1. Variable la plus corrélée au Prix :
   Surface (r={corr_surface:.3f}) → +2000€ par m² en moyenne

2. Outliers détectés :
   {n_out} biens hors fourchette IQR → vérifier avant modélisation

3. Quartier le plus cher :
   {prix_moy_quartier.index[0]} ({prix_moy_quartier.iloc[0]:.0f}€ en moyenne)
   vs le moins cher : {prix_moy_quartier.index[-1]} ({prix_moy_quartier.iloc[-1]:.0f}€)

4. Maisons vs Appartements :
   Maisons  : {prix_moy_type.get('Maison', 0):.0f}€ en moyenne
   Apparts  : {prix_moy_type.get('Appartement', 0):.0f}€ en moyenne

5. Recommandations Feature Engineering ML :
   → Créer 'prix_par_m2' = Prix / Surface
   → Créer 'age_categorie' (neuf/recent/ancien/vieux)
   → Encoder 'Quartier' en One-Hot (4 colonnes binaires)
   → Transformer Distance_Centre en log (distribution exponentielle)
""")


# ============================================================
# RÉCAPITULATIF FINAL
# ============================================================

print("=" * 60)
print("   RÉCAPITULATIF - TP JOUR 3 VISUALISATION")
print("=" * 60)
print("""
TP MATIN — Dashboard Financier (Matplotlib)
  Tâche 1 : ax.plot() + markevery    → évolution multi-séries
  Tâche 2 : ax.bar() + couleurs cond → rendements mensuels
  Tâche 3 : ax.scatter() + polyfit   → corrélation + tendance
  Tâche 4 : subplots(2,2)            → dashboard complet

TP APRÈS-MIDI — EDA Immobilier (Seaborn)
  Tâche 1 : sns.heatmap()            → matrice corrélations
  Tâche 2 : histplot/violin/boxplot  → distributions
  Tâche 3 : scatter + régression     → relations bivariées
  Tâche 4 : barplot/countplot        → analyse catégorielle
  Tâche 5 : subplots(2,3)            → dashboard EDA complet
  Tâche 6 : 5 insights               → rapport final

FICHIERS GÉNÉRÉS :
  tache1_lineaire.png     tache2_barres.png
  tache3_scatter.png      tache4_dashboard.png
  eda_t1_heatmap.png      eda_t2_distributions.png
  eda_t3_bivarie.png      eda_t4_categoriel.png
  eda_t5_dashboard.png

PIÈGES À RETENIR :
  ⚠️  Toujours plt.close() après savefig() → libère la mémoire
  ⚠️  tight_layout() AVANT savefig() → évite les coupures
  ⚠️  Interface objet (fig, ax) → préférer à plt.xxx() direct
  ⚠️  seaborn-v0_8-darkgrid → nom du style pour Seaborn récent
  ⚠️  cmap='coolwarm' avec center=0 → indispensable pour heatmap
""")

print("✅ Tous les graphiques ont été sauvegardés avec succès !")