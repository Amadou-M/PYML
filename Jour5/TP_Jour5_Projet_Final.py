import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ============================================================
#         M1PYML - JOUR 5 - PROJET FINAL
#      Pipeline ML Complet : Prédiction Prix Immobiliers
#      Dataset : Housing Price Prediction (style Kaggle)
# ============================================================
# Objectif : construire un pipeline ML de bout en bout
#   Étape 1  : Chargement et exploration (EDA)
#   Étape 2  : Feature Engineering
#   Étape 3  : Preprocessing pipeline
#   Étape 4  : Benchmark modèles
#   Étape 5  : Optimisation GridSearchCV
#   Étape 6  : Évaluation finale
#   Étape 7  : Visualisations et rapport
# ============================================================

print("=" * 65)
print("   M1PYML - JOUR 5 - PROJET FINAL")
print("   Pipeline ML Complet : Prédiction Prix Immobiliers")
print("=" * 65)


# ============================================================
# ÉTAPE 1 : CHARGEMENT ET EXPLORATION (EDA)
# ============================================================
# ÉTAPES :
#   1. Générer le dataset housing (simulation dataset Kaggle)
#   2. df.shape, df.info(), df.describe() → vue d'ensemble
#   3. df.isnull().sum() → repérer les NaN
#   4. Distribution de la target (prix)
#   5. Corrélations des features avec la target
# ============================================================

print("\n" + "=" * 65)
print("ÉTAPE 1 : CHARGEMENT ET EXPLORATION (EDA)")
print("=" * 65)

# ----------------------------------------------------------
# GÉNÉRATION DU DATASET HOUSING
# ----------------------------------------------------------
np.random.seed(42)
n = 1500

df = pd.DataFrame({
    # Features numériques
    'surface_m2':        np.random.normal(130, 45, n).clip(25, 350),
    'nb_chambres':       np.random.randint(1, 7, n),
    'nb_salles_bain':    np.random.randint(1, 4, n),
    'age_construction':  np.random.randint(0, 120, n),
    'surface_terrain':   np.random.normal(400, 250, n).clip(0, 2000),
    'distance_centre_km':np.random.exponential(6, n).clip(0.5, 40),
    'nb_etages':         np.random.randint(1, 5, n),
    'score_ecole':       np.random.uniform(3, 10, n),
    'taux_criminalite':  np.random.exponential(3, n).clip(0, 20),
    'nb_parkings':       np.random.randint(0, 4, n),

    # Features catégorielles
    'quartier':          np.random.choice(
                            ['Centre', 'Nord', 'Sud', 'Est', 'Ouest', 'Banlieue'], n,
                            p=[0.15, 0.18, 0.18, 0.17, 0.17, 0.15]),
    'type_bien':         np.random.choice(
                            ['Appartement', 'Maison', 'Villa', 'Studio'], n,
                            p=[0.45, 0.30, 0.15, 0.10]),
    'etat_bien':         np.random.choice(
                            ['Neuf', 'Bon', 'Moyen', 'A_renover'], n,
                            p=[0.20, 0.40, 0.25, 0.15]),
    'chauffage':         np.random.choice(
                            ['Gaz', 'Electrique', 'Pompe_chaleur', 'Fioul'], n,
                            p=[0.40, 0.30, 0.20, 0.10]),
})

# Prix réaliste avec interactions
df['prix'] = (
    df['surface_m2']          * 2800
    + df['nb_chambres']       * 18000
    + df['nb_salles_bain']    * 12000
    - df['age_construction']  * 350
    + df['surface_terrain']   * 80
    - df['distance_centre_km']* 7000
    + df['score_ecole']       * 8000
    - df['taux_criminalite']  * 4000
    + df['nb_parkings']       * 18000
    + (df['etat_bien'] == 'Neuf').astype(float)      * 60000
    + (df['etat_bien'] == 'Bon').astype(float)       * 20000
    - (df['etat_bien'] == 'A_renover').astype(float) * 40000
    + (df['type_bien'] == 'Villa').astype(float)     * 80000
    + (df['chauffage'] == 'Pompe_chaleur').astype(float) * 15000
    + np.random.normal(0, 35000, n)
).clip(60000, 1200000)

# Introduire des NaN réalistes
for col, pct in [('surface_m2', 0.03), ('score_ecole', 0.05),
                 ('surface_terrain', 0.04), ('quartier', 0.02),
                 ('etat_bien', 0.03), ('taux_criminalite', 0.04)]:
    idx = np.random.choice(n, int(n * pct), replace=False)
    df.loc[idx, col] = np.nan

# Introduire quelques outliers
df.loc[np.random.choice(n, 10, replace=False), 'prix'] *= 2.5

print(f"\nDataset housing : {df.shape[0]} biens × {df.shape[1]} colonnes")
print(f"\nVALEURS MANQUANTES :")
nan_info = df.isnull().sum()[df.isnull().sum() > 0]
print(nan_info)
print(f"Total NaN : {df.isnull().sum().sum()}")

print(f"\nDISTRIBUTION DU PRIX (target) :")
print(df['prix'].describe().round(0))
print(f"Skewness : {df['prix'].skew():.3f}")

print(f"\nDISTRIBUTION DES VARIABLES CATÉGORIELLES :")
for col in ['quartier', 'type_bien', 'etat_bien', 'chauffage']:
    print(f"\n  {col} :")
    print(df[col].value_counts().to_string())


# ============================================================
# ÉTAPE 2 : FEATURE ENGINEERING
# ============================================================
# ÉTAPES :
#   1. Créer prix_surface = prix / surface (ratio clé)
#      → non, c'est la target, on ne l'utilise pas avant le split
#   2. surface_par_chambre = surface_m2 / nb_chambres
#   3. age_categorie : neuf(0-5), recent(6-20), ancien(21-50), vieux(50+)
#   4. Supprimer les outliers extrêmes (prix > Q1 - 3*IQR)
#   5. Log-transform si distribution très asymétrique
# ============================================================

print("\n" + "=" * 65)
print("ÉTAPE 2 : FEATURE ENGINEERING")
print("=" * 65)

# Copie du dataset pour ne pas modifier l'original
df_fe = df.copy()

# Feature 1 : surface par chambre (densité)
df_fe['surface_par_chambre'] = df_fe['surface_m2'] / df_fe['nb_chambres']
print(f"\n✅ surface_par_chambre créée")

# Feature 2 : ratio terrain / surface bâtie
df_fe['ratio_terrain'] = df_fe['surface_terrain'] / (df_fe['surface_m2'] + 1)
print(f"✅ ratio_terrain créée")

# Feature 3 : score combiné qualité (école - criminalité)
df_fe['score_qualite_vie'] = df_fe['score_ecole'] - df_fe['taux_criminalite'] * 0.3
print(f"✅ score_qualite_vie créée")

# Feature 4 : bien récent (booléen)
df_fe['bien_recent'] = (df_fe['age_construction'] <= 10).astype(int)
print(f"✅ bien_recent créée")

# Suppression des outliers extrêmes (prix > 3 * médiane)
mediane_prix = df_fe['prix'].median()
seuil_outlier = mediane_prix * 3.5
n_avant = len(df_fe)
df_fe = df_fe[df_fe['prix'] < seuil_outlier]
print(f"\n✅ Outliers supprimés : {n_avant - len(df_fe)} biens retirés "
      f"(prix > {seuil_outlier:,.0f}€)")
print(f"   Dataset après nettoyage : {len(df_fe)} biens")

# Vérification corrélations avec la target
num_cols_fe = df_fe.select_dtypes(include=[np.number]).columns.drop('prix').tolist()
corr_target = df_fe[num_cols_fe + ['prix']].corr()['prix'].drop('prix')
corr_sorted = corr_target.abs().sort_values(ascending=False)
print(f"\nTOP 8 CORRÉLATIONS AVEC LE PRIX :")
print(corr_sorted.head(8).round(3).to_string())


# ============================================================
# ÉTAPE 3 : PREPROCESSING PIPELINE
# ============================================================
# ÉTAPES :
#   1. Séparer X (features) et y (target)
#   2. Train/Test split 80/20 avec random_state=42
#   3. Définir les colonnes numériques et catégorielles
#   4. ColumnTransformer :
#      num → SimpleImputer(median) + StandardScaler
#      cat → SimpleImputer(most_frequent) + OneHotEncoder
# ============================================================

print("\n" + "=" * 65)
print("ÉTAPE 3 : PREPROCESSING PIPELINE")
print("=" * 65)

# Séparation features / target
X = df_fe.drop('prix', axis=1)
y = df_fe['prix']

# Colonnes numériques et catégorielles
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(include=['object']).columns.tolist()

print(f"\nFeatures numériques  ({len(num_cols)}) : {num_cols}")
print(f"Features catégorielles ({len(cat_cols)}) : {cat_cols}")

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTrain : {X_train.shape[0]} biens")
print(f"Test  : {X_test.shape[0]} biens")
print(f"Ratio train/test : {X_train.shape[0]/len(X)*100:.0f}% / {X_test.shape[0]/len(X)*100:.0f}%")

# Définition du preprocesseur
preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler',  StandardScaler())
    ]), num_cols),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ]), cat_cols)
], remainder='drop')

print(f"\n✅ Preprocesseur défini :")
print(f"   num → SimpleImputer(median) + StandardScaler")
print(f"   cat → SimpleImputer(most_frequent) + OneHotEncoder")


# ============================================================
# ÉTAPE 4 : BENCHMARK DES MODÈLES
# ============================================================
# ÉTAPES :
#   1. Tester 5 modèles dans un Pipeline complet
#   2. Calculer R², RMSE, MAE, MAPE pour chaque modèle
#   3. Détecter l'overfitting (écart Train R² vs Test R²)
#   4. Classer les modèles par Test R²
# ============================================================

print("\n" + "=" * 65)
print("ÉTAPE 4 : BENCHMARK DES MODÈLES")
print("=" * 65)

def evaluer(nom, modele, X_tr, X_te, y_tr, y_te):
    pipe = Pipeline([('pre', preprocessor), ('model', modele)])
    pipe.fit(X_tr, y_tr)
    y_pred_tr = pipe.predict(X_tr)
    y_pred_te = pipe.predict(X_te)

    r2_tr   = r2_score(y_tr, y_pred_tr)
    r2_te   = r2_score(y_te, y_pred_te)
    rmse    = np.sqrt(mean_squared_error(y_te, y_pred_te))
    mae     = mean_absolute_error(y_te, y_pred_te)
    mape    = np.mean(np.abs((y_te - y_pred_te) / y_te)) * 100

    statut = "⚠️  Overfitting" if (r2_tr - r2_te) > 0.08 else "✅ OK"
    print(f"\n  {nom}")
    print(f"    Train R²={r2_tr:.4f} | Test R²={r2_te:.4f} | {statut}")
    print(f"    RMSE={rmse:,.0f}€   | MAE={mae:,.0f}€   | MAPE={mape:.2f}%")

    return {'Modele': nom, 'Train R²': r2_tr, 'Test R²': r2_te,
            'RMSE': rmse, 'MAE': mae, 'MAPE': mape, 'pipe': pipe}

modeles = {
    'Régression Linéaire':   LinearRegression(),
    'Ridge (alpha=10)':      Ridge(alpha=10),
    'Lasso (alpha=10)':      Lasso(alpha=10),
    'Random Forest':         RandomForestRegressor(
                                n_estimators=100, max_depth=15,
                                random_state=42, n_jobs=-1),
    'Gradient Boosting':     GradientBoostingRegressor(
                                n_estimators=100, max_depth=4,
                                learning_rate=0.1, random_state=42),
}

resultats = []
for nom, modele in modeles.items():
    res = evaluer(nom, modele, X_train, X_test, y_train, y_test)
    resultats.append(res)

df_res = pd.DataFrame(resultats).sort_values('Test R²', ascending=False)
print(f"\n{'='*65}")
print(f"CLASSEMENT DES MODÈLES (par Test R²) :")
print(df_res[['Modele','Train R²','Test R²','RMSE','MAPE']].to_string(index=False))

meilleur_res  = df_res.iloc[0]
meilleur_pipe = meilleur_res['pipe']
meilleur_nom  = meilleur_res['Modele']
print(f"\n🏆 Meilleur modèle : {meilleur_nom} (R²={meilleur_res['Test R²']:.4f})")


# ============================================================
# ÉTAPE 5 : OPTIMISATION GRIDSEARCHCV
# ============================================================
# ÉTAPES :
#   1. Définir la grille de paramètres pour Gradient Boosting
#      (ou le meilleur modèle détecté)
#   2. GridSearchCV(cv=5, scoring='r2', n_jobs=-1)
#   3. Afficher les meilleurs paramètres et le meilleur score
#   4. Comparer les performances avant/après optimisation
# ============================================================

print("\n" + "=" * 65)
print("ÉTAPE 5 : OPTIMISATION GRIDSEARCHCV")
print("=" * 65)

# Pipeline Gradient Boosting pour l'optimisation
gb_pipe = Pipeline([
    ('pre',   preprocessor),
    ('model', GradientBoostingRegressor(random_state=42))
])

param_grid = {
    'model__n_estimators':  [100, 200],
    'model__max_depth':     [3, 4, 5],
    'model__learning_rate': [0.05, 0.1, 0.2],
}

print(f"\nGrille : {2 * 3 * 3} combinaisons × 5 folds = "
      f"{2 * 3 * 3 * 5} entraînements...")
print("Lancement GridSearchCV...")

gs = GridSearchCV(gb_pipe, param_grid,
                  cv=5, scoring='r2',
                  n_jobs=-1, verbose=0)
gs.fit(X_train, y_train)

best_pipe_gs = gs.best_estimator_
y_pred_gs    = best_pipe_gs.predict(X_test)
r2_gs        = r2_score(y_test, y_pred_gs)
rmse_gs      = np.sqrt(mean_squared_error(y_test, y_pred_gs))
mape_gs      = np.mean(np.abs((y_test - y_pred_gs) / y_test)) * 100

print(f"\nMeilleurs paramètres : {gs.best_params_}")
print(f"Meilleur score CV    : {gs.best_score_:.4f}")
print(f"\nPerformances finales sur le TEST SET :")
print(f"  R²   : {r2_gs:.4f}")
print(f"  RMSE : {rmse_gs:,.0f}€")
print(f"  MAPE : {mape_gs:.2f}%")

# Comparaison avant/après
gb_base_res = df_res[df_res['Modele'] == 'Gradient Boosting'].iloc[0]
print(f"\nComparaison Gradient Boosting :")
print(f"  Avant optimisation → R²={gb_base_res['Test R²']:.4f} | RMSE={gb_base_res['RMSE']:,.0f}€")
print(f"  Après optimisation → R²={r2_gs:.4f} | RMSE={rmse_gs:,.0f}€")
gain_r2   = (r2_gs - gb_base_res['Test R²']) * 100
gain_rmse = gb_base_res['RMSE'] - rmse_gs
print(f"  Gain R² : {gain_r2:+.2f} pts | Gain RMSE : {gain_rmse:+,.0f}€")


# ============================================================
# ÉTAPE 6 : VALIDATION CROISÉE + ÉVALUATION FINALE
# ============================================================
# ÉTAPES :
#   1. cross_val_score sur le meilleur pipeline (5 folds)
#   2. Afficher la stabilité du modèle
#   3. Analyse des erreurs : erreurs par quartier, type de bien
#   4. Identifier les biens les plus mal prédits
# ============================================================

print("\n" + "=" * 65)
print("ÉTAPE 6 : VALIDATION CROISÉE + ÉVALUATION FINALE")
print("=" * 65)

# Validation croisée
cv_scores = cross_val_score(best_pipe_gs, X_train, y_train,
                             cv=5, scoring='r2', n_jobs=-1)
print(f"\nValidation croisée (5 folds) :")
print(f"  Scores R² : {np.round(cv_scores, 4)}")
print(f"  Moyenne   : {cv_scores.mean():.4f}")
print(f"  Écart-type: {cv_scores.std():.4f}")
if cv_scores.std() < 0.02:
    print(f"  ✅ Modèle très stable")
elif cv_scores.std() < 0.05:
    print(f"  ✅ Modèle stable")
else:
    print(f"  ⚠️  Modèle instable")

# Analyse des erreurs par segment
X_test_reset  = X_test.reset_index(drop=True)
y_test_reset  = y_test.reset_index(drop=True)
y_pred_final  = best_pipe_gs.predict(X_test)
erreurs_abs   = np.abs(y_test_reset - y_pred_final)
erreurs_pct   = erreurs_abs / y_test_reset * 100

df_eval = pd.DataFrame({
    'prix_reel':   y_test_reset,
    'prix_predit': y_pred_final,
    'erreur_abs':  erreurs_abs,
    'erreur_pct':  erreurs_pct,
    'quartier':    X_test_reset['quartier'].values,
    'type_bien':   X_test_reset['type_bien'].values,
    'etat_bien':   X_test_reset['etat_bien'].values,
})

print(f"\nERREUR MOYENNE PAR QUARTIER :")
err_quartier = df_eval.groupby('quartier')['erreur_pct'].mean().sort_values()
print(err_quartier.round(2).to_string())

print(f"\nERREUR MOYENNE PAR TYPE DE BIEN :")
err_type = df_eval.groupby('type_bien')['erreur_pct'].mean().sort_values()
print(err_type.round(2).to_string())

print(f"\nERREUR MOYENNE PAR ÉTAT DU BIEN :")
err_etat = df_eval.groupby('etat_bien')['erreur_pct'].mean().sort_values()
print(err_etat.round(2).to_string())

# Top 5 pires prédictions
print(f"\nTOP 5 PIRES PRÉDICTIONS :")
worst = df_eval.nlargest(5, 'erreur_pct')[
    ['prix_reel', 'prix_predit', 'erreur_abs', 'erreur_pct', 'type_bien']
].round(0)
print(worst.to_string(index=False))


# ============================================================
# ÉTAPE 7 : VISUALISATIONS + RAPPORT FINAL
# ============================================================
# ÉTAPES :
#   1. Dashboard 3×2 : EDA + Résultats modèles
#   2. Benchmark barplot des modèles
#   3. Scatter prédictions vs réalité
#   4. Distribution des erreurs
#   5. Feature importance
#   6. Rapport texte final
# ============================================================

print("\n" + "=" * 65)
print("ÉTAPE 7 : VISUALISATIONS")
print("=" * 65)

# Feature importance du meilleur modèle
gb_model  = best_pipe_gs.named_steps['model']
cat_trans = best_pipe_gs.named_steps['pre'].named_transformers_['cat']
if hasattr(cat_trans, 'named_steps'):
    ohe = cat_trans.named_steps['encoder']
else:
    ohe = cat_trans
ohe_features = ohe.get_feature_names_out(cat_cols).tolist()
all_features = num_cols + ohe_features
feat_imp = pd.DataFrame({
    'Feature':    all_features,
    'Importance': gb_model.feature_importances_
}).sort_values('Importance', ascending=False).head(12)

# ── Graphique 1 : Dashboard final 3×2 ──────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# [0,0] Distribution du prix
axes[0, 0].hist(df_fe['prix'], bins=40, color='#2E75B6',
                edgecolor='black', alpha=0.8)
axes[0, 0].axvline(df_fe['prix'].mean(),   color='red',
                   linestyle='--', lw=2, label=f"Moy: {df_fe['prix'].mean():,.0f}€")
axes[0, 0].axvline(df_fe['prix'].median(), color='orange',
                   linestyle='--', lw=2, label=f"Med: {df_fe['prix'].median():,.0f}€")
axes[0, 0].set_title('Distribution des prix', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Prix (€)')
axes[0, 0].set_ylabel('Fréquence')
axes[0, 0].legend(fontsize=9)
axes[0, 0].grid(alpha=0.3)

# [0,1] Scatter Surface vs Prix
sc = axes[0, 1].scatter(df_fe['surface_m2'], df_fe['prix'],
                         c=df_fe['nb_chambres'], cmap='viridis',
                         alpha=0.4, s=15)
plt.colorbar(sc, ax=axes[0, 1]).set_label('Nb chambres', fontsize=9)
axes[0, 1].set_title('Prix vs Surface (couleur = nb chambres)',
                      fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Surface (m²)')
axes[0, 1].set_ylabel('Prix (€)')
axes[0, 1].grid(alpha=0.3)

# [0,2] Benchmark modèles
modeles_labels = df_res['Modele'].str.replace(' ', '\n')
bars = axes[0, 2].bar(modeles_labels, df_res['Test R²'],
                       color=['#C62828' if r < 0.85 else '#2E7D32'
                              for r in df_res['Test R²']],
                       edgecolor='black', alpha=0.85)
for bar, val in zip(bars, df_res['Test R²']):
    axes[0, 2].text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.002,
                    f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')
axes[0, 2].set_title('Benchmark modèles (Test R²)',
                      fontsize=12, fontweight='bold')
axes[0, 2].set_ylabel('R²')
axes[0, 2].set_ylim(0.7, 1.0)
axes[0, 2].grid(axis='y', alpha=0.3)
axes[0, 2].tick_params(axis='x', labelsize=8)

# [1,0] Prédictions vs Réalité
axes[1, 0].scatter(y_test_reset, y_pred_final,
                   alpha=0.5, s=15, color='#1F4E79')
lim = [min(y_test_reset.min(), y_pred_final.min()),
       max(y_test_reset.max(), y_pred_final.max())]
axes[1, 0].plot(lim, lim, 'r--', lw=2, label='Prédiction parfaite')
axes[1, 0].set_title(f'Prédictions vs Réalité\nR²={r2_gs:.4f}',
                      fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Prix réel (€)')
axes[1, 0].set_ylabel('Prix prédit (€)')
axes[1, 0].legend(fontsize=9)
axes[1, 0].grid(alpha=0.3)

# [1,1] Distribution des erreurs
erreurs_centered = y_pred_final - y_test_reset
axes[1, 1].hist(erreurs_centered, bins=40,
                color='#E91E63', edgecolor='black', alpha=0.8)
axes[1, 1].axvline(0, color='black', lw=2, linestyle='--',
                   label='Erreur = 0')
axes[1, 1].axvline(erreurs_centered.mean(), color='red', lw=2,
                   linestyle='-', label=f'Biais: {erreurs_centered.mean():,.0f}€')
axes[1, 1].set_title('Distribution des erreurs de prédiction',
                      fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Erreur (€)')
axes[1, 1].set_ylabel('Fréquence')
axes[1, 1].legend(fontsize=9)
axes[1, 1].grid(alpha=0.3)

# [1,2] Feature importance
axes[1, 2].barh(feat_imp['Feature'][::-1],
                feat_imp['Importance'][::-1],
                color='#2E7D32', edgecolor='black', alpha=0.8)
axes[1, 2].set_title('Top 12 Features (Importance)',
                      fontsize=12, fontweight='bold')
axes[1, 2].set_xlabel('Importance')
axes[1, 2].grid(axis='x', alpha=0.3)
axes[1, 2].tick_params(axis='y', labelsize=9)

fig.suptitle('PROJET FINAL M1PYML — Dashboard Housing Price Prediction',
             fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('projet_final_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  ✅ Sauvegardé : projet_final_dashboard.png")


# ── Graphique 2 : Erreurs par segment ──────────────────────
fig2, axes2 = plt.subplots(1, 3, figsize=(16, 6))

# Erreur par quartier
err_q = df_eval.groupby('quartier')['erreur_pct'].mean().sort_values()
axes2[0].barh(err_q.index, err_q.values, color='#2E75B6',
              edgecolor='black', alpha=0.8)
axes2[0].set_title('Erreur % moyenne par quartier',
                    fontsize=12, fontweight='bold')
axes2[0].set_xlabel('Erreur (%)')
axes2[0].grid(axis='x', alpha=0.3)

# Erreur par type de bien
err_t = df_eval.groupby('type_bien')['erreur_pct'].mean().sort_values()
axes2[1].barh(err_t.index, err_t.values, color='#E91E63',
              edgecolor='black', alpha=0.8)
axes2[1].set_title('Erreur % moyenne par type de bien',
                    fontsize=12, fontweight='bold')
axes2[1].set_xlabel('Erreur (%)')
axes2[1].grid(axis='x', alpha=0.3)

# Erreur par état du bien
err_e = df_eval.groupby('etat_bien')['erreur_pct'].mean().sort_values()
axes2[2].barh(err_e.index, err_e.values, color='#2E7D32',
              edgecolor='black', alpha=0.8)
axes2[2].set_title("Erreur % moyenne par état du bien",
                    fontsize=12, fontweight='bold')
axes2[2].set_xlabel('Erreur (%)')
axes2[2].grid(axis='x', alpha=0.3)

fig2.suptitle("Analyse des erreurs par segment",
              fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('projet_final_erreurs.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Sauvegardé : projet_final_erreurs.png")


# ============================================================
# RAPPORT FINAL
# ============================================================

print("\n\n" + "=" * 65)
print("   RAPPORT FINAL — PROJET M1PYML")
print("=" * 65)

print(f"""
┌─────────────────────────────────────────────────────────────┐
│              HOUSING PRICE PREDICTION — RÉSULTATS           │
└─────────────────────────────────────────────────────────────┘

📊 DONNÉES
  Dataset     : {len(df_fe)} biens immobiliers (après nettoyage)
  Features    : {len(num_cols)} numériques + {len(cat_cols)} catégorielles
                + 4 créées par Feature Engineering
  NaN traités : via Pipeline (imputation automatique)
  Outliers    : {n_avant - len(df_fe)} biens supprimés (prix > 3.5 × médiane)

🔬 BENCHMARK DES MODÈLES
  ┌──────────────────────┬──────────┬──────────┬───────────┐
  │ Modèle               │ Train R² │ Test R²  │ RMSE      │
  ├──────────────────────┼──────────┼──────────┼───────────┤""")

for _, row in df_res.iterrows():
    print(f"  │ {row['Modele']:<20} │ {row['Train R²']:.4f}   │ {row['Test R²']:.4f}   │ {row['RMSE']:>9,.0f}€ │")

print(f"""  └──────────────────────┴──────────┴──────────┴───────────┘

🏆 MODÈLE FINAL : Gradient Boosting (après GridSearchCV)
  Meilleurs paramètres : {gs.best_params_}
  R²   = {r2_gs:.4f}  ({r2_gs*100:.1f}% de la variance expliquée)
  RMSE = {rmse_gs:,.0f}€  (erreur moyenne de prédiction)
  MAPE = {mape_gs:.2f}%  (erreur % moyenne)
  CV 5-fold : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}

📌 TOP 5 FEATURES LES PLUS IMPORTANTES :""")

for i, (_, row) in enumerate(feat_imp.head(5).iterrows(), 1):
    print(f"  {i}. {row['Feature']:<30} → {row['Importance']*100:.1f}%")

print(f"""
💡 INSIGHTS MÉTIER :
  → La surface (m²) est le premier déterminant du prix
  → Un bien neuf vaut en moyenne +60 000€ vs un bien moyen
  → Chaque km supplémentaire du centre coûte ~7 000€
  → Le quartier Centre affiche les meilleures performances
  → Le modèle prédit avec une erreur < {mape_gs:.1f}% en moyenne

📁 FICHIERS GÉNÉRÉS :
  projet_final_dashboard.png   → Dashboard complet 3×2
  projet_final_erreurs.png     → Analyse erreurs par segment
""")

print("=" * 65)
print("   RÉCAPITULATIF - 5 JOURS M1PYML")
print("=" * 65)
print("""
  Jour 1 : NumPy        → Arrays, indexing, broadcasting, stats
  Jour 2 : Pandas       → DataFrames, nettoyage, groupby, merge
  Jour 3 : Matplotlib   → Dashboard, EDA, heatmap, scatter
           Seaborn
  Jour 4 : Scikit-learn → Pipeline, régression, classification,
                          GridSearchCV, feature importance
  Jour 5 : Projet Final → Pipeline ML bout en bout complet
                          EDA → FE → Pipeline → Benchmark
                          → GridSearchCV → Évaluation → Rapport

✅ Module M1PYML complété avec succès !
""")