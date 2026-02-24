import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (mean_squared_error, r2_score, mean_absolute_error,
                              accuracy_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay, f1_score)

# ============================================================
#       M1PYML - JOUR 4 - TP COMPLET SCIKIT-LEARN
#   TP1 Matin     : Prédiction de Prix Immobiliers (Régression)
#   TP2 Après-midi: Prédiction du Churn Client (Classification)
# ============================================================


# ============================================================
#     TP1 MATIN - PRÉDICTION DE PRIX IMMOBILIERS
# ============================================================
# Contexte : Agence immobilière qui veut automatiser
# l'estimation de prix de vente des biens.
# Objectif : prédire le prix à partir des caractéristiques.
# ============================================================

print("=" * 60)
print("   TP1 MATIN - Prédiction Prix Immobiliers (Régression)")
print("=" * 60)

# ----------------------------------------------------------
# GÉNÉRATION DU DATASET (simulation housing_data.csv)
# ----------------------------------------------------------
np.random.seed(42)
n = 1000

df_housing = pd.DataFrame({
    'surface':      np.random.normal(120, 40, n).clip(20, 300),
    'chambres':     np.random.randint(1, 7, n),
    'age':          np.random.randint(0, 100, n),
    'distance_centre': np.random.exponential(5, n).clip(0, 30),
    'quartier':     np.random.choice(['Centre', 'Nord', 'Sud', 'Est', 'Ouest'], n),
    'type_bien':    np.random.choice(['Appartement', 'Maison'], n, p=[0.6, 0.4]),
    'etage':        np.random.randint(0, 15, n),
    'parking':      np.random.choice([0, 1], n, p=[0.4, 0.6]),
    'ascenseur':    np.random.choice([0, 1], n, p=[0.5, 0.5]),
})

# Prix réaliste corrélé aux features
df_housing['prix'] = (
    df_housing['surface']          * 2500
    + df_housing['chambres']       * 15000
    - df_housing['age']            * 400
    - df_housing['distance_centre']* 6000
    + df_housing['parking']        * 20000
    + df_housing['ascenseur']      * 15000
    + np.random.normal(0, 30000, n)
).clip(50000, 900000)

# Ajouter quelques NaN réalistes
df_housing.loc[np.random.choice(n, 30, replace=False), 'surface']   = np.nan
df_housing.loc[np.random.choice(n, 20, replace=False), 'etage']     = np.nan
df_housing.loc[np.random.choice(n, 15, replace=False), 'quartier']  = np.nan

print(f"\nDataset : {df_housing.shape[0]} biens, {df_housing.shape[1]} colonnes")
print(f"Valeurs manquantes :\n{df_housing.isnull().sum()[df_housing.isnull().sum()>0]}")
print(f"\nDistribution du prix cible :")
print(df_housing['prix'].describe().round(2))


# ============================================================
# ÉTAPE 1 : Exploration initiale
# ============================================================
# ÉTAPES :
#   1. df.info() et df.describe() pour comprendre les données
#   2. Vérifier la distribution de la target (prix)
#   3. Identifier les colonnes numériques et catégorielles
# ============================================================

print("\n" + "-" * 60)
print("ÉTAPE 1 : Exploration initiale")
print("-" * 60)

num_cols = df_housing.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df_housing.select_dtypes(include=['object']).columns.tolist()
num_cols.remove('prix')   # la target n'est pas une feature

print(f"Colonnes numériques  : {num_cols}")
print(f"Colonnes catégorielles: {cat_cols}")
print(f"Skewness du prix     : {df_housing['prix'].skew():.3f}")


# ============================================================
# ÉTAPE 2 : Preprocessing - Traitement des NaN
# ============================================================
# ÉTAPES :
#   1. SimpleImputer(strategy='median') pour colonnes numériques
#      → robuste aux outliers contrairement à la moyenne
#   2. SimpleImputer(strategy='most_frequent') pour catégorielles
#   3. IMPORTANT : fit_transform sur TRAIN seulement
#      transform() seulement sur TEST → évite le data leakage
# ============================================================

print("\n" + "-" * 60)
print("ÉTAPE 2 : Preprocessing")
print("-" * 60)

# Séparation features / target
X = df_housing.drop('prix', axis=1)
y = df_housing['prix']

# ============================================================
# ÉTAPE 3 : Train / Test Split
# ============================================================
# ÉTAPES :
#   1. train_test_split(X, y, test_size=0.2, random_state=42)
#      → 80% train, 20% test
#   2. random_state=42 pour reproductibilité
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train : {X_train.shape[0]} exemples")
print(f"Test  : {X_test.shape[0]} exemples")


# ============================================================
# ÉTAPE 4 : Pipeline de preprocessing
# ============================================================
# ÉTAPES :
#   1. ColumnTransformer pour appliquer différentes
#      transformations selon le type de colonne
#   2. num → SimpleImputer(median) + StandardScaler
#   3. cat → SimpleImputer(most_frequent) + OneHotEncoder
#   4. remainder='drop' pour ignorer les autres colonnes
# ============================================================

print("\n" + "-" * 60)
print("ÉTAPE 4 : Pipeline preprocessing + modèles")
print("-" * 60)

# Preprocesseur
preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler',  StandardScaler())
    ]), num_cols),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ]), cat_cols)
])


# ============================================================
# ÉTAPE 5 : Entraînement et évaluation de la régression
# ============================================================
# ÉTAPES :
#   1. Créer un Pipeline : preprocessor + modèle
#   2. Entraîner avec pipe.fit(X_train, y_train)
#   3. Prédire avec pipe.predict(X_test)
#   4. Calculer RMSE, MAE, R²
#      RMSE = racine de l'erreur quadratique moyenne
#      MAE  = erreur absolue moyenne
#      R²   = proportion de variance expliquée (0 à 1)
#   5. MAPE = erreur % moyenne (métrique business)
# ============================================================

def evaluer_modele(nom, pipe, X_train, X_test, y_train, y_test):
    """Entraîne et évalue un pipeline, retourne les métriques."""
    pipe.fit(X_train, y_train)
    y_pred_train = pipe.predict(X_train)
    y_pred_test  = pipe.predict(X_test)

    train_r2  = r2_score(y_train, y_pred_train)
    test_r2   = r2_score(y_test,  y_pred_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    test_mae  = mean_absolute_error(y_test, y_pred_test)
    mape      = np.mean(np.abs((y_test - y_pred_test) / y_test)) * 100

    print(f"\n  {nom}")
    print(f"    Train R² : {train_r2:.4f}  |  Test R²  : {test_r2:.4f}")
    print(f"    RMSE     : {test_rmse:,.0f}€  |  MAE      : {test_mae:,.0f}€")
    print(f"    MAPE     : {mape:.2f}%")
    if train_r2 - test_r2 > 0.10:
        print(f"    ⚠️  Possible overfitting (écart Train/Test = {train_r2-test_r2:.3f})")
    else:
        print(f"    ✅ Pas d'overfitting détecté")

    return {
        'Modele': nom, 'Train R²': train_r2, 'Test R²': test_r2,
        'RMSE': test_rmse, 'MAE': test_mae, 'MAPE': mape
    }

# Définir les modèles à tester
modeles_reg = {
    'Régression Linéaire': Pipeline([('pre', preprocessor), ('model', LinearRegression())]),
    'Ridge (alpha=1)':     Pipeline([('pre', preprocessor), ('model', Ridge(alpha=1.0))]),
    'Lasso (alpha=1)':     Pipeline([('pre', preprocessor), ('model', Lasso(alpha=1.0))]),
    'Random Forest':       Pipeline([('pre', preprocessor), ('model', RandomForestRegressor(
                                        n_estimators=100, max_depth=15, random_state=42, n_jobs=-1))]),
}

print("\n-- Benchmark des modèles de régression --")
resultats_reg = []
for nom, pipe in modeles_reg.items():
    res = evaluer_modele(nom, pipe, X_train, X_test, y_train, y_test)
    resultats_reg.append(res)

df_resultats = pd.DataFrame(resultats_reg).sort_values('Test R²', ascending=False)
print(f"\n-- Tableau comparatif --")
print(df_resultats[['Modele', 'Train R²', 'Test R²', 'RMSE', 'MAPE']].to_string(index=False))

meilleur_nom  = df_resultats.iloc[0]['Modele']
meilleur_pipe = modeles_reg[meilleur_nom]
print(f"\n🏆 Meilleur modèle : {meilleur_nom}")


# ============================================================
# ÉTAPE 6 : Régression Polynomiale (degré 2 et 3)
# ============================================================
# ÉTAPES :
#   1. Appliquer PolynomialFeatures APRÈS le preprocessing
#   2. Créer les features polynomiales des colonnes numériques
#   3. Comparer avec la régression linéaire simple
#   4. Un R² plus bas en test qu'en degré 1 = overfitting
# ============================================================

print("\n" + "-" * 60)
print("ÉTAPE 6 : Régression Polynomiale")
print("-" * 60)

# Preprocessing uniquement sur les colonnes numériques pour le poly
pre_num_only = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler())
])
X_train_num = df_housing[num_cols].loc[X_train.index]
X_test_num  = df_housing[num_cols].loc[X_test.index]

X_train_num_sc = pre_num_only.fit_transform(X_train_num)
X_test_num_sc  = pre_num_only.transform(X_test_num)

for degre in [2, 3]:
    poly     = PolynomialFeatures(degree=degre, include_bias=False)
    X_tr_p   = poly.fit_transform(X_train_num_sc)
    X_te_p   = poly.transform(X_test_num_sc)
    model_p  = LinearRegression()
    model_p.fit(X_tr_p, y_train)
    y_pred_p = model_p.predict(X_te_p)
    r2_tr    = r2_score(y_train, model_p.predict(X_tr_p))
    r2_te    = r2_score(y_test,  y_pred_p)
    rmse_p   = np.sqrt(mean_squared_error(y_test, y_pred_p))
    print(f"  Degré {degre} : Train R²={r2_tr:.4f} | Test R²={r2_te:.4f} | RMSE={rmse_p:,.0f}€")


# ============================================================
# ÉTAPE 7 : Visualisation prédictions vs réalité
# ============================================================

print("\n" + "-" * 60)
print("ÉTAPE 7 : Visualisation des prédictions")
print("-" * 60)

y_pred_best = meilleur_pipe.predict(X_test)
errors      = y_test - y_pred_best

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Scatter prédictions vs réalité
axes[0].scatter(y_test, y_pred_best, alpha=0.5, s=20, color='#1F4E79')
axes[0].plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()], 'r--', lw=2, label='Prédiction parfaite')
axes[0].set_title(f'Prédictions vs Réalité\n{meilleur_nom}', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Prix réel (€)')
axes[0].set_ylabel('Prix prédit (€)')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Distribution des erreurs
axes[1].hist(errors, bins=40, color='#2E75B6', edgecolor='black', alpha=0.8)
axes[1].axvline(0, color='red', linestyle='--', lw=2, label='Erreur nulle')
axes[1].set_title('Distribution des erreurs', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Erreur (€)')
axes[1].set_ylabel('Fréquence')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('tp1_regression_resultats.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Sauvegardé : tp1_regression_resultats.png")


# ============================================================
#    TP2 APRÈS-MIDI - PRÉDICTION DU CHURN CLIENT
# ============================================================
# Contexte : Opérateur télécom qui perd 20% de clients/an.
# Objectif : prédire quels clients vont partir (churn=1)
# pour cibler les offres de rétention.
# ============================================================

print("\n\n" + "=" * 60)
print("   TP2 APRÈS-MIDI - Prédiction Churn Client (Classification)")
print("=" * 60)

# ----------------------------------------------------------
# GÉNÉRATION DU DATASET CHURN (simulation telecom_churn.csv)
# ----------------------------------------------------------
np.random.seed(42)
n = 2000

df_churn = pd.DataFrame({
    'duree_contrat_mois':  np.random.randint(1, 72, n),
    'montant_facture':     np.random.normal(65, 30, n).clip(10, 200),
    'nb_appels_service':   np.random.randint(0, 15, n),
    'nb_reclamations':     np.random.randint(0, 8, n),
    'type_contrat':        np.random.choice(['Mensuel', 'Annuel', 'Biennal'], n, p=[0.5, 0.3, 0.2]),
    'service_internet':    np.random.choice(['Fibre', 'ADSL', 'Non'], n, p=[0.5, 0.3, 0.2]),
    'paiement_auto':       np.random.choice([0, 1], n, p=[0.4, 0.6]),
    'age_client':          np.random.randint(18, 75, n),
    'nb_services':         np.random.randint(1, 6, n),
})

# Churn réaliste (corrélé aux features)
prob_churn = (
    0.3
    + (df_churn['nb_appels_service'] > 5).astype(float)   * 0.2
    + (df_churn['nb_reclamations']   > 3).astype(float)   * 0.25
    + (df_churn['type_contrat'] == 'Mensuel').astype(float) * 0.15
    - (df_churn['duree_contrat_mois'] > 24).astype(float)  * 0.15
    - (df_churn['paiement_auto'] == 1).astype(float)       * 0.1
).clip(0.05, 0.95)

df_churn['churn'] = (np.random.rand(n) < prob_churn).astype(int)

print(f"\nDataset : {df_churn.shape[0]} clients")
print(f"Distribution churn :")
print(df_churn['churn'].value_counts())
print(f"Taux de churn : {df_churn['churn'].mean()*100:.1f}%")


# ============================================================
# ÉTAPE 1 : Exploration et équilibre des classes
# ============================================================
# ÉTAPES :
#   1. y.value_counts() → vérifier l'équilibre des classes
#   2. Si déséquilibre fort → utiliser class_weight='balanced'
#   3. Identifier features numériques et catégorielles
# ============================================================

print("\n" + "-" * 60)
print("ÉTAPE 1 : Exploration - Équilibre des classes")
print("-" * 60)

taux_churn = df_churn['churn'].mean()
print(f"Churn = 1 : {(df_churn['churn']==1).sum()} clients ({taux_churn*100:.1f}%)")
print(f"Churn = 0 : {(df_churn['churn']==0).sum()} clients ({(1-taux_churn)*100:.1f}%)")

if taux_churn < 0.3 or taux_churn > 0.7:
    print("⚠️  Classes déséquilibrées → utiliser class_weight='balanced'")
else:
    print("✅ Classes relativement équilibrées")

num_cols_c = ['duree_contrat_mois', 'montant_facture', 'nb_appels_service',
              'nb_reclamations', 'age_client', 'nb_services', 'paiement_auto']
cat_cols_c = ['type_contrat', 'service_internet']


# ============================================================
# ÉTAPE 2 : Train / Test Split stratifié
# ============================================================
# ÉTAPES :
#   1. stratify=y → garde la même proportion de churn
#      dans train et test (essentiel pour classes déséquilibrées)
#   2. random_state=42 pour reproductibilité
# ============================================================

print("\n" + "-" * 60)
print("ÉTAPE 2 : Train/Test Split stratifié")
print("-" * 60)

X_c = df_churn.drop('churn', axis=1)
y_c = df_churn['churn']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_c, y_c, test_size=0.2, random_state=42, stratify=y_c
)
print(f"Train : {X_train_c.shape[0]} clients "
      f"(churn={y_train_c.mean()*100:.1f}%)")
print(f"Test  : {X_test_c.shape[0]} clients "
      f"(churn={y_test_c.mean()*100:.1f}%)")
print("✅ Stratification : même proportion de churn dans train et test")


# ============================================================
# ÉTAPE 3 : Pipeline preprocessing classification
# ============================================================

preprocessor_c = ColumnTransformer(transformers=[
    ('num', StandardScaler(), num_cols_c),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols_c)
])


# ============================================================
# ÉTAPE 4 : Entraînement des modèles de classification
# ============================================================
# ÉTAPES :
#   1. Logistic Regression → baseline rapide et interprétable
#   2. Decision Tree       → arbre de décision visualisable
#   3. Random Forest       → ensemble robuste (meilleure baseline)
#   4. Évaluer avec : accuracy, precision, recall, f1-score
#   5. Pour le churn : le RECALL est critique
#      → on veut détecter MAX de clients qui vont partir
#      Un faux négatif (client qui part non détecté) coûte plus cher
#      qu'un faux positif (client qui reste ciblé par erreur)
# ============================================================

print("\n" + "-" * 60)
print("ÉTAPE 4 : Benchmark des modèles de classification")
print("-" * 60)

def evaluer_classification(nom, pipe, X_train, X_test, y_train, y_test):
    """Entraîne et évalue un pipeline de classification."""
    pipe.fit(X_train, y_train)
    y_pred      = pipe.predict(X_test)
    y_pred_train= pipe.predict(X_train)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc  = accuracy_score(y_test,  y_pred)
    f1        = f1_score(y_test, y_pred)
    from sklearn.metrics import recall_score, precision_score
    recall    = recall_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)

    print(f"\n  {nom}")
    print(f"    Train Acc : {train_acc:.4f}  |  Test Acc  : {test_acc:.4f}")
    print(f"    Precision : {precision:.4f}  |  Recall    : {recall:.4f}")
    print(f"    F1-Score  : {f1:.4f}")
    if train_acc - test_acc > 0.05:
        print(f"    ⚠️  Possible overfitting")
    else:
        print(f"    ✅ Pas d'overfitting")

    return {
        'Modele': nom, 'Train Acc': train_acc, 'Test Acc': test_acc,
        'Precision': precision, 'Recall': recall, 'F1': f1
    }, pipe

modeles_clf = {
    'Logistic Regression': Pipeline([
        ('pre',   preprocessor_c),
        ('model', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
    ]),
    'Decision Tree': Pipeline([
        ('pre',   preprocessor_c),
        ('model', DecisionTreeClassifier(max_depth=5, random_state=42, class_weight='balanced'))
    ]),
    'Random Forest': Pipeline([
        ('pre',   preprocessor_c),
        ('model', RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42,
            class_weight='balanced', n_jobs=-1))
    ]),
}

resultats_clf  = []
pipes_entraines = {}
for nom, pipe in modeles_clf.items():
    res, pipe_entraine = evaluer_classification(
        nom, pipe, X_train_c, X_test_c, y_train_c, y_test_c
    )
    resultats_clf.append(res)
    pipes_entraines[nom] = pipe_entraine

df_res_clf = pd.DataFrame(resultats_clf).sort_values('F1', ascending=False)
print(f"\n-- Tableau comparatif --")
print(df_res_clf[['Modele', 'Test Acc', 'Precision', 'Recall', 'F1']].to_string(index=False))

meilleur_clf_nom  = df_res_clf.iloc[0]['Modele']
meilleur_clf_pipe = pipes_entraines[meilleur_clf_nom]
print(f"\n🏆 Meilleur modèle : {meilleur_clf_nom}")


# ============================================================
# ÉTAPE 5 : Rapport de classification + Matrice de confusion
# ============================================================
# ÉTAPES :
#   1. classification_report() → tableau complet precision/recall/f1
#      par classe
#   2. confusion_matrix() → visualiser les vrais/faux positifs/négatifs
#      TP = churn prédit ET réel
#      FN = churn réel mais non détecté (le plus coûteux !)
#      FP = non-churn prédit comme churn (offre de rétention inutile)
# ============================================================

print("\n" + "-" * 60)
print("ÉTAPE 5 : Rapport détaillé + Matrice de confusion")
print("-" * 60)

y_pred_final = meilleur_clf_pipe.predict(X_test_c)

print(f"\nRapport de classification ({meilleur_clf_nom}) :")
print(classification_report(y_test_c, y_pred_final,
                             target_names=['Reste (0)', 'Churn (1)']))

cm = confusion_matrix(y_test_c, y_pred_final)
print(f"Matrice de confusion :")
print(f"              Prédit 0    Prédit 1")
print(f"  Réel 0  :    {cm[0,0]:>6}      {cm[0,1]:>6}  (TN / FP)")
print(f"  Réel 1  :    {cm[1,0]:>6}      {cm[1,1]:>6}  (FN / TP)")
print(f"\n  TP (churn bien détecté)    : {cm[1,1]}")
print(f"  FN (churn non détecté ❌)  : {cm[1,0]}  ← le plus coûteux")
print(f"  FP (alerte fausse)         : {cm[0,1]}")
print(f"  TN (non-churn bien prédit) : {cm[0,0]}")

fig_cm, ax_cm = plt.subplots(figsize=(7, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=['Reste', 'Churn'])
disp.plot(cmap='Blues', ax=ax_cm)
ax_cm.set_title(f'Matrice de confusion\n{meilleur_clf_nom}',
                fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('tp2_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  ✅ Sauvegardé : tp2_confusion_matrix.png")


# ============================================================
# ÉTAPE 6 : Validation croisée
# ============================================================
# ÉTAPES :
#   1. cross_val_score(model, X, y, cv=5, scoring='f1')
#      → divise les données en 5 folds
#      → entraîne sur 4, évalue sur 1, répète 5 fois
#   2. scores.mean() → performance moyenne
#   3. scores.std()  → stabilité du modèle
#      Un std faible (<0.05) = modèle stable et fiable
# ============================================================

print("\n" + "-" * 60)
print("ÉTAPE 6 : Validation croisée (5 folds)")
print("-" * 60)

cv_scores = cross_val_score(
    meilleur_clf_pipe, X_train_c, y_train_c,
    cv=5, scoring='f1', n_jobs=-1
)
print(f"\nScores F1 par fold : {np.round(cv_scores, 4)}")
print(f"Moyenne            : {cv_scores.mean():.4f}")
print(f"Écart-type         : {cv_scores.std():.4f}")
if cv_scores.std() < 0.05:
    print("✅ Modèle stable : faible variance entre les folds")
else:
    print("⚠️  Modèle instable : forte variance entre les folds")


# ============================================================
# ÉTAPE 7 : GridSearchCV - Optimisation des hyperparamètres
# ============================================================
# ÉTAPES :
#   1. Définir une grille de paramètres à tester
#      Notation : 'nom_etape__parametre' pour les pipelines
#   2. GridSearchCV teste toutes les combinaisons en CV
#   3. grid_search.best_params_ → meilleurs hyperparamètres
#   4. grid_search.best_estimator_ → meilleur modèle prêt à l'emploi
# ============================================================

print("\n" + "-" * 60)
print("ÉTAPE 7 : GridSearchCV - Tuning des hyperparamètres")
print("-" * 60)

# Grille de paramètres pour Random Forest
param_grid = {
    'model__n_estimators': [50, 100, 200],
    'model__max_depth':    [5, 10, 15],
    'model__min_samples_split': [2, 5]
}

rf_pipe = Pipeline([
    ('pre',   preprocessor_c),
    ('model', RandomForestClassifier(
        class_weight='balanced', random_state=42, n_jobs=-1))
])

print("Lancement GridSearchCV (3 paramètres × 3/3/2 valeurs = 18 combinaisons × 5 folds)...")
grid_search = GridSearchCV(
    rf_pipe, param_grid,
    cv=5, scoring='f1',
    n_jobs=-1, verbose=0
)
grid_search.fit(X_train_c, y_train_c)

print(f"\nMeilleurs paramètres : {grid_search.best_params_}")
print(f"Meilleur score CV    : {grid_search.best_score_:.4f}")

# Évaluer le meilleur modèle sur le test set
best_model_gs = grid_search.best_estimator_
y_pred_gs     = best_model_gs.predict(X_test_c)
print(f"\nPerformances après optimisation :")
print(f"  Test Accuracy : {accuracy_score(y_test_c, y_pred_gs):.4f}")
print(f"  Test F1-Score : {f1_score(y_test_c, y_pred_gs):.4f}")


# ============================================================
# ÉTAPE 8 : Feature Importance
# ============================================================
# ÉTAPES :
#   1. Récupérer le modèle RF depuis le pipeline avec .named_steps
#   2. Récupérer les noms des features après OneHotEncoding
#   3. Créer un DataFrame trié par importance décroissante
# ============================================================

print("\n" + "-" * 60)
print("ÉTAPE 8 : Feature Importance")
print("-" * 60)

# Récupérer le modèle RF et les noms de features
rf_model     = best_model_gs.named_steps['model']
cat_transformer = best_model_gs.named_steps['pre'].named_transformers_['cat']
# Peut être un Pipeline ou directement un OHE selon la version sklearn
if hasattr(cat_transformer, 'named_steps'):
    ohe = cat_transformer.named_steps['encoder']
else:
    ohe = cat_transformer
ohe_features = ohe.get_feature_names_out(cat_cols_c).tolist()
all_features = num_cols_c + ohe_features

feat_imp = pd.DataFrame({
    'Feature':    all_features,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False).head(10)

print("\nTop 10 features les plus importantes :")
print(feat_imp.to_string(index=False))

fig_fi, ax_fi = plt.subplots(figsize=(10, 6))
ax_fi.barh(feat_imp['Feature'][::-1], feat_imp['Importance'][::-1],
           color='#1F4E79', edgecolor='black', alpha=0.8)
ax_fi.set_title('Top 10 Features — Prédiction Churn', fontsize=14, fontweight='bold')
ax_fi.set_xlabel('Importance', fontsize=12)
ax_fi.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('tp2_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  ✅ Sauvegardé : tp2_feature_importance.png")


# ============================================================
# RÉCAPITULATIF FINAL
# ============================================================

print("\n\n" + "=" * 60)
print("   RÉCAPITULATIF - TP JOUR 4 SCIKIT-LEARN")
print("=" * 60)
print(f"""
TP1 MATIN — Régression Immobilier
  Étape 1 : exploration             → comprendre les données
  Étape 2 : SimpleImputer           → traiter les NaN
  Étape 3 : train_test_split 80/20  → {X_train.shape[0]} train / {X_test.shape[0]} test
  Étape 4 : ColumnTransformer       → preprocessing numérique + catégoriel
  Étape 5 : benchmark 4 modèles     → meilleur = {meilleur_nom}
  Étape 6 : PolynomialFeatures      → attention overfitting degré 3
  Étape 7 : visualisation           → prédictions vs réalité

TP2 APRÈS-MIDI — Classification Churn
  Étape 1 : équilibre classes       → {taux_churn*100:.1f}% de churn
  Étape 2 : stratify=y              → même proportion train/test
  Étape 3 : ColumnTransformer       → scaler + OHE
  Étape 4 : benchmark 3 modèles     → meilleur = {meilleur_clf_nom}
  Étape 5 : confusion matrix        → TP={cm[1,1]}, FN={cm[1,0]} (coûteux!)
  Étape 6 : cross_val_score 5-fold  → moy={cv_scores.mean():.4f} ± {cv_scores.std():.4f}
  Étape 7 : GridSearchCV            → meilleur F1={grid_search.best_score_:.4f}
  Étape 8 : feature importance      → top feature = {feat_imp.iloc[0]['Feature']}

FICHIERS GÉNÉRÉS :
  tp1_regression_resultats.png
  tp2_confusion_matrix.png
  tp2_feature_importance.png

PIÈGES À RETENIR :
  ⚠️  fit_transform() sur TRAIN seulement → transform() sur TEST
  ⚠️  Accuracy trompeuse si classes déséquilibrées → utiliser F1
  ⚠️  Train R² >> Test R² → overfitting (réduire complexité)
  ⚠️  stratify=y obligatoire pour classification déséquilibrée
  ⚠️  Pipeline notation : 'etape__parametre' dans GridSearchCV
  ⚠️  Recall critique pour churn : détecter MAX de vrais positifs
""")

print("✅ TP Jour 4 terminé avec succès !")
