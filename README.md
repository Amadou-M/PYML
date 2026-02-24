# 🤖 M1PYML — Python Machine Learning
> Module de formation intensive 5 jours — Master 1 BigData, Unité 2

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy)
![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3%2B-F7931E?logo=scikit-learn)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-11557c)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📋 Description

Ce dépôt contient l'ensemble des **Travaux Pratiques (TP)** réalisés dans le cadre du module **M1PYML** à l'**École IT**.  
Chaque journée couvre un outil clé de la Data Science / Machine Learning en Python, du traitement des données jusqu'au pipeline ML complet.

---

## 🗂️ Structure du projet

```
M1PYML/
│
├── jour1/
│   └── TP_Jour1_NumPy_Complet.py        # Arrays météo + analyse financière
│
├── jour2/
│   └── TP_Jour2_Pandas_Complet.py       # Exploration clients + e-commerce
│
├── jour3/
│   └── TP_Jour3_Visualisation_Complet.py # Dashboard financier + EDA immobilier
│
├── jour4/
│   └── TP_Jour4_Sklearn_Complet.py      # Régression + Classification churn
│
├── jour5/
│   └── TP_Jour5_Projet_Final.py         # Pipeline ML complet housing price
│
└── README.md
```

---

## 📅 Programme des 5 jours

### Jour 1 — NumPy : Calcul Scientifique
| TP | Sujet | Concepts |
|---|---|---|
| Matin | Analyse données météo (24h) | Arrays, indexing, slicing, masques booléens |
| Après-midi | Analyse matricielle financière (5 actions × 4 jours) | Matrices 2D, broadcasting, corrélation |

**Résultats clés :**
- Température max à 13h (indice chaleur = 24.36)
- Corrélation Apple/Microsoft = 0.9778
- Portefeuille : +0.15€ sur 50€ investis

---

### Jour 2 — Pandas : Manipulation de Données
| TP | Sujet | Concepts |
|---|---|---|
| Matin | Exploration dataset clients SaaS (10 clients) | DataFrame, NaN, fillna, groupby, pivot_table |
| Après-midi | Analyse e-commerce (3 tables fusionnées) | merge, agg, sort_values, datetime |

**Résultats clés :**
- 6 NaN traités → 0 valeur manquante
- Paris = ville la plus rentable (1989.53€)
- Premium génère 8.7× plus de revenus que Basic
- Produit star : Laptop Pro (1999.98€ de CA)

---

### Jour 3 — Matplotlib & Seaborn : Visualisation
| TP | Sujet | Concepts |
|---|---|---|
| Matin | Dashboard financier boursier | plot, bar, scatter, subplots(2×2), polyfit |
| Après-midi | EDA dataset immobilier (500 biens) | heatmap, histplot, violinplot, boxplot, barplot |

**Fichiers générés :** 9 graphiques PNG (dashboards, heatmaps, distributions)

**Résultats clés :**
- Surface = feature n°1 (r = 0.838 avec le prix)
- 7 outliers détectés via méthode IQR
- Quartier Sud = le plus cher

---

### Jour 4 — Scikit-learn : Machine Learning
| TP | Sujet | Concepts |
|---|---|---|
| Matin | Prédiction prix immobiliers (1000 biens) | Pipeline, ColumnTransformer, Ridge, RMSE, R² |
| Après-midi | Prédiction churn télécom (2000 clients) | Classification, F1-score, GridSearchCV, CV |

**Résultats clés :**
- Meilleur modèle régression : **Ridge (R²=0.901, RMSE=33 267€)**
- Meilleur modèle classification : **Decision Tree (F1=0.567)**
- GridSearchCV → F1 = 0.606 après optimisation
- Top feature churn : `nb_reclamations` (27.6%)

---

### Jour 5 — Projet Final : Pipeline ML Complet
**Objectif :** Prédire les prix immobiliers de bout en bout (style compétition Kaggle)

**Pipeline complet :**
```
Données brutes
    ↓ EDA (exploration + statistiques)
    ↓ Feature Engineering (4 nouvelles features)
    ↓ Preprocessing Pipeline (imputation + scaling + encoding)
    ↓ Benchmark 5 modèles
    ↓ GridSearchCV (optimisation hyperparamètres)
    ↓ Évaluation finale + Validation croisée
    ↓ Rapport + Visualisations
```

**Résultats finaux :**
| Modèle | Test R² | RMSE |
|---|---|---|
| **Lasso** | **0.768** | **78 680€** |
| Régression Linéaire | 0.768 | 78 684€ |
| Ridge | 0.768 | 78 754€ |
| Gradient Boosting | 0.710 | 87 887€ |
| Random Forest | 0.665 | 94 540€ |

**Top 5 features :**
1. `surface_m2` → 66.2%
2. `distance_centre_km` → 7.0%
3. `nb_chambres` → 4.5%
4. `type_bien_Villa` → 3.4%
5. `score_qualite_vie` → 3.3%

---

## 🛠️ Installation

```bash
# Cloner le dépôt
git clone https://github.com/VOTRE_USERNAME/m1pyml-housing-prediction.git
cd m1pyml-housing-prediction

# Installer les dépendances
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

## 🚀 Utilisation

```bash
# Jour 1 - NumPy
python jour1/TP_Jour1_NumPy_Complet.py

# Jour 2 - Pandas
python jour2/TP_Jour2_Pandas_Complet.py

# Jour 3 - Visualisation
python jour3/TP_Jour3_Visualisation_Complet.py

# Jour 4 - Scikit-learn
python jour4/TP_Jour4_Sklearn_Complet.py

# Jour 5 - Projet Final
python jour5/TP_Jour5_Projet_Final.py
```

---

## 📦 Dépendances

| Bibliothèque | Version | Usage |
|---|---|---|
| `numpy` | ≥ 1.24 | Calcul scientifique, arrays |
| `pandas` | ≥ 2.0 | Manipulation de données |
| `matplotlib` | ≥ 3.7 | Visualisation |
| `seaborn` | ≥ 0.12 | Visualisation statistique |
| `scikit-learn` | ≥ 1.3 | Machine Learning |

---

## 💡 Concepts clés abordés

- **NumPy** : broadcasting, vectorisation, masques booléens, algèbre linéaire
- **Pandas** : nettoyage de données, groupby, merge, pivot_table, datetime
- **Matplotlib/Seaborn** : dashboards, EDA, heatmaps, distributions
- **Scikit-learn** : Pipeline, ColumnTransformer, GridSearchCV, cross-validation
- **ML** : régression, classification, feature engineering, évaluation de modèles

---

## 📊 Métriques utilisées

| Tâche | Métrique principale | Pourquoi |
|---|---|---|
| Régression | R² + RMSE | R² = variance expliquée, RMSE = erreur en € |
| Classification | F1-Score | Équilibre Precision/Recall pour le churn |
| Validation | Cross-validation 5-fold | Robustesse du modèle |

---

## ⚠️ Pièges à retenir

```python
# ❌ Ne jamais nommer son fichier comme une bibliothèque
numpy.py / pandas.py / sklearn.py  → INTERDIT

# ❌ Data leakage : fit sur tout le dataset
scaler.fit_transform(X)  → FAUX

# ✅ Fit uniquement sur le train set
scaler.fit_transform(X_train)
scaler.transform(X_test)  → CORRECT

# ❌ Accuracy trompeuse sur classes déséquilibrées
# ✅ Utiliser F1-score pour le churn

# ❌ Slicing inclusif
temperatures[6:18]  # exclut 18h

# ✅ Correct
temperatures[6:19]  # inclut 18h
```

---

## 👤 Auteur

**Amadou MAIGA**  
Master 1 BigData — École IT  
Promotion 2025-2026

---

## 📄 Licence

Ce projet est sous licence MIT — voir le fichier [LICENSE](LICENSE) pour les détails.