import pandas as pd
import numpy as np

# ============================================================
#           M1PYML - JOUR 2 - TP COMPLET PANDAS
#      TP Matin  : Exploration de Données Clients
#      TP Après-midi : Analyse E-commerce Complète
# ============================================================


# ============================================================
#          TP MATIN - EXPLORATION DE DONNÉES CLIENTS
# ============================================================
# Contexte : Data analyst dans une startup SaaS.
# Vous analysez un fichier clients pour en extraire
# des insights et préparer les données pour l'analyse.
# ============================================================

print("=" * 60)
print("   TP MATIN - Exploration de Données Clients")
print("=" * 60)

# ----------------------------------------------------------
# DONNÉES FOURNIES
# ----------------------------------------------------------
np.random.seed(42)
clients_data = {
    'Client_ID':        ['C001','C002','C003','C004','C005',
                         'C006','C007','C008','C009','C010'],
    'Nom':              ['Alice Martin','Bob Dupont','Charlie Leroy',
                         'David Bernard','Eve Petit','Frank Moreau',
                         'Grace Simon', np.nan,'Iris Blanc','Jack Noir'],
    'Age':              [25, 34, np.nan, 45, 29, 38, 52, 31, np.nan, 41],
    'Ville':            ['Paris','Lyon','Paris','Marseille','Lyon',
                         'Paris', np.nan,'Toulouse','Paris','Lyon'],
    'Abonnement':       ['Premium','Basic','Premium','Basic','Premium',
                         'Basic','Premium','Basic','Premium','Basic'],
    'Montant_Mensuel':  [49.99, 9.99, 49.99, 9.99, 49.99,
                         9.99, np.nan, 9.99, 49.99, 9.99],
    'Anciennete_Mois':  [12, 6, 18, 3, 24, 9, 15, np.nan, 8, 14]
}
df = pd.DataFrame(clients_data)

print("\nDataset chargé :")
print(df.to_string())


# ============================================================
# TÂCHE 1 : Exploration initiale
# ============================================================
# ÉTAPES :
#   1. df.head()        → afficher les 5 premières lignes
#   2. df.info()        → types de colonnes + valeurs non-null
#   3. df.describe()    → statistiques descriptives colonnes numériques
#   4. len(df)          → nombre total de clients
#   5. df.isnull().sum()→ nombre de NaN par colonne
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 1 : Exploration initiale")
print("-" * 60)

# Étape 1 : premières lignes
print("\n-- 5 premières lignes --")
print(df.head())

# Étape 2 : types et valeurs non-null
print("\n-- Informations générales --")
print(df.info())

# Étape 3 : statistiques descriptives
print("\n-- Statistiques descriptives --")
print(df.describe())

# Étape 4 : nombre de clients
print(f"\nNombre total de clients : {len(df)}")

# Étape 5 : valeurs manquantes par colonne
print("\n-- Valeurs manquantes par colonne --")
print(df.isnull().sum())
print(f"Total de NaN dans le dataset : {df.isnull().sum().sum()}")


# ============================================================
# TÂCHE 2 : Nettoyage des données
# ============================================================
# ÉTAPES :
#   1. Remplir les NaN de Age     avec la médiane de Age
#   2. Remplir les NaN de Ville   avec 'Inconnu'
#   3. Remplir les NaN de Montant_Mensuel selon l'abonnement :
#      Basic=9.99, Premium=49.99 → utiliser df.loc[] + condition
#   4. Remplir les NaN de Anciennete_Mois avec la moyenne
#   5. Remplir les NaN de Nom avec 'Inconnu'
#   6. Vérifier qu'il ne reste plus de NaN
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 2 : Nettoyage des données")
print("-" * 60)

# Étape 1 : NaN Age → médiane
age_mediane = df['Age'].median()
df['Age'] = df['Age'].fillna(age_mediane)
print(f"Age médiane utilisée pour imputation : {age_mediane}")

# Étape 2 : NaN Ville → 'Inconnu'
df['Ville'] = df['Ville'].fillna('Inconnu')

# Étape 3 : NaN Montant_Mensuel selon le type d'abonnement
# On utilise df.loc[] avec une condition pour cibler les bonnes lignes
df.loc[(df['Montant_Mensuel'].isnull()) & (df['Abonnement'] == 'Basic'),    'Montant_Mensuel'] = 9.99
df.loc[(df['Montant_Mensuel'].isnull()) & (df['Abonnement'] == 'Premium'),  'Montant_Mensuel'] = 49.99

# Étape 4 : NaN Anciennete_Mois → moyenne
anciennete_moy = df['Anciennete_Mois'].mean()
df['Anciennete_Mois'] = df['Anciennete_Mois'].fillna(anciennete_moy)
print(f"Ancienneté moyenne utilisée pour imputation : {anciennete_moy:.2f}")

# Étape 5 : NaN Nom → 'Inconnu'
df['Nom'] = df['Nom'].fillna('Inconnu')

# Étape 6 : vérification
print("\n-- Valeurs manquantes après nettoyage --")
print(df.isnull().sum())
print(f"\nTotal NaN restants : {df.isnull().sum().sum()}")
print("\nDataFrame nettoyé :")
print(df.to_string())


# ============================================================
# TÂCHE 3 : Sélection et filtrage
# ============================================================
# ÉTAPES :
#   1. df[df['Abonnement'] == 'Premium']          → clients Premium
#   2. df[df['Ville'].isin(['Paris','Lyon'])]      → Paris OU Lyon
#   3. Combiner 2 conditions avec &                → Premium ET ancienneté > 12
#   4. df[df['Age'] < 30]                          → moins de 30 ans
#   5. df.nlargest(3, 'Age')                       → 3 clients les plus âgés
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 3 : Sélection et filtrage")
print("-" * 60)

# Étape 1 : clients Premium uniquement
df_premium = df[df['Abonnement'] == 'Premium']
print(f"\nClients Premium ({len(df_premium)}) :")
print(df_premium[['Nom', 'Ville', 'Abonnement', 'Anciennete_Mois']].to_string())

# Étape 2 : clients de Paris OU Lyon
df_paris_lyon = df[df['Ville'].isin(['Paris', 'Lyon'])]
print(f"\nClients de Paris ou Lyon ({len(df_paris_lyon)}) :")
print(df_paris_lyon[['Nom', 'Ville', 'Abonnement']].to_string())

# Étape 3 : Premium ET ancienneté > 12 mois
df_premium_fidele = df[(df['Abonnement'] == 'Premium') & (df['Anciennete_Mois'] > 12)]
print(f"\nClients Premium avec ancienneté > 12 mois ({len(df_premium_fidele)}) :")
print(df_premium_fidele[['Nom', 'Abonnement', 'Anciennete_Mois']].to_string())

# Étape 4 : clients de moins de 30 ans
df_jeunes = df[df['Age'] < 30]
print(f"\nNombre de clients < 30 ans : {len(df_jeunes)}")

# Étape 5 : 3 clients les plus âgés
top3_ages = df.nlargest(3, 'Age')[['Nom', 'Ville', 'Age']]
print(f"\nTop 3 clients les plus âgés :")
print(top3_ages.to_string())


# ============================================================
# TÂCHE 4 : Colonnes dérivées
# ============================================================
# ÉTAPES :
#   1. Revenue_Total = Montant_Mensuel × Anciennete_Mois
#   2. Categorie_Age avec np.select() :
#      - 'Jeune'  si Age < 30
#      - 'Adulte' si 30 <= Age < 50
#      - 'Senior' si Age >= 50
#   3. Client_Fidele = True si Anciennete_Mois > 12, False sinon
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 4 : Colonnes dérivées")
print("-" * 60)

# Étape 1 : revenu total généré par chaque client
df['Revenue_Total'] = df['Montant_Mensuel'] * df['Anciennete_Mois']
print("\nColonne Revenue_Total créée")

# Étape 2 : catégorie d'âge avec np.select()
conditions  = [df['Age'] < 30, (df['Age'] >= 30) & (df['Age'] < 50), df['Age'] >= 50]
choix       = ['Jeune', 'Adulte', 'Senior']
df['Categorie_Age'] = np.select(conditions, choix, default='Inconnu').astype(str)
print("Colonne Categorie_Age créée")

# Étape 3 : client fidèle si ancienneté > 12 mois
df['Client_Fidele'] = df['Anciennete_Mois'] > 12
print("Colonne Client_Fidele créée")

# Affichage du résultat
print("\nDataFrame avec nouvelles colonnes :")
print(df[['Nom', 'Age', 'Categorie_Age', 'Revenue_Total', 'Client_Fidele']].to_string())


# ============================================================
# TÂCHE 5 : Statistiques par segment
# ============================================================
# ÉTAPES :
#   1. groupby('Abonnement')['Revenue_Total'].mean()
#      → revenu moyen par type d'abonnement
#   2. groupby('Ville')['Age'].mean()
#      → âge moyen par ville
#   3. groupby(['Ville','Abonnement']).size()
#      → comptage clients par ville ET abonnement
#   4. groupby('Ville')['Revenue_Total'].sum().idxmax()
#      → ville qui génère le plus de revenus
#   5. pivot_table()
#      → vue croisée Ville / Abonnement
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 5 : Statistiques par segment")
print("-" * 60)

# Étape 1 : revenu moyen par abonnement
print("\n-- Revenu total moyen par abonnement --")
rev_par_abo = df.groupby('Abonnement')['Revenue_Total'].mean().round(2)
print(rev_par_abo)

# Étape 2 : âge moyen par ville
print("\n-- Âge moyen par ville --")
age_par_ville = df.groupby('Ville')['Age'].mean().round(1)
print(age_par_ville)

# Étape 3 : nombre de clients par ville ET abonnement
print("\n-- Nombre de clients par ville et abonnement --")
nb_clients = df.groupby(['Ville', 'Abonnement']).size()
print(nb_clients)

# Étape 4 : ville la plus rentable
rev_par_ville = df.groupby('Ville')['Revenue_Total'].sum()
ville_top     = rev_par_ville.idxmax()
print(f"\n-- Ville la plus rentable --")
print(rev_par_ville.sort_values(ascending=False))
print(f"\nVille générant le plus de revenus : {ville_top} ({rev_par_ville[ville_top]:.2f}€)")

# Étape 5 : pivot table
print("\n-- Pivot table : Montant mensuel moyen par Ville et Abonnement --")
pivot = df.pivot_table(
    values   = 'Montant_Mensuel',
    index    = 'Ville',
    columns  = 'Abonnement',
    aggfunc  = 'mean'
)
print(pivot)


# ============================================================
#          TP APRÈS-MIDI - ANALYSE E-COMMERCE COMPLÈTE
# ============================================================
# Contexte : Data analyst dans un e-commerce.
# Vous disposez de 3 tables : produits, commandes, clients.
# Objectif : produire une analyse de performance complète.
# ============================================================

print("\n\n" + "=" * 60)
print("   TP APRÈS-MIDI - Analyse E-commerce Complète")
print("=" * 60)

# ----------------------------------------------------------
# DONNÉES FOURNIES
# ----------------------------------------------------------
produits = pd.DataFrame({
    'Produit_ID':    ['P001','P002','P003','P004','P005'],
    'Nom_Produit':   ['Laptop Pro','Souris Gamer','Clavier Mécanique','Écran 27"','Webcam HD'],
    'Categorie':     ['Informatique','Accessoire','Accessoire','Informatique','Accessoire'],
    'Prix_Unitaire': [999.99, 49.99, 129.99, 349.99, 79.99]
})

commandes = pd.DataFrame({
    'Commande_ID': ['CMD001','CMD002','CMD003','CMD004','CMD005','CMD006','CMD007','CMD008'],
    'Client_ID':   ['C001','C002','C001','C003','C002','C004','C001','C003'],
    'Produit_ID':  ['P001','P002','P003','P001','P004','P002','P005','P003'],
    'Quantite':    [1, 2, 1, 1, 1, 3, 2, 1],
    'Date':        pd.to_datetime([
        '2025-01-15','2025-01-16','2025-01-17','2025-01-18',
        '2025-01-19','2025-01-20','2025-01-21','2025-01-22'
    ])
})

clients = pd.DataFrame({
    'Client_ID': ['C001','C002','C003','C004'],
    'Nom':       ['Alice Martin','Bob Dupont','Charlie Leroy','David Bernard'],
    'Ville':     ['Paris','Lyon','Paris','Marseille'],
    'Type':      ['Premium','Basic','Premium','Basic']
})

print("\nTable Produits :")
print(produits.to_string())
print("\nTable Commandes :")
print(commandes.to_string())
print("\nTable Clients :")
print(clients.to_string())


# ============================================================
# TÂCHE 1 : Fusion des tables
# ============================================================
# ÉTAPES :
#   1. Joindre commandes + produits sur 'Produit_ID'
#      → on récupère les infos produit dans chaque commande
#   2. Joindre le résultat + clients sur 'Client_ID'
#      → on récupère les infos client dans chaque commande
#   3. Vérifier qu'il n'y a pas de NaN introduits
#   4. Afficher les 5 premières lignes du DataFrame unifié
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 1 : Fusion des trois tables")
print("-" * 60)

# Étape 1 : commandes + produits (jointure sur Produit_ID)
df1 = pd.merge(commandes, produits, on='Produit_ID', how='inner')
print(f"\nAprès merge commandes + produits : {df1.shape}")

# Étape 2 : résultat + clients (jointure sur Client_ID)
df_final = pd.merge(df1, clients, on='Client_ID', how='inner')
print(f"Après merge + clients           : {df_final.shape}")

# Étape 3 : vérification NaN
print(f"Valeurs manquantes              : {df_final.isnull().sum().sum()}")

# Étape 4 : aperçu
print("\n-- DataFrame unifié (5 premières lignes) --")
cols_affichage = ['Commande_ID','Date','Nom','Ville','Type','Nom_Produit','Categorie','Prix_Unitaire','Quantite']
print(df_final[cols_affichage].to_string())


# ============================================================
# TÂCHE 2 : Colonnes calculées
# ============================================================
# ÉTAPES :
#   1. Montant_Total = Prix_Unitaire × Quantite
#   2. Mois          = df['Date'].dt.month
#   3. Jour_Semaine  = df['Date'].dt.day_name()
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 2 : Colonnes calculées")
print("-" * 60)

# Étape 1 : montant total de chaque commande
df_final['Montant_Total'] = df_final['Prix_Unitaire'] * df_final['Quantite']

# Étape 2 : mois extrait de la date
df_final['Mois'] = df_final['Date'].dt.month

# Étape 3 : jour de la semaine
df_final['Jour_Semaine'] = df_final['Date'].dt.day_name()

print("\n-- DataFrame avec colonnes calculées --")
print(df_final[['Commande_ID','Nom_Produit','Quantite','Prix_Unitaire',
                'Montant_Total','Mois','Jour_Semaine']].to_string())


# ============================================================
# TÂCHE 3 : Analyse par client
# ============================================================
# ÉTAPES :
#   1. groupby('Nom')['Montant_Total'].agg(['sum','count','mean'])
#      → montant total, nb commandes, panier moyen PAR CLIENT
#   2. .idxmax() sur la colonne 'sum' → client le plus rentable
#   3. groupby('Type')['Montant_Total'].mean()
#      → panier moyen Premium vs Basic
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 3 : Analyse par client")
print("-" * 60)

# Étape 1 : agrégations par client
analyse_clients = df_final.groupby('Nom')['Montant_Total'].agg(
    Total_Depense = 'sum',
    Nb_Commandes  = 'count',
    Panier_Moyen  = 'mean'
).round(2)
print("\n-- Récapitulatif par client --")
print(analyse_clients.sort_values('Total_Depense', ascending=False).to_string())

# Étape 2 : client le plus rentable
client_top = analyse_clients['Total_Depense'].idxmax()
print(f"\nClient le plus rentable : {client_top} "
      f"({analyse_clients.loc[client_top,'Total_Depense']:.2f}€)")

# Étape 3 : panier moyen Premium vs Basic
print("\n-- Panier moyen Premium vs Basic --")
panier_type = df_final.groupby('Type')['Montant_Total'].mean().round(2)
print(panier_type)


# ============================================================
# TÂCHE 4 : Analyse par produit
# ============================================================
# ÉTAPES :
#   1. groupby('Nom_Produit').agg({'Montant_Total':'sum','Quantite':'sum'})
#      → CA et quantité vendue PAR PRODUIT
#   2. .sort_values() pour classer par CA décroissant
#   3. groupby('Categorie')['Montant_Total'].sum()
#      → CA PAR CATÉGORIE
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 4 : Analyse par produit")
print("-" * 60)

# Étape 1 : CA et quantité par produit
analyse_produits = df_final.groupby('Nom_Produit').agg(
    CA_Total       = ('Montant_Total', 'sum'),
    Quantite_Total = ('Quantite',      'sum')
).round(2)

# Étape 2 : tri par CA décroissant
analyse_produits = analyse_produits.sort_values('CA_Total', ascending=False)
print("\n-- CA et quantité par produit (classement) --")
print(analyse_produits.to_string())

produit_top_ca  = analyse_produits['CA_Total'].idxmax()
produit_top_qty = analyse_produits['Quantite_Total'].idxmax()
print(f"\nProduit le plus rentable (CA)       : {produit_top_ca}")
print(f"Produit le plus vendu (quantité)    : {produit_top_qty}")

# Étape 3 : CA par catégorie
print("\n-- CA par catégorie --")
ca_categorie = df_final.groupby('Categorie')['Montant_Total'].sum().sort_values(ascending=False)
print(ca_categorie)
print(f"\nCatégorie la plus performante : {ca_categorie.idxmax()} ({ca_categorie.max():.2f}€)")


# ============================================================
# TÂCHE 5 : Analyse géographique
# ============================================================
# ÉTAPES :
#   1. groupby('Ville')['Montant_Total'].sum()  → CA par ville
#   2. groupby('Ville')['Commande_ID'].count()  → nb commandes par ville
#   3. pivot_table() : Ville × Catégorie → CA total
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 5 : Analyse géographique")
print("-" * 60)

# Étape 1 : CA par ville
ca_par_ville = df_final.groupby('Ville')['Montant_Total'].sum().sort_values(ascending=False)
print("\n-- CA total par ville --")
print(ca_par_ville)
print(f"\nVille la plus rentable : {ca_par_ville.idxmax()} ({ca_par_ville.max():.2f}€)")

# Étape 2 : nombre de commandes par ville
nb_cmd_ville = df_final.groupby('Ville')['Commande_ID'].count().sort_values(ascending=False)
print("\n-- Nombre de commandes par ville --")
print(nb_cmd_ville)

# Étape 3 : pivot table Ville × Catégorie
print("\n-- Pivot table : CA par Ville et Catégorie --")
pivot_geo = df_final.pivot_table(
    values  = 'Montant_Total',
    index   = 'Ville',
    columns = 'Categorie',
    aggfunc = 'sum',
    fill_value = 0
)
print(pivot_geo)
ville_info = pivot_geo['Informatique'].idxmax()
print(f"\nVille qui achète le plus de produits Informatique : {ville_info}")


# ============================================================
# TÂCHE 6 : Rapport final
# ============================================================
# ÉTAPES :
#   1. Reprendre les résultats des tâches précédentes
#   2. Identifier top 2 clients, produit star, catégorie leader,
#      ville la plus rentable, Premium vs Basic
#   3. Rédiger les insights en commentaires
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 6 : Rapport final")
print("-" * 60)

# Top 2 clients
top2_clients = analyse_clients['Total_Depense'].nlargest(2)

# Panier moyen Premium vs Basic
panier_premium = panier_type.get('Premium', 0)
panier_basic   = panier_type.get('Basic', 0)

print("""
╔══════════════════════════════════════════════════════════╗
║           RAPPORT D'ANALYSE E-COMMERCE                  ║
╚══════════════════════════════════════════════════════════╝
""")
print(f"1. Top 2 clients      : {top2_clients.index[0]} ({top2_clients.iloc[0]:.2f}€)"
      f" | {top2_clients.index[1]} ({top2_clients.iloc[1]:.2f}€)")
print(f"2. Produit star (CA)  : {produit_top_ca} ({analyse_produits.loc[produit_top_ca,'CA_Total']:.2f}€)")
print(f"3. Catégorie leader   : {ca_categorie.idxmax()} ({ca_categorie.max():.2f}€)")
print(f"4. Ville la + rentable: {ca_par_ville.idxmax()} ({ca_par_ville.max():.2f}€)")
print(f"5. Premium vs Basic   : panier moyen Premium = {panier_premium:.2f}€ "
      f"| Basic = {panier_basic:.2f}€")


# ============================================================
# RÉCAPITULATIF FINAL
# ============================================================

print("\n\n" + "=" * 60)
print("   RÉCAPITULATIF - TP JOUR 2 PANDAS")
print("=" * 60)
print("""
TP MATIN — Données Clients
  Tâche 1 : df.info() / describe()   → exploration initiale
  Tâche 2 : fillna() / df.loc[]      → nettoyage NaN
  Tâche 3 : filtrage booléen / isin  → sélections ciblées
  Tâche 4 : colonnes calculées       → Revenue_Total, Categorie_Age
  Tâche 5 : groupby + pivot_table    → insights par segment

TP APRÈS-MIDI — E-commerce
  Tâche 1 : pd.merge() × 2           → fusion 3 tables
  Tâche 2 : dt.month / dt.day_name() → colonnes temporelles
  Tâche 3 : groupby + agg()          → analyse clients
  Tâche 4 : groupby + sort_values()  → ranking produits
  Tâche 5 : pivot_table()            → analyse géographique
  Tâche 6 : rapport final            → 5 insights clés

PIÈGES À RETENIR :
  ⚠️  Toujours df.copy() avant de modifier un sous-ensemble
  ⚠️  fillna(inplace=True) évité en prod → préférer df['col'] = df['col'].fillna()
  ⚠️  merge() how='inner' par défaut → vérifier le nombre de lignes après
  ⚠️  groupby() retourne un objet GroupBy → toujours appliquer .agg() ou .sum() etc.
  ⚠️  pivot_table() avec fill_value=0 pour éviter les NaN dans le tableau croisé
""")