import numpy as np

# ============================================================
#           M1PYML - JOUR 1 - TP COMPLET NUMPY
#         TP Matin : Manipulation d'Arrays Météo
#       TP Après-midi : Analyse Matricielle Financière
# ============================================================


# ============================================================
#              TP MATIN - MANIPULATION D'ARRAYS MÉTÉO
# ============================================================
# Contexte : Data analyst dans une startup météorologique.
# Vous analysez les relevés de température et d'humidité
# sur 24 heures (une valeur par heure, de 0h à 23h).
# ============================================================

print("=" * 60)
print("   TP MATIN - Manipulation d'Arrays Météo")
print("=" * 60)

# ----------------------------------------------------------
# DONNÉES FOURNIES
# ----------------------------------------------------------
# 24 valeurs de température (une par heure, de 0h à 23h)
temperatures = np.array([
    15.2, 14.8, 14.5, 14.2, 14.0, 14.1, 15.0, 16.5, 18.3, 20.1,
    21.5, 22.3, 23.1, 23.5, 23.2, 22.8, 21.5, 19.8, 18.2, 17.5,
    16.8, 16.2, 15.8, 15.3
])

# 24 valeurs d'humidité (une par heure, de 0h à 23h)
humidity = np.array([
    72, 75, 78, 80, 82, 81, 78, 72, 65, 58,
    52, 48, 45, 43, 44, 46, 50, 55, 62, 68,
    72, 74, 75, 73
])

print(f"\nNombre de mesures : {len(temperatures)} heures (0h à 23h)")
print(f"Températures : {temperatures}")
print(f"Humidité     : {humidity}")


# ============================================================
# TÂCHE 1 : Indexation basique
# ============================================================
# ÉTAPES :
#   1. Comprendre que l'array a 24 valeurs (indices 0 à 23)
#      chaque indice correspond directement à l'heure
#      → indice 0 = 0h, indice 9 = 9h, indice 21 = 21h
#   2. Accéder à l'élément à l'indice 9  → temperatures[9]
#   3. Accéder à l'élément à l'indice 21 → temperatures[21]
#   4. Afficher les deux valeurs
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 1 : Indexation basique")
print("-" * 60)

# Étape 1 : accès par indice (indice = heure)
temp_9h  = temperatures[9]    # indice 9  = 9h du matin
temp_21h = temperatures[21]   # indice 21 = 21h du soir

# Étape 2 : affichage
print(f"Température à 9h  (indice 9)  : {temp_9h}°C")
print(f"Température à 21h (indice 21) : {temp_21h}°C")


# ============================================================
# TÂCHE 2 : Slicing pour extraction de périodes
# ============================================================
# ÉTAPES :
#   1. Identifier les indices : 6h = indice 6, 18h = indice 18
#   2. Le slicing Python EXCLUT la borne droite
#      → pour inclure l'indice 18, écrire temperatures[6:19]
#   3. Calculer la moyenne du slice avec np.mean()
#   4. Afficher le slice et la moyenne
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 2 : Slicing période diurne (6h à 18h inclus)")
print("-" * 60)

# Étape 1 : slicing de l'indice 6 à 18 inclus
# ATTENTION : [6:18] exclut 18h, il faut [6:19]
periode_jour = temperatures[6:19]   # indices 6 à 18 inclus

# Étape 2 : calcul de la moyenne sur la période extraite
moyenne_jour = np.mean(periode_jour)

# Étape 3 : affichage
print(f"Températures extraites (6h→18h) : {periode_jour}")
print(f"Nombre de valeurs               : {len(periode_jour)} heures")
print(f"Température moyenne diurne      : {moyenne_jour:.2f}°C")


# ============================================================
# TÂCHE 3 : Filtrage avec masques booléens
# ============================================================
# ÉTAPES :
#   1. Créer un masque booléen : temperatures > 20
#      → retourne un array de True/False pour chaque heure
#   2. Utiliser np.where() pour obtenir les indices (heures) True
#   3. Appliquer le masque pour filtrer les températures
#   4. Compter le nombre de True avec .sum()
#      (True vaut 1 et False vaut 0 en Python)
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 3 : Filtrage - heures où T° > 20°C")
print("-" * 60)

# Étape 1 : création du masque booléen
masque_chaud = temperatures > 20
print(f"Masque booléen : {masque_chaud}")

# Étape 2 : récupérer les indices (heures) où le masque est True
heures_chaudes = np.where(masque_chaud)[0]
print(f"Heures concernées     : {heures_chaudes}h")

# Étape 3 : filtrer les températures avec le masque
print(f"Températures > 20°C   : {temperatures[masque_chaud]}")

# Étape 4 : compter le nombre de True
nb_heures_chaudes = masque_chaud.sum()
print(f"Nombre d'heures > 20°C : {nb_heures_chaudes} heures")


# ============================================================
# TÂCHE 4 : Opérations vectorielles - Indice de chaleur
# ============================================================
# ÉTAPES :
#   1. Appliquer la formule vectoriellement sur tout l'array :
#      indice_chaleur = temperature + (humidity / 100 * 2)
#      NumPy applique cette formule sur les 24 heures en 1 ligne
#   2. Trouver l'indice de la valeur maximale avec np.argmax()
#      np.argmax() retourne la POSITION (= l'heure), pas la valeur
#   3. Utiliser cette position pour afficher l'heure et la valeur
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 4 : Indice de chaleur = T° + (humidité / 100 × 2)")
print("-" * 60)

# Étape 1 : calcul vectoriel (appliqué sur les 24 heures en une seule ligne)
indice_chaleur = temperatures + (humidity / 100 * 2)
print(f"Indices calculés : {np.round(indice_chaleur, 2)}")

# Étape 2 : trouver la POSITION (heure) du maximum
heure_max = np.argmax(indice_chaleur)   # retourne l'indice = l'heure

# Étape 3 : affichage
print(f"Heure avec indice maximal : {heure_max}h")
print(f"Valeur de l'indice max    : {indice_chaleur[heure_max]:.2f}")
print(f"(T°={temperatures[heure_max]}°C, Humidité={humidity[heure_max]}%)")


# ============================================================
# TÂCHE 5 : Analyse statistique complète
# ============================================================
# ÉTAPES :
#   1. np.min()    → valeur minimale
#   2. np.max()    → valeur maximale
#   3. np.mean()   → moyenne arithmétique
#   4. np.median() → valeur centrale (robuste aux outliers)
#   5. np.std()    → écart-type (mesure la dispersion)
#   6. Calculer l'amplitude = max - min
#   7. Interpréter les résultats
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 5 : Analyse statistique des températures")
print("-" * 60)

# Étape 1-6 : calcul des statistiques
t_min      = np.min(temperatures)
t_max      = np.max(temperatures)
t_moyenne  = np.mean(temperatures)
t_mediane  = np.median(temperatures)
t_ecart    = np.std(temperatures)
amplitude  = t_max - t_min

# Étape 7 : affichage et interprétation
print(f"Minimum    : {t_min:.1f}°C")
print(f"Maximum    : {t_max:.1f}°C")
print(f"Amplitude  : {amplitude:.1f}°C")
print(f"Moyenne    : {t_moyenne:.2f}°C")
print(f"Médiane    : {t_mediane:.2f}°C")
print(f"Écart-type : {t_ecart:.2f}°C")
print()
print("Interprétation :")
print(f"  → Amplitude de {amplitude:.1f}°C : forte variation thermique sur la journée")
print(f"  → Pic de chaleur en début d'après-midi (13h-14h)")
print(f"  → Médiane ({t_mediane}°C) < Moyenne ({t_moyenne:.2f}°C)")
print(f"     Les hautes T° tirent la moyenne vers le haut")
print(f"  → Écart-type {t_ecart:.2f}°C : dispersion modérée autour de la moyenne")


# ============================================================
#          TP APRÈS-MIDI - ANALYSE MATRICIELLE FINANCIÈRE
# ============================================================
# Contexte : Analyste financier dans une fintech.
# Vous analysez les cours de 5 actions sur 4 jours.
# Structure de la matrice : 5 lignes (actions) × 4 colonnes (jours)
# ============================================================

print("\n\n" + "=" * 60)
print("   TP APRÈS-MIDI - Analyse Matricielle Financière")
print("=" * 60)

# ----------------------------------------------------------
# DONNÉES FOURNIES
# ----------------------------------------------------------
prices = np.array([
    [142.50, 143.20, 142.80, 144.10],     # Ligne 0 : Apple
    [2850.00, 2860.00, 2855.00, 2870.00], # Ligne 1 : Google
    [175.30, 176.50, 175.80, 177.20],     # Ligne 2 : Microsoft
    [3.45,   3.42,   3.40,   3.38],       # Ligne 3 : Action D
    [289.50, 290.20, 289.80, 291.30]      # Ligne 4 : Action E
])
noms = ["Apple", "Google", "Microsoft", "Action D", "Action E"]

print(f"\nDimensions de la matrice : {prices.shape}")
print(f"  → {prices.shape[0]} actions × {prices.shape[1]} jours")
print(f"\nMatrice des prix :")
print(f"{'Action':12s} | {'Jour 1':>8s} | {'Jour 2':>8s} | {'Jour 3':>8s} | {'Jour 4':>8s}")
print("-" * 55)
for i, nom in enumerate(noms):
    print(f"{nom:12s} | {prices[i,0]:>8.2f} | {prices[i,1]:>8.2f} | {prices[i,2]:>8.2f} | {prices[i,3]:>8.2f}")


# ============================================================
# TÂCHE 1 : Extraction et analyse par action (Apple)
# ============================================================
# ÉTAPES :
#   1. Extraire toute la ligne 0 avec prices[0, :]
#      → retourne un array 1D avec les 4 prix d'Apple
#   2. Calculer le prix moyen avec np.mean()
#   3. Calculer la variation absolue = np.max() - np.min()
#   4. Calculer le % de variation Jour1 → Jour4 :
#      formule = (prix_final - prix_initial) / prix_initial × 100
#      prix_final   = apple[-1]  (dernier élément = Jour 4)
#      prix_initial = apple[0]   (premier élément = Jour 1)
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 1 : Analyse de l'action Apple (ligne 0)")
print("-" * 60)

# Étape 1 : extraction de la ligne 0 (Apple)
apple = prices[0, :]   # équivalent à prices[0]
print(f"Prix Apple sur 4 jours : {apple}")

# Étape 2 : prix moyen
prix_moy = np.mean(apple)

# Étape 3 : variation absolue min → max
variation = np.max(apple) - np.min(apple)

# Étape 4 : pourcentage de variation Jour 1 → Jour 4
pct_var = (apple[-1] - apple[0]) / apple[0] * 100

# Affichage
print(f"Prix moyen sur 4 jours   : {prix_moy:.2f}$")
print(f"Variation min → max      : {variation:.2f}$")
print(f"Variation Jour1 → Jour4  : {pct_var:+.2f}%")


# ============================================================
# TÂCHE 2 : Matrice de variations (%) vs Jour 1
# ============================================================
# ÉTAPES :
#   1. Extraire la colonne Jour 1 en GARDANT la forme 2D :
#      prices[:, 0:1] → shape (5,1) = matrice colonne
#      IMPORTANT : prices[:, 0] donne shape (5,) = vecteur 1D
#      → le broadcasting ne fonctionnerait pas correctement
#   2. Appliquer la formule sur toute la matrice :
#      (prices - prix_jour1) / prix_jour1 × 100
#      NumPy étend automatiquement (5,1) pour matcher (5,4)
#      chaque prix est comparé au prix Jour1 de SA ligne
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 2 : Variations (%) de chaque jour vs Jour 1")
print("-" * 60)

# Étape 1 : extraire colonne Jour 1 en gardant shape (5,1)
prix_jour1 = prices[:, 0:1]           # shape (5,1) pour broadcasting
print(f"Shape prix_jour1 : {prix_jour1.shape}  (nécessaire pour broadcasting)")

# Étape 2 : calcul vectoriel sur toute la matrice
variations_pct = (prices - prix_jour1) / prix_jour1 * 100  # shape (5,4)

# Affichage
print(f"\n{'Action':12s} | {'Jour 1':>8s} | {'Jour 2':>8s} | {'Jour 3':>8s} | {'Jour 4':>8s}")
print("-" * 60)
for i, nom in enumerate(noms):
    vals = variations_pct[i]
    print(f"{nom:12s} | {vals[0]:>+7.3f}% | {vals[1]:>+7.3f}% | {vals[2]:>+7.3f}% | {vals[3]:>+7.3f}%")


# ============================================================
# TÂCHE 3 : Prix moyen par action + action la plus chère
# ============================================================
# ÉTAPES :
#   1. Utiliser np.mean() avec axis=1 :
#      axis=0 → réduit par colonnes → un résultat par colonne
#      axis=1 → réduit par lignes   → un résultat par ligne (action)
#   2. Utiliser np.argmax() pour trouver l'INDICE de la valeur max
#   3. Utiliser cet indice pour récupérer le nom de l'action
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 3 : Prix moyen par action")
print("-" * 60)

# Étape 1 : moyenne par ligne (axis=1 = réduction sur les colonnes)
prix_moy_par_action = np.mean(prices, axis=1)

# Affichage des moyennes
for i, nom in enumerate(noms):
    print(f"  {nom:12s} : {prix_moy_par_action[i]:.2f}$")

# Étape 2 : trouver l'indice de la valeur max
indice_plus_chere = np.argmax(prix_moy_par_action)

# Étape 3 : utiliser l'indice pour le nom
print(f"\nAction la plus chère : {noms[indice_plus_chere]} "
      f"({prix_moy_par_action[indice_plus_chere]:.2f}$)")


# ============================================================
# TÂCHE 4 : Corrélation entre Apple et Microsoft
# ============================================================
# ÉTAPES :
#   1. Utiliser np.corrcoef() avec les deux arrays 1D
#   2. La fonction retourne une matrice 2×2 :
#        [[corr(A,A),  corr(A,B)],
#         [corr(B,A),  corr(B,B)]]
#      → corr(A,A) = corr(B,B) = 1.0 toujours
#      → la valeur utile est à l'indice [0,1] (ou [1,0])
#   3. Interpréter :
#      proche de  1 = forte corrélation positive
#      proche de -1 = forte corrélation négative
#      proche de  0 = pas de corrélation
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 4 : Corrélation Apple / Microsoft")
print("-" * 60)

# Étape 1 : calcul de la matrice de corrélation
matrice_corr = np.corrcoef(prices[0], prices[2])

# Étape 2 : affichage de la matrice complète
print(f"Matrice de corrélation :")
print(f"  [[corr(Apple,Apple)     corr(Apple,Microsoft)]")
print(f"   [corr(Microsoft,Apple) corr(Microsoft,Microsoft)]]")
print(f"\n  = {matrice_corr}")

# Étape 3 : extraire la valeur utile
corr_valeur = matrice_corr[0, 1]
print(f"\nCoefficient de corrélation Apple / Microsoft : {corr_valeur:.4f}")

# Interprétation
if corr_valeur > 0.9:
    print("Interprétation : Très forte corrélation positive")
    print("  → Les deux actions évoluent quasi identiquement sur ces 4 jours")
elif corr_valeur > 0.7:
    print("Interprétation : Forte corrélation positive")
else:
    print("Interprétation : Corrélation modérée")


# ============================================================
# TÂCHE 5 : Simulation de portefeuille équipondéré
# ============================================================
# ÉTAPES :
#   1. Définir l'investissement par action = 10€
#   2. Calculer le nombre d'actions achetées au Jour 1 :
#      nb_actions = investissement / prices[:, 0]
#      → division vectorielle sur toute la colonne 0 (Jour 1)
#   3. Calculer la valeur de chaque position au Jour 4 :
#      valeur = nb_actions × prices[:, -1]
#      → multiplication vectorielle (colonne -1 = Jour 4)
#   4. Sommer toutes les valeurs → valeur totale du portefeuille
#   5. Calculer profit = valeur_totale - investissement_total
# ============================================================

print("\n" + "-" * 60)
print("TÂCHE 5 : Simulation portefeuille équipondéré (10€/action)")
print("-" * 60)

# Étape 1 : investissement par action
investissement = 10.0

# Étape 2 : nombre d'actions achetées au Jour 1 (prix colonne 0)
nb_actions = investissement / prices[:, 0]

# Étape 3 : valeur de chaque position au Jour 4 (prix colonne -1)
valeur_par_action = nb_actions * prices[:, -1]

# Étape 4 : valeur totale du portefeuille
investissement_total = investissement * len(noms)   # 5 × 10€ = 50€
valeur_totale = np.sum(valeur_par_action)

# Étape 5 : profit
profit = valeur_totale - investissement_total

# Affichage détaillé
print(f"\n{'Action':12s} | {'Prix J1':>9s} | {'Nb actions':>12s} | "
      f"{'Prix J4':>9s} | {'Valeur finale':>14s}")
print("-" * 65)
for i, nom in enumerate(noms):
    signe = "✅" if valeur_par_action[i] >= investissement else "❌"
    print(f"{nom:12s} | {prices[i,0]:>9.2f}$ | {nb_actions[i]:>12.6f} | "
          f"{prices[i,-1]:>9.2f}$ | {valeur_par_action[i]:>12.4f}€ {signe}")

print()
print(f"Investissement total  : {investissement_total:.2f}€")
print(f"Valeur finale Jour 4  : {valeur_totale:.4f}€")
print(f"Profit                : {profit:+.4f}€")
print()
print("Interprétation :")
print("  → Seule l'Action D est en perte sur ces 4 jours (-2.03%)")
print("  → Les 4 autres actions sont toutes en hausse")
print(f"  → Le portefeuille est globalement gagnant (+{profit:.4f}€ sur {investissement_total:.0f}€)")


# ============================================================
# RÉCAPITULATIF FINAL
# ============================================================

print("\n\n" + "=" * 60)
print("   RÉCAPITULATIF - TP JOUR 1 NUMPY")
print("=" * 60)

print("""
TP MATIN — Arrays Météo
  Tâche 1 : array[indice]   → T°9h=20.1°C, T°21h=16.2°C
  Tâche 2 : array[6:19]     → Moyenne diurne = 20.45°C
  Tâche 3 : masque booléen  → 8 heures > 20°C (9h à 16h)
  Tâche 4 : np.argmax()     → Indice max à 13h (valeur=24.36)
  Tâche 5 : np.mean/std()   → Amplitude=9.5°C, Moy=18.09°C

TP APRÈS-MIDI — Finance
  Tâche 1 : prices[0, :]    → Apple moy=143.15$, +1.12%
  Tâche 2 : broadcasting    → Matrice variations % vs Jour 1
  Tâche 3 : axis=1           → Google = action la plus chère
  Tâche 4 : np.corrcoef()   → Corr Apple/Microsoft = 0.9778
  Tâche 5 : vectorisation   → Profit portefeuille = +0.15€

PIÈGES À RETENIR :
  ⚠️  Slicing : [6:19] pour inclure l'indice 18 (borne droite exclue)
  ⚠️  Masques : (a > 1) & (a < 5)  et non  a > 1 and a < 5
  ⚠️  Broadcasting 2D : prices[:, 0:1] shape (5,1) et non prices[:, 0]
  ⚠️  argmax() retourne la POSITION, pas la valeur
  ⚠️  axis=1 calcule par ligne, axis=0 calcule par colonne
""")