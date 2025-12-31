import numpy as np
from scipy.optimize import linprog

# ------------------------------
# Construction du tableau initial pour l'algorithme du simplexe
# ------------------------------
def construire_tableau_initial(A, b, c):
    """
    Crée le tableau initial du simplexe avec les variables d'écart
    et la fonction objectif.
    """
    nb_contraintes, nb_variables = A.shape
    
    # Matrice identité pour les variables d'écart
    identite = np.eye(nb_contraintes)
    
    # On ajoute la colonne des constantes b à droite
    tableau_haut = np.hstack((A, identite, b.reshape(-1, 1)))
    
    # La dernière ligne correspond à la fonction objectif
    # On complète c avec des zéros pour les variables d'écart et la colonne de z
    ligne_objectif = np.hstack((c, np.zeros(nb_contraintes + 1)))
    
    # On assemble le tableau complet du simplexe
    return np.vstack((tableau_haut, ligne_objectif)).astype(float)


# ------------------------------
# Vérification de l'optimalité
# ------------------------------
def est_optimal(v):
    """
    Vérifie si tous les coûts réduits sont positifs ou nuls.
    Si c'est le cas, la solution courante est optimale.
    """
    optimal = np.all(v >= 0)
    valeur_min = np.min(v)
    indice_min = np.argmin(v)
    return optimal, valeur_min, indice_min


# ------------------------------
# Recherche de la ligne pivot
# ------------------------------
def trouver_ligne_pivot(coeff_colonne, constantes):
    """
    Calcule le rapport minimal pour choisir la variable sortante.
    """
    rapports = []
    indices_possibles = []

    for i in range(len(coeff_colonne)):
        if coeff_colonne[i] > 0:
            rapports.append(constantes[i] / coeff_colonne[i])
            indices_possibles.append(i)

    if not rapports:
        # Aucun rapport positif : problème non borné
        return None

    # Retourne l'indice de la ligne pivot
    return indices_possibles[np.argmin(rapports)]


# ------------------------------
# Opérations de pivot de Gauss
# ------------------------------
def appliquer_pivot_gauss(tableau, ligne_pivot, colonne_pivot):
    """
    Transforme le pivot en 1 et annule tous les autres éléments
    de la colonne pivot.
    """
    tableau[ligne_pivot, :] /= tableau[ligne_pivot, colonne_pivot]

    for i in range(tableau.shape[0]):
        if i != ligne_pivot:
            tableau[i, :] -= tableau[i, colonne_pivot] * tableau[ligne_pivot, :]

    return tableau


# ------------------------------
# Algorithme du simplexe
# ------------------------------
def resoudre_simplexe(A, b, c):
    """
    Résout un problème de programmation linéaire en utilisant l'algorithme du simplexe.
    """
    tableau = construire_tableau_initial(A, b, c)

    while True:
        # On examine les coûts réduits de la dernière ligne
        couts_reduits = tableau[-1, :-1]
        optimal, _, colonne_pivot = est_optimal(couts_reduits)

        if optimal:
            # Tous les coûts réduits sont positifs ou nuls : on a trouvé la solution optimale
            break

        # Trouver la ligne pivot (variable sortante)
        ligne_pivot = trouver_ligne_pivot(tableau[:-1, colonne_pivot], tableau[:-1, -1])
        if ligne_pivot is None:
            # Problème non borné
            return None

        # Mettre à jour le tableau en appliquant le pivot
        tableau = appliquer_pivot_gauss(tableau, ligne_pivot, colonne_pivot)

    return tableau


# ------------------------------
# Exemple d'application
# ------------------------------
A = np.array([[1, 1],
              [1, 2]])
b = np.array([4, 6])
c = np.array([-3, -2])

# Résolution avec notre algorithme du simplexe
tableau_final = resoudre_simplexe(A, b, c)

if tableau_final is not None:
    valeur_opt = -tableau_final[-1, -1]  # La valeur optimale est -z dans le tableau
    print("Valeur optimale (simplexe) :", valeur_opt)

# Vérification avec SciPy pour comparer
resultat_scipy = linprog(c, A_ub=A, b_ub=b, method="highs")
print("Valeur optimale (linprog) :", resultat_scipy.fun)
print("Variables optimales :", resultat_scipy.x)
