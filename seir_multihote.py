"""Modèle compartimental SEIR couplé à n sous-populations et analyse spectrale.

Ce module implémente avec NumPy et SciPy la formulation mathématique et la
résolution numérique d'un système dynamique SEIR multi-hôtes (ou multi-strates),
ainsi que la construction de la matrice de nouvelle génération K = F V^{-1} à
l'équilibre trivial sans maladie (Diekmann, Heesterbeek et Metz 1990 ;
van den Driessche et Watmough 2002).

Conventions:
- Le vecteur d'état global y est de taille 4*n et rangé par blocs:
  y = [S_1..S_n, E_1..E_n, I_1..I_n, R_1..R_n].
- La matrice de transmission beta est de taille (n, n) avec beta[i, j]
  désignant le taux de transmission de la sous-population j vers i.
- La force d'infection subie par la sous-population i s'écrit:
  lambda_i(I) = sum_j beta[i, j] * (I_j / N_j).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp
from scipy.linalg import eig, eigvals, solve

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class ParametresSEIR:
    """Paramètres d'un modèle SEIR couplé à n sous-populations.

    Attributs:
        N: Effectifs totaux par sous-population (strictement positifs).
        beta: Matrice de transmission (n, n) où beta[i, j] représente la
            transmission de j vers i (valeurs positives ou nulles).
        sigma: Taux d'incubation par sous-population (inverse de la période
            d'incubation, strictement positifs).
        gamma: Taux de guérison ou sortie d'infectiosité par sous-population
            (inverse de la durée infectieuse, strictement positifs).
        mu: Taux optionnels de renouvellement démographique (natalité égale à
            mortalité naturelle par sous-population, positifs ou nuls). Nuls
            par défaut pour un système fermé sans démographie.
        noms: Étiquettes lisibles associées à chaque sous-population.
    """

    N: FloatArray
    beta: FloatArray
    sigma: FloatArray
    gamma: FloatArray
    mu: FloatArray | None = None
    noms: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        N_arr = np.asarray(self.N, dtype=np.float64)
        beta_arr = np.asarray(self.beta, dtype=np.float64)
        sigma_arr = np.asarray(self.sigma, dtype=np.float64)
        gamma_arr = np.asarray(self.gamma, dtype=np.float64)

        if N_arr.ndim != 1 or N_arr.size == 0:
            raise ValueError("N doit être un vecteur 1D non vide.")
        n = N_arr.size

        mu_arr = (
            np.zeros(n, dtype=np.float64)
            if self.mu is None
            else np.asarray(self.mu, dtype=np.float64)
        )

        if beta_arr.shape != (n, n):
            raise ValueError(
                f"beta doit être de forme ({n}, {n}), reçu {beta_arr.shape}."
            )
        if sigma_arr.shape != (n,):
            raise ValueError(
                f"sigma doit être de forme ({n},), reçu {sigma_arr.shape}."
            )
        if gamma_arr.shape != (n,):
            raise ValueError(
                f"gamma doit être de forme ({n},), reçu {gamma_arr.shape}."
            )
        if mu_arr.shape != (n,):
            raise ValueError(
                f"mu doit être de forme ({n},), reçu {mu_arr.shape}."
            )

        for nom_champ, tableau in (
            ("N", N_arr),
            ("beta", beta_arr),
            ("sigma", sigma_arr),
            ("gamma", gamma_arr),
            ("mu", mu_arr),
        ):
            if not np.all(np.isfinite(tableau)):
                raise ValueError(
                    f"{nom_champ} ne doit contenir que des valeurs finies."
                )

        if np.any(N_arr <= 0.0):
            raise ValueError("Tous les effectifs N doivent être > 0.")
        if np.any(beta_arr < 0.0):
            raise ValueError("Tous les coefficients de beta doivent être >= 0.")
        if np.any(sigma_arr <= 0.0):
            raise ValueError("Tous les taux sigma doivent être > 0.")
        if np.any(gamma_arr <= 0.0):
            raise ValueError("Tous les taux gamma doivent être > 0.")
        if np.any(mu_arr < 0.0):
            raise ValueError("Tous les taux mu doivent être >= 0.")

        if self.noms is None:
            noms_tuple = tuple(f"Sous-population {i + 1}" for i in range(n))
        else:
            noms_tuple = tuple(self.noms)
            if len(noms_tuple) != n:
                raise ValueError(
                    f"noms doit contenir {n} éléments, reçu {len(noms_tuple)}."
                )

        for tableau in (N_arr, beta_arr, sigma_arr, gamma_arr, mu_arr):
            tableau.setflags(write=False)

        object.__setattr__(self, "N", N_arr)
        object.__setattr__(self, "beta", beta_arr)
        object.__setattr__(self, "sigma", sigma_arr)
        object.__setattr__(self, "gamma", gamma_arr)
        object.__setattr__(self, "mu", mu_arr)
        object.__setattr__(self, "noms", noms_tuple)

    @property
    def n_populations(self) -> int:
        """Retourne le nombre n de sous-populations."""
        return int(self.N.size)


@dataclass(frozen=True)
class ConditionsInitialesSEIR:
    """Conditions initiales des compartiments S, E, I, R pour n populations."""

    S0: FloatArray
    E0: FloatArray
    I0: FloatArray
    R0: FloatArray

    def __post_init__(self) -> None:
        S0 = np.asarray(self.S0, dtype=np.float64)
        E0 = np.asarray(self.E0, dtype=np.float64)
        I0 = np.asarray(self.I0, dtype=np.float64)
        R0 = np.asarray(self.R0, dtype=np.float64)

        if S0.ndim != 1 or S0.size == 0:
            raise ValueError("S0 doit être un vecteur 1D non vide.")
        n = S0.size

        for nom, arr in (("S0", S0), ("E0", E0), ("I0", I0), ("R0", R0)):
            if arr.shape != (n,):
                raise ValueError(
                    f"{nom} doit être de forme ({n},), reçu {arr.shape}."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{nom} doit contenir des valeurs finies.")
            if np.any(arr < 0.0):
                raise ValueError(f"{nom} doit contenir des valeurs >= 0.")
            arr.setflags(write=False)

        object.__setattr__(self, "S0", S0)
        object.__setattr__(self, "E0", E0)
        object.__setattr__(self, "I0", I0)
        object.__setattr__(self, "R0", R0)

    @classmethod
    def depuis_infectes(
        cls,
        parametres: ParametresSEIR,
        I0: ArrayLike,
        E0: ArrayLike | None = None,
        R0: ArrayLike | None = None,
    ) -> ConditionsInitialesSEIR:
        """Construit les conditions initiales en déduisant S0 = N - E0 - I0 - R0."""
        n = parametres.n_populations
        I0_arr = np.asarray(I0, dtype=np.float64)
        E0_arr = (
            np.zeros(n, dtype=np.float64)
            if E0 is None
            else np.asarray(E0, dtype=np.float64)
        )
        R0_arr = (
            np.zeros(n, dtype=np.float64)
            if R0 is None
            else np.asarray(R0, dtype=np.float64)
        )
        S0_arr = parametres.N - E0_arr - I0_arr - R0_arr
        if np.any(S0_arr < -1e-12):
            raise ValueError(
                "La somme E0 + I0 + R0 dépasse l'effectif total N pour au moins "
                "une sous-population."
            )
        S0_arr = np.maximum(S0_arr, 0.0)
        return cls(S0=S0_arr, E0=E0_arr, I0=I0_arr, R0=R0_arr)

    def vers_vecteur(self) -> FloatArray:
        """Assemble le vecteur d'état plat de taille 4*n."""
        return np.concatenate([self.S0, self.E0, self.I0, self.R0])


@dataclass(frozen=True)
class InterventionSanitaire:
    """Mesure réduisant la matrice de transmission à partir d'un jour donné.

    Attributs:
        jour_debut: Instant de déclenchement de l'intervention (en jours).
        reduction_transmission: Fraction de réduction appliquée à beta dans
            [0, 1] (par exemple 0.50 réduit chaque taux beta[i, j] de 50 %).
    """

    jour_debut: float
    reduction_transmission: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.jour_debut) or self.jour_debut < 0.0:
            raise ValueError("jour_debut doit être fini et >= 0.")
        if not np.isfinite(self.reduction_transmission) or not (
            0.0 <= self.reduction_transmission <= 1.0
        ):
            raise ValueError(
                "reduction_transmission doit appartenir à l'intervalle [0, 1]."
            )

    def appliquer_a(self, parametres: ParametresSEIR) -> ParametresSEIR:
        """Retourne un nouvel objet ParametresSEIR avec beta réduite."""
        facteur = 1.0 - self.reduction_transmission
        return ParametresSEIR(
            N=parametres.N,
            beta=parametres.beta * facteur,
            sigma=parametres.sigma,
            gamma=parametres.gamma,
            mu=parametres.mu,
            noms=parametres.noms,
        )


@dataclass(frozen=True)
class ResultatSimulationSEIR:
    """Trajectoires numériques issues de l'intégration du système SEIR."""

    t: FloatArray
    S: FloatArray
    E: FloatArray
    I: FloatArray
    R: FloatArray
    noms: tuple[str, ...]
    succes: bool
    message: str
    nfev: int

    def erreur_conservation(self, N: ArrayLike) -> float:
        """Mesure l'écart maximal absolu de conservation S + E + I + R = N."""
        N_arr = np.asarray(N, dtype=np.float64)[:, np.newaxis]
        somme = self.S + self.E + self.I + self.R
        return float(np.max(np.abs(somme - N_arr)))

    def pics_infectieux(self) -> dict[str, tuple[float, float]]:
        """Retourne (instant_pic, amplitude_pic) du compartiment I par population."""
        pics: dict[str, tuple[float, float]] = {}
        for i, nom in enumerate(self.noms):
            idx = int(np.argmax(self.I[i]))
            pics[nom] = (float(self.t[idx]), float(self.I[i, idx]))
        return pics

    def taux_attaque(self, N: ArrayLike) -> FloatArray:
        """Estime la fraction cumulée infectée au cours de la simulation.

        Exclut les individus déjà immunisés dans R(0) lorsque R0 > 0.
        """
        N_arr = np.asarray(N, dtype=np.float64)
        infectes_cumules = np.maximum(
            0.0, self.S[:, 0] - self.S[:, -1] + self.E[:, 0] + self.I[:, 0]
        )
        return infectes_cumules / N_arr


@dataclass(frozen=True)
class AnalyseSpectraleNGM:
    """Résultats spectraux de la matrice de nouvelle génération K = F V^{-1}.

    Attributs:
        F: Matrice jacobienne des nouvelles infections à l'équilibre sans
            maladie, de forme (2n, 2n) sur les compartiments (E, I).
        V: Matrice jacobienne des transitions entre compartiments infectés et
            des sorties, de forme (2n, 2n).
        K: Matrice de nouvelle génération complète K = F V^{-1}, de forme
            (2n, 2n).
        K_reduite: Bloc supérieur gauche de K, de forme (n, n), sur le
            sous-espace des nouvelles infections E. Possède les mêmes valeurs
            propres non nulles que K.
        rayon_spectral: Rayon spectral rho(K) = R_0 (ou R_eff si S_eq < N).
        valeurs_propres: Valeurs propres de K triées par module décroissant
            (avec la valeur propre réelle positive de Perron-Frobenius en tête).
        vecteurs_propres_droits: Matrice (2n, 2n) dont la colonne k vérifie
            K @ v_k = lambda_k * v_k.
        vecteurs_propres_gauches: Matrice (2n, 2n) dont la colonne k vérifie
            w_k^H @ K = lambda_k * w_k^H.
        vecteur_propre_dominant_droit: Vecteur propre réel à droite associé au
            rayon spectral, orienté positivement et normalisé en norme L2.
        vecteur_propre_dominant_gauche: Vecteur propre réel à gauche associé au
            rayon spectral, orienté positivement et normalisé en norme L2.
        distribution_generation: Répartition normalisée (somme 1) des nouvelles
            infections par sous-population dans le mode dominant à droite.
        valeurs_reproductives: Valeur reproductive relative (somme 1) de chaque
            sous-population dans le mode dominant à gauche.
        sensibilites: Matrice (n, n) des dérivées partielles d(R_0)/d(K_reduite[i, j])
            lorsque la valeur propre dominante est simple et strictement positive,
            None sinon.
        elasticites: Matrice (n, n) des élasticités (K_reduite[i, j] / R_0) *
            d(R_0)/d(K_reduite[i, j]), de somme égale à 1 lorsque définie.
        abscisse_spectrale_fv: Valeur maximale de Re(lambda) pour F - V.
            Négative si et seulement si rho(K) < 1, positive si rho(K) > 1.
    """

    F: FloatArray
    V: FloatArray
    K: FloatArray
    K_reduite: FloatArray
    rayon_spectral: float
    valeurs_propres: ComplexArray
    vecteurs_propres_droits: ComplexArray
    vecteurs_propres_gauches: ComplexArray
    vecteur_propre_dominant_droit: FloatArray
    vecteur_propre_dominant_gauche: FloatArray
    distribution_generation: FloatArray
    valeurs_reproductives: FloatArray
    sensibilites: FloatArray | None
    elasticites: FloatArray | None
    abscisse_spectrale_fv: float


def derivees_seir(
    t: float,
    y: FloatArray,
    parametres: ParametresSEIR,
) -> FloatArray:
    """Calcule le second membre dy/dt du système SEIR couplé à n populations."""
    del t  # Système autonome
    n = parametres.n_populations
    S, E, I, R = y.reshape((4, n))
    N = parametres.N
    mu = parametres.mu
    assert mu is not None

    force_infection = parametres.beta @ (I / N)
    flux_infection = S * force_infection

    dS = mu * (N - S) - flux_infection
    dE = flux_infection - (parametres.sigma + mu) * E
    dI = parametres.sigma * E - (parametres.gamma + mu) * I
    dR = parametres.gamma * I - mu * R

    return np.concatenate([dS, dE, dI, dR])


def jacobienne_seir(
    t: float,
    y: FloatArray,
    parametres: ParametresSEIR,
) -> FloatArray:
    """Calcule la matrice jacobienne analytique J(y) de forme (4n, 4n)."""
    del t  # Système autonome
    n = parametres.n_populations
    S, _, I, _ = y.reshape((4, n))
    N = parametres.N
    mu = parametres.mu
    assert mu is not None

    force_infection = parametres.beta @ (I / N)
    # Bloc d(flux_infection)/dI : A[i, j] = S_i * beta[i, j] / N_j
    bloc_transmission = (S[:, np.newaxis] * parametres.beta) / N[np.newaxis, :]

    J = np.zeros((4 * n, 4 * n), dtype=np.float64)
    idx = np.arange(n)

    # Bloc dS
    J[idx, idx] = -(force_infection + mu)
    J[0:n, 2 * n : 3 * n] = -bloc_transmission

    # Bloc dE
    J[n + idx, idx] = force_infection
    J[n + idx, n + idx] = -(parametres.sigma + mu)
    J[n : 2 * n, 2 * n : 3 * n] = bloc_transmission

    # Bloc dI
    J[2 * n + idx, n + idx] = parametres.sigma
    J[2 * n + idx, 2 * n + idx] = -(parametres.gamma + mu)

    # Bloc dR
    J[3 * n + idx, 2 * n + idx] = parametres.gamma
    J[3 * n + idx, 3 * n + idx] = -mu

    return J


def _integrer_segment(
    parametres: ParametresSEIR,
    y0: FloatArray,
    t_span: tuple[float, float],
    t_eval: FloatArray | None,
    methode: str,
    rtol: float,
    atol: float,
    utiliser_jacobienne: bool,
) -> tuple[FloatArray, FloatArray, int]:
    """Intègre un segment temporel continu avec solve_ivp."""
    options_ivp: dict[str, object] = {
        "method": methode,
        "t_eval": t_eval,
        "rtol": rtol,
        "atol": atol,
    }
    if utiliser_jacobienne:
        options_ivp["jac"] = lambda t, y: jacobienne_seir(t, y, parametres)

    sol = solve_ivp(
        fun=lambda t, y: derivees_seir(t, y, parametres),
        t_span=t_span,
        y0=y0,
        **options_ivp,
    )
    if not sol.success:
        raise RuntimeError(f"Échec de solve_ivp ({methode}): {sol.message}")
    return sol.t, sol.y, int(sol.nfev)


def resoudre_seir(
    parametres: ParametresSEIR,
    conditions_initiales: ConditionsInitialesSEIR,
    t_span: tuple[float, float],
    t_eval: ArrayLike | None = None,
    methode: str = "RK45",
    rtol: float = 1e-8,
    atol: float = 1e-10,
    utiliser_jacobienne: bool | None = None,
    intervention: InterventionSanitaire | None = None,
) -> ResultatSimulationSEIR:
    """Intègre numériquement le système SEIR couplé avec scipy.integrate.solve_ivp."""
    n = parametres.n_populations
    y0 = conditions_initiales.vers_vecteur()

    if y0.size != 4 * n:
        raise ValueError(
            f"Dimensions incompatibles: y0 contient {y0.size} composantes pour "
            f"{n} sous-populations (attendu {4 * n})."
        )

    somme_init = (
        conditions_initiales.S0
        + conditions_initiales.E0
        + conditions_initiales.I0
        + conditions_initiales.R0
    )
    if not np.allclose(somme_init, parametres.N, rtol=1e-9, atol=1e-9):
        raise ValueError(
            "Les conditions initiales doivent satisfaire S0 + E0 + I0 + R0 = N."
        )

    methodes_implicites = {"Radau", "BDF", "LSODA"}
    if utiliser_jacobienne is None:
        utiliser_jacobienne = methode in methodes_implicites

    t_debut, t_fin = float(t_span[0]), float(t_span[1])
    t_eval_arr = (
        None if t_eval is None else np.asarray(t_eval, dtype=np.float64)
    )

    if intervention is None or intervention.reduction_transmission == 0.0 or intervention.jour_debut >= t_fin:
        t_res, y_res, nfev = _integrer_segment(
            parametres, y0, (t_debut, t_fin), t_eval_arr, methode, rtol, atol, utiliser_jacobienne
        )
    elif intervention.jour_debut <= t_debut:
        params_post = intervention.appliquer_a(parametres)
        t_res, y_res, nfev = _integrer_segment(
            params_post, y0, (t_debut, t_fin), t_eval_arr, methode, rtol, atol, utiliser_jacobienne
        )
    else:
        t_coupure = intervention.jour_debut
        params_post = intervention.appliquer_a(parametres)

        if t_eval_arr is None:
            t1, y1, nfev1 = _integrer_segment(
                parametres, y0, (t_debut, t_coupure), None, methode, rtol, atol, utiliser_jacobienne
            )
            t2, y2, nfev2 = _integrer_segment(
                params_post, y1[:, -1], (t_coupure, t_fin), None, methode, rtol, atol, utiliser_jacobienne
            )
            t_res = np.concatenate([t1[:-1], t2])
            y_res = np.concatenate([y1[:, :-1], y2], axis=1)
            nfev = nfev1 + nfev2
        else:
            masque_avant = t_eval_arr < t_coupure
            t_eval_1 = np.append(t_eval_arr[masque_avant], t_coupure)
            t_eval_2 = t_eval_arr[~masque_avant]
            t1, y1, nfev1 = _integrer_segment(
                parametres, y0, (t_debut, t_coupure), t_eval_1, methode, rtol, atol, utiliser_jacobienne
            )
            y_coupure = y1[:, -1]
            if t_eval_2.size > 0:
                t2, y2, nfev2 = _integrer_segment(
                    params_post, y_coupure, (t_coupure, t_fin), t_eval_2, methode, rtol, atol, utiliser_jacobienne
                )
                t_res = np.concatenate([t1[:-1], t2])
                y_res = np.concatenate([y1[:, :-1], y2], axis=1)
                nfev = nfev1 + nfev2
            else:
                t_res, y_res, nfev = t1[:-1], y1[:, :-1], nfev1

    S_res, E_res, I_res, R_res = y_res.reshape((4, n, -1))
    assert parametres.noms is not None
    return ResultatSimulationSEIR(
        t=t_res,
        S=S_res,
        E=E_res,
        I=I_res,
        R=R_res,
        noms=parametres.noms,
        succes=True,
        message="Intégration achevée avec succès.",
        nfev=nfev,
    )


def construire_matrices_fv(
    parametres: ParametresSEIR,
    S_eq: ArrayLike | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Construit les matrices F et V de taille (2n, 2n) à l'équilibre sans maladie.

    L'ordre des compartiments infectés est X = [E_1..E_n, I_1..I_n].
    Par défaut (S_eq=None), la linéarisation est évaluée à l'équilibre trivial
    totalement susceptible S* = N, E* = 0, I* = 0, R* = 0.
    """
    n = parametres.n_populations
    mu = parametres.mu
    assert mu is not None

    if S_eq is None:
        S_etoile = parametres.N
    else:
        S_etoile = np.asarray(S_eq, dtype=np.float64)
        if S_etoile.shape != (n,):
            raise ValueError(
                f"S_eq doit être de forme ({n},), reçu {S_etoile.shape}."
            )
        if not np.all(np.isfinite(S_etoile)):
            raise ValueError("S_eq doit contenir des valeurs finies.")
        if np.any(S_etoile < 0.0) or np.any(S_etoile > parametres.N + 1e-12):
            raise ValueError("Chaque composante de S_eq doit être dans [0, N_i].")

    # Bloc de nouvelles infections T[i, j] = beta[i, j] * S_i* / N_j
    T = (S_etoile[:, np.newaxis] * parametres.beta) / parametres.N[np.newaxis, :]

    F = np.zeros((2 * n, 2 * n), dtype=np.float64)
    F[0:n, n : 2 * n] = T

    V = np.zeros((2 * n, 2 * n), dtype=np.float64)
    idx = np.arange(n)
    V[idx, idx] = parametres.sigma + mu
    V[n + idx, idx] = -parametres.sigma
    V[n + idx, n + idx] = parametres.gamma + mu

    return F, V


def _orienter_vecteur_positif(vecteur: ComplexArray, tol: float = 1e-12) -> FloatArray:
    """Extrait la partie réelle d'un vecteur propre de Perron et l'oriente >= 0."""
    v = np.asarray(vecteur, dtype=np.complex128)
    idx_max = int(np.argmax(np.abs(v)))
    if np.abs(v[idx_max]) > 0.0:
        # Aligne la phase complexe sur la composante de plus grand module
        v = v * np.exp(-1j * np.angle(v[idx_max]))

    v_reel = np.real(v).copy()
    v_reel[np.abs(v_reel) < tol] = 0.0

    # Si le signe global reste négatif (cas dégénéré), inverse le vecteur
    if np.sum(v_reel) < 0.0:
        v_reel = -v_reel

    norme = float(np.linalg.norm(v_reel))
    if norme > 0.0:
        v_reel /= norme
    return v_reel


def _normaliser_distribution(vecteur: FloatArray) -> FloatArray:
    """Normalise un vecteur non négatif en distribution de somme 1."""
    positif = np.maximum(vecteur, 0.0)
    somme = float(np.sum(positif))
    if somme <= 0.0:
        return np.zeros_like(positif)
    return positif / somme


def analyser_matrice_transition(
    parametres: ParametresSEIR,
    S_eq: ArrayLike | None = None,
) -> AnalyseSpectraleNGM:
    """Calcule K = F V^{-1}, son rayon spectral et ses vecteurs propres au DFE.

    Paramètres:
        parametres: Paramètres du modèle SEIR multi-populations.
        S_eq: Effectifs susceptibles à l'équilibre sans maladie. Par défaut
            None correspond à l'équilibre trivial S* = N (calcul de R_0).
            Fournir un vecteur S_eq <= N permet d'évaluer le nombre de
            reproduction effectif R_eff sous immunité partielle.

    Retourne:
        Un objet AnalyseSpectraleNGM contenant F, V, K, le rayon spectral
        rho(K), l'ensemble des valeurs propres et vecteurs propres (droits et
        gauches), les modes dominants orientés positivement, les sensibilités,
        les élasticités et l'abscisse spectrale de F - V.
    """
    n = parametres.n_populations
    F, V = construire_matrices_fv(parametres, S_eq=S_eq)

    # K = F V^{-1} résolu par système linéaire V^T K^T = F^T (plus stable que inv(V))
    K = solve(V.T, F.T).T
    K_reduite = K[0:n, 0:n].copy()

    valeurs_propres_brutes, vl_bruts, vr_bruts = eig(K, left=True, right=True)

    # Tri par module décroissant, puis partie réelle décroissante afin de placer
    # la valeur propre réelle positive de Perron-Frobenius en indice 0 même pour
    # une matrice périodique (par exemple spectre {+R_0, -R_0}).
    ordre = np.lexsort(
        (
            np.abs(valeurs_propres_brutes.imag),
            -valeurs_propres_brutes.real,
            -np.abs(valeurs_propres_brutes),
        )
    )
    valeurs_propres = valeurs_propres_brutes[ordre]
    vecteurs_gauches = vl_bruts[:, ordre]
    vecteurs_droits = vr_bruts[:, ordre]

    rayon_spectral = float(np.max(np.abs(valeurs_propres)))
    if rayon_spectral < 1e-15:
        rayon_spectral = 0.0

    # Pour la matrice K non négative, la valeur propre dominante de Perron-Frobenius
    # est réelle positive ou nulle. Ses vecteurs propres associés sont en colonne 0.
    v_dom_droit = _orienter_vecteur_positif(vecteurs_droits[:, 0])
    v_dom_gauche = _orienter_vecteur_positif(vecteurs_gauches[:, 0])

    if rayon_spectral > 0.0:
        distribution_gen = _normaliser_distribution(v_dom_droit[0:n])
        valeurs_reprod = _normaliser_distribution(v_dom_gauche[0:n])
    else:
        distribution_gen = np.zeros(n, dtype=np.float64)
        valeurs_reprod = np.zeros(n, dtype=np.float64)

    # Sensibilités et élasticités sur K_reduite lorsque la valeur propre dominante
    # est strictement positive et algébriquement simple.
    sensibilites: FloatArray | None = None
    elasticites: FloatArray | None = None
    if rayon_spectral > 0.0:
        vp_reduite = eigvals(K_reduite)
        tol_sep = 1e-9 * max(1.0, rayon_spectral)
        nb_proches = int(np.sum(np.abs(vp_reduite - rayon_spectral) <= tol_sep))
        u_e = v_dom_droit[0:n]
        w_e = v_dom_gauche[0:n]
        produit_scalaire = float(np.dot(w_e, u_e))
        if nb_proches == 1 and abs(produit_scalaire) > 1e-12:
            sensibilites = np.outer(w_e, u_e) / produit_scalaire
            elasticites = (K_reduite / rayon_spectral) * sensibilites

    vp_fv = eigvals(F - V)
    abscisse_spectrale_fv = float(np.max(np.real(vp_fv)))

    return AnalyseSpectraleNGM(
        F=F,
        V=V,
        K=K,
        K_reduite=K_reduite,
        rayon_spectral=rayon_spectral,
        valeurs_propres=valeurs_propres,
        vecteurs_propres_droits=vecteurs_droits,
        vecteurs_propres_gauches=vecteurs_gauches,
        vecteur_propre_dominant_droit=v_dom_droit,
        vecteur_propre_dominant_gauche=v_dom_gauche,
        distribution_generation=distribution_gen,
        valeurs_reproductives=valeurs_reprod,
        sensibilites=sensibilites,
        elasticites=elasticites,
        abscisse_spectrale_fv=abscisse_spectrale_fv,
    )


def formater_rapport_analyse(
    parametres: ParametresSEIR,
    analyse: AnalyseSpectraleNGM,
    simulation: ResultatSimulationSEIR | None = None,
) -> str:
    """Génère une synthèse textuelle structurée des résultats spectraux et EDO."""
    assert parametres.noms is not None
    lignes: list[str] = []
    lignes.append(
        f"Modèle SEIR couplé ({parametres.n_populations} sous-populations): "
        + ", ".join(parametres.noms)
    )
    lignes.append(f"Rayon spectral rho(K) = R_0 = {analyse.rayon_spectral:.6f}")
    lignes.append(
        f"Abscisse spectrale s(F - V) = {analyse.abscisse_spectrale_fv:.6f} jour^-1 "
        + (
            "(équilibre trivial instable, régime épidémique)"
            if analyse.rayon_spectral > 1.0
            else "(équilibre trivial asymptotiquement stable, extinction)"
        )
    )
    lignes.append("Valeurs propres non nulles de K_reduite:")
    for vp in analyse.valeurs_propres[: parametres.n_populations]:
        if abs(vp.imag) < 1e-12:
            lignes.append(f"  lambda = {vp.real:.6f}")
        else:
            lignes.append(f"  lambda = {vp.real:.6f} {vp.imag:+.6f}j")

    lignes.append("Mode propre dominant à droite (répartition des nouvelles infections):")
    for nom, part in zip(parametres.noms, analyse.distribution_generation):
        lignes.append(f"  {nom}: {100.0 * part:.2f} %")

    lignes.append("Mode propre dominant à gauche (valeur reproductive relative):")
    for nom, val in zip(parametres.noms, analyse.valeurs_reproductives):
        lignes.append(f"  {nom}: {100.0 * val:.2f} %")

    if analyse.elasticites is not None:
        lignes.append("Matrice des élasticités de R_0 (ligne i <- colonne j):")
        lignes.append(np.array2string(analyse.elasticites, precision=4, suppress_small=True))

    if simulation is not None:
        lignes.append(
            f"Erreur maximale de conservation (S + E + I + R - N): "
            f"{simulation.erreur_conservation(parametres.N):.3e}"
        )
        pics = simulation.pics_infectieux()
        attaques = simulation.taux_attaque(parametres.N)
        lignes.append("Résumé de la trajectoire simulée:")
        for i, nom in enumerate(parametres.noms):
            t_pic, amp_pic = pics[nom]
            lignes.append(
                f"  {nom}: pic I = {amp_pic:.2f} individus à t = {t_pic:.2f} j, "
                f"taux d'attaque final = {100.0 * attaques[i]:.2f} %"
            )

    return "\n".join(lignes)


def _executer_demonstration(noms: Sequence[str] | None = None) -> None:
    """Exécute le scénario de référence issu de pseudo_code.py et un scénario 3 hôtes."""
    # Scénario 1: exactement les paramètres de pseudo_code.py (Bovins, Chats)
    params_2 = ParametresSEIR(
        N=np.array([1000.0, 50.0]),
        beta=np.array(
            [
                [0.50, 0.00],
                [0.15, 0.05],
            ]
        ),
        sigma=np.array([1.0 / 3.0, 1.0 / 2.0]),
        gamma=np.array([1.0 / 7.0, 1.0 / 5.0]),
        noms=tuple(noms) if noms is not None else ("Bovins", "Chats"),
    )
    ci_2 = ConditionsInitialesSEIR.depuis_infectes(params_2, I0=[1.0, 0.0])
    analyse_2 = analyser_matrice_transition(params_2)
    sim_2 = resoudre_seir(
        params_2,
        ci_2,
        t_span=(0.0, 100.0),
        t_eval=np.linspace(0.0, 100.0, 501),
    )

    print("=== Scénario 1: exemple de référence (pseudo_code.py) ===")
    print(formater_rapport_analyse(params_2, analyse_2, sim_2))
    print()

    # Scénario 2: système couplé à 3 sous-populations (Volailles, Bovins, Humains)
    # Paramètres illustratifs cohérents avec les ordres de grandeur du dossier H5N1
    # (R0_volailles > 3, R0_bovins > 1, R0_humain ~ 0.05 << 1, spillover unidirectionnel
    # et rétro-couplage très faible).
    params_3 = ParametresSEIR(
        N=np.array([5000.0, 1000.0, 200.0]),
        beta=np.array(
            [
                [0.65, 0.01, 0.00],  # Volailles (exposition intra + retour faible bovin)
                [0.08, 0.30, 0.00],  # Bovins (spillover aviaire + transmission intra-bovine)
                [0.02, 0.04, 0.008],  # Humains exposés (zoonose + R0 interhumain << 1)
            ]
        ),
        sigma=np.array([1.0 / 2.0, 1.0 / 3.0, 1.0 / 4.0]),
        gamma=np.array([1.0 / 5.0, 1.0 / 7.0, 1.0 / 6.0]),
        noms=("Volailles", "Bovins", "Humains exposés"),
    )
    ci_3 = ConditionsInitialesSEIR.depuis_infectes(params_3, I0=[5.0, 0.0, 0.0])
    analyse_3 = analyser_matrice_transition(params_3)
    sim_3 = resoudre_seir(
        params_3,
        ci_3,
        t_span=(0.0, 120.0),
        t_eval=np.linspace(0.0, 120.0, 601),
        methode="Radau",
    )

    print("=== Scénario 2: système couplé à 3 sous-populations (illustratif H5N1) ===")
    print(formater_rapport_analyse(params_3, analyse_3, sim_3))


if __name__ == "__main__":
    _executer_demonstration()
