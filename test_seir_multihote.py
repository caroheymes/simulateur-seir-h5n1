"""Suite de tests mathématiques et numériques pour seir_multihote."""

from __future__ import annotations

import numpy as np
import pytest

from seir_multihote import (
    ConditionsInitialesSEIR,
    InterventionSanitaire,
    ParametresSEIR,
    analyser_matrice_transition,
    construire_matrices_fv,
    derivees_seir,
    formater_rapport_analyse,
    jacobienne_seir,
    resoudre_seir,
)


@pytest.fixture
def params_reference_2() -> ParametresSEIR:
    """Paramètres exacts issus de pseudo_code.py (Bovins et Chats)."""
    return ParametresSEIR(
        N=np.array([1000.0, 50.0]),
        beta=np.array(
            [
                [0.50, 0.00],
                [0.15, 0.05],
            ]
        ),
        sigma=np.array([1.0 / 3.0, 1.0 / 2.0]),
        gamma=np.array([1.0 / 7.0, 1.0 / 5.0]),
        noms=("Bovins", "Chats"),
    )


@pytest.fixture
def params_irreductible_3() -> ParametresSEIR:
    """Système fortement couplé et irréductible à 3 sous-populations."""
    return ParametresSEIR(
        N=np.array([5000.0, 1000.0, 200.0]),
        beta=np.array(
            [
                [0.60, 0.04, 0.01],
                [0.10, 0.25, 0.02],
                [0.03, 0.05, 0.08],
            ]
        ),
        sigma=np.array([1.0 / 2.0, 1.0 / 3.0, 1.0 / 4.0]),
        gamma=np.array([1.0 / 5.0, 1.0 / 7.0, 1.0 / 6.0]),
        mu=np.array([0.002, 0.0005, 0.0001]),
        noms=("Volailles", "Bovins", "Humains"),
    )


class TestValidationEntrees:
    """Vérifie le rejet des paramètres biologiquement ou algébriquement invalides."""

    def test_rejet_population_nulle_ou_negative(self) -> None:
        with pytest.raises(ValueError, match="N"):
            ParametresSEIR(
                N=np.array([100.0, 0.0]),
                beta=np.zeros((2, 2)),
                sigma=np.array([0.5, 0.5]),
                gamma=np.array([0.2, 0.2]),
            )

    def test_rejet_beta_negatif(self) -> None:
        with pytest.raises(ValueError, match="beta"):
            ParametresSEIR(
                N=np.array([100.0]),
                beta=np.array([[-0.1]]),
                sigma=np.array([0.5]),
                gamma=np.array([0.2]),
            )

    def test_rejet_forme_beta_incompatible(self) -> None:
        with pytest.raises(ValueError, match="beta"):
            ParametresSEIR(
                N=np.array([100.0, 200.0]),
                beta=np.array([[0.3]]),
                sigma=np.array([0.5, 0.5]),
                gamma=np.array([0.2, 0.2]),
            )

    def test_rejet_conditions_initiales_excedant_N(
        self, params_reference_2: ParametresSEIR
    ) -> None:
        with pytest.raises(ValueError, match="dépasse"):
            ConditionsInitialesSEIR.depuis_infectes(
                params_reference_2, I0=[1001.0, 0.0]
            )

    def test_rejet_s_eq_hors_bornes(
        self, params_reference_2: ParametresSEIR
    ) -> None:
        with pytest.raises(ValueError, match="S_eq"):
            analyser_matrice_transition(
                params_reference_2, S_eq=np.array([1200.0, 50.0])
            )


class TestAnalyseSpectraleNGM:
    """Vérifie la construction de F, V, K = F V^{-1} et ses propriétés spectrales."""

    def test_cas_scalaire_sans_et_avec_demographie(self) -> None:
        beta_val = 0.6
        sigma_val = 0.25
        gamma_val = 0.15

        # Sans démographie (mu = 0)
        p0 = ParametresSEIR(
            N=np.array([1000.0]),
            beta=np.array([[beta_val]]),
            sigma=np.array([sigma_val]),
            gamma=np.array([gamma_val]),
        )
        a0 = analyser_matrice_transition(p0)
        r0_exact = beta_val / gamma_val
        assert np.isclose(a0.rayon_spectral, r0_exact, rtol=1e-12)
        assert np.allclose(a0.K, np.array([[r0_exact, r0_exact], [0.0, 0.0]]))
        assert np.allclose(a0.vecteur_propre_dominant_droit, np.array([1.0, 0.0]))
        assert np.allclose(
            a0.vecteur_propre_dominant_gauche,
            np.array([1.0, 1.0]) / np.sqrt(2.0),
        )

        # Avec démographie (mu > 0): survie à l'incubation sigma / (sigma + mu)
        mu_val = 0.05
        p_mu = ParametresSEIR(
            N=np.array([1000.0]),
            beta=np.array([[beta_val]]),
            sigma=np.array([sigma_val]),
            gamma=np.array([gamma_val]),
            mu=np.array([mu_val]),
        )
        a_mu = analyser_matrice_transition(p_mu)
        r0_mu_exact = (beta_val / (gamma_val + mu_val)) * (
            sigma_val / (sigma_val + mu_val)
        )
        assert np.isclose(a_mu.rayon_spectral, r0_mu_exact, rtol=1e-12)

        # Seuil d'immunité collective S_eq = N / R0 => R_eff = 1 et s(F - V) = 0
        s_seuil = p_mu.N / r0_mu_exact
        a_seuil = analyser_matrice_transition(p_mu, S_eq=s_seuil)
        assert np.isclose(a_seuil.rayon_spectral, 1.0, atol=1e-12)
        assert np.isclose(a_seuil.abscisse_spectrale_fv, 0.0, atol=1e-12)

    def test_cas_reference_triangulaire_pseudo_code(
        self, params_reference_2: ParametresSEIR
    ) -> None:
        analyse = analyser_matrice_transition(params_reference_2)

        # K_S = [[3.5, 0], [0.0525, 0.25]]
        k_attendue = np.array([[3.5, 0.0], [0.0525, 0.25]])
        assert np.allclose(analyse.K_reduite, k_attendue, rtol=1e-12, atol=1e-12)
        assert np.isclose(analyse.rayon_spectral, 3.5, rtol=1e-12)

        # Identité exacte K @ V = F
        assert np.allclose(analyse.K @ analyse.V, analyse.F, rtol=1e-12, atol=1e-12)

        # Vérification des vecteurs propres dominants exacts
        ratio_chat_bovin = 0.0525 / (3.5 - 0.25)  # 21 / 1300
        u_e_attendu = np.array([1.0, ratio_chat_bovin])
        u_e_attendu /= np.linalg.norm(u_e_attendu)
        assert np.allclose(
            analyse.vecteur_propre_dominant_droit,
            np.concatenate([u_e_attendu, np.zeros(2)]),
            rtol=1e-12,
            atol=1e-12,
        )
        # Vecteur propre gauche dominant: w_E = (1, 0), w_I = w_E (car mu = 0)
        assert np.allclose(
            analyse.vecteur_propre_dominant_gauche,
            np.array([1.0, 0.0, 1.0, 0.0]) / np.sqrt(2.0),
            rtol=1e-12,
            atol=1e-12,
        )

        # Sensibilité exacte par rapport à une rétro-transmission chat -> bovin
        assert analyse.sensibilites is not None
        assert analyse.elasticites is not None
        assert np.isclose(analyse.sensibilites[0, 1], ratio_chat_bovin, rtol=1e-12)
        assert np.allclose(
            analyse.elasticites, np.array([[1.0, 0.0], [0.0, 0.0]]), atol=1e-12
        )

    def test_equations_propres_completes_et_sensibilites_numeriques(
        self, params_irreductible_3: ParametresSEIR
    ) -> None:
        analyse = analyser_matrice_transition(params_irreductible_3)
        K = analyse.K

        # Chaque paire propre (droite et gauche) doit satisfaire la définition
        for idx, lam in enumerate(analyse.valeurs_propres):
            v = analyse.vecteurs_propres_droits[:, idx]
            w = analyse.vecteurs_propres_gauches[:, idx]
            assert np.allclose(K @ v, lam * v, rtol=1e-11, atol=1e-12)
            assert np.allclose(w.conj().T @ K, lam * w.conj().T, rtol=1e-11, atol=1e-12)

        # Mode dominant strictement positif (Perron-Frobenius pour matrice irréductible)
        n = params_irreductible_3.n_populations
        assert np.all(analyse.distribution_generation > 0.0)
        assert np.all(analyse.valeurs_reproductives > 0.0)
        assert np.isclose(np.sum(analyse.distribution_generation), 1.0, atol=1e-12)
        assert np.isclose(np.sum(analyse.valeurs_reproductives), 1.0, atol=1e-12)

        # Vérification des sensibilités par différences finies centrées sur K_reduite
        assert analyse.sensibilites is not None
        assert analyse.elasticites is not None
        assert np.isclose(np.sum(analyse.elasticites), 1.0, rtol=1e-12)

        eps = 1e-7
        K_s = analyse.K_reduite
        for i in range(n):
            for j in range(n):
                K_plus = K_s.copy()
                K_moins = K_s.copy()
                K_plus[i, j] += eps
                K_moins[i, j] -= eps
                r_plus = float(np.max(np.abs(np.linalg.eigvals(K_plus))))
                r_moins = float(np.max(np.abs(np.linalg.eigvals(K_moins))))
                deriv_num = (r_plus - r_moins) / (2.0 * eps)
                assert np.isclose(
                    analyse.sensibilites[i, j], deriv_num, rtol=1e-5, atol=1e-7
                )

    def test_matrice_periodique_selectionne_valeur_propre_positive(self) -> None:
        # Couplage purement croisé (biparti): spectre {+R_0, -R_0}
        params = ParametresSEIR(
            N=np.array([500.0, 200.0]),
            beta=np.array([[0.0, 0.8], [0.4, 0.0]]),
            sigma=np.array([0.5, 0.5]),
            gamma=np.array([0.2, 0.25]),
        )
        analyse = analyser_matrice_transition(params)
        r0_attendu = np.sqrt((0.8 / 0.25) * (0.4 / 0.2))

        assert np.isclose(analyse.rayon_spectral, r0_attendu, rtol=1e-12)
        assert np.isclose(analyse.valeurs_propres[0].real, r0_attendu, rtol=1e-12)
        assert np.isclose(analyse.valeurs_propres[0].imag, 0.0, atol=1e-12)
        assert np.all(analyse.distribution_generation > 0.0)
        assert np.all(analyse.valeurs_reproductives > 0.0)

    def test_invariance_spectre_proportions_et_mise_a_echelle_vecteur_propre(
        self,
    ) -> None:
        beta = np.array([[0.4, 0.15], [0.2, 0.1]])
        gamma = np.array([0.2, 0.25])
        sigma = np.array([0.5, 0.4])

        p_egal = ParametresSEIR(
            N=np.array([1.0, 1.0]), beta=beta, sigma=sigma, gamma=gamma
        )
        p_echelle = ParametresSEIR(
            N=np.array([2500.0, 100.0]), beta=beta, sigma=sigma, gamma=gamma
        )
        a_egal = analyser_matrice_transition(p_egal)
        a_echelle = analyser_matrice_transition(p_echelle)

        # Le rayon spectral est invariant par changement d'effectifs N
        assert np.isclose(a_egal.rayon_spectral, a_echelle.rayon_spectral, rtol=1e-12)

        # Le vecteur propre en effectifs est proportionnel à diag(N) @ u_prop
        u_attendu = p_echelle.N * a_egal.vecteur_propre_dominant_droit[:2]
        u_attendu /= np.linalg.norm(u_attendu)
        assert np.allclose(
            a_echelle.vecteur_propre_dominant_droit[:2], u_attendu, rtol=1e-12
        )

    def test_cas_degeneres_transmission_nulle_et_valeur_propre_double(self) -> None:
        # Cas 1: transmission nulle
        p_nul = ParametresSEIR(
            N=np.array([100.0, 100.0]),
            beta=np.zeros((2, 2)),
            sigma=np.array([0.5, 0.5]),
            gamma=np.array([0.2, 0.2]),
        )
        a_nul = analyser_matrice_transition(p_nul)
        assert a_nul.rayon_spectral == 0.0
        assert a_nul.sensibilites is None
        assert a_nul.elasticites is None
        assert a_nul.abscisse_spectrale_fv < 0.0

        # Cas 2: deux sous-populations identiques découplées (valeur propre double)
        p_double = ParametresSEIR(
            N=np.array([100.0, 100.0]),
            beta=np.array([[0.4, 0.0], [0.0, 0.4]]),
            sigma=np.array([0.5, 0.5]),
            gamma=np.array([0.2, 0.2]),
        )
        a_double = analyser_matrice_transition(p_double)
        assert np.isclose(a_double.rayon_spectral, 2.0, rtol=1e-12)
        assert a_double.sensibilites is None
        assert a_double.elasticites is None


class TestDynamiqueEtJacobienne:
    """Vérifie la résolution EDO, la jacobienne analytique et le seuil R0 = 1."""

    def test_jacobienne_analytique_vs_differences_finies_et_bloc_fv(
        self, params_irreductible_3: ParametresSEIR
    ) -> None:
        n = params_irreductible_3.n_populations
        # 1. Comparaison au DFE: le bloc (E, I) de J(x*) vaut exactement F - V
        y_dfe = np.concatenate(
            [params_irreductible_3.N, np.zeros(n), np.zeros(n), np.zeros(n)]
        )
        J_dfe = jacobienne_seir(0.0, y_dfe, params_irreductible_3)
        F, V = construire_matrices_fv(params_irreductible_3)
        assert np.allclose(
            J_dfe[n : 3 * n, n : 3 * n], F - V, rtol=1e-12, atol=1e-12
        )

        # 2. Comparaison en un point non trivial contre les différences finies
        y_test = np.array(
            [
                4200.0, 810.0, 175.0,  # S
                120.0, 40.0, 5.0,      # E
                230.0, 60.0, 8.0,      # I
                450.0, 90.0, 12.0,     # R
            ]
        )
        J_ana = jacobienne_seir(0.0, y_test, params_irreductible_3)
        eps = 1e-6
        J_num = np.zeros_like(J_ana)
        for col in range(4 * n):
            dy = np.zeros(4 * n)
            dy[col] = eps
            f_plus = derivees_seir(0.0, y_test + dy, params_irreductible_3)
            f_moins = derivees_seir(0.0, y_test - dy, params_irreductible_3)
            J_num[:, col] = (f_plus - f_moins) / (2.0 * eps)

        assert np.allclose(J_ana, J_num, rtol=1e-6, atol=1e-8)

    def test_conservation_et_coherence_rk45_radau(
        self, params_irreductible_3: ParametresSEIR
    ) -> None:
        ci = ConditionsInitialesSEIR.depuis_infectes(
            params_irreductible_3, I0=[10.0, 2.0, 0.0]
        )
        t_eval = np.linspace(0.0, 80.0, 201)

        sim_rk = resoudre_seir(
            params_irreductible_3, ci, t_span=(0.0, 80.0), t_eval=t_eval, methode="RK45"
        )
        sim_radau = resoudre_seir(
            params_irreductible_3, ci, t_span=(0.0, 80.0), t_eval=t_eval, methode="Radau"
        )

        assert sim_rk.erreur_conservation(params_irreductible_3.N) < 1e-9
        assert sim_radau.erreur_conservation(params_irreductible_3.N) < 1e-9
        assert np.all(sim_rk.S >= -1e-9)
        assert np.all(sim_rk.E >= -1e-9)
        assert np.all(sim_rk.I >= -1e-9)
        assert np.all(sim_rk.R >= -1e-9)
        assert np.allclose(sim_rk.I, sim_radau.I, rtol=1e-5, atol=1e-5)

    def test_theoreme_seuil_sous_critique_vs_sur_critique(self) -> None:
        # Régime sous-critique: R0 < 1 => s(F - V) < 0 et extinction
        p_sous = ParametresSEIR(
            N=np.array([1000.0, 500.0]),
            beta=np.array([[0.10, 0.05], [0.04, 0.08]]),
            sigma=np.array([0.5, 0.4]),
            gamma=np.array([0.25, 0.20]),
        )
        a_sous = analyser_matrice_transition(p_sous)
        assert a_sous.rayon_spectral < 1.0
        assert a_sous.abscisse_spectrale_fv < 0.0

        ci_sous = ConditionsInitialesSEIR.depuis_infectes(p_sous, I0=[1.0, 0.5])
        sim_sous = resoudre_seir(p_sous, ci_sous, t_span=(0.0, 150.0))
        assert np.all(sim_sous.I[:, -1] < 1e-4)
        assert np.all(sim_sous.taux_attaque(p_sous.N) < 0.02)

        # Régime sur-critique: R0 > 1 => s(F - V) > 0 et poussée épidémique
        p_sur = ParametresSEIR(
            N=np.array([1000.0, 500.0]),
            beta=np.array([[0.50, 0.15], [0.12, 0.30]]),
            sigma=np.array([0.5, 0.4]),
            gamma=np.array([0.20, 0.20]),
        )
        a_sur = analyser_matrice_transition(p_sur)
        assert a_sur.rayon_spectral > 1.0
        assert a_sur.abscisse_spectrale_fv > 0.0

        ci_sur = ConditionsInitialesSEIR.depuis_infectes(p_sur, I0=[1.0, 0.0])
        sim_sur = resoudre_seir(
            p_sur, ci_sur, t_span=(0.0, 120.0), t_eval=np.linspace(0.0, 120.0, 481)
        )
        assert np.all(sim_sur.taux_attaque(p_sur.N) > 0.50)

    def test_formatage_rapport(self, params_reference_2: ParametresSEIR) -> None:
        analyse = analyser_matrice_transition(params_reference_2)
        ci = ConditionsInitialesSEIR.depuis_infectes(params_reference_2, I0=[1.0, 0.0])
        sim = resoudre_seir(
            params_reference_2,
            ci,
            t_span=(0.0, 50.0),
            t_eval=np.linspace(0.0, 50.0, 101),
        )
        rapport = formater_rapport_analyse(params_reference_2, analyse, sim)
        assert "Rayon spectral" in rapport
        assert "3.500000" in rapport
        assert "Bovins" in rapport
        assert "Chats" in rapport

    def test_intervention_sanitaire_reduit_pic_et_taux_attaque(
        self, params_reference_2: ParametresSEIR
    ) -> None:
        ci = ConditionsInitialesSEIR.depuis_infectes(params_reference_2, I0=[1.0, 0.0])
        t_eval = np.linspace(0.0, 100.0, 201)
        sim_sans = resoudre_seir(
            params_reference_2, ci, t_span=(0.0, 100.0), t_eval=t_eval
        )
        intervention = InterventionSanitaire(jour_debut=15.0, reduction_transmission=0.60)
        sim_avec = resoudre_seir(
            params_reference_2,
            ci,
            t_span=(0.0, 100.0),
            t_eval=t_eval,
            intervention=intervention,
        )
        assert sim_avec.erreur_conservation(params_reference_2.N) < 1e-9
        assert sim_avec.taux_attaque(params_reference_2.N)[0] < sim_sans.taux_attaque(
            params_reference_2.N
        )[0]
        assert np.max(sim_avec.I[0]) < np.max(sim_sans.I[0])

    def test_taux_attaque_exclut_immunite_initiale(
        self, params_reference_2: ParametresSEIR
    ) -> None:
        # 80 % de bovins immunisés au départ: R_eff = 3.5 * 0.2 = 0.7 < 1
        r0_init = np.array([800.0, 0.0])
        ci = ConditionsInitialesSEIR.depuis_infectes(
            params_reference_2, I0=[1.0, 0.0], R0=r0_init
        )
        sim = resoudre_seir(
            params_reference_2,
            ci,
            t_span=(0.0, 100.0),
            t_eval=np.linspace(0.0, 100.0, 201),
        )
        # Le taux d'attaque doit rester très faible (< 2 %), sans compter R0 = 80 %
        assert sim.taux_attaque(params_reference_2.N)[0] < 0.02


