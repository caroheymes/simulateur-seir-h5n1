"""Suite de tests unitaires pour le modèle métapopulationnel seir_spatial."""

from __future__ import annotations

import numpy as np
import pytest

from seir_multihote import InterventionSanitaire, ParametresSEIR, analyser_matrice_transition
from seir_spatial import (
    TERRITOIRES_DEFAUT,
    ConfigurationTerritoire,
    CouloirEpidemiologique,
    FoyerSpatial,
    calculer_flux_inter_foyers,
    construire_modele_spatial,
    distance_haversine_km,
    extraire_parametres_effectifs_scenario,
    simuler_propagation_spatiale,
    territoire_depuis_dict,
    territoire_vers_dict,
)


@pytest.fixture
def params_h2() -> ParametresSEIR:
    """Scénario H2 (Volailles, Bovins, Humains exposés)."""
    return ParametresSEIR(
        N=np.array([5000.0, 1000.0, 200.0]),
        beta=np.array(
            [
                [0.65, 0.01, 0.0],
                [0.08, 0.30, 0.0],
                [0.02, 0.04, 0.0077],
            ]
        ),
        sigma=np.array([0.5, 1.0 / 3.0, 0.25]),
        gamma=np.array([0.2, 1.0 / 7.0, 1.0 / 6.0]),
        noms=("Volailles", "Bovins", "Humains exposés"),
    )


class TestGeodesieEtValidation:
    """Vérifie la distance de Haversine et le rejet des configurations invalides."""

    def test_haversine_distances_connues(self) -> None:
        assert distance_haversine_km(48.8566, 2.3522, 48.8566, 2.3522) == 0.0
        d_paris_ny = distance_haversine_km(48.8566, 2.3522, 40.7128, -74.0060)
        assert 5800.0 < d_paris_ny < 5870.0
        # Symétrie
        d_ny_paris = distance_haversine_km(40.7128, -74.0060, 48.8566, 2.3522)
        assert np.isclose(d_paris_ny, d_ny_paris, rtol=1e-12)

    def test_rejet_foyer_ou_couloir_invalide(self) -> None:
        with pytest.raises(ValueError, match="Latitude"):
            FoyerSpatial("x", "Invalide", 95.0, 0.0, "aviaire", 1000.0)
        with pytest.raises(ValueError, match="I0"):
            FoyerSpatial("x", "Invalide", 10.0, 10.0, "aviaire", 100.0, I0=150.0)
        with pytest.raises(ValueError, match="distincts"):
            CouloirEpidemiologique("a", "a", 0.5)

    def test_serialisation_territoires_aller_retour(self) -> None:
        for tid, terr in TERRITOIRES_DEFAUT.items():
            d = territoire_vers_dict(terr)
            terr2 = territoire_depuis_dict(d)
            assert terr2 == terr
            assert terr2.id == tid


class TestCouplageEtPropagationSpatiale:
    """Vérifie le couplage multi-hôtes -> spatial, la conservation et la quarantaine."""

    def test_extraction_preserve_exactement_r0_et_reff(
        self, params_h2: ParametresSEIR
    ) -> None:
        s_eq_h5 = params_h2.N * np.array([0.25, 0.40, 1.0])
        analyse_base = analyser_matrice_transition(params_h2, S_eq=None)
        analyse_eff = analyser_matrice_transition(params_h2, S_eq=s_eq_h5)

        beta_base, sigma_eff, gamma_eff, imm_eff = extraire_parametres_effectifs_scenario(
            params_h2, S_eq=s_eq_h5
        )
        assert sigma_eff > 0.0 and gamma_eff > 0.0
        assert np.isclose(beta_base / gamma_eff, analyse_base.rayon_spectral, rtol=1e-12)
        assert np.isclose(
            (beta_base / gamma_eff) * (1.0 - imm_eff),
            analyse_eff.rayon_spectral,
            rtol=1e-12,
        )

    def test_couplage_nul_empeche_toute_propagation_hors_foyers_initiaux(
        self, params_h2: ParametresSEIR
    ) -> None:
        terr = TERRITOIRES_DEFAUT["europe"]
        res = simuler_propagation_spatiale(
            terr, params_h2, horizon=90.0, couplage_spatial=0.0
        )
        assert res.simulation.erreur_conservation(res.parametres.N) < 1e-9
        for idx, foyer in enumerate(terr.foyers):
            if foyer.I0 == 0.0:
                assert float(np.max(res.simulation.I[idx])) < 1e-12
                assert res.jours_arrivee[foyer.id] is None
            else:
                assert float(np.max(res.simulation.I[idx])) > foyer.I0

    def test_propagation_active_et_conservation_sur_les_trois_territoires(
        self, params_h2: ParametresSEIR
    ) -> None:
        for tid, terr in TERRITOIRES_DEFAUT.items():
            res = simuler_propagation_spatiale(terr, params_h2, horizon=120.0)
            assert res.simulation.erreur_conservation(res.parametres.N) < 1e-8, tid
            assert res.analyse.rayon_spectral > 3.0
            # Tous les foyers doivent finir par être atteints sous H2 sans contrôle
            foyers_atteints = [fid for fid, j in res.jours_arrivee.items() if j is not None]
            assert len(foyers_atteints) == len(terr.foyers), tid
            # Flux inter-foyers strictement positifs au milieu de la vague
            flux = calculer_flux_inter_foyers(res, indice_temps=40)
            assert float(np.max(flux)) > 0.0
            assert np.all(np.diag(flux) == 0.0)

    def test_cordon_sanitaire_freine_la_vague_et_reduit_flux(
        self, params_h2: ParametresSEIR
    ) -> None:
        terr = TERRITOIRES_DEFAUT["usa"]
        res_libre = simuler_propagation_spatiale(terr, params_h2, horizon=100.0)

        # Mise en quarantaine des foyers initiaux (Texas, Californie, Washington/Oregon)
        foyers_q = tuple(
            FoyerSpatial(
                id=f.id,
                nom=f.nom,
                lat=f.lat,
                lon=f.lon,
                type_hote=f.type_hote,
                N=f.N,
                I0=f.I0,
                poids_local=f.poids_local,
                quarantaine=(f.I0 > 0.0),
                contexte=f.contexte,
            )
            for f in terr.foyers
        )
        terr_q = ConfigurationTerritoire(
            id=terr.id,
            label=terr.label,
            description=terr.description,
            distance_echelle_km=terr.distance_echelle_km,
            exposant_gravite=terr.exposant_gravite,
            poids_gravite=terr.poids_gravite,
            couplage_defaut=terr.couplage_defaut,
            foyers=foyers_q,
            couloirs=terr.couloirs,
        )
        res_q = simuler_propagation_spatiale(terr_q, params_h2, horizon=100.0)

        # L'arrivée au Michigan doit être nettement retardée sous cordon sanitaire
        arr_mi_libre = res_libre.jours_arrivee["mi"]
        arr_mi_q = res_q.jours_arrivee["mi"]
        assert arr_mi_libre is not None
        assert arr_mi_q is None or arr_mi_q > arr_mi_libre + 5.0

        # Le flux sortant des foyers initiaux en début de vague (j10) chute fortement
        idx_j10 = int(np.argmin(np.abs(res_libre.simulation.t - 10.0)))
        flux_libre = calculer_flux_inter_foyers(res_libre, idx_j10)
        flux_q = calculer_flux_inter_foyers(res_q, idx_j10)
        assert float(np.sum(flux_q[:, 0])) < 0.15 * float(np.sum(flux_libre[:, 0]))

    def test_scenario_controle_h5_eteint_la_propagation(
        self, params_h2: ParametresSEIR
    ) -> None:
        terr = TERRITOIRES_DEFAUT["monde"]
        s_eq_h5 = params_h2.N * np.array([0.25, 0.40, 1.0])
        intervention_h5 = InterventionSanitaire(jour_debut=10.0, reduction_transmission=0.50)

        res = simuler_propagation_spatiale(
            terr,
            params_h2,
            horizon=120.0,
            S_eq_hotes=s_eq_h5,
            intervention=intervention_h5,
        )
        # Avec H5 (immunité + bio-sécurité j10), la vague reste sous-critique et s'éteint
        assert float(np.max(res.simulation.I[:, -1])) < 0.05
        # Les foyers non semés au départ restent quasiment indemnes
        attaques = res.simulation.taux_attaque(res.parametres.N)
        assert float(np.max(attaques)) < 0.02
