"""Modèle métapopulationnel SEIR spatial par foyers géographiques.

Ce module étend seir_multihote.py à P foyers géographiques couplés par:
- un noyau gravitaire fondé sur la distance géodésique de Haversine et les
  effectifs locaux,
- des couloirs épidémiologiques documentés (voies migratoires aviaires,
  transferts inter-États de cheptels laitiers ICVI, axes commerciaux),
- des mesures locales de cordon sanitaire (quarantaine réduisant la mobilité
  entrante/sortante et la transmission intra-foyer).

La matrice de transmission spatiale B_spatial (P x P) suit exactement la
convention de seir_multihote.ParametresSEIR, permettant d'appliquer
directement analyser_matrice_transition (K_spatial = F V^{-1}) et
resoudre_seir (SciPy solve_ivp) sans dupliquer le solveur numérique.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from seir_multihote import (
    AnalyseSpectraleNGM,
    ConditionsInitialesSEIR,
    InterventionSanitaire,
    ParametresSEIR,
    ResultatSimulationSEIR,
    analyser_matrice_transition,
    resoudre_seir,
)

FloatArray = NDArray[np.float64]

RAYON_TERRE_KM = 6371.0
REDUCTION_QUARANTAINE_MOBILITE = 0.90
REDUCTION_QUARANTAINE_LOCALE = 0.55
SEUIL_DETECTION_FOYER = 1.0


@dataclass(frozen=True)
class FoyerSpatial:
    """Foyer géographique (patch) d'un territoire métapopulationnel."""

    id: str
    nom: str
    lat: float
    lon: float
    type_hote: str
    N: float
    I0: float = 0.0
    poids_local: float = 1.0
    quarantaine: bool = False
    contexte: str = ""

    def __post_init__(self) -> None:
        if not self.id or not self.nom:
            raise ValueError("Un foyer doit posséder un identifiant et un nom non vides.")
        if not (-90.0 <= self.lat <= 90.0):
            raise ValueError(f"Latitude hors bornes [-90, 90] pour {self.id}: {self.lat}")
        if not (-180.0 <= self.lon <= 180.0):
            raise ValueError(f"Longitude hors bornes [-180, 180] pour {self.id}: {self.lon}")
        if not math.isfinite(self.N) or self.N <= 0.0:
            raise ValueError(f"Effectif N invalide pour {self.id}: {self.N}")
        if not math.isfinite(self.I0) or self.I0 < 0.0 or self.I0 > self.N:
            raise ValueError(f"I0 invalide pour {self.id}: {self.I0} (N={self.N})")
        if not math.isfinite(self.poids_local) or self.poids_local <= 0.0:
            raise ValueError(f"poids_local invalide pour {self.id}: {self.poids_local}")


@dataclass(frozen=True)
class CouloirEpidemiologique:
    """Liaison épidémiologique orientée ou bidirectionnelle entre deux foyers."""

    source: str
    cible: str
    poids: float
    type_couloir: str = "migratoire"
    bidirectionnel: bool = True

    def __post_init__(self) -> None:
        if not self.source or not self.cible or self.source == self.cible:
            raise ValueError("Un couloir doit relier deux foyers distincts.")
        if not math.isfinite(self.poids) or self.poids < 0.0:
            raise ValueError(f"Poids de couloir négatif ou invalide: {self.poids}")


@dataclass(frozen=True)
class ConfigurationTerritoire:
    """Configuration complète d'une carte métapopulationnelle (foyers + couloirs)."""

    id: str
    label: str
    description: str
    distance_echelle_km: float
    exposant_gravite: float
    poids_gravite: float
    couplage_defaut: float
    foyers: tuple[FoyerSpatial, ...]
    couloirs: tuple[CouloirEpidemiologique, ...]

    def __post_init__(self) -> None:
        if len(self.foyers) < 2:
            raise ValueError("Un territoire doit contenir au moins 2 foyers.")
        ids = [f.id for f in self.foyers]
        if len(set(ids)) != len(ids):
            raise ValueError("Les identifiants de foyers doivent être uniques.")
        if self.distance_echelle_km <= 0.0 or self.exposant_gravite <= 0.0:
            raise ValueError("Les paramètres de distance gravitaire doivent être > 0.")
        if self.poids_gravite < 0.0 or self.couplage_defaut < 0.0:
            raise ValueError("Les poids gravitaires et de couplage doivent être >= 0.")
        id_set = set(ids)
        for c in self.couloirs:
            if c.source not in id_set or c.cible not in id_set:
                raise ValueError(
                    f"Couloir ({c.source} -> {c.cible}) référence un foyer inexistant."
                )


@dataclass(frozen=True)
class ResultatSimulationSpatiale:
    """Résultat complet d'une simulation métapopulationnelle spatiale."""

    territoire_id: str
    foyer_ids: tuple[str, ...]
    parametres: ParametresSEIR
    analyse: AnalyseSpectraleNGM
    simulation: ResultatSimulationSEIR
    matrice_couplage: FloatArray
    jours_arrivee: dict[str, float | None]
    beta_base: float
    immunite_eff: float
    couplage_spatial: float


def distance_haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calcule la distance orthodromique en kilomètres entre deux coordonnées WGS84."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi * 0.5) ** 2
        + math.cos(phi1) * math.cos(phi2) * (math.sin(dlam * 0.5) ** 2)
    )
    a = min(1.0, max(0.0, a))
    return 2.0 * RAYON_TERRE_KM * math.asin(math.sqrt(a))


def extraire_parametres_effectifs_scenario(
    parametres_hotes: ParametresSEIR,
    S_eq: ArrayLike | None = None,
) -> tuple[float, float, float, float]:
    """Dérive (beta_base, sigma_eff, gamma_eff, immunite_eff) d'un scénario multi-hôtes.

    La calibration garantit qu'un foyer unitaire isolé reproduit exactement le
    rayon spectral rho(K) et le nombre de reproduction effectif rho(K_eff) du
    système multi-hôtes actif.
    """
    analyse_base = analyser_matrice_transition(parametres_hotes, S_eq=None)
    analyse_eff = analyser_matrice_transition(parametres_hotes, S_eq=S_eq)

    r0_base = analyse_base.rayon_spectral
    r0_eff = analyse_eff.rayon_spectral

    if r0_base > 1e-12 and float(np.sum(analyse_base.distribution_generation)) > 0.0:
        poids = analyse_base.distribution_generation
    else:
        poids = parametres_hotes.N / float(np.sum(parametres_hotes.N))

    sigma_eff = float(np.dot(poids, parametres_hotes.sigma))
    gamma_eff = float(np.dot(poids, parametres_hotes.gamma))
    beta_base = r0_base * gamma_eff

    if S_eq is None:
        immunite_eff = 0.0
    elif r0_base > 1e-12:
        immunite_eff = max(0.0, min(0.99, 1.0 - (r0_eff / r0_base)))
    else:
        s_eq_arr = np.asarray(S_eq, dtype=np.float64)
        immunite_eff = float(
            max(0.0, min(0.99, np.dot(poids, 1.0 - s_eq_arr / parametres_hotes.N)))
        )

    return beta_base, sigma_eff, gamma_eff, immunite_eff


def construire_modele_spatial(
    territoire: ConfigurationTerritoire,
    beta_base: float,
    sigma_eff: float,
    gamma_eff: float,
    immunite_eff: float = 0.0,
    couplage_spatial: float | None = None,
    reduction_quarantaine_mobilite: float = REDUCTION_QUARANTAINE_MOBILITE,
    reduction_quarantaine_locale: float = REDUCTION_QUARANTAINE_LOCALE,
) -> tuple[ParametresSEIR, ConditionsInitialesSEIR, FloatArray, FloatArray]:
    """Assemble ParametresSEIR, ConditionsInitialesSEIR, S_eq et W pour un territoire."""
    if not math.isfinite(beta_base) or beta_base < 0.0:
        raise ValueError("beta_base doit être fini et >= 0.")
    if not math.isfinite(sigma_eff) or sigma_eff <= 0.0:
        raise ValueError("sigma_eff doit être fini et > 0.")
    if not math.isfinite(gamma_eff) or gamma_eff <= 0.0:
        raise ValueError("gamma_eff doit être fini et > 0.")
    if not math.isfinite(immunite_eff) or not (0.0 <= immunite_eff < 1.0):
        raise ValueError("immunite_eff doit appartenir à [0, 1).")

    m_spatial = territoire.couplage_defaut if couplage_spatial is None else float(couplage_spatial)
    if not math.isfinite(m_spatial) or m_spatial < 0.0:
        raise ValueError("couplage_spatial doit être fini et >= 0.")

    foyers = territoire.foyers
    p_count = len(foyers)
    id_to_idx = {f.id: idx for idx, f in enumerate(foyers)}

    N_vec = np.array([f.N for f in foyers], dtype=np.float64)
    n_moy = float(np.mean(N_vec))

    # Matrice des couloirs explicites C[i, j] = flux dirigé de j vers i
    C = np.zeros((p_count, p_count), dtype=np.float64)
    for c in territoire.couloirs:
        j = id_to_idx[c.source]
        i = id_to_idx[c.cible]
        C[i, j] += c.poids
        if c.bidirectionnel:
            C[j, i] += c.poids

    W = np.zeros((p_count, p_count), dtype=np.float64)
    beta_spatial = np.zeros((p_count, p_count), dtype=np.float64)

    for i, fi in enumerate(foyers):
        q_loc_i = (1.0 - reduction_quarantaine_locale) if fi.quarantaine else 1.0
        beta_spatial[i, i] = beta_base * fi.poids_local * q_loc_i

        for j, fj in enumerate(foyers):
            if i == j:
                continue
            d_km = distance_haversine_km(fi.lat, fi.lon, fj.lat, fj.lon)
            grav = ((fi.N / n_moy) ** 0.35 * (fj.N / n_moy) ** 0.35) / (
                (1.0 + d_km / territoire.distance_echelle_km) ** territoire.exposant_gravite
            )
            q_mob = (
                ((1.0 - reduction_quarantaine_mobilite) if fi.quarantaine else 1.0)
                * ((1.0 - reduction_quarantaine_mobilite) if fj.quarantaine else 1.0)
            )
            w_ij = m_spatial * (C[i, j] + territoire.poids_gravite * grav) * q_mob
            W[i, j] = w_ij
            beta_spatial[i, j] = beta_base * w_ij

    params_spatial = ParametresSEIR(
        N=N_vec,
        beta=beta_spatial,
        sigma=np.full(p_count, sigma_eff, dtype=np.float64),
        gamma=np.full(p_count, gamma_eff, dtype=np.float64),
        mu=np.zeros(p_count, dtype=np.float64),
        noms=tuple(f.nom for f in foyers),
    )

    R0_vec = N_vec * immunite_eff
    I0_vec = np.array(
        [min(f.I0, max(0.0, f.N - R0_vec[idx])) for idx, f in enumerate(foyers)],
        dtype=np.float64,
    )
    ci_spatial = ConditionsInitialesSEIR.depuis_infectes(
        params_spatial, I0=I0_vec, R0=R0_vec
    )
    s_eq_spatial = N_vec * (1.0 - immunite_eff)

    return params_spatial, ci_spatial, s_eq_spatial, W


def calculer_flux_inter_foyers(
    resultat: ResultatSimulationSpatiale,
    indice_temps: int,
    intervention: InterventionSanitaire | None = None,
) -> FloatArray:
    """Calcule la matrice des flux instantanés de contagion j -> i à t[indice_temps]."""
    sim = resultat.simulation
    t_val = float(sim.t[indice_temps])
    facteur = 1.0
    if (
        intervention is not None
        and intervention.reduction_transmission > 0.0
        and t_val >= intervention.jour_debut
    ):
        facteur = 1.0 - intervention.reduction_transmission

    S_t = sim.S[:, indice_temps]
    I_t = sim.I[:, indice_temps]
    N = resultat.parametres.N
    beta = resultat.parametres.beta

    p_count = N.size
    flux = np.zeros((p_count, p_count), dtype=np.float64)
    for i in range(p_count):
        for j in range(p_count):
            if i == j:
                continue
            flux[i, j] = facteur * S_t[i] * beta[i, j] * (I_t[j] / N[j])
    return flux


def simuler_propagation_spatiale(
    territoire: ConfigurationTerritoire,
    parametres_hotes: ParametresSEIR,
    horizon: float = 120.0,
    S_eq_hotes: ArrayLike | None = None,
    couplage_spatial: float | None = None,
    intervention: InterventionSanitaire | None = None,
    n_points: int = 241,
    seuil_detection: float = SEUIL_DETECTION_FOYER,
) -> ResultatSimulationSpatiale:
    """Exécute la simulation métapopulationnelle spatiale couplée au scénario actif."""
    beta_base, sigma_eff, gamma_eff, immunite_eff = extraire_parametres_effectifs_scenario(
        parametres_hotes, S_eq=S_eq_hotes
    )
    m_spatial = territoire.couplage_defaut if couplage_spatial is None else float(couplage_spatial)
    params_sp, ci_sp, s_eq_sp, W = construire_modele_spatial(
        territoire=territoire,
        beta_base=beta_base,
        sigma_eff=sigma_eff,
        gamma_eff=gamma_eff,
        immunite_eff=immunite_eff,
        couplage_spatial=m_spatial,
    )
    analyse_sp = analyser_matrice_transition(params_sp, S_eq=s_eq_sp)
    t_eval = np.linspace(0.0, float(horizon), max(2, int(n_points)))
    sim_sp = resoudre_seir(
        params_sp,
        ci_sp,
        t_span=(0.0, float(horizon)),
        t_eval=t_eval,
        intervention=intervention,
    )

    jours_arrivee: dict[str, float | None] = {}
    for idx, foyer in enumerate(territoire.foyers):
        indices = np.where(sim_sp.I[idx] >= seuil_detection)[0]
        if indices.size > 0:
            jours_arrivee[foyer.id] = float(sim_sp.t[int(indices[0])])
        else:
            jours_arrivee[foyer.id] = None

    return ResultatSimulationSpatiale(
        territoire_id=territoire.id,
        foyer_ids=tuple(f.id for f in territoire.foyers),
        parametres=params_sp,
        analyse=analyse_sp,
        simulation=sim_sp,
        matrice_couplage=W,
        jours_arrivee=jours_arrivee,
        beta_base=beta_base,
        immunite_eff=immunite_eff,
        couplage_spatial=m_spatial,
    )


def territoire_depuis_dict(data: dict[str, Any]) -> ConfigurationTerritoire:
    """Construit une ConfigurationTerritoire validée depuis un dictionnaire JSON."""
    foyers = tuple(
        FoyerSpatial(
            id=str(f["id"]),
            nom=str(f["nom"]),
            lat=float(f["lat"]),
            lon=float(f["lon"]),
            type_hote=str(f.get("type_hote", "aviaire")),
            N=float(f["N"]),
            I0=float(f.get("I0", 0.0)),
            poids_local=float(f.get("poids_local", 1.0)),
            quarantaine=bool(f.get("quarantaine", False)),
            contexte=str(f.get("contexte", "")),
        )
        for f in data["foyers"]
    )
    couloirs = tuple(
        CouloirEpidemiologique(
            source=str(c["source"]),
            cible=str(c["cible"]),
            poids=float(c["poids"]),
            type_couloir=str(c.get("type_couloir", "migratoire")),
            bidirectionnel=bool(c.get("bidirectionnel", True)),
        )
        for c in data.get("couloirs", [])
    )
    return ConfigurationTerritoire(
        id=str(data["id"]),
        label=str(data["label"]),
        description=str(data.get("description", "")),
        distance_echelle_km=float(data["distance_echelle_km"]),
        exposant_gravite=float(data.get("exposant_gravite", 1.8)),
        poids_gravite=float(data.get("poids_gravite", 0.35)),
        couplage_defaut=float(data.get("couplage_defaut", 0.06)),
        foyers=foyers,
        couloirs=couloirs,
    )


def territoire_vers_dict(territoire: ConfigurationTerritoire) -> dict[str, Any]:
    """Sérialise une ConfigurationTerritoire en dictionnaire JSON canonique."""
    return {
        "id": territoire.id,
        "label": territoire.label,
        "description": territoire.description,
        "distance_echelle_km": territoire.distance_echelle_km,
        "exposant_gravite": territoire.exposant_gravite,
        "poids_gravite": territoire.poids_gravite,
        "couplage_defaut": territoire.couplage_defaut,
        "foyers": [
            {
                "id": f.id,
                "nom": f.nom,
                "lat": f.lat,
                "lon": f.lon,
                "type_hote": f.type_hote,
                "N": f.N,
                "I0": f.I0,
                "poids_local": f.poids_local,
                "quarantaine": f.quarantaine,
                "contexte": f.contexte,
            }
            for f in territoire.foyers
        ],
        "couloirs": [
            {
                "source": c.source,
                "cible": c.cible,
                "poids": c.poids,
                "type_couloir": c.type_couloir,
                "bidirectionnel": c.bidirectionnel,
            }
            for c in territoire.couloirs
        ],
    }


def construire_territoires_defaut() -> dict[str, ConfigurationTerritoire]:
    """Retourne les trois territoires pré-calibrés (Monde, États-Unis, Europe / France)."""
    monde = ConfigurationTerritoire(
        id="monde",
        label="Monde",
        description="Foyers H5N1 documentés (OMS, FAO, CDC, EFSA) et grands couloirs migratoires ou commerciaux.",
        distance_echelle_km=1800.0,
        exposant_gravite=1.8,
        poids_gravite=0.25,
        couplage_defaut=0.055,
        foyers=(
            FoyerSpatial("us_ca", "Californie (USA)", 36.7, -119.8, "bovin", 2600.0, 8.0, 1.05, False, "Principal bassin laitier américain touché par le génotype B3.13."),
            FoyerSpatial("us_tx", "Texas / Plaines (USA)", 33.8, -101.5, "bovin", 2000.0, 5.0, 1.02, False, "Zone d'émergence initiale de l'épizootie bovine B3.13 en 2024."),
            FoyerSpatial("us_nw", "Nord-Ouest (USA)", 46.6, -120.5, "aviaire", 1500.0, 0.0, 1.00, False, "Couloir Pacifique, détections aviaires D1.1 et cas humains sévères."),
            FoyerSpatial("pe_cl", "Côte Pacifique (Pérou)", -12.0, -77.0, "faune", 1700.0, 0.0, 0.96, False, "Couloir migratoire Pacifique, faune aviaire et mammifères marins."),
            FoyerSpatial("fr_sw", "France (Sud-Ouest)", 44.2, -0.6, "aviaire", 2200.0, 4.0, 1.03, False, "Bassin avicole à haute densité, veille active SpF SAGA et ANSES."),
            FoyerSpatial("eu_nl", "Mer du Nord (NL / DE)", 52.6, 6.2, "aviaire", 2100.0, 0.0, 1.02, False, "Nœud européen de détections EFSA (avifaune et élevages)."),
            FoyerSpatial("uk_gb", "Royaume-Uni", 53.5, -1.5, "faune", 1500.0, 0.0, 0.98, False, "Couloir Atlantique Est, oiseaux marins et élevages côtiers."),
            FoyerSpatial("eg_nile", "Delta du Nil (Égypte)", 30.6, 31.2, "aviaire", 1900.0, 0.0, 1.00, False, "Foyer historique OMS (359 cas, 120 décès cumulés), axe Mer Noire-Méditerranée."),
            FoyerSpatial("kh_vn", "Mékong (Cambodge / VN)", 11.6, 105.0, "aviaire", 2400.0, 5.0, 1.04, False, "Clade 2.3.2.1e endémique en volailles (90 cas, 52 décès cumulés au Cambodge)."),
            FoyerSpatial("id_jv", "Java (Indonésie)", -6.9, 109.0, "aviaire", 2200.0, 0.0, 0.98, False, "Foyer historique OMS (200 cas, 168 décès cumulés), couloir Asie-Australasie."),
            FoyerSpatial("cn_ea", "Est Chine / Corée", 32.5, 118.8, "aviaire", 2900.0, 0.0, 1.03, False, "Forte densité avicole, marchés vivants et couloir Est-Asiatique."),
            FoyerSpatial("za_af", "Afrique australe", -29.5, 25.5, "faune", 1300.0, 0.0, 0.95, False, "Oiseaux côtiers et élevages, extrémité sud du couloir Est-Africain."),
        ),
        couloirs=(
            CouloirEpidemiologique("us_ca", "us_tx", 0.55, "transport"),
            CouloirEpidemiologique("us_ca", "us_nw", 0.50, "migratoire"),
            CouloirEpidemiologique("us_ca", "pe_cl", 0.25, "migratoire"),
            CouloirEpidemiologique("us_tx", "pe_cl", 0.18, "migratoire"),
            CouloirEpidemiologique("us_nw", "uk_gb", 0.16, "migratoire"),
            CouloirEpidemiologique("us_tx", "eu_nl", 0.14, "aerien"),
            CouloirEpidemiologique("uk_gb", "eu_nl", 0.60, "migratoire"),
            CouloirEpidemiologique("uk_gb", "fr_sw", 0.45, "migratoire"),
            CouloirEpidemiologique("eu_nl", "fr_sw", 0.65, "migratoire"),
            CouloirEpidemiologique("fr_sw", "eg_nile", 0.28, "migratoire"),
            CouloirEpidemiologique("eu_nl", "eg_nile", 0.30, "migratoire"),
            CouloirEpidemiologique("eg_nile", "za_af", 0.22, "migratoire"),
            CouloirEpidemiologique("eu_nl", "cn_ea", 0.20, "migratoire"),
            CouloirEpidemiologique("eg_nile", "cn_ea", 0.22, "migratoire"),
            CouloirEpidemiologique("cn_ea", "kh_vn", 0.60, "migratoire"),
            CouloirEpidemiologique("kh_vn", "id_jv", 0.45, "migratoire"),
            CouloirEpidemiologique("cn_ea", "us_nw", 0.20, "migratoire"),
        ),
    )

    usa = ConfigurationTerritoire(
        id="usa",
        label="États-Unis",
        description="Épizootie 2024-2026: réseau laitier inter-États (certificats ICVI, B3.13) et quatre couloirs migratoires aviaires (D1.1).",
        distance_echelle_km=550.0,
        exposant_gravite=1.75,
        poids_gravite=0.30,
        couplage_defaut=0.065,
        foyers=(
            FoyerSpatial("tx", "Texas (Panhandle)", 34.8, -101.8, "bovin", 2200.0, 10.0, 1.04, False, "Épicentre initial du spillover bovin B3.13 détecté en mars 2024."),
            FoyerSpatial("ca", "Californie (Vallée centr.)", 36.6, -119.7, "bovin", 3200.0, 6.0, 1.06, False, "Plus forte concentration d'élevages laitiers touchés (plusieurs centaines de fermes)."),
            FoyerSpatial("id", "Idaho", 43.2, -114.6, "bovin", 1600.0, 0.0, 1.01, False, "Bassin laitier relié par transferts routiers inter-États (ICVI)."),
            FoyerSpatial("co", "Colorado", 39.8, -104.5, "mixte", 1500.0, 0.0, 1.02, False, "Foyers bovins et avicoles, séroprévalence documentée chez travailleurs laitiers."),
            FoyerSpatial("ks", "Kansas / N.-Mexique", 37.8, -100.2, "bovin", 1400.0, 0.0, 1.00, False, "Corridor laitier des Grandes Plaines contigu au Texas."),
            FoyerSpatial("mi", "Michigan", 43.2, -84.6, "bovin", 1700.0, 0.0, 1.01, False, "Foyer laitier précoce semé par transfert de bétail depuis le Texas."),
            FoyerSpatial("ia_mn", "Iowa / Minnesota", 43.1, -93.8, "aviaire", 2400.0, 0.0, 1.03, False, "Premier bassin avicole américain sur le couloir du Mississippi."),
            FoyerSpatial("wa_or", "Washington / Oregon", 46.6, -120.5, "aviaire", 1400.0, 3.0, 1.00, False, "Foyers avicoles D1.1 sur le couloir Pacifique et cas humains graves."),
            FoyerSpatial("la", "Louisiane", 30.9, -91.9, "aviaire", 1200.0, 0.0, 0.97, False, "Delta du Mississippi, premier décès américain documenté (génotype D1.1)."),
            FoyerSpatial("oh_pa", "Ohio / Pennsylvanie", 40.5, -80.4, "aviaire", 1800.0, 0.0, 1.00, False, "Bassin avicole et laitier de l'Est américain."),
            FoyerSpatial("nc_ga", "Carolines / Géorgie", 34.4, -81.8, "aviaire", 2000.0, 0.0, 1.01, False, "Élevages de volailles du Sud-Est sur le couloir Atlantique."),
        ),
        couloirs=(
            CouloirEpidemiologique("tx", "ks", 0.75, "transport"),
            CouloirEpidemiologique("tx", "mi", 0.55, "transport"),
            CouloirEpidemiologique("tx", "id", 0.50, "transport"),
            CouloirEpidemiologique("tx", "co", 0.65, "transport"),
            CouloirEpidemiologique("id", "ca", 0.65, "transport"),
            CouloirEpidemiologique("co", "ca", 0.45, "transport"),
            CouloirEpidemiologique("ks", "ia_mn", 0.50, "transport"),
            CouloirEpidemiologique("mi", "oh_pa", 0.60, "transport"),
            CouloirEpidemiologique("wa_or", "ca", 0.55, "migratoire"),
            CouloirEpidemiologique("wa_or", "id", 0.45, "migratoire"),
            CouloirEpidemiologique("ia_mn", "mi", 0.50, "migratoire"),
            CouloirEpidemiologique("ia_mn", "la", 0.55, "migratoire"),
            CouloirEpidemiologique("ks", "la", 0.35, "migratoire"),
            CouloirEpidemiologique("oh_pa", "nc_ga", 0.55, "migratoire"),
            CouloirEpidemiologique("la", "nc_ga", 0.40, "migratoire"),
        ),
    )

    europe = ConfigurationTerritoire(
        id="europe",
        label="Europe / France",
        description="Bassins avicoles européens (EFSA / SpF) et axes migratoires Atlantique Est, Baltique et Méditerranée.",
        distance_echelle_km=320.0,
        exposant_gravite=1.8,
        poids_gravite=0.35,
        couplage_defaut=0.065,
        foyers=(
            FoyerSpatial("fr_landes", "Sud-Ouest / Landes (FR)", 43.8, -0.6, "aviaire", 2400.0, 8.0, 1.05, False, "Bassin palmipèdes à très forte densité, zone sentinelle nationale."),
            FoyerSpatial("fr_bretagne", "Bretagne / Loire (FR)", 48.1, -2.2, "aviaire", 2600.0, 0.0, 1.04, False, "Premier bassin avicole français sur la façade Atlantique."),
            FoyerSpatial("fr_camargue", "Camargue / Rhône (FR)", 43.6, 4.6, "faune", 1300.0, 0.0, 0.98, False, "Zone humide clé sur la voie migratoire méditerranéenne."),
            FoyerSpatial("nl_be", "Pays-Bas / Flandre", 52.2, 5.3, "aviaire", 2300.0, 5.0, 1.04, False, "Carrefour avicole et littoral Mer du Nord à forte incidence EFSA."),
            FoyerSpatial("de_nord", "Allemagne du Nord", 53.1, 9.2, "aviaire", 2200.0, 0.0, 1.02, False, "Basse-Saxe et côtes Mer du Nord / Baltique."),
            FoyerSpatial("uk_east", "Angleterre Est (UK)", 52.8, 0.2, "faune", 1700.0, 0.0, 1.00, False, "Estuaires côtiers et élevages avicoles de l'Est anglais."),
            FoyerSpatial("it_po", "Plaine du Pô (Italie)", 45.2, 10.9, "aviaire", 2100.0, 0.0, 1.03, False, "Principal bassin avicole italien, historique d'épizooties HPAI."),
            FoyerSpatial("pl_maz", "Pologne (Mazovie)", 52.2, 18.8, "aviaire", 2300.0, 0.0, 1.02, False, "Premier producteur avicole de l'Union européenne."),
            FoyerSpatial("hu_danube", "Bassin du Danube (HU)", 46.8, 19.6, "aviaire", 1600.0, 0.0, 1.00, False, "Axe Mer Noire-Méditerranée, élevages de palmipèdes."),
            FoyerSpatial("es_gal", "Espagne (Castille / Galice)", 41.7, -4.7, "faune", 1500.0, 0.0, 0.96, False, "Prolongement sud du couloir migratoire franco-ibérique."),
        ),
        couloirs=(
            CouloirEpidemiologique("de_nord", "nl_be", 0.70, "migratoire"),
            CouloirEpidemiologique("nl_be", "uk_east", 0.55, "migratoire"),
            CouloirEpidemiologique("nl_be", "fr_bretagne", 0.60, "migratoire"),
            CouloirEpidemiologique("uk_east", "fr_bretagne", 0.45, "migratoire"),
            CouloirEpidemiologique("fr_bretagne", "fr_landes", 0.65, "transport"),
            CouloirEpidemiologique("fr_landes", "es_gal", 0.50, "migratoire"),
            CouloirEpidemiologique("fr_landes", "fr_camargue", 0.45, "migratoire"),
            CouloirEpidemiologique("fr_camargue", "es_gal", 0.35, "migratoire"),
            CouloirEpidemiologique("fr_camargue", "it_po", 0.55, "migratoire"),
            CouloirEpidemiologique("de_nord", "pl_maz", 0.60, "migratoire"),
            CouloirEpidemiologique("pl_maz", "hu_danube", 0.50, "migratoire"),
            CouloirEpidemiologique("hu_danube", "it_po", 0.45, "migratoire"),
        ),
    )

    return {"monde": monde, "usa": usa, "europe": europe}


TERRITOIRES_DEFAUT: dict[str, ConfigurationTerritoire] = construire_territoires_defaut()
