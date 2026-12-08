"""Seuils opérationnels de surveillance grippale: MEM corrigé (Bracher-Littek) et MASS.

Ce module implémente de manière déterministe et reproductible:
1. La méthode MEM (Moving Epidemic Method, Vega et al. 2013, 2015) dans sa
   configuration par défaut (n = 30/m taux maximaux par saison, quantiles
   normaux) et dans sa version statistiquement corrigée selon Bracher et Littek
   (2024/2025, J R Stat Soc Ser A): un seul pic annuel (n = 1), transformation
   logarithmique, quantiles prédictifs de Student (facteur sqrt(1 + 1/m) * t_{m-1})
   et exclusion explicite des saisons perturbées COVID-19 (2020-2022).
2. Le dispositif français MASS (Multi-source and Multi-method Application for
   Surveillance, Pelat et al. 2017, Santé publique France): 3 flux cliniques
   (Sentinelles médecine de ville, SOS Médecins, OSCOUR urgences) croisés avec
   3 modèles statistiques sur 5 saisons historiques (régression périodique de
   Serfling écrêtée au 85e percentile, régression périodique robuste par IRLS de
   Huber sans écrêtage, modèle de Markov caché gaussien à 2 états initialisé au
   80e percentile), synthétisés en proportion d'alarmes p = n_a / 9 (< 40 %,
   40 à < 100 %, 100 %) avec porte optionnelle de positivité virologique ECDC
   (>= 10 %).
3. La conversion d'une trajectoire compartimentale SEIR multi-hôtes en taux
   d'incidence hebdomadaire de syndromes grippaux (ILI) médicalisés pour
   100 000 habitants, en tenant compte des fractions asymptomatique/subclinique
   et du recours aux soins.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from seir_multihote import ParametresSEIR, ResultatSimulationSEIR

FloatArray = NDArray[np.float64]

Z_95_UNILATERAL = float(stats.norm.ppf(0.95))
Z_40 = float(stats.norm.ppf(0.40))
Z_90 = float(stats.norm.ppf(0.90))
Z_975 = float(stats.norm.ppf(0.975))
SEUIL_VIROLOGIQUE_ECDC = 0.10
FOND_NON_GRIPPAL_DEFAUT = 22.0
FRACTION_CONSULTATION_DEFAUT = 0.12
PERIODE_ANNUELLE_SEMAINES = 52.0
SEMAINES_HIVER_MEM = 33

ORDRE_NIVEAUX_MEM: dict[str, int] = {
    "ligne_base": 0,
    "faible": 1,
    "moyen": 2,
    "eleve": 3,
    "tres_eleve": 4,
}

ORDRE_PHASES_MASS: dict[str, int] = {
    "inter_epidemique": 0,
    "post_epidemique": 1,
    "pre_epidemique": 2,
    "epidemique": 3,
}


@dataclass(frozen=True)
class SaisonHistorique:
    """Série hebdomadaire (52 semaines, S40 à S39) d'incidence ILI / 100 000."""

    label: str
    taux_hebdo: tuple[float, ...]
    perturbee_covid: bool = False
    sous_type: str = ""

    def __post_init__(self) -> None:
        if not self.label:
            raise ValueError("Le libellé d'une saison historique ne peut pas être vide.")
        if len(self.taux_hebdo) < SEMAINES_HIVER_MEM:
            raise ValueError(
                f"La saison {self.label} doit contenir au moins {SEMAINES_HIVER_MEM} semaines."
            )
        if any((not math.isfinite(x)) or x < 0.0 for x in self.taux_hebdo):
            raise ValueError(f"Taux hebdomadaire négatif ou non fini dans la saison {self.label}.")


@dataclass(frozen=True)
class SeuilsMEM:
    """Seuils épidémique et d'intensité produits par MEM (défaut ou corrigé)."""

    methode: str
    nb_saisons: int
    n_par_saison: int
    exclure_covid: bool
    seuil_epidemique: float
    seuil_post_epidemique: float
    seuil_moyen: float
    seuil_eleve: float
    seuil_tres_eleve: float
    moyenne_log: float
    ecart_type_log: float
    facteur_quantile_tres_eleve: float


@dataclass(frozen=True)
class ResultatEvaluationMEM:
    """Comparaison d'une courbe hebdomadaire face à MEM corrigé et MEM défaut."""

    seuils_corrige: SeuilsMEM
    seuils_defaut: SeuilsMEM
    niveau_max_corrige: str
    niveau_max_defaut: str
    surclassification_defaut: bool
    semaine_debut_corrige: int | None
    semaine_debut_defaut: int | None
    semaine_pic: int
    pic_incidence: float
    niveaux_hebdo_corrige: tuple[str, ...]
    niveaux_hebdo_defaut: tuple[str, ...]


@dataclass(frozen=True)
class ResultatAlarmeMASS:
    """Synthèse hebdomadaire multi-sources (3 flux x 3 modèles) du dispositif MASS."""

    semaines: tuple[int, ...]
    incidence_sentinelles: tuple[float, ...]
    incidence_sos_medecins: tuple[float, ...]
    incidence_oscour: tuple[float, ...]
    positivite_virologique: tuple[float, ...]
    alarmes_par_semaine: tuple[int, ...]
    proportions_alarmes: tuple[float, ...]
    detail_modeles: dict[str, tuple[int, ...]]
    phases_hebdo: tuple[str, ...]
    phase_max: str
    semaine_pre_epidemique: int | None
    semaine_epidemique: int | None
    nb_semaines_epidemiques: int
    filtre_virologique_ecdc: bool
    exclure_covid: bool
    seuils_serfling_sentinelles: tuple[float, ...]


def _construire_courbe_saison(
    pic: float,
    semaine_pic: float,
    largeur: float,
    fond_hiver: float,
    fond_ete: float,
    pic_secondaire: float = 0.0,
    decalage_secondaire: float = 4.5,
) -> tuple[float, ...]:
    """Construit une saison annuelle synthétique calibrée sur l'échelle Sentinelles (S40-S39)."""
    valeurs: list[float] = []
    for w in range(52):
        # Modulation saisonnière douce du bruit de fond non grippal (max hiver S01-S05, min été S30)
        phase_hiver = 0.5 * (1.0 + math.cos(2.0 * math.pi * (w - 14.0) / 52.0))
        fond = fond_ete + (fond_hiver - fond_ete) * phase_hiver
        vague = (pic - fond_hiver) * math.exp(-0.5 * ((w - semaine_pic) / largeur) ** 2)
        if pic_secondaire > 0.0:
            vague += pic_secondaire * math.exp(
                -0.5 * ((w - (semaine_pic + decalage_secondaire)) / (largeur * 0.85)) ** 2
            )
        valeurs.append(round(max(2.0, fond + max(0.0, vague)), 2))
    return tuple(valeurs)


# Jeu historique calibré sur les ordres de grandeur du Réseau Sentinelles France (ILI / 100 000 hab.),
# comprenant 6 saisons hivernales régulières (hors pandémie 2009) et 2 saisons perturbées COVID-19.
SAISONS_HISTORIQUES_DEFAUT: tuple[SaisonHistorique, ...] = (
    SaisonHistorique(
        label="2015-2016",
        taux_hebdo=_construire_courbe_saison(
            pic=305.0, semaine_pic=19.0, largeur=2.9, fond_hiver=24.0, fond_ete=10.0, pic_secondaire=38.0
        ),
        perturbee_covid=False,
        sous_type="A(H1N1)pdm09 + B",
    ),
    SaisonHistorique(
        label="2016-2017",
        taux_hebdo=_construire_courbe_saison(
            pic=418.0, semaine_pic=14.5, largeur=2.5, fond_hiver=26.0, fond_ete=11.0
        ),
        perturbee_covid=False,
        sous_type="A(H3N2)",
    ),
    SaisonHistorique(
        label="2017-2018",
        taux_hebdo=_construire_courbe_saison(
            pic=352.0, semaine_pic=13.5, largeur=2.8, fond_hiver=25.0, fond_ete=10.0, pic_secondaire=55.0
        ),
        perturbee_covid=False,
        sous_type="A(H1N1)pdm09 + B/Yamagata",
    ),
    SaisonHistorique(
        label="2018-2019",
        taux_hebdo=_construire_courbe_saison(
            pic=368.0, semaine_pic=18.0, largeur=2.4, fond_hiver=23.0, fond_ete=10.0
        ),
        perturbee_covid=False,
        sous_type="A(H3N2) + A(H1N1)pdm09",
    ),
    SaisonHistorique(
        label="2019-2020",
        taux_hebdo=_construire_courbe_saison(
            pic=272.0, semaine_pic=17.5, largeur=2.6, fond_hiver=24.0, fond_ete=9.0
        ),
        perturbee_covid=False,
        sous_type="A(H1N1)pdm09 + B/Victoria",
    ),
    SaisonHistorique(
        label="2020-2021",
        taux_hebdo=_construire_courbe_saison(
            pic=24.0, semaine_pic=16.0, largeur=3.5, fond_hiver=16.0, fond_ete=8.0
        ),
        perturbee_covid=True,
        sous_type="Compression INP COVID-19 (-92 à -99 %)",
    ),
    SaisonHistorique(
        label="2021-2022",
        taux_hebdo=_construire_courbe_saison(
            pic=168.0, semaine_pic=25.5, largeur=2.7, fond_hiver=21.0, fond_ete=10.0
        ),
        perturbee_covid=True,
        sous_type="Vague tardive atypique post-INP",
    ),
    SaisonHistorique(
        label="2022-2023",
        taux_hebdo=_construire_courbe_saison(
            pic=334.0, semaine_pic=12.5, largeur=2.5, fond_hiver=25.0, fond_ete=11.0, pic_secondaire=48.0
        ),
        perturbee_covid=False,
        sous_type="Rebond A(H3N2) + B/Victoria",
    ),
)


def saisons_historiques_vers_dict(saisons: Sequence[SaisonHistorique]) -> list[dict[str, Any]]:
    """Sérialise une séquence de saisons historiques vers JSON."""
    return [
        {
            "label": s.label,
            "taux_hebdo": list(s.taux_hebdo),
            "perturbee_covid": s.perturbee_covid,
            "sous_type": s.sous_type,
        }
        for s in saisons
    ]


def saisons_historiques_depuis_dict(items: Sequence[dict[str, Any]]) -> tuple[SaisonHistorique, ...]:
    """Reconstruit une séquence validée de saisons historiques depuis JSON."""
    return tuple(
        SaisonHistorique(
            label=str(item["label"]),
            taux_hebdo=tuple(float(v) for v in item["taux_hebdo"]),
            perturbee_covid=bool(item.get("perturbee_covid", False)),
            sous_type=str(item.get("sous_type", "")),
        )
        for item in items
    )


def _filtrer_saisons(
    saisons: Sequence[SaisonHistorique], exclure_covid: bool
) -> list[SaisonHistorique]:
    retenues = [s for s in saisons if (not exclure_covid or not s.perturbee_covid)]
    if len(retenues) < 3:
        raise ValueError(
            "Au moins 3 saisons historiques valides sont requises pour calibrer les seuils MEM/MASS."
        )
    return retenues


def extraire_fenetre_epidemique_map(
    taux_saison: Sequence[float], delta_pct: float = 2.8
) -> tuple[int, int]:
    """Détermine l'intervalle épidémique [debut, fin) via la courbe MAP (Vega 2013).

    Pour chaque durée candidate r, la courbe MAP vaut la part cumulée maximale
    de l'incidence hivernale concentrée sur r semaines consécutives. La durée
    optimale r* est la plus grande durée dont le gain marginal atteint au moins
    delta_pct (en points de pourcentage, plage canonique 2 à 4 %).
    """
    arr = np.asarray(taux_saison[:SEMAINES_HIVER_MEM], dtype=np.float64)
    w = len(arr)
    if w < 10:
        raise ValueError("Une saison hivernale doit comporter au moins 10 semaines.")
    total = float(np.sum(arr))
    if total <= 1e-12:
        mid = w // 2
        return max(1, mid - 2), min(w - 1, mid + 2)

    cumsum = np.concatenate([[0.0], np.cumsum(arr)])
    map_vals = np.zeros(w + 1, dtype=np.float64)
    best_starts = np.zeros(w + 1, dtype=np.int64)

    for r in range(1, w + 1):
        fenetres = cumsum[r:] - cumsum[:-r]
        idx_max = int(np.argmax(fenetres))
        map_vals[r] = 100.0 * float(fenetres[idx_max]) / total
        best_starts[r] = idx_max

    r_opt = 3
    r_max = min(w - 4, 18)
    for r in range(2, r_max + 1):
        if (map_vals[r] - map_vals[r - 1]) >= delta_pct:
            r_opt = r
        elif r >= 4:
            break

    r_opt = max(3, min(r_opt, r_max))
    debut = int(best_starts[r_opt])
    fin = debut + r_opt
    # Garantit au moins 2 semaines pré-épidémiques et 2 post-épidémiques
    debut = max(2, min(debut, w - 5))
    fin = max(debut + 3, min(fin, w - 2))
    return debut, fin


def _calculer_seuils_pre_post_epidemiques(
    saisons_retenues: Sequence[SaisonHistorique], delta_pct: float
) -> tuple[float, float, list[FloatArray]]:
    """Extrait les taux pré-, épidémiques et post-épidémiques et les bornes Vega (2013)."""
    m = len(saisons_retenues)
    n_pre_par_saison = max(1, int(round(30.0 / m)))
    pre_pool: list[float] = []
    post_pool: list[float] = []
    epi_par_saison: list[FloatArray] = []

    for s in saisons_retenues:
        hiver = np.asarray(s.taux_hebdo[:SEMAINES_HIVER_MEM], dtype=np.float64)
        debut, fin = extraire_fenetre_epidemique_map(hiver, delta_pct=delta_pct)
        pre = np.sort(hiver[:debut])[::-1]
        post = np.sort(hiver[fin:])[::-1]
        epi = np.sort(hiver[debut:fin])[::-1]

        pre_pool.extend(float(v) for v in pre[: min(n_pre_par_saison, len(pre))])
        post_pool.extend(float(v) for v in post[: min(n_pre_par_saison, len(post))])
        epi_par_saison.append(epi)

    pre_arr = np.asarray(pre_pool, dtype=np.float64)
    post_arr = np.asarray(post_pool, dtype=np.float64)

    mean_pre = float(np.mean(pre_arr))
    sd_pre = float(np.std(pre_arr, ddof=1)) if len(pre_arr) > 1 else 0.0
    seuil_epi = mean_pre + Z_95_UNILATERAL * sd_pre

    mean_post = float(np.mean(post_arr))
    sd_post = float(np.std(post_arr, ddof=1)) if len(post_arr) > 1 else 0.0
    seuil_post = mean_post + Z_95_UNILATERAL * sd_post

    return seuil_epi, seuil_post, epi_par_saison


def calculer_seuils_mem_defaut(
    saisons: Sequence[SaisonHistorique] = SAISONS_HISTORIQUES_DEFAUT,
    exclure_covid: bool = True,
    delta_pct: float = 2.8,
) -> SeuilsMEM:
    """Calcule les seuils MEM par défaut (Vega 2015: n = 30/m taux/saison, loi normale)."""
    retenues = _filtrer_saisons(saisons, exclure_covid=exclure_covid)
    m = len(retenues)
    seuil_epi, seuil_post, epi_par_saison = _calculer_seuils_pre_post_epidemiques(
        retenues, delta_pct=delta_pct
    )

    n_par_saison = max(1, int(round(30.0 / m)))
    pool_epi: list[float] = []
    for epi in epi_par_saison:
        k = min(n_par_saison, len(epi))
        pool_epi.extend(max(1e-3, float(v)) for v in epi[:k])

    log_vals = np.log(np.asarray(pool_epi, dtype=np.float64))
    mu_log = float(np.mean(log_vals))
    sd_log = float(np.std(log_vals, ddof=1)) if len(log_vals) > 1 else 0.0

    seuil_moyen = max(seuil_epi, math.exp(mu_log + Z_40 * sd_log))
    seuil_eleve = max(seuil_moyen, math.exp(mu_log + Z_90 * sd_log))
    seuil_tres_eleve = max(seuil_eleve, math.exp(mu_log + Z_975 * sd_log))

    return SeuilsMEM(
        methode="mem_defaut",
        nb_saisons=m,
        n_par_saison=n_par_saison,
        exclure_covid=exclure_covid,
        seuil_epidemique=seuil_epi,
        seuil_post_epidemique=seuil_post,
        seuil_moyen=seuil_moyen,
        seuil_eleve=seuil_eleve,
        seuil_tres_eleve=seuil_tres_eleve,
        moyenne_log=mu_log,
        ecart_type_log=sd_log,
        facteur_quantile_tres_eleve=Z_975,
    )


def calculer_seuils_mem_corrige(
    saisons: Sequence[SaisonHistorique] = SAISONS_HISTORIQUES_DEFAUT,
    exclure_covid: bool = True,
    delta_pct: float = 2.8,
) -> SeuilsMEM:
    """Calcule les seuils MEM corrigés selon Bracher et Littek (2024/2025, JRSS-A).

    Corrections appliquées par rapport aux paramètres par défaut de Vega (2015):
    1. Un seul pic par saison historique (n = 1) au lieu de n = 30/m semaines.
    2. Transformation logarithmique systématique des pics saisonniers.
    3. Quantiles prédictifs de Student à df = m - 1 degrés de liberté avec
       facteur d'incertitude prédictive sqrt(1 + 1/m) * t_{m-1, alpha}.
    4. Aucun lissage asymétrique des courbes historiques.
    """
    retenues = _filtrer_saisons(saisons, exclure_covid=exclure_covid)
    m = len(retenues)
    seuil_epi, seuil_post, _ = _calculer_seuils_pre_post_epidemiques(
        retenues, delta_pct=delta_pct
    )

    pics = np.asarray(
        [max(1e-3, float(max(s.taux_hebdo[:SEMAINES_HIVER_MEM]))) for s in retenues],
        dtype=np.float64,
    )
    log_pics = np.log(pics)
    mu_log = float(np.mean(log_pics))
    sd_log = float(np.std(log_pics, ddof=1))

    df = m - 1
    facteur_pred = math.sqrt(1.0 + 1.0 / m)
    q_40 = facteur_pred * float(stats.t.ppf(0.40, df=df))
    q_90 = facteur_pred * float(stats.t.ppf(0.90, df=df))
    q_975 = facteur_pred * float(stats.t.ppf(0.975, df=df))

    seuil_moyen = max(seuil_epi, math.exp(mu_log + q_40 * sd_log))
    seuil_eleve = max(seuil_moyen, math.exp(mu_log + q_90 * sd_log))
    seuil_tres_eleve = max(seuil_eleve, math.exp(mu_log + q_975 * sd_log))

    return SeuilsMEM(
        methode="mem_corrige_bracher_littek",
        nb_saisons=m,
        n_par_saison=1,
        exclure_covid=exclure_covid,
        seuil_epidemique=seuil_epi,
        seuil_post_epidemique=seuil_post,
        seuil_moyen=seuil_moyen,
        seuil_eleve=seuil_eleve,
        seuil_tres_eleve=seuil_tres_eleve,
        moyenne_log=mu_log,
        ecart_type_log=sd_log,
        facteur_quantile_tres_eleve=q_975,
    )


def classifier_niveau_mem(valeur: float, seuils: SeuilsMEM) -> str:
    """Classe une incidence hebdomadaire sur l'échelle MEM à 5 paliers."""
    if valeur < seuils.seuil_epidemique:
        return "ligne_base"
    if valeur < seuils.seuil_moyen:
        return "faible"
    if valeur < seuils.seuil_eleve:
        return "moyen"
    if valeur < seuils.seuil_tres_eleve:
        return "eleve"
    return "tres_eleve"


def evaluer_trajectoire_mem(
    incidence_hebdo: Sequence[float],
    saisons: Sequence[SaisonHistorique] = SAISONS_HISTORIQUES_DEFAUT,
    exclure_covid: bool = True,
    delta_pct: float = 2.8,
) -> ResultatEvaluationMEM:
    """Évalue une trajectoire hebdomadaire face à MEM corrigé et MEM défaut."""
    if not incidence_hebdo:
        raise ValueError("La série d'incidence hebdomadaire ne peut pas être vide.")
    vals = [float(v) for v in incidence_hebdo]
    s_cor = calculer_seuils_mem_corrige(saisons, exclure_covid=exclure_covid, delta_pct=delta_pct)
    s_def = calculer_seuils_mem_defaut(saisons, exclure_covid=exclure_covid, delta_pct=delta_pct)

    niv_cor = tuple(classifier_niveau_mem(v, s_cor) for v in vals)
    niv_def = tuple(classifier_niveau_mem(v, s_def) for v in vals)

    idx_pic = int(np.argmax(vals))
    pic_val = vals[idx_pic]
    niv_max_cor = classifier_niveau_mem(pic_val, s_cor)
    niv_max_def = classifier_niveau_mem(pic_val, s_def)

    sem_debut_cor = next((i + 1 for i, v in enumerate(vals) if v >= s_cor.seuil_epidemique), None)
    sem_debut_def = next((i + 1 for i, v in enumerate(vals) if v >= s_def.seuil_epidemique), None)

    return ResultatEvaluationMEM(
        seuils_corrige=s_cor,
        seuils_defaut=s_def,
        niveau_max_corrige=niv_max_cor,
        niveau_max_defaut=niv_max_def,
        surclassification_defaut=ORDRE_NIVEAUX_MEM[niv_max_def] > ORDRE_NIVEAUX_MEM[niv_max_cor],
        semaine_debut_corrige=sem_debut_cor,
        semaine_debut_defaut=sem_debut_def,
        semaine_pic=idx_pic + 1,
        pic_incidence=pic_val,
        niveaux_hebdo_corrige=niv_cor,
        niveaux_hebdo_defaut=niv_def,
    )


def _deriver_flux_cliniques(serie_sentinelles: Sequence[float]) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Dérive les trois flux MASS (Sentinelles, SOS Médecins, OSCOUR) avec décalages cliniques."""
    s0 = np.asarray(serie_sentinelles, dtype=np.float64)
    n = len(s0)
    # Flux 2 (SOS Médecins, % activité ambulatoire d'urgence): légèrement précoce sur la montée
    s0_suiv = np.empty_like(s0)
    s0_suiv[:-1] = s0[1:]
    s0_suiv[-1] = s0[-1]
    sos = 0.042 * s0 + 0.008 * s0_suiv

    # Flux 3 (OSCOUR urgences hospitalières, % passages J09-J11): retard clinique d'environ 0,7 semaine
    s0_prec = np.empty_like(s0)
    s0_prec[0] = s0[0]
    s0_prec[1:] = s0[:-1]
    oscour = 0.0115 * (0.35 * s0 + 0.65 * s0_prec)
    return s0, sos, oscour


def _matrice_plan_periodique(t_idx: FloatArray, t_echelle: float) -> FloatArray:
    """Matrice de design périodique (constante + tendance linéaire + 2 harmoniques annuelles)."""
    w1 = 2.0 * math.pi * t_idx / PERIODE_ANNUELLE_SEMAINES
    w2 = 4.0 * math.pi * t_idx / PERIODE_ANNUELLE_SEMAINES
    t_norm = t_idx / max(t_echelle, 1.0)
    return np.column_stack(
        [np.ones_like(t_idx), t_norm, np.cos(w1), np.sin(w1), np.cos(w2), np.sin(w2)]
    )


def _alarme_regression_periodique_serfling(
    y_hist: FloatArray, y_eval: FloatArray
) -> tuple[list[int], list[float]]:
    """Modèle MASS 1: régression périodique de Serfling écrêtée au 85e percentile (IP 95 % bilatéral)."""
    l_hist = len(y_hist)
    t_hist = np.arange(l_hist, dtype=np.float64)
    t_eval = np.arange(l_hist, l_hist + len(y_eval), dtype=np.float64)

    q85 = float(np.quantile(y_hist, 0.85))
    masque = y_hist <= q85
    if int(np.sum(masque)) < 12:
        masque = np.ones(l_hist, dtype=bool)

    X_all = _matrice_plan_periodique(t_hist, float(l_hist))
    X_fit = X_all[masque]
    y_fit = y_hist[masque]

    n_fit, p = X_fit.shape
    xtx = X_fit.T @ X_fit + 1e-8 * np.eye(p)
    xtx_inv = np.linalg.inv(xtx)
    beta = xtx_inv @ (X_fit.T @ y_fit)

    resid = y_fit - X_fit @ beta
    ddl = max(1, n_fit - p)
    sigma = math.sqrt(float(np.dot(resid, resid)) / ddl)
    t_crit = float(stats.t.ppf(0.975, df=ddl))

    X_eval = _matrice_plan_periodique(t_eval, float(l_hist))
    y_pred = X_eval @ beta
    seuils: list[float] = []
    alarmes: list[int] = []
    for k in range(len(y_eval)):
        xk = X_eval[k]
        lev = float(xk @ xtx_inv @ xk)
        seuil_k = float(y_pred[k] + t_crit * sigma * math.sqrt(1.0 + max(0.0, lev)))
        seuils.append(seuil_k)
        alarmes.append(1 if float(y_eval[k]) > seuil_k else 0)
    return alarmes, seuils


def _alarme_regression_periodique_robuste(
    y_hist: FloatArray, y_eval: FloatArray
) -> tuple[list[int], list[float]]:
    """Modèle MASS 2: régression périodique robuste par IRLS de Huber sans écrêtage (équiv. MASS::rlm)."""
    l_hist = len(y_hist)
    t_hist = np.arange(l_hist, dtype=np.float64)
    t_eval = np.arange(l_hist, l_hist + len(y_eval), dtype=np.float64)

    X = _matrice_plan_periodique(t_hist, float(l_hist))
    p = X.shape[1]
    eye_reg = 1e-8 * np.eye(p)

    # Initialisation MCO puis 20 itérations IRLS de Huber (k = 1,345)
    w = np.ones(l_hist, dtype=np.float64)
    beta = np.linalg.solve(X.T @ X + eye_reg, X.T @ y_hist)
    for _ in range(20):
        resid = y_hist - X @ beta
        med_r = float(np.median(resid))
        mad = float(np.median(np.abs(resid - med_r))) * 1.4826
        scale = max(mad, 1e-4)
        seuil_huber = 1.345 * scale
        abs_r = np.abs(resid)
        w = np.where(abs_r <= seuil_huber, 1.0, seuil_huber / np.maximum(abs_r, 1e-12))
        xw = X * w[:, None]
        beta_new = np.linalg.solve(xw.T @ X + eye_reg, xw.T @ y_hist)
        if float(np.max(np.abs(beta_new - beta))) < 1e-9:
            beta = beta_new
            break
        beta = beta_new

    resid = y_hist - X @ beta
    med_r = float(np.median(resid))
    sigma_rob = max(float(np.median(np.abs(resid - med_r))) * 1.4826, 1e-4)

    xw = X * w[:, None]
    cov_inv = np.linalg.inv(xw.T @ X + eye_reg)
    X_eval = _matrice_plan_periodique(t_eval, float(l_hist))
    y_pred = X_eval @ beta

    seuils: list[float] = []
    alarmes: list[int] = []
    for k in range(len(y_eval)):
        xk = X_eval[k]
        lev = float(xk @ cov_inv @ xk)
        seuil_k = float(y_pred[k] + Z_975 * sigma_rob * math.sqrt(1.0 + max(0.0, lev)))
        seuils.append(seuil_k)
        alarmes.append(1 if float(y_eval[k]) > seuil_k else 0)
    return alarmes, seuils


def _gauss_pdf(x: float, mu: float, sigma: float) -> float:
    s = max(sigma, 1e-4)
    z = (x - mu) / s
    return math.exp(-0.5 * z * z) / (s * math.sqrt(2.0 * math.pi))


def _alarme_hmm_deux_etats(y_hist: FloatArray, y_eval: FloatArray) -> list[int]:
    """Modèle MASS 3: HMM gaussien à 2 états initialisé au 80e percentile + filtrage causal."""
    l_hist = len(y_hist)
    q80 = float(np.quantile(y_hist, 0.80))
    bas = y_hist[y_hist <= q80]
    haut = y_hist[y_hist > q80]
    std_glob = max(float(np.std(y_hist)), 1e-3)
    sig_min = max(0.05 * std_glob, 1e-3)

    mu0 = float(np.mean(bas)) if len(bas) > 0 else float(np.min(y_hist))
    sig0 = max(float(np.std(bas, ddof=1)) if len(bas) > 1 else 0.25 * std_glob, sig_min)
    mu1 = float(np.mean(haut)) if len(haut) > 0 else mu0 + 2.0 * std_glob
    sig1 = max(float(np.std(haut, ddof=1)) if len(haut) > 1 else 0.6 * std_glob, sig_min)
    if mu1 <= mu0 + sig_min:
        mu1 = mu0 + max(std_glob, 1.0)

    a00, a01 = 0.92, 0.08
    a10, a11 = 0.18, 0.82
    pi0, pi1 = 0.90, 0.10

    # Affinement EM Baum-Welch déterministe (12 itérations) sur la fenêtre historique
    for _ in range(12):
        alpha = np.zeros((l_hist, 2), dtype=np.float64)
        scales = np.ones(l_hist, dtype=np.float64)
        b = np.zeros((l_hist, 2), dtype=np.float64)
        for t in range(l_hist):
            yt = float(y_hist[t])
            b[t, 0] = max(_gauss_pdf(yt, mu0, sig0), 1e-300)
            b[t, 1] = max(_gauss_pdf(yt, mu1, sig1), 1e-300)

        alpha[0, 0] = pi0 * b[0, 0]
        alpha[0, 1] = pi1 * b[0, 1]
        c0 = alpha[0, 0] + alpha[0, 1]
        scales[0] = c0 if c0 > 0.0 else 1.0
        alpha[0] /= scales[0]

        for t in range(1, l_hist):
            alpha[t, 0] = (alpha[t - 1, 0] * a00 + alpha[t - 1, 1] * a10) * b[t, 0]
            alpha[t, 1] = (alpha[t - 1, 0] * a01 + alpha[t - 1, 1] * a11) * b[t, 1]
            ct = alpha[t, 0] + alpha[t, 1]
            scales[t] = ct if ct > 0.0 else 1.0
            alpha[t] /= scales[t]

        beta_bw = np.zeros((l_hist, 2), dtype=np.float64)
        beta_bw[l_hist - 1] = 1.0
        for t in range(l_hist - 2, -1, -1):
            b0 = b[t + 1, 0] * beta_bw[t + 1, 0]
            b1 = b[t + 1, 1] * beta_bw[t + 1, 1]
            beta_bw[t, 0] = (a00 * b0 + a01 * b1) / scales[t + 1]
            beta_bw[t, 1] = (a10 * b0 + a11 * b1) / scales[t + 1]

        gamma_em = alpha * beta_bw
        g_sum = np.maximum(gamma_em.sum(axis=1, keepdims=True), 1e-300)
        gamma_em /= g_sum

        w0_sum = float(np.sum(gamma_em[:, 0]))
        w1_sum = float(np.sum(gamma_em[:, 1]))
        if w0_sum < 1.0 or w1_sum < 1.0:
            break

        mu0_new = float(np.dot(gamma_em[:, 0], y_hist) / w0_sum)
        mu1_new = float(np.dot(gamma_em[:, 1], y_hist) / w1_sum)
        sig0_new = max(
            math.sqrt(float(np.dot(gamma_em[:, 0], (y_hist - mu0_new) ** 2) / w0_sum)),
            sig_min,
        )
        sig1_new = max(
            math.sqrt(float(np.dot(gamma_em[:, 1], (y_hist - mu1_new) ** 2) / w1_sum)),
            sig_min,
        )

        # Mise à jour des transitions avec lissage de Laplace
        xi00 = xi01 = xi10 = xi11 = 0.0
        for t in range(l_hist - 1):
            n00 = alpha[t, 0] * a00 * b[t + 1, 0] * beta_bw[t + 1, 0]
            n01 = alpha[t, 0] * a01 * b[t + 1, 1] * beta_bw[t + 1, 1]
            n10 = alpha[t, 1] * a10 * b[t + 1, 0] * beta_bw[t + 1, 0]
            n11 = alpha[t, 1] * a11 * b[t + 1, 1] * beta_bw[t + 1, 1]
            tot = max(n00 + n01 + n10 + n11, 1e-300)
            xi00 += n00 / tot
            xi01 += n01 / tot
            xi10 += n10 / tot
            xi11 += n11 / tot

        a00 = (xi00 + 1.0) / (xi00 + xi01 + 2.0)
        a01 = 1.0 - a00
        a11 = (xi11 + 1.0) / (xi10 + xi11 + 2.0)
        a10 = 1.0 - a11

        if mu0_new <= mu1_new:
            mu0, sig0, mu1, sig1 = mu0_new, sig0_new, mu1_new, sig1_new
        else:
            mu0, sig0, mu1, sig1 = mu1_new, sig1_new, mu0_new, sig0_new
            a00, a11 = a11, a00
            a01, a10 = 1.0 - a00, 1.0 - a11

    # Filtrage causal en temps réel sur la série évaluée
    p0, p1 = 0.95, 0.05
    alarmes: list[int] = []
    for yt in y_eval:
        pred0 = p0 * a00 + p1 * a10
        pred1 = p0 * a01 + p1 * a11
        l0 = pred0 * max(_gauss_pdf(float(yt), mu0, sig0), 1e-300)
        l1 = pred1 * max(_gauss_pdf(float(yt), mu1, sig1), 1e-300)
        denom = l0 + l1
        if denom <= 0.0:
            p0, p1 = 1.0, 0.0
        else:
            p0, p1 = l0 / denom, l1 / denom
        # Garantie supplémentaire: l'état épidémique ne s'active que si y dépasse le milieu (mu0 + mu1)/2
        # ou présente une vraisemblance clairement supérieure à l'état de base
        alarmes.append(1 if (p1 >= 0.50 and float(yt) > mu0 + 1.5 * sig0) else 0)
    return alarmes


def evaluer_consensus_mass(
    incidence_hebdo: Sequence[float],
    saisons: Sequence[SaisonHistorique] = SAISONS_HISTORIQUES_DEFAUT,
    exclure_covid: bool = True,
    filtre_virologique_ecdc: bool = False,
    fond_non_grippal: float = FOND_NON_GRIPPAL_DEFAUT,
) -> ResultatAlarmeMASS:
    """Évalue le consensus hebdomadaire MASS (3 flux x 3 modèles, seuils < 40 %, 40-99 %, 100 %)."""
    if not incidence_hebdo:
        raise ValueError("La série d'incidence hebdomadaire ne peut pas être vide.")
    retenues = _filtrer_saisons(saisons, exclure_covid=exclure_covid)
    # Fenêtre glissante de 5 saisons complètes (260 semaines, alignée sur les 5 ans de MASS)
    fenetre_saisons = retenues[-5:] if len(retenues) >= 5 else retenues
    hist_sent_concat = np.concatenate(
        [np.asarray(s.taux_hebdo[:52], dtype=np.float64) for s in fenetre_saisons]
    )
    h_sent, h_sos, h_osc = _deriver_flux_cliniques(hist_sent_concat)
    e_sent, e_sos, e_osc = _deriver_flux_cliniques(incidence_hebdo)

    w_count = len(e_sent)
    alarm_serf = [0] * w_count
    alarm_rob = [0] * w_count
    alarm_hmm = [0] * w_count
    seuils_serf_sent: list[float] = []

    flux_pairs = ((h_sent, e_sent), (h_sos, e_sos), (h_osc, e_osc))
    for idx_flux, (yh, ye) in enumerate(flux_pairs):
        a_s, s_s = _alarme_regression_periodique_serfling(yh, ye)
        a_r, _ = _alarme_regression_periodique_robuste(yh, ye)
        a_h = _alarme_hmm_deux_etats(yh, ye)
        if idx_flux == 0:
            seuils_serf_sent = s_s
        for w in range(w_count):
            alarm_serf[w] += a_s[w]
            alarm_rob[w] += a_r[w]
            alarm_hmm[w] += a_h[w]

    # Positivité virologique sentinelle simulée (grippe / (grippe + bruit respiratoire hivernal non grippal))
    pos_viro: list[float] = []
    fond = max(1.0, float(fond_non_grippal))
    for v in e_sent:
        inc_grippe = max(0.0, float(v) - fond)
        pos = inc_grippe / (inc_grippe + 4.0 * fond)
        pos_viro.append(min(0.95, pos))

    # Synthèse MASS: n_a / 9 + porte optionnelle virologique ECDC (>= 10 %)
    totaux_alarmes: list[int] = []
    proportions: list[float] = []
    for w in range(w_count):
        n_a = alarm_serf[w] + alarm_rob[w] + alarm_hmm[w]
        if filtre_virologique_ecdc and pos_viro[w] < SEUIL_VIROLOGIQUE_ECDC:
            n_a = 0
        totaux_alarmes.append(n_a)
        proportions.append(n_a / 9.0)

    idx_pic = int(np.argmax(e_sent))
    phases: list[str] = []
    for w in range(w_count):
        p_w = proportions[w]
        if p_w >= 1.0 - 1e-12:
            phases.append("epidemique")
        elif p_w >= 0.40 - 1e-12:
            phases.append("pre_epidemique" if w <= idx_pic else "post_epidemique")
        else:
            phases.append("inter_epidemique")

    phase_max = max(phases, key=lambda ph: ORDRE_PHASES_MASS[ph])
    sem_pre = next(
        (w + 1 for w, ph in enumerate(phases) if ph in {"pre_epidemique", "epidemique"}), None
    )
    sem_epi = next((w + 1 for w, ph in enumerate(phases) if ph == "epidemique"), None)
    nb_epi = sum(1 for ph in phases if ph == "epidemique")

    return ResultatAlarmeMASS(
        semaines=tuple(range(1, w_count + 1)),
        incidence_sentinelles=tuple(float(v) for v in e_sent),
        incidence_sos_medecins=tuple(float(v) for v in e_sos),
        incidence_oscour=tuple(float(v) for v in e_osc),
        positivite_virologique=tuple(pos_viro),
        alarmes_par_semaine=tuple(totaux_alarmes),
        proportions_alarmes=tuple(proportions),
        detail_modeles={
            "serfling": tuple(alarm_serf),
            "robuste": tuple(alarm_rob),
            "hmm": tuple(alarm_hmm),
        },
        phases_hebdo=tuple(phases),
        phase_max=phase_max,
        semaine_pre_epidemique=sem_pre,
        semaine_epidemique=sem_epi,
        nb_semaines_epidemiques=nb_epi,
        filtre_virologique_ecdc=filtre_virologique_ecdc,
        exclure_covid=exclure_covid,
        seuils_serfling_sentinelles=tuple(seuils_serf_sent),
    )


def detecter_indices_humains(parametres: ParametresSEIR, categorie: str | None = None) -> tuple[int, ...]:
    """Identifie les indices de sous-populations humaines d'un scénario SEIR."""
    if categorie == "grippe_humaine":
        return tuple(range(parametres.n_populations))
    mots_humains = ("humain", "enfant", "adulte", "senior", "personne")
    indices = tuple(
        i
        for i, nom in enumerate(parametres.noms)
        if any(mot in nom.lower() for mot in mots_humains)
    )
    return indices


def convertir_simulation_en_incidence_hebdo(
    simulation: ResultatSimulationSEIR,
    parametres: ParametresSEIR,
    indices_humains: Sequence[int] | None = None,
    fraction_consultation: float = FRACTION_CONSULTATION_DEFAUT,
    fond_non_grippal: float = FOND_NON_GRIPPAL_DEFAUT,
) -> tuple[float, ...]:
    """Convertit une trajectoire SEIR continue en incidence ILI hebdomadaire pour 100 000 humains.

    Intègre le flux entrant dans le compartiment infectieux (sigma_i * E_i(t)) sur
    chaque tranche de 7 jours par règle des trapèzes, normalise pour 100 000
    humains, applique la fraction de recours médicalisé (tenant compte des formes
    asymptomatiques et subcliniques) et ajoute le bruit de fond syndromique hivernal.
    """
    if fraction_consultation < 0.0 or fraction_consultation > 1.0:
        raise ValueError("fraction_consultation doit appartenir à [0, 1].")
    if fond_non_grippal < 0.0:
        raise ValueError("fond_non_grippal doit être >= 0.")

    t = np.asarray(simulation.t, dtype=np.float64)
    horizon = float(t[-1])
    nb_semaines = max(1, int(horizon // 7.0))

    if indices_humains is None:
        indices = detecter_indices_humains(parametres)
    else:
        indices = tuple(int(i) for i in indices_humains)

    if not indices:
        return tuple(float(fond_non_grippal) for _ in range(nb_semaines))

    n_hum_total = float(sum(parametres.N[i] for i in indices))
    if n_hum_total <= 0.0:
        return tuple(float(fond_non_grippal) for _ in range(nb_semaines))

    # Flux instantané de nouveaux cas infectieux humains (cas / jour)
    flux_jour = np.zeros_like(t, dtype=np.float64)
    for i in indices:
        flux_jour += float(parametres.sigma[i]) * np.asarray(simulation.E[i], dtype=np.float64)

    # Intégrale cumulative par trapèzes puis interpolation exacte aux multiples de 7 jours
    dt = np.diff(t)
    aires = 0.5 * (flux_jour[:-1] + flux_jour[1:]) * dt
    cumul = np.concatenate([[0.0], np.cumsum(aires)])
    bornes = np.arange(0, nb_semaines + 1, dtype=np.float64) * 7.0
    cumul_sem = np.interp(bornes, t, cumul)
    nouveaux_cas_sem = np.maximum(0.0, np.diff(cumul_sem))

    taux_100k = (nouveaux_cas_sem / n_hum_total) * 100000.0
    ili_hebdo = fond_non_grippal + fraction_consultation * taux_100k
    return tuple(float(v) for v in ili_hebdo)


def evaluer_surveillance_simulation(
    simulation: ResultatSimulationSEIR,
    parametres: ParametresSEIR,
    saisons: Sequence[SaisonHistorique] = SAISONS_HISTORIQUES_DEFAUT,
    indices_humains: Sequence[int] | None = None,
    categorie: str | None = None,
    fraction_consultation: float = FRACTION_CONSULTATION_DEFAUT,
    fond_non_grippal: float = FOND_NON_GRIPPAL_DEFAUT,
    exclure_covid: bool = True,
    filtre_virologique_ecdc: bool = False,
) -> dict[str, Any]:
    """Exécute la chaîne complète SEIR -> incidence hebdo -> MEM corrigé/défaut + MASS."""
    if indices_humains is None:
        indices = detecter_indices_humains(parametres, categorie=categorie)
    else:
        indices = tuple(indices_humains)

    incidence = convertir_simulation_en_incidence_hebdo(
        simulation=simulation,
        parametres=parametres,
        indices_humains=indices,
        fraction_consultation=fraction_consultation,
        fond_non_grippal=fond_non_grippal,
    )
    mem = evaluer_trajectoire_mem(
        incidence_hebdo=incidence,
        saisons=saisons,
        exclure_covid=exclure_covid,
    )
    mass = evaluer_consensus_mass(
        incidence_hebdo=incidence,
        saisons=saisons,
        exclure_covid=exclure_covid,
        filtre_virologique_ecdc=filtre_virologique_ecdc,
        fond_non_grippal=fond_non_grippal,
    )
    return {
        "indices_humains": indices,
        "incidence_hebdo": incidence,
        "mem": mem,
        "mass": mass,
    }
