"""Actualisation hybride et validation des statistiques H5N1 (stats_h5n1.json).

Ce module permet de mettre à jour les indicateurs épidémiologiques et de
revalider mathématiquement tous les scénarios avec seir_multihote.py:
- en local (mode en ligne vers les sources publiques ou mode --offline avec
  surcharges manuelles),
- sur Google Cloud (Cloud Run Job ou endpoint /api/refresh planifié via Cloud
  Scheduler, avec synchronisation optionnelle vers un bucket Cloud Storage).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from seir_multihote import ParametresSEIR, analyser_matrice_transition
from seir_spatial import (
    TERRITOIRES_DEFAUT,
    simuler_propagation_spatiale,
    territoire_depuis_dict,
    territoire_vers_dict,
)
from seuils_surveillance import (
    FOND_NON_GRIPPAL_DEFAUT,
    FRACTION_CONSULTATION_DEFAUT,
    SAISONS_HISTORIQUES_DEFAUT,
    SEUIL_VIROLOGIQUE_ECDC,
    calculer_seuils_mem_corrige,
    calculer_seuils_mem_defaut,
    saisons_historiques_depuis_dict,
    saisons_historiques_vers_dict,
)

RACINE = Path(__file__).resolve().parent
FICHIER_STATS_DEFAUT = RACINE / "stats_h5n1.json"

USER_AGENT = "SEIR-H5N1-Updater/1.0 (+https://cloud.google.com/run)"
TIMEOUT_HTTP_SEC = 12

URL_CDC = "https://www.cdc.gov/bird-flu/situation-summary/index.html"
URL_ECDC = "https://www.ecdc.europa.eu/en/avian-influenza"
URL_EUROPEPMC = (
    "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    "?query=H5N1+AND+PUB_YEAR:[2024+TO+2026]&format=json&pageSize=1"
)
URL_METADATA_TOKEN = (
    "http://metadata.google.internal/computeMetadata/v1/"
    "instance/service-accounts/default/token"
)


def _requete_http_texte(url: str, timeout: int = TIMEOUT_HTTP_SEC) -> str:
    """Exécute une requête GET HTTPS avec timeout strict et User-Agent explicite."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def collecter_cdc() -> dict[str, Any]:
    """Extrait prudemment les indicateurs publics depuis la page de synthèse CDC."""
    html = _requete_http_texte(URL_CDC)
    texte = re.sub(r"<[^>]+>", " ", html)
    texte = re.sub(r"\s+", " ", texte)

    resultat: dict[str, Any] = {"source": "cdc", "statut": "ok"}

    # Recherche prudente du décompte cumulatif des cas humains américains
    motif_cas = re.search(
        r"Total\s+(?:Reported\s+)?Human\s+Cases[^0-9]{0,40}(\d{2,4})",
        texte,
        flags=re.IGNORECASE,
    )
    if motif_cas:
        resultat["cas_us_2024_2026"] = int(motif_cas.group(1))

    if re.search(r"No\s+person-to-person\s+spread", texte, flags=re.IGNORECASE):
        resultat["statut_interhumain"] = (
            "Aucune transmission interhumaine confirmée (vérifié sur CDC)"
        )

    return resultat


def collecter_europepmc() -> dict[str, Any]:
    """Interroge l'API JSON officielle Europe PMC sur les publications 2024-2026."""
    brut = _requete_http_texte(URL_EUROPEPMC)
    donnees = json.loads(brut)
    hit_count = donnees.get("hitCount")
    resultat: dict[str, Any] = {"source": "europepmc", "statut": "ok"}
    if isinstance(hit_count, int) and hit_count >= 0:
        resultat["publications_europepmc_2024_2026"] = hit_count
    return resultat


def collecter_ecdc() -> dict[str, Any]:
    """Vérifie la disponibilité de la page veille grippe aviaire de l'ECDC."""
    html = _requete_http_texte(URL_ECDC)
    motif_date = re.search(r"\b(202[5-9]-\d{2}-\d{2})\b", html)
    resultat: dict[str, Any] = {"source": "ecdc", "statut": "ok"}
    if motif_date:
        resultat["date_ecdc"] = motif_date.group(1)
    return resultat


def valider_et_enrichir_scenarios(donnees: dict[str, Any]) -> dict[str, Any]:
    """Valide chaque scénario avec seir_multihote.py et recalcule son spectre exact."""
    if "indicateurs" not in donnees or "scenarios" not in donnees:
        raise ValueError("Le JSON doit contenir les clés 'indicateurs' et 'scenarios'.")

    ind = donnees["indicateurs"]
    cas_oms = int(ind["cas_oms_cumules"])
    deces_oms = int(ind["deces_oms_cumules"])
    if cas_oms <= 0 or deces_oms < 0 or deces_oms > cas_oms:
        raise ValueError("Indicateurs OMS incohérents (cas_oms_cumules / deces_oms_cumules).")
    ind["cfr_oms_pct"] = round(100.0 * deces_oms / cas_oms, 1)

    cas_us = int(ind["cas_us_2024_2026"])
    deces_us = int(ind["deces_us_2024_2026"])
    if cas_us <= 0 or deces_us < 0 or deces_us > cas_us:
        raise ValueError("Indicateurs US incohérents (cas_us_2024_2026 / deces_us_2024_2026).")
    ind["cfr_us_estime_pct"] = round(100.0 * deces_us / cas_us, 1)

    r0_humain = float(ind["r0_humain_median"])
    if not np.isfinite(r0_humain) or r0_humain < 0.0:
        raise ValueError("r0_humain_median doit être fini et >= 0.")

    for sc in donnees["scenarios"]:
        n = len(sc["N"])
        if n < 2 or n > 4:
            raise ValueError(f"Scénario {sc.get('id')}: le nombre d'hôtes doit être dans [2, 4].")

        if "categorie" not in sc:
            sc_id = str(sc.get("id", ""))
            sc["categorie"] = (
                "grippe_humaine"
                if sc_id.startswith(("h6_", "h7_", "h8_", "h9_"))
                else "zoonose_h5n1"
            )

        # Si le scénario représente la zoonose actuelle (H2 ou H5), synchronise beta_HH avec r0_humain
        if sc.get("id") in {"h2_h5n1_actuel", "h5_controle"} and n >= 3:
            duree_inf_h = float(sc["infectieuse"][2])
            sc["beta"][2][2] = round(r0_humain / duree_inf_h, 6)

        sigma = 1.0 / np.asarray(sc["incubation"], dtype=np.float64)
        gamma = 1.0 / np.asarray(sc["infectieuse"], dtype=np.float64)
        params = ParametresSEIR(
            N=np.asarray(sc["N"], dtype=np.float64),
            beta=np.asarray(sc["beta"], dtype=np.float64),
            sigma=sigma,
            gamma=gamma,
            mu=np.asarray(sc["mu"], dtype=np.float64),
            noms=tuple(sc["noms"]),
        )
        s_eq = params.N * (1.0 - np.asarray(sc["immunity"], dtype=np.float64))
        analyse = analyser_matrice_transition(params, S_eq=s_eq)
        sc["verification_scipy"] = {
            "rayon_spectral": round(analyse.rayon_spectral, 6),
            "abscisse_spectrale_fv": round(analyse.abscisse_spectrale_fv, 6),
        }

    # Validation et enrichissement optionnel de la carte métapopulationnelle par foyers
    if "carte_foyers" not in donnees or not isinstance(donnees["carte_foyers"], dict):
        donnees["carte_foyers"] = {
            tid: territoire_vers_dict(terr) for tid, terr in TERRITOIRES_DEFAUT.items()
        }

    # Paramètres de référence H2 pour vérifier le spectre spatial de chaque territoire
    sc_ref = next(
        (s for s in donnees["scenarios"] if s.get("id") == "h2_h5n1_actuel"),
        donnees["scenarios"][0],
    )
    params_ref = ParametresSEIR(
        N=np.asarray(sc_ref["N"], dtype=np.float64),
        beta=np.asarray(sc_ref["beta"], dtype=np.float64),
        sigma=1.0 / np.asarray(sc_ref["incubation"], dtype=np.float64),
        gamma=1.0 / np.asarray(sc_ref["infectieuse"], dtype=np.float64),
        mu=np.asarray(sc_ref["mu"], dtype=np.float64),
        noms=tuple(sc_ref["noms"]),
    )
    for tid, terr_dict in list(donnees["carte_foyers"].items()):
        terr = territoire_depuis_dict(terr_dict)
        res_sp = simuler_propagation_spatiale(
            terr, params_ref, horizon=float(sc_ref.get("horizon", 120.0)), n_points=61
        )
        terr_out = territoire_vers_dict(terr)
        terr_out["verification_scipy_h2"] = {
            "rayon_spectral_spatial": round(res_sp.analyse.rayon_spectral, 6),
            "abscisse_spectrale_spatiale": round(res_sp.analyse.abscisse_spectrale_fv, 6),
            "foyers_atteints": sum(1 for j in res_sp.jours_arrivee.values() if j is not None),
        }
        donnees["carte_foyers"][tid] = terr_out

    # Validation et enrichissement des seuils de surveillance MEM corrigé / MASS
    surv_bloc = donnees.get("surveillance_mem_mass")
    if isinstance(surv_bloc, dict) and isinstance(surv_bloc.get("saisons_historiques"), list):
        saisons = saisons_historiques_depuis_dict(surv_bloc["saisons_historiques"])
    else:
        saisons = SAISONS_HISTORIQUES_DEFAUT

    mem_cor_clean = calculer_seuils_mem_corrige(saisons, exclure_covid=True)
    mem_def_clean = calculer_seuils_mem_defaut(saisons, exclure_covid=True)
    mem_cor_covid = calculer_seuils_mem_corrige(saisons, exclure_covid=False)

    donnees["surveillance_mem_mass"] = {
        "referentiel": (
            "Saisons hivernales calibrées sur l'échelle Sentinelles France (ILI pour 100 000 hab.), "
            "MEM corrigé (Bracher et Littek 2024/2025, JRSS-A) et consensus MASS (Pelat et al. 2017, SpF)."
        ),
        "parametres_defaut": {
            "fraction_consultation": FRACTION_CONSULTATION_DEFAUT,
            "fond_non_grippal": FOND_NON_GRIPPAL_DEFAUT,
            "seuil_virologique_ecdc": SEUIL_VIROLOGIQUE_ECDC,
            "exclure_covid": True,
            "delta_map_pct": 2.8,
        },
        "saisons_historiques": saisons_historiques_vers_dict(saisons),
        "verification_scipy": {
            "mem_corrige_hors_covid": {
                "nb_saisons": mem_cor_clean.nb_saisons,
                "n_par_saison": mem_cor_clean.n_par_saison,
                "seuil_epidemique": round(mem_cor_clean.seuil_epidemique, 2),
                "seuil_moyen": round(mem_cor_clean.seuil_moyen, 2),
                "seuil_eleve": round(mem_cor_clean.seuil_eleve, 2),
                "seuil_tres_eleve": round(mem_cor_clean.seuil_tres_eleve, 2),
                "facteur_quantile_tres_eleve": round(mem_cor_clean.facteur_quantile_tres_eleve, 4),
            },
            "mem_defaut_hors_covid": {
                "nb_saisons": mem_def_clean.nb_saisons,
                "n_par_saison": mem_def_clean.n_par_saison,
                "seuil_epidemique": round(mem_def_clean.seuil_epidemique, 2),
                "seuil_moyen": round(mem_def_clean.seuil_moyen, 2),
                "seuil_eleve": round(mem_def_clean.seuil_eleve, 2),
                "seuil_tres_eleve": round(mem_def_clean.seuil_tres_eleve, 2),
                "facteur_quantile_tres_eleve": round(mem_def_clean.facteur_quantile_tres_eleve, 4),
            },
            "mem_corrige_avec_covid": {
                "nb_saisons": mem_cor_covid.nb_saisons,
                "seuil_epidemique": round(mem_cor_covid.seuil_epidemique, 2),
                "seuil_moyen": round(mem_cor_covid.seuil_moyen, 2),
                "seuil_eleve": round(mem_cor_covid.seuil_eleve, 2),
                "seuil_tres_eleve": round(mem_cor_covid.seuil_tres_eleve, 2),
            },
        },
    }

    # Synchronisation de cohérence sur le bloc optionnel des repères épizootiques fiabilisés
    reperes = donnees.get("reperes_epizootie_fiabilises")
    if isinstance(reperes, dict):
        bilan_h = reperes.get("bilan_humain_annuel")
        if isinstance(bilan_h, dict):
            bilan_h["cumul_2003_2026"] = {
                "cas": cas_oms,
                "deces": deces_oms,
                "cfr_pct": ind["cfr_oms_pct"],
            }

    return donnees


def _obtenir_jeton_gcp_metadata() -> str:
    """Récupère le jeton OAuth2 du compte de service Cloud Run via le serveur de métadonnées."""
    req = urllib.request.Request(
        URL_METADATA_TOKEN,
        headers={"Metadata-Flavor": "Google"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    token = payload.get("access_token")
    if not token:
        raise RuntimeError("Jeton d'accès GCP absent de la réponse de métadonnées.")
    return str(token)


def televerser_vers_gcs(
    contenu_json: bytes,
    bucket: str,
    objet: str = "stats_h5n1.json",
) -> None:
    """Téléverse stats_h5n1.json vers Cloud Storage via l'API JSON officielle."""
    token = _obtenir_jeton_gcp_metadata()
    objet_enc = urllib.parse.quote(objet, safe="")
    url = (
        f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o"
        f"?uploadType=media&name={objet_enc}"
    )
    req = urllib.request.Request(
        url,
        data=contenu_json,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
            "Cache-Control": "no-cache, max-age=300",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        if resp.status not in (200, 201):
            raise RuntimeError(f"Échec du téléversement GCS (HTTP {resp.status}).")


def lire_depuis_gcs(
    bucket: str,
    objet: str = "stats_h5n1.json",
) -> bytes:
    """Télécharge stats_h5n1.json depuis un bucket Cloud Storage via API JSON."""
    token = _obtenir_jeton_gcp_metadata()
    objet_enc = urllib.parse.quote(objet, safe="")
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{objet_enc}?alt=media"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.read()


def actualiser(
    chemin_fichier: Path = FICHIER_STATS_DEFAUT,
    en_ligne: bool = True,
    surcharges: dict[str, Any] | None = None,
    gcs_bucket: str | None = None,
    gcs_objet: str = "stats_h5n1.json",
) -> dict[str, Any]:
    """Met à jour stats_h5n1.json, valide les scénarios et synchronise optionnellement GCS."""
    donnees = json.loads(chemin_fichier.read_text(encoding="utf-8"))
    maintenant = datetime.now(timezone.utc)
    horodatage_iso = maintenant.strftime("%Y-%m-%dT%H:%M:%SZ")
    date_jour = maintenant.strftime("%Y-%m-%d")

    journal_collecte: list[dict[str, str]] = []

    if en_ligne:
        for nom, fn in (
            ("cdc", collecter_cdc),
            ("europepmc", collecter_europepmc),
            ("ecdc", collecter_ecdc),
        ):
            try:
                res = fn()
                journal_collecte.append({"source": nom, "statut": "ok"})
                for cle in (
                    "cas_us_2024_2026",
                    "publications_europepmc_2024_2026",
                ):
                    if cle in res:
                        donnees["indicateurs"][cle] = res[cle]
                if "statut_interhumain" in res:
                    donnees["statut_interhumain"] = res["statut_interhumain"]
                for src in donnees.get("sources", []):
                    if src.get("id") == nom:
                        src["date_verif"] = date_jour
                        src["statut"] = "actualise"
            except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
                journal_collecte.append({"source": nom, "statut": f"echec: {type(exc).__name__}"})
                for src in donnees.get("sources", []):
                    if src.get("id") == nom:
                        src["statut"] = "conserve_precedent"

    if surcharges:
        ind = donnees["indicateurs"]
        cles_entieres = {
            "cas_oms_cumules",
            "deces_oms_cumules",
            "cas_us_2024_2026",
            "deces_us_2024_2026",
            "fermes_laitieres_us",
            "etats_laitiers_us",
            "publications_europepmc_2024_2026",
        }
        for cle, val in surcharges.items():
            if val is None:
                continue
            if cle in cles_entieres:
                ind[cle] = int(val)
            elif cle == "r0_humain_median":
                ind[cle] = float(val)
            elif cle == "statut_interhumain":
                donnees["statut_interhumain"] = str(val)

    donnees["updated_at"] = horodatage_iso
    donnees["date_coupure"] = date_jour
    donnees = valider_et_enrichir_scenarios(donnees)

    contenu_texte = json.dumps(donnees, ensure_ascii=False, indent=2) + "\n"
    chemin_tmp = chemin_fichier.with_suffix(".json.tmp")
    chemin_tmp.write_text(contenu_texte, encoding="utf-8")
    os.replace(chemin_tmp, chemin_fichier)

    if gcs_bucket:
        televerser_vers_gcs(contenu_texte.encode("utf-8"), bucket=gcs_bucket, objet=gcs_objet)

    return {
        "updated_at": horodatage_iso,
        "indicateurs": donnees["indicateurs"],
        "collecte": journal_collecte,
        "gcs_synchronise": bool(gcs_bucket),
    }


def _construire_parseur() -> argparse.ArgumentParser:
    parseur = argparse.ArgumentParser(
        description="Actualise stats_h5n1.json et revalide les scénarios SEIR avec SciPy."
    )
    parseur.add_argument(
        "--fichier",
        type=Path,
        default=FICHIER_STATS_DEFAUT,
        help="Chemin du fichier stats_h5n1.json à mettre à jour.",
    )
    parseur.add_argument(
        "--offline",
        action="store_true",
        help="N'interroge pas les sources distantes; applique uniquement les surcharges et la validation SciPy.",
    )
    parseur.add_argument("--cas-oms", type=int, default=None)
    parseur.add_argument("--deces-oms", type=int, default=None)
    parseur.add_argument("--cas-us", type=int, default=None)
    parseur.add_argument("--deces-us", type=int, default=None)
    parseur.add_argument("--fermes-us", type=int, default=None)
    parseur.add_argument("--etats-us", type=int, default=None)
    parseur.add_argument("--r0-humain", type=float, default=None)
    parseur.add_argument("--statut-interhumain", type=str, default=None)
    parseur.add_argument(
        "--gcs-bucket",
        type=str,
        default=os.environ.get("GCS_BUCKET"),
        help="Nom du bucket Cloud Storage cible (optionnel).",
    )
    return parseur


def main() -> None:
    args = _construire_parseur().parse_args()
    surcharges = {
        "cas_oms_cumules": args.cas_oms,
        "deces_oms_cumules": args.deces_oms,
        "cas_us_2024_2026": args.cas_us,
        "deces_us_2024_2026": args.deces_us,
        "fermes_laitieres_us": args.fermes_us,
        "etats_laitiers_us": args.etats_us,
        "r0_humain_median": args.r0_humain,
        "statut_interhumain": args.statut_interhumain,
    }
    bilan = actualiser(
        chemin_fichier=args.fichier,
        en_ligne=not args.offline,
        surcharges=surcharges,
        gcs_bucket=args.gcs_bucket,
    )
    print(json.dumps(bilan, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
