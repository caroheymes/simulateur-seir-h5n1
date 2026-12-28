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
import csv
import html as html_lib
import io
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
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
FICHIER_HISTORIQUE_DEFAUT = RACINE / "historique_stats.json"

USER_AGENT = "SEIR-H5N1-Updater/1.2 (+https://github.com/caroheymes/simulateur-seir-h5n1)"
TIMEOUT_HTTP_SEC = 12
TIMEOUT_FAO_SEC = 25

URL_CDC = "https://www.cdc.gov/bird-flu/situation-summary/index.html"
URL_ECDC = "https://www.ecdc.europa.eu/en/avian-influenza"
URL_EUROPEPMC = (
    "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    "?query=H5N1+AND+PUB_YEAR:[2024+TO+2026]&format=json&pageSize=1"
)
URL_CHP_PDF_TEMPLATE = (
    "https://www.chp.gov.hk/files/pdf/"
    "{annee}_avian_influenza_report_vol{volume}_wk{semaine:02d}.pdf"
)
URL_FAO_EMPRESI_BASE = (
    "https://api.data.apps.fao.org/api/v2/bigquery"
    "?sql_url=https://data.apps.fao.org/catalog/dataset/"
    "96641600-b15c-493e-8e8d-6c22f145a960/resource/"
    "2fc21534-05da-4c58-b773-93a0f28bd1f6/download/"
    "avian-influenza-parameterized-query.sql"
)
URL_AGRICULTURE_FR = "https://agriculture.gouv.fr/influenza-aviaire-la-situation-en-france"
URL_ADIS_PORTAL = "https://food.ec.europa.eu/animals/animal-diseases/animal-disease-information-system-adis_en"
URL_ADIS_WEEKLY_PDF = "https://webgate.ec.europa.eu/tracesnt/adis/public/notification/outbreaks-weekly-report"
URL_ADIS_YEAR_PDF = "https://webgate.ec.europa.eu/tracesnt/adis/public/notification/outbreaks-current-year-report"
URL_WOAH_AI_INDEX = "https://www.woah.org/en/disease/avian-influenza/"
URL_METADATA_TOKEN = (
    "http://metadata.google.internal/computeMetadata/v1/"
    "instance/service-accounts/default/token"
)

_MOTS_NOMBRES_FR = {
    "aucun": 0,
    "zéro": 0,
    "zero": 0,
    "un": 1,
    "une": 1,
    "deux": 2,
    "trois": 3,
    "quatre": 4,
    "cinq": 5,
    "six": 6,
    "sept": 7,
    "huit": 8,
    "neuf": 9,
    "dix": 10,
    "onze": 11,
    "douze": 12,
    "treize": 13,
    "quatorze": 14,
    "quinze": 15,
    "seize": 16,
    "dix-sept": 17,
    "dix-huit": 18,
    "dix-neuf": 19,
    "vingt": 20,
}


def _requete_http_octets(url: str, timeout: int = TIMEOUT_HTTP_SEC) -> bytes:
    """Exécute une requête GET HTTPS et renvoie les octets bruts."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/json,text/csv,application/pdf;q=0.9,*/*;q=0.8",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _requete_http_texte(url: str, timeout: int = TIMEOUT_HTTP_SEC) -> str:
    """Exécute une requête GET HTTPS avec timeout strict et User-Agent explicite."""
    return _requete_http_octets(url, timeout=timeout).decode("utf-8", errors="replace")


def parser_html_cdc(html_brut: str) -> dict[str, Any]:
    """Extrait prudemment les indicateurs publics depuis le HTML CDC."""
    texte = html_lib.unescape(re.sub(r"<[^>]+>", " ", html_brut))
    texte = re.sub(r"\s+", " ", texte)

    resultat: dict[str, Any] = {"source": "cdc", "statut": "ok"}

    # Recherche du décompte cumulatif (deux formulations observées sur cdc.gov)
    motif_cas = re.search(
        r"\b(\d{2,4})\s+total\s+(?:reported\s+)?human\s+cases\b",
        texte,
        flags=re.IGNORECASE,
    ) or re.search(
        r"Total\s+(?:Reported\s+)?Human\s+Cases[^0-9]{0,40}(\d{2,4})",
        texte,
        flags=re.IGNORECASE,
    )
    if motif_cas:
        cas_us = int(motif_cas.group(1))
        if 50 <= cas_us <= 10000:
            resultat["cas_us_2024_2026"] = cas_us

    if re.search(r"No\s+person-to-person\s+spread", texte, flags=re.IGNORECASE):
        resultat["statut_interhumain"] = (
            "Aucune transmission interhumaine confirmée (vérifié sur CDC)"
        )

    return resultat


def collecter_cdc() -> dict[str, Any]:
    """Extrait prudemment les indicateurs publics depuis la page de synthèse CDC."""
    return parser_html_cdc(_requete_http_texte(URL_CDC))


def candidats_urls_chp_hk(
    date_ref: date | None = None,
    nb_semaines: int = 5,
) -> list[tuple[str, int, int, int]]:
    """Construit les URL candidates décroissantes des derniers bulletins hebdomadaires CHP."""
    ref = date_ref or datetime.now(timezone.utc).date()
    vus: set[tuple[int, int]] = set()
    candidats: list[tuple[str, int, int, int]] = []
    for k in range(max(1, nb_semaines)):
        d = ref - timedelta(days=7 * k)
        iso_annee, iso_semaine, _ = d.isocalendar()
        if (iso_annee, iso_semaine) in vus:
            continue
        vus.add((iso_annee, iso_semaine))
        volume = iso_annee - 2004
        url = URL_CHP_PDF_TEMPLATE.format(
            annee=iso_annee,
            volume=volume,
            semaine=iso_semaine,
        )
        candidats.append((url, iso_annee, volume, iso_semaine))
    return candidats


def parser_texte_chp_hk(texte: str, url: str = "") -> dict[str, Any]:
    """Parse le texte extrait du PDF CHP Hong Kong (Tableaux 3 et 4)."""
    resultat: dict[str, Any] = {"source": "chp_hk", "statut": "ok", "url": url}

    m_vol = re.search(r"VOLUME\s+(\d+)\s*,\s*NUMBER\s+(\d+)", texte, flags=re.IGNORECASE)
    if m_vol:
        resultat["volume"] = int(m_vol.group(1))
        resultat["numero"] = int(m_vol.group(2))

    m_pub = re.search(
        r"Published\s+on\s+([A-Za-z]+\s+\d{1,2}\s*,\s*202\d)",
        texte,
        flags=re.IGNORECASE,
    )
    if m_pub:
        resultat["date_publication"] = re.sub(r"\s+", " ", m_pub.group(1)).strip()

    # Isolation du Tableau 3 (cumul annuel et total 2003-202x)
    idx_t3 = texte.find("Table 3.")
    idx_t4 = texte.find("Table 4.")
    bloc_t3 = (
        texte[idx_t3:idx_t4]
        if idx_t3 != -1 and idx_t4 != -1 and idx_t4 > idx_t3
        else (texte[idx_t3:] if idx_t3 != -1 else texte)
    )

    m_overall = re.search(
        r"\bOverall\s+(\d{3,5})\s+(\d{2,5})\s+(\d+(?:\.\d+)?)\s*%",
        bloc_t3,
        flags=re.IGNORECASE,
    )
    if not m_overall:
        raise ValueError("Ligne 'Overall' du Tableau 3 introuvable dans le PDF CHP.")

    cas_total = int(m_overall.group(1))
    deces_total = int(m_overall.group(2))
    cfr_pct = float(m_overall.group(3))
    if cas_total < 950 or deces_total < 450 or deces_total > cas_total:
        raise ValueError(f"Totaux CHP hors bornes plausibles ({cas_total}/{deces_total}).")

    resultat["cas_oms_cumules"] = cas_total
    resultat["deces_oms_cumules"] = deces_total
    resultat["cfr_oms_pct"] = round(cfr_pct, 1)

    annees_recentes: dict[str, dict[str, Any]] = {}
    for m_yr in re.finditer(
        r"\b(202[4-9])\*?\s+(\d{1,4})\s+(\d{1,4})\s+(\d+(?:\.\d+)?)\s*%",
        bloc_t3,
    ):
        yr = m_yr.group(1)
        annees_recentes[f"annee_{yr}"] = {
            "cas": int(m_yr.group(2)),
            "deces": int(m_yr.group(3)),
            "cfr_pct": round(float(m_yr.group(4)), 1),
        }
    if annees_recentes:
        resultat["annees_recentes"] = annees_recentes

    # Extraction optionnelle du décompte États-Unis depuis le Tableau 4
    if idx_t4 != -1:
        idx_t5 = texte.find("Table 5.", idx_t4)
        bloc_t4 = texte[idx_t4:idx_t5] if idx_t5 != -1 else texte[idx_t4 : idx_t4 + 2500]
        m_us = re.search(
            r"United\s+States\s+of\s+America\s+(\d{2,4})\*?",
            bloc_t4,
            flags=re.IGNORECASE,
        )
        if m_us:
            cas_us = int(m_us.group(1))
            if 50 <= cas_us <= 10000:
                resultat["cas_us_chp"] = cas_us

    return resultat


def collecter_chp_hk(date_ref: date | None = None) -> dict[str, Any]:
    """Télécharge et parse le dernier PDF hebdomadaire Avian Influenza Report du CHP."""
    try:
        import pypdf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Dépendance optionnelle 'pypdf' absente pour collecter CHP.") from exc

    derniere_err: Exception | None = None
    for url, _annee, volume, semaine in candidats_urls_chp_hk(date_ref=date_ref):
        try:
            octets = _requete_http_octets(url, timeout=TIMEOUT_HTTP_SEC)
            if not octets.startswith(b"%PDF"):
                continue
            lecteur = pypdf.PdfReader(io.BytesIO(octets))
            texte = "\n".join(
                (lecteur.pages[i].extract_text() or "")
                for i in range(min(4, len(lecteur.pages)))
            )
            res = parser_texte_chp_hk(texte, url=url)
            res.setdefault("volume", volume)
            res.setdefault("numero", semaine)
            return res
        except urllib.error.HTTPError as exc:
            derniere_err = exc
            if exc.code == 404:
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            derniere_err = exc
            continue

    raise ValueError(f"Aucun bulletin PDF CHP valide trouvé ({derniere_err}).")


def parser_csv_fao_empresi(
    texte_csv: str,
    fenetre_debut: str,
    fenetre_fin: str,
) -> dict[str, Any]:
    """Agrège un export CSV FAO EMPRES-i+ (foyers animaux mondiaux officiels)."""
    lecteur = csv.DictReader(io.StringIO(texte_csv))
    champs = set(lecteur.fieldnames or ())
    if not {"disease", "country"}.issubset(champs):
        raise ValueError("En-tête CSV FAO EMPRES-i+ invalide.")

    total = 0
    domestiques = 0
    faune_sauvage = 0
    captifs = 0
    pays: set[str] = set()
    derniere_obs = ""

    for ligne in lecteur:
        total += 1
        c = (ligne.get("country") or "").strip()
        if c:
            pays.add(c)
        atype = (ligne.get("animal_type_list") or ligne.get("animal_type") or "").lower()
        if "domestic" in atype:
            domestiques += 1
        if "wild" in atype:
            faune_sauvage += 1
        if "captive" in atype:
            captifs += 1
        d_obs = (ligne.get("observation_date") or ligne.get("report_date") or "").strip()[:10]
        if re.match(r"^202\d-\d{2}-\d{2}$", d_obs) and d_obs > derniere_obs:
            derniere_obs = d_obs

    return {
        "source": "fao",
        "statut": "ok",
        "fao_empresi_30j": {
            "source": "FAO EMPRES-i+ (API publique CSV agrégeant WOAH WAHIS, CC BY 4.0)",
            "url": "https://data.apps.fao.org/catalog/iso/4849cca2-a2bf-4f1a-8348-ea01a692ff30",
            "fenetre_debut": fenetre_debut,
            "fenetre_fin": fenetre_fin,
            "foyers_total": total,
            "foyers_domestiques": domestiques,
            "foyers_faune_sauvage": faune_sauvage,
            "foyers_captifs": captifs,
            "pays_touches": len(pays),
            "pays_liste": sorted(pays),
            "derniere_observation": derniere_obs or None,
            "tronque_limite_1000": total >= 1000,
        },
    }


def collecter_fao_empresi(
    date_ref: date | None = None,
    jours: int = 30,
) -> dict[str, Any]:
    """Interroge l'API CSV ouverte FAO EMPRES-i+ sur une fenêtre glissante de 30 jours."""
    fin = date_ref or datetime.now(timezone.utc).date()
    debut = fin - timedelta(days=jours)
    url = (
        f"{URL_FAO_EMPRESI_BASE}"
        f"&start_date={debut.isoformat()}&end_date={fin.isoformat()}"
        "&diagnosis_status=all&animal_type=all"
        "&disease=Influenza%20-%20Avian&country=all"
    )
    brut = _requete_http_texte(url, timeout=TIMEOUT_FAO_SEC)
    return parser_csv_fao_empresi(brut, fenetre_debut=debut.isoformat(), fenetre_fin=fin.isoformat())


def parser_html_agriculture_fr(html_brut: str) -> dict[str, Any]:
    """Extrait le niveau de risque IAHP et les foyers de la saison en cours sur agriculture.gouv.fr."""
    texte = html_lib.unescape(re.sub(r"<[^>]+>", " ", html_brut))
    texte = re.sub(r"\s+", " ", texte)

    info: dict[str, Any] = {
        "source": "Ministère de l'Agriculture (DGAL France)",
        "url": URL_AGRICULTURE_FR,
    }

    m_date = re.search(
        r"\b(\d{1,2}\s+(?:janvier|février|mars|avril|mai|juin|juillet|août|"
        r"septembre|octobre|novembre|décembre)\s+202\d)\b",
        texte,
        flags=re.IGNORECASE,
    )
    if m_date:
        info["date_maj"] = m_date.group(1)

    m_risque = re.search(
        r"Niveau\s+de\s+risque\s+actuel\s+pour\s+l['’]IAHP\s*:\s*(élevé|modéré|négligeable)",
        texte,
        flags=re.IGNORECASE,
    ) or re.search(
        r"placée\s+en\s+risque\s+(élevé|modéré|négligeable)",
        texte,
        flags=re.IGNORECASE,
    )
    if m_risque:
        info["niveau_risque"] = m_risque.group(1).lower()

    m_depuis = re.search(
        r"risque\s+(?:élevé|modéré|négligeable)\s+depuis\s+le\s+"
        r"(\d{1,2}\s+(?:janvier|février|mars|avril|mai|juin|juillet|août|"
        r"septembre|octobre|novembre|décembre)\s+202\d)",
        texte,
        flags=re.IGNORECASE,
    )
    if m_depuis:
        info["depuis_le"] = m_depuis.group(1)

    # Restriction au paragraphe de la saison actuelle pour ne pas lire la saison précédente
    m_saison = re.search(
        r"Pour\s+la\s+saison\s+actuelle(.+?)(?:Pour\s+la\s+saison\s+précédente|$)",
        texte,
        flags=re.IGNORECASE,
    )
    bloc_saison = m_saison.group(1)[:600] if m_saison else ""

    m_comm = re.search(
        r"\b(\d{1,4})\s+foyers?\s+en\s+élevages?\s+commerciaux",
        bloc_saison,
        flags=re.IGNORECASE,
    )
    m_bc = re.search(
        r"\b(\d{1,4})\s+foyers?\s+en\s+basse-cour",
        bloc_saison,
        flags=re.IGNORECASE,
    )
    if m_comm:
        info["foyers_commerciaux_saison"] = int(m_comm.group(1))
    if m_bc:
        info["foyers_basse_cour_saison"] = int(m_bc.group(1))

    if m_comm and m_bc:
        info["foyers_total_saison"] = int(m_comm.group(1)) + int(m_bc.group(1))
    elif bloc_saison:
        m_tot = re.search(
            r"\b(\d{1,4}|aucun|zéro|zero|un|une|deux|trois|quatre|cinq|six|sept|"
            r"huit|neuf|dix|onze|douze|treize|quatorze|quinze|seize|dix-sept|"
            r"dix-huit|dix-neuf|vingt)\s+foyers?\s+d['’]IAHP",
            bloc_saison,
            flags=re.IGNORECASE,
        )
        if m_tot:
            tok = m_tot.group(1).lower()
            info["foyers_total_saison"] = int(tok) if tok.isdigit() else _MOTS_NOMBRES_FR[tok]

    if "niveau_risque" not in info and "foyers_total_saison" not in info:
        raise ValueError("Indicateurs IAHP introuvables sur agriculture.gouv.fr.")

    return {"source": "agriculture_fr", "statut": "ok", "france_agriculture": info}


def collecter_agriculture_fr() -> dict[str, Any]:
    """Collecte le niveau de risque IAHP et les foyers de la saison en cours en France."""
    return parser_html_agriculture_fr(_requete_http_texte(URL_AGRICULTURE_FR))


_RE_CELLULE_ADIS = re.compile(r"(\d+)\s+(\d{2}/\d{2}/\d{2})|(?<!\d)/(?!\d)")
_RE_LIGNE_HPAI_ADIS = re.compile(
    r"(HPAI\(NON-P\)\s+in\s+(?:Captive|Wild)\s+Birds\s*/\s*"
    r"(?:H\d+N\d+|H\d+\s*\(N\s+untyped\)|Untyped\s+or\s+partially\s+typed)"
    r"|High\s+pathogenicity\s+avian\s+influenza\s+viruses\s*\(Inf\.\s*with\)\s*\(poultry\)\s*/\s*"
    r"(?:H\d+N\d+|H\d+\s*\(N\s+untyped\)|Untyped\s+or\s+partially\s+typed))",
    flags=re.IGNORECASE,
)


def _date_adis_vers_iso(tok: str | None) -> str | None:
    """Convertit une date ADIS ('dd/mm/yy' ou 'dd/mm/yyyy') en ISO 'YYYY-MM-DD'."""
    if not tok:
        return None
    m = re.match(r"^(\d{2})/(\d{2})/(\d{2,4})$", tok.strip())
    if not m:
        return None
    jour, mois, an = m.group(1), m.group(2), m.group(3)
    if len(an) == 2:
        an = f"20{an}"
    return f"{an}-{mois}-{jour}"


def parser_pages_adis_france(
    pages_texte: list[str],
    code_pays: str = "FR",
    est_hebdo: bool = False,
) -> dict[str, Any]:
    """Extrait les foyers IAHP notifiés par un État membre depuis les pages de synthèse d'un PDF ADIS."""
    complet = "\n".join(pages_texte)
    m_per = re.search(
        r"Reporting\s+period\s*:\s*(\d{2}/\d{2}/\d{4})\s*-\s*(\d{2}/\d{2}/\d{4})",
        complet,
        flags=re.IGNORECASE,
    )
    m_crea = re.search(r"created\s+on\s+(\d{2}/\d{2}/\d{4})", complet, flags=re.IGNORECASE)

    codes_pays: list[str] = []
    for page in pages_texte:
        m_hdr = re.search(r"Disease\s*/\s*Disease\s+type[ \t]+([A-Z]{2}(?:[ \t]+[A-Z]{2})+)(?=\s|$)", page)
        if m_hdr:
            codes_pays = m_hdr.group(1).split()
            break
    if not codes_pays:
        raise ValueError("En-tête des pays introuvable dans la synthèse ADIS.")

    periode_debut = _date_adis_vers_iso(m_per.group(1)) if m_per else None
    periode_fin = _date_adis_vers_iso(m_per.group(2)) if m_per else None
    date_creation = _date_adis_vers_iso(m_crea.group(1)) if m_crea else None

    # Sur le rapport hebdomadaire, un pays sans aucune notification sur 7 jours n'a pas de colonne
    if code_pays not in codes_pays:
        if est_hebdo:
            return {
                "periode_debut": periode_debut,
                "periode_fin": periode_fin,
                "date_creation": date_creation,
                "volailles": 0,
                "oiseaux_captifs": 0,
                "faune_sauvage": 0,
                "total": 0,
                "derniere_notification": None,
                "derniere_date_volailles": None,
                "derniere_date_captifs": None,
                "derniere_date_faune": None,
            }
        raise ValueError(f"Code pays '{code_pays}' absent de la synthèse annuelle ADIS.")

    idx_pays = codes_pays.index(code_pays)
    nb_cols = len(codes_pays)

    pages_propres: list[str] = []
    for page in pages_texte:
        p = re.sub(r"Total of outbreaks by disease / disease type and country.*", "", page)
        p = re.sub(r"Reporting period:.*", "", p)
        p = re.sub(r"Disease\s*/\s*Disease\s+type[ \t]+[A-Z]{2}(?:[ \t]+[A-Z]{2})+(?=\s|$)", "", p)
        p = re.sub(r"Legend[\s\S]*$", "", p)
        p = re.sub(r"\n\d+\s*\nAdis\s+(?:Weekly|current\s+year)\s+notification:.*", "", p, flags=re.IGNORECASE)
        p = re.sub(r"Adis\s+(?:Weekly|current\s+year)\s+notification:.*", "", p, flags=re.IGNORECASE)
        p = re.sub(r"The data in this report reflect.*", "", p, flags=re.IGNORECASE)
        pages_propres.append(p)

    bloc = "\n".join(pages_propres)
    compteurs = {"volailles": 0, "oiseaux_captifs": 0, "faune_sauvage": 0}
    dates_cat: dict[str, list[str]] = {"volailles": [], "oiseaux_captifs": [], "faune_sauvage": []}

    for m in _RE_LIGNE_HPAI_ADIS.finditer(bloc):
        lib = re.sub(r"\s+", " ", m.group(1)).strip().lower()
        suite = bloc[m.end() :]
        cellules: list[tuple[int, str | None]] = []
        for cm in _RE_CELLULE_ADIS.finditer(suite):
            if cm.group(1) is not None:
                cellules.append((int(cm.group(1)), _date_adis_vers_iso(cm.group(2))))
            else:
                cellules.append((0, None))
            if len(cellules) == nb_cols:
                break
        if len(cellules) != nb_cols:
            continue

        nb, dt_iso = cellules[idx_pays]
        if "(poultry)" in lib:
            cat = "volailles"
        elif "captive" in lib:
            cat = "oiseaux_captifs"
        else:
            cat = "faune_sauvage"
        compteurs[cat] += nb
        if nb > 0 and dt_iso:
            dates_cat[cat].append(dt_iso)

    toutes_dates = [d for liste in dates_cat.values() for d in liste]
    return {
        "periode_debut": periode_debut,
        "periode_fin": periode_fin,
        "date_creation": date_creation,
        "volailles": compteurs["volailles"],
        "oiseaux_captifs": compteurs["oiseaux_captifs"],
        "faune_sauvage": compteurs["faune_sauvage"],
        "total": compteurs["volailles"] + compteurs["oiseaux_captifs"] + compteurs["faune_sauvage"],
        "derniere_notification": max(toutes_dates) if toutes_dates else None,
        "derniere_date_volailles": max(dates_cat["volailles"]) if dates_cat["volailles"] else None,
        "derniere_date_captifs": max(dates_cat["oiseaux_captifs"]) if dates_cat["oiseaux_captifs"] else None,
        "derniere_date_faune": max(dates_cat["faune_sauvage"]) if dates_cat["faune_sauvage"] else None,
    }


def _lire_pages_synthese_adis(url_pdf: str) -> list[str]:
    """Télécharge un rapport PDF ADIS et extrait uniquement ses premières pages de synthèse."""
    try:
        import pypdf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Dépendance optionnelle 'pypdf' absente pour collecter ADIS.") from exc

    octets = _requete_http_octets(url_pdf, timeout=TIMEOUT_FAO_SEC)
    if not octets.startswith(b"%PDF"):
        raise ValueError(f"Réponse non PDF depuis {url_pdf}.")
    lecteur = pypdf.PdfReader(io.BytesIO(octets))
    pages: list[str] = []
    for i in range(min(5, len(lecteur.pages))):
        txt = lecteur.pages[i].extract_text() or ""
        if i == 0 or "Total of outbreaks by disease" in txt:
            pages.append(txt)
    if not pages:
        raise ValueError(f"Aucune page de synthèse lisible dans {url_pdf}.")
    return pages


def collecter_adis_france() -> dict[str, Any]:
    """Collecte les bilans officiels ADIS (Commission européenne) pour la France (année civile et semaine)."""
    pages_an = _lire_pages_synthese_adis(URL_ADIS_YEAR_PDF)
    pages_hebdo = _lire_pages_synthese_adis(URL_ADIS_WEEKLY_PDF)
    an = parser_pages_adis_france(pages_an, code_pays="FR", est_hebdo=False)
    sem = parser_pages_adis_france(pages_hebdo, code_pays="FR", est_hebdo=True)
    return {
        "source": "adis_eu",
        "statut": "ok",
        "france_adis": {
            "source": "Commission européenne ADIS (Animal Disease Information System)",
            "url_portail": URL_ADIS_PORTAL,
            "url_annuel": URL_ADIS_YEAR_PDF,
            "url_hebdo": URL_ADIS_WEEKLY_PDF,
            "date_creation": an.get("date_creation") or sem.get("date_creation"),
            "annee_en_cours": {
                "periode_debut": an.get("periode_debut"),
                "periode_fin": an.get("periode_fin"),
                "volailles": an["volailles"],
                "oiseaux_captifs": an["oiseaux_captifs"],
                "faune_sauvage": an["faune_sauvage"],
                "total": an["total"],
                "derniere_notification": an.get("derniere_notification"),
                "derniere_date_volailles": an.get("derniere_date_volailles"),
                "derniere_date_captifs": an.get("derniere_date_captifs"),
                "derniere_date_faune": an.get("derniere_date_faune"),
            },
            "semaine": {
                "periode_debut": sem.get("periode_debut"),
                "periode_fin": sem.get("periode_fin"),
                "volailles": sem["volailles"],
                "oiseaux_captifs": sem["oiseaux_captifs"],
                "faune_sauvage": sem["faune_sauvage"],
                "total": sem["total"],
                "derniere_notification": sem.get("derniere_notification"),
            },
        },
    }


def extraire_dernier_pdf_woah(html_brut: str) -> tuple[str, int]:
    """Repère l'URL du dernier HPAI Situation Report PDF indexé sur woah.org."""
    trouves: list[tuple[int, str]] = []
    for m in re.finditer(
        r"(https?://[^\s\"'<>]*hpai-situation-report-(\d+)\.pdf)",
        html_brut,
        flags=re.IGNORECASE,
    ):
        trouves.append((int(m.group(2)), m.group(1)))
    if not trouves:
        raise ValueError("Aucun PDF 'hpai-situation-report-*.pdf' trouvé sur woah.org.")
    trouves.sort(key=lambda item: item[0], reverse=True)
    num, url = trouves[0]
    return url, num


def _entier_en(tok: str) -> int:
    return int(tok.replace(",", "").strip())


def _corriger_crenage_annees(texte: str) -> str:
    """Répare les coupures de crénage PDF sur les années (ex. '202 6' -> '2026')."""
    corrige = re.sub(r"\b(20\d)\s+(\d)\b", r"\1\2", texte)
    return re.sub(r"\b(20)\s+(\d{2})\b", r"\1\2", corrige)


def parser_texte_woah_sitrep(
    texte: str,
    url: str = "",
    numero: int | None = None,
) -> dict[str, Any]:
    """Extrait le Tableau 1 (trois vagues saisonnières) d'un WOAH HPAI Situation Report."""
    norm = re.sub(r"\s+", " ", texte)

    num_rep = numero
    m_num = re.search(r"Situation\s+Report\s+(\d{1,4})\b", norm, flags=re.IGNORECASE)
    if m_num:
        num_rep = int(m_num.group(1))

    periode_couverte = None
    m_per = re.search(
        r"Period\s+covered\s*:\s*([A-Za-z0-9\s\-–—]+?)\s+This\s+report",
        norm,
        flags=re.IGNORECASE,
    )
    if m_per:
        periode_couverte = _corriger_crenage_annees(m_per.group(1).strip())

    idx_t1 = norm.find("Table 1.")
    bloc_t1 = _corriger_crenage_annees(norm[idx_t1 : idx_t1 + 1800] if idx_t1 != -1 else norm)

    periodes = re.findall(
        r"\d{2}\s+[A-Za-z]{3,9}\s+202\d\s*[-–—]\s*\d{2}\s+[A-Za-z]{3,9}\s+202\d",
        bloc_t1,
    )
    periodes = [re.sub(r"\s*[-–—]\s*", " - ", re.sub(r"\s+", " ", p)).strip() for p in periodes[:3]]

    def _trois_entiers(libelle_regex: str) -> list[int]:
        m = re.search(
            libelle_regex + r"\s+(\d[\d,]*)\s+(\d[\d,]*)\s+(\d[\d,]*)",
            bloc_t1,
            flags=re.IGNORECASE,
        )
        if not m:
            raise ValueError(f"Ligne Tableau 1 introuvable pour '{libelle_regex}'.")
        return [_entier_en(m.group(1)), _entier_en(m.group(2)), _entier_en(m.group(3))]

    pays_vol = _trois_entiers(r"Countries\s+and\s+territories\s+reporting\s+HPAI\s+in\s+poultry")
    foyers_vol = _trois_entiers(r"No\.\s*of\s+HPAI\s+outbreaks\s+in\s+poultry")
    pays_wild = _trois_entiers(r"Countries\s+and\s+territories\s+reporting\s+HPAI\s+in\s+wild\s+birds")
    foyers_wild = _trois_entiers(r"No\.\s*of\s+HPAI\s+outbreaks\s+in\s+wild\s+birds")

    vagues = []
    for i in range(3):
        vagues.append(
            {
                "periode": periodes[i] if i < len(periodes) else f"Vague {i + 1}",
                "pays_volailles": pays_vol[i],
                "foyers_volailles": foyers_vol[i],
                "pays_faune_sauvage": pays_wild[i],
                "foyers_faune_sauvage": foyers_wild[i],
            }
        )

    lib_num = f" {num_rep}" if num_rep is not None else ""
    lib_per = f" ({periode_couverte})" if periode_couverte else ""
    return {
        "source": "woah_wahis",
        "statut": "ok",
        "woah_sitrep": {
            "source": f"WOAH / OMSA, HPAI Situation Report{lib_num}{lib_per}",
            "url": url or URL_WOAH_AI_INDEX,
            "page_index": URL_WOAH_AI_INDEX,
            "numero_rapport": num_rep,
            "periode_couverte": periode_couverte,
            "vagues": vagues,
        },
    }


def collecter_woah_sitrep() -> dict[str, Any]:
    """Télécharge et parse le dernier WOAH HPAI Situation Report PDF via pypdf."""
    try:
        import pypdf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Dépendance optionnelle 'pypdf' absente pour collecter WOAH.") from exc

    html_index = _requete_http_texte(URL_WOAH_AI_INDEX, timeout=TIMEOUT_HTTP_SEC)
    pdf_url, num_rep = extraire_dernier_pdf_woah(html_index)
    octets = _requete_http_octets(pdf_url, timeout=TIMEOUT_FAO_SEC)
    if not octets.startswith(b"%PDF"):
        raise ValueError(f"Réponse non PDF depuis {pdf_url}.")
    lecteur = pypdf.PdfReader(io.BytesIO(octets))
    texte = "\n".join(
        (lecteur.pages[i].extract_text() or "")
        for i in range(min(4, len(lecteur.pages)))
    )
    return parser_texte_woah_sitrep(texte, url=pdf_url, numero=num_rep)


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

    # Synchronisation de cohérence sur l'atlas mondial (cas humains A(H5N1))
    atlas = donnees.get("atlas_mondial")
    if isinstance(atlas, dict):
        hum = atlas.get("cas_humains_h5n1")
        if isinstance(hum, dict):
            hum["total_cas"] = cas_oms
            hum["total_deces"] = deces_oms
            hum["cfr_pct"] = ind["cfr_oms_pct"]
            pays_hum = hum.get("pays")
            if isinstance(pays_hum, dict) and isinstance(pays_hum.get("USA"), dict):
                pays_hum["USA"]["cas"] = cas_us
                pays_hum["USA"]["deces"] = deces_us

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


def construire_snapshot_historique(donnees: dict[str, Any]) -> dict[str, Any]:
    """Extrait un point chronologique compact depuis stats_h5n1.json."""
    ind = donnees.get("indicateurs") or {}
    veille = donnees.get("veille_automatisee") or {}
    fao = veille.get("fao_empresi_30j") or {}
    fr = veille.get("france_agriculture") or {}
    adis = veille.get("france_adis") or {}
    adis_an = adis.get("annee_en_cours") or {}
    adis_sem = adis.get("semaine") or {}

    sources_cibles = {
        "cdc",
        "chp_hk",
        "woah_wahis",
        "fao",
        "agriculture_fr",
        "adis_eu",
        "europepmc",
        "ecdc",
    }
    sources_statut: dict[str, str] = {}
    for src in donnees.get("sources") or []:
        sid = src.get("id")
        if sid in sources_cibles:
            sources_statut[str(sid)] = str(src.get("statut") or "inconnu")

    return {
        "date": str(donnees.get("date_coupure") or (donnees.get("updated_at") or "")[:10]),
        "updated_at": str(donnees.get("updated_at") or ""),
        "indicateurs": {
            "cas_oms_cumules": ind.get("cas_oms_cumules"),
            "deces_oms_cumules": ind.get("deces_oms_cumules"),
            "cfr_oms_pct": ind.get("cfr_oms_pct"),
            "cas_us_2024_2026": ind.get("cas_us_2024_2026"),
            "deces_us_2024_2026": ind.get("deces_us_2024_2026"),
            "cfr_us_estime_pct": ind.get("cfr_us_estime_pct"),
            "fermes_laitieres_us": ind.get("fermes_laitieres_us"),
            "etats_laitiers_us": ind.get("etats_laitiers_us"),
            "r0_humain_median": ind.get("r0_humain_median"),
            "publications_europepmc_2024_2026": ind.get("publications_europepmc_2024_2026"),
        },
        "fao_30j": {
            "fenetre_debut": fao.get("fenetre_debut"),
            "fenetre_fin": fao.get("fenetre_fin"),
            "foyers_total": fao.get("foyers_total"),
            "foyers_domestiques": fao.get("foyers_domestiques"),
            "foyers_faune_sauvage": fao.get("foyers_faune_sauvage"),
            "foyers_captifs": fao.get("foyers_captifs"),
            "pays_touches": fao.get("pays_touches"),
            "pays_liste": list(fao.get("pays_liste") or []),
        },
        "france": {
            "date_maj": fr.get("date_maj"),
            "niveau_risque": fr.get("niveau_risque"),
            "foyers_commerciaux_saison": fr.get("foyers_commerciaux_saison"),
            "foyers_basse_cour_saison": fr.get("foyers_basse_cour_saison"),
            "foyers_total_saison": fr.get("foyers_total_saison"),
        },
        "france_adis": {
            "date_creation": adis.get("date_creation"),
            "periode_fin": adis_an.get("periode_fin"),
            "annee_volailles": adis_an.get("volailles"),
            "annee_captifs": adis_an.get("oiseaux_captifs"),
            "annee_faune_sauvage": adis_an.get("faune_sauvage"),
            "annee_total": adis_an.get("total"),
            "semaine_volailles": adis_sem.get("volailles"),
            "semaine_captifs": adis_sem.get("oiseaux_captifs"),
            "semaine_faune_sauvage": adis_sem.get("faune_sauvage"),
            "semaine_total": adis_sem.get("total"),
        },
        "statut_interhumain": str(donnees.get("statut_interhumain") or ""),
        "sources_statut": sources_statut,
    }


def mettre_a_jour_historique(
    donnees: dict[str, Any],
    chemin_historique: Path = FICHIER_HISTORIQUE_DEFAUT,
) -> dict[str, Any]:
    """Ajoute ou met à jour le snapshot du jour dans historique_stats.json."""
    if chemin_historique.exists():
        historique = json.loads(chemin_historique.read_text(encoding="utf-8"))
        if not isinstance(historique, dict) or not isinstance(historique.get("snapshots"), list):
            historique = {}
    else:
        historique = {}

    snapshots: list[dict[str, Any]] = list(historique.get("snapshots") or [])
    point = construire_snapshot_historique(donnees)
    date_point = point["date"]

    remplace = False
    for idx, existant in enumerate(snapshots):
        if existant.get("date") == date_point:
            snapshots[idx] = point
            remplace = True
            break
    if not remplace:
        snapshots.append(point)

    snapshots.sort(key=lambda s: str(s.get("date") or ""))

    sortie = {
        "schema_version": "1.0",
        "description": (
            "Série chronologique hebdomadaire des indicateurs observés H5N1/IAHP "
            "(mode ajout dédupliqué par date_coupure)."
        ),
        "updated_at": str(donnees.get("updated_at") or ""),
        "snapshots": snapshots,
    }
    contenu = json.dumps(sortie, ensure_ascii=False, indent=2) + "\n"
    chemin_tmp = chemin_historique.with_suffix(".json.tmp")
    chemin_tmp.write_text(contenu, encoding="utf-8")
    os.replace(chemin_tmp, chemin_historique)
    return sortie


def actualiser(
    chemin_fichier: Path = FICHIER_STATS_DEFAUT,
    en_ligne: bool = True,
    surcharges: dict[str, Any] | None = None,
    gcs_bucket: str | None = None,
    gcs_objet: str = "stats_h5n1.json",
    chemin_historique: Path | None = None,
) -> dict[str, Any]:
    """Met à jour stats_h5n1.json, valide les scénarios et synchronise optionnellement GCS."""
    donnees = json.loads(chemin_fichier.read_text(encoding="utf-8"))
    maintenant = datetime.now(timezone.utc)
    horodatage_iso = maintenant.strftime("%Y-%m-%dT%H:%M:%SZ")
    date_jour = maintenant.strftime("%Y-%m-%d")

    journal_collecte: list[dict[str, str]] = []

    if en_ligne:
        veille = donnees.setdefault("veille_automatisee", {})
        cas_us_actualise_par_cdc = False

        for nom, fn in (
            ("cdc", collecter_cdc),
            ("chp_hk", collecter_chp_hk),
            ("woah_wahis", collecter_woah_sitrep),
            ("fao", collecter_fao_empresi),
            ("agriculture_fr", collecter_agriculture_fr),
            ("adis_eu", collecter_adis_france),
            ("europepmc", collecter_europepmc),
            ("ecdc", collecter_ecdc),
        ):
            try:
                res = fn()
                journal_collecte.append({"source": nom, "statut": "ok"})
                ind = donnees["indicateurs"]

                if nom == "cdc":
                    if "cas_us_2024_2026" in res and int(res["cas_us_2024_2026"]) >= int(ind["cas_us_2024_2026"]):
                        ind["cas_us_2024_2026"] = int(res["cas_us_2024_2026"])
                        cas_us_actualise_par_cdc = True
                    if "statut_interhumain" in res:
                        donnees["statut_interhumain"] = res["statut_interhumain"]

                elif nom == "chp_hk":
                    cas_chp = int(res["cas_oms_cumules"])
                    dec_chp = int(res["deces_oms_cumules"])
                    if cas_chp >= int(ind["cas_oms_cumules"]) and dec_chp >= int(ind["deces_oms_cumules"]):
                        ind["cas_oms_cumules"] = cas_chp
                        ind["deces_oms_cumules"] = dec_chp
                    if (
                        not cas_us_actualise_par_cdc
                        and "cas_us_chp" in res
                        and int(res["cas_us_chp"]) >= int(ind["cas_us_2024_2026"])
                    ):
                        ind["cas_us_2024_2026"] = int(res["cas_us_chp"])

                    veille["chp_hk_bulletin"] = {
                        "volume": res.get("volume"),
                        "numero": res.get("numero"),
                        "date_publication": res.get("date_publication"),
                        "url": res.get("url"),
                        "cas_cumules": cas_chp,
                        "deces_cumules": dec_chp,
                        "cfr_pct": res.get("cfr_oms_pct"),
                    }
                    reperes = donnees.get("reperes_epizootie_fiabilises")
                    if isinstance(reperes, dict) and isinstance(reperes.get("bilan_humain_annuel"), dict):
                        bh = reperes["bilan_humain_annuel"]
                        if res.get("url"):
                            bh["url"] = res["url"]
                        if res.get("volume") and res.get("numero"):
                            pub_str = f" ({res['date_publication']})" if res.get("date_publication") else ""
                            bh["source"] = (
                                f"CHP Hong Kong, Avian Influenza Report Vol. {res['volume']} "
                                f"N°{res['numero']}{pub_str}"
                            )
                        for k_yr, v_yr in (res.get("annees_recentes") or {}).items():
                            bh[k_yr] = v_yr

                elif nom == "woah_wahis" and "woah_sitrep" in res:
                    veille["woah_sitrep"] = res["woah_sitrep"]

                elif nom == "fao" and "fao_empresi_30j" in res:
                    veille["fao_empresi_30j"] = res["fao_empresi_30j"]

                elif nom == "agriculture_fr" and "france_agriculture" in res:
                    veille["france_agriculture"] = res["france_agriculture"]

                elif nom == "adis_eu" and "france_adis" in res:
                    veille["france_adis"] = res["france_adis"]

                elif nom == "europepmc" and "publications_europepmc_2024_2026" in res:
                    ind["publications_europepmc_2024_2026"] = int(res["publications_europepmc_2024_2026"])

                elif nom == "ecdc" and "date_ecdc" in res:
                    veille["ecdc_derniere_date"] = res["date_ecdc"]

                ids_maj = {nom}
                if nom == "chp_hk":
                    ids_maj.add("oms")

                for src in donnees.get("sources", []):
                    if src.get("id") in ids_maj:
                        src["date_verif"] = date_jour
                        src["statut"] = "actualise"
                        if nom == "chp_hk" and src.get("id") == "chp_hk" and res.get("url"):
                            src["url"] = res["url"]
            except (
                urllib.error.URLError,
                TimeoutError,
                ValueError,
                OSError,
                RuntimeError,
                ImportError,
            ) as exc:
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

    cible_historique = (
        chemin_historique
        if chemin_historique is not None
        else chemin_fichier.parent / "historique_stats.json"
    )
    historique = mettre_a_jour_historique(donnees, chemin_historique=cible_historique)

    if gcs_bucket:
        televerser_vers_gcs(contenu_texte.encode("utf-8"), bucket=gcs_bucket, objet=gcs_objet)

    return {
        "updated_at": horodatage_iso,
        "indicateurs": donnees["indicateurs"],
        "collecte": journal_collecte,
        "historique_points": len(historique["snapshots"]),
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
