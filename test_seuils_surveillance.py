"""Suite de tests unitaires pour le module seuils_surveillance (MEM corrigé et MASS)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from seir_multihote import (
    ConditionsInitialesSEIR,
    ParametresSEIR,
    resoudre_seir,
)
from seuils_surveillance import (
    SAISONS_HISTORIQUES_DEFAUT,
    SaisonHistorique,
    calculer_seuils_mem_corrige,
    calculer_seuils_mem_defaut,
    classifier_niveau_mem,
    convertir_simulation_en_incidence_hebdo,
    evaluer_consensus_mass,
    evaluer_surveillance_simulation,
    evaluer_trajectoire_mem,
    extraire_fenetre_epidemique_map,
    saisons_historiques_depuis_dict,
    saisons_historiques_vers_dict,
)


class TestDonneesHistoriquesEtMAP:
    """Vérifie le jeu historique Sentinelles et le découpage MAP (Vega 2013)."""

    def test_jeu_historique_defaut_coherent_et_serialisable(self) -> None:
        assert len(SAISONS_HISTORIQUES_DEFAUT) >= 7
        reg = [s for s in SAISONS_HISTORIQUES_DEFAUT if not s.perturbee_covid]
        cov = [s for s in SAISONS_HISTORIQUES_DEFAUT if s.perturbee_covid]
        assert len(reg) >= 5
        assert len(cov) == 2
        for s in SAISONS_HISTORIQUES_DEFAUT:
            assert len(s.taux_hebdo) == 52
            assert min(s.taux_hebdo) > 0.0

        ser = saisons_historiques_vers_dict(SAISONS_HISTORIQUES_DEFAUT)
        rebuilt = saisons_historiques_depuis_dict(ser)
        assert rebuilt == SAISONS_HISTORIQUES_DEFAUT

    def test_fenetre_map_encadre_le_pic_hivernal(self) -> None:
        saison = SAISONS_HISTORIQUES_DEFAUT[1]
        hiver = saison.taux_hebdo[:33]
        debut, fin = extraire_fenetre_epidemique_map(hiver)
        idx_pic = int(np.argmax(hiver))
        assert 0 < debut <= idx_pic < fin < 33
        assert 3 <= (fin - debut) <= 18


class TestMEMDefautVsCorrigeBracherLittek:
    """Vérifie les équations exactes de MEM défaut et MEM corrigé (Bracher et Littek 2024)."""

    def test_formule_exacte_student_predictif_sur_pics_uniques(self) -> None:
        saisons_reg = [s for s in SAISONS_HISTORIQUES_DEFAUT if not s.perturbee_covid]
        m = len(saisons_reg)
        pics = np.array([max(s.taux_hebdo[:33]) for s in saisons_reg], dtype=np.float64)
        log_pics = np.log(pics)
        mu_log = float(np.mean(log_pics))
        sd_log = float(np.std(log_pics, ddof=1))

        seuils = calculer_seuils_mem_corrige(SAISONS_HISTORIQUES_DEFAUT, exclure_covid=True)
        assert seuils.methode == "mem_corrige_bracher_littek"
        assert seuils.nb_saisons == m
        assert seuils.n_par_saison == 1
        assert math.isclose(seuils.moyenne_log, mu_log, rel_tol=1e-12)
        assert math.isclose(seuils.ecart_type_log, sd_log, rel_tol=1e-12)

        facteur_pred = math.sqrt(1.0 + 1.0 / m)
        attendu_eleve = math.exp(mu_log + sd_log * facteur_pred * float(stats.t.ppf(0.90, df=m - 1)))
        attendu_tres_eleve = math.exp(mu_log + sd_log * facteur_pred * float(stats.t.ppf(0.975, df=m - 1)))
        attendu_moyen = max(
            seuils.seuil_epidemique,
            math.exp(mu_log + sd_log * facteur_pred * float(stats.t.ppf(0.40, df=m - 1))),
        )

        assert math.isclose(seuils.seuil_moyen, attendu_moyen, rel_tol=1e-10)
        assert math.isclose(seuils.seuil_eleve, attendu_eleve, rel_tol=1e-10)
        assert math.isclose(seuils.seuil_tres_eleve, attendu_tres_eleve, rel_tol=1e-10)
        assert seuils.seuil_epidemique <= seuils.seuil_moyen <= seuils.seuil_eleve <= seuils.seuil_tres_eleve

    def test_mem_defaut_sous_estime_les_seuils_intensite_et_surclasse(self) -> None:
        s_def = calculer_seuils_mem_defaut(SAISONS_HISTORIQUES_DEFAUT, exclure_covid=True)
        s_cor = calculer_seuils_mem_corrige(SAISONS_HISTORIQUES_DEFAUT, exclure_covid=True)

        # Le cumul n = 30/m + loi normale tire les seuils vers le bas (Bracher et Littek 2024)
        assert s_def.n_par_saison > 1
        assert s_cor.n_par_saison == 1
        assert s_cor.seuil_moyen > s_def.seuil_moyen
        assert s_cor.seuil_eleve > s_def.seuil_eleve
        assert s_cor.seuil_tres_eleve > s_def.seuil_tres_eleve

        # Une incidence entre le seuil tres_eleve defaut et corrige provoque une surclassification
        val_intermediaire = 0.5 * (s_def.seuil_tres_eleve + s_cor.seuil_tres_eleve)
        assert classifier_niveau_mem(val_intermediaire, s_def) == "tres_eleve"
        assert classifier_niveau_mem(val_intermediaire, s_cor) in {"moyen", "eleve"}

        courbe = [22.0] * 6 + [90.0, 200.0, val_intermediaire, 210.0, 95.0] + [22.0] * 14
        ev = evaluer_trajectoire_mem(courbe, exclure_covid=True)
        assert ev.niveau_max_defaut == "tres_eleve"
        assert ev.surclassification_defaut is True

    def test_exclusion_covid_evite_distorsion_log_ecart_type(self) -> None:
        s_clean = calculer_seuils_mem_corrige(SAISONS_HISTORIQUES_DEFAUT, exclure_covid=True)
        s_polluted = calculer_seuils_mem_corrige(SAISONS_HISTORIQUES_DEFAUT, exclure_covid=False)

        # Inclure 2020-2021 (pic quasi nul) fait exploser la variance logarithmique et déforme le seuil très élevé
        assert s_polluted.nb_saisons == s_clean.nb_saisons + 2
        assert s_polluted.ecart_type_log > s_clean.ecart_type_log * 2.5
        assert s_polluted.seuil_tres_eleve > s_clean.seuil_tres_eleve * 2.0

    def test_rejet_historique_insuffisant(self) -> None:
        with pytest.raises(ValueError, match="saisons"):
            calculer_seuils_mem_corrige(SAISONS_HISTORIQUES_DEFAUT[:2], exclure_covid=True)


class TestConsensusMASS:
    """Vérifie le consensus 3 sources x 3 modèles de MASS (Pelat 2017 / SpF)."""

    def test_courbe_plate_reste_inter_epidemique(self) -> None:
        courbe_calme = [22.0] * 25
        res = evaluer_consensus_mass(courbe_calme, exclure_covid=True)
        assert res.phase_max == "inter_epidemique"
        assert res.semaine_pre_epidemique is None
        assert res.semaine_epidemique is None
        assert res.nb_semaines_epidemiques == 0
        assert max(res.alarmes_par_semaine) <= 3

    def test_vague_saisonniere_traverse_pre_epidemique_puis_epidemique(self) -> None:
        # Vague réaliste culminant à 340 / 100 000
        t = np.arange(25, dtype=np.float64)
        courbe = 22.0 + 320.0 * np.exp(-0.5 * ((t - 11.0) / 2.4) ** 2)
        res = evaluer_consensus_mass(courbe.tolist(), exclure_covid=True)

        assert res.phase_max == "epidemique"
        assert res.semaine_epidemique is not None
        assert res.nb_semaines_epidemiques >= 2
        assert max(res.alarmes_par_semaine) == 9
        # Les 3 familles de modèles déclenchent bien au pic
        idx_pic = int(np.argmax(courbe))
        assert res.detail_modeles["serfling"][idx_pic] == 3
        assert res.detail_modeles["robuste"][idx_pic] == 3
        assert res.detail_modeles["hmm"][idx_pic] == 3
        # Vérifie que toute phase intermédiaire après le pic est étiquetée post_epidemique
        for idx, phase in enumerate(res.phases_hebdo):
            if idx > idx_pic and 4 <= res.alarmes_par_semaine[idx] < 9:
                assert phase == "post_epidemique"

    def test_filtre_virologique_ecdc_bloque_fausse_alerte_non_grippale(self) -> None:
        # Pic syndromique modéré mais pos_viro < 10 % lorsque le fond non grippal est très élevé
        courbe = [22.0] * 8 + [120.0, 145.0, 130.0] + [22.0] * 14
        res_sans = evaluer_consensus_mass(
            courbe, exclure_covid=True, filtre_virologique_ecdc=False, fond_non_grippal=140.0
        )
        res_avec = evaluer_consensus_mass(
            courbe, exclure_covid=True, filtre_virologique_ecdc=True, fond_non_grippal=140.0
        )
        assert max(res_avec.positivite_virologique) < 0.10
        assert res_avec.phase_max == "inter_epidemique"
        assert res_avec.nb_semaines_epidemiques == 0
        # Sans filtre virologique, la même bosse déclenche au moins des alarmes statistiques
        assert max(res_sans.alarmes_par_semaine) >= max(res_avec.alarmes_par_semaine)


class TestIntegrationSEIRSurveillance:
    """Vérifie le pont entre trajectoires SEIR humaines et seuils MEM/MASS."""

    def test_grippe_saisonniere_vs_vaccination_pediatrique(self) -> None:
        N = np.array([21000.0, 58000.0, 21000.0])
        beta = np.array(
            [
                [0.4326, 0.2390, 0.0360],
                [0.0865, 0.3811, 0.0577],
                [0.0360, 0.1593, 0.1339],
            ]
        )
        params = ParametresSEIR(
            N=N,
            beta=beta,
            sigma=np.full(3, 1.0 / 1.4),
            gamma=np.full(3, 1.0 / 2.8),
            noms=("Enfants (0-17)", "Adultes (18-64)", "Seniors (65+)"),
        )
        t_eval = np.linspace(0.0, 180.0, 361)

        # H6: grippe saisonnière A(H3N2)
        ci_h6 = ConditionsInitialesSEIR.depuis_infectes(
            params, I0=[15.0, 10.0, 2.0], R0=N * np.array([0.16, 0.25, 0.30])
        )
        sim_h6 = resoudre_seir(params, ci_h6, (0.0, 180.0), t_eval=t_eval)
        inc_h6 = convertir_simulation_en_incidence_hebdo(
            sim_h6, params, indices_humains=(0, 1, 2), fraction_consultation=0.10, fond_non_grippal=22.0
        )
        assert len(inc_h6) == 25
        assert 200.0 <= max(inc_h6) <= 400.0

        eval_h6 = evaluer_surveillance_simulation(
            sim_h6, params, indices_humains=(0, 1, 2), fraction_consultation=0.10
        )
        assert eval_h6["mass"].phase_max == "epidemique"
        assert eval_h6["mem"].niveau_max_corrige in {"faible", "moyen", "eleve"}

        # H9: vaccination pédiatrique (60 % d'immunité chez les enfants)
        ci_h9 = ConditionsInitialesSEIR.depuis_infectes(
            params, I0=[15.0, 10.0, 2.0], R0=N * np.array([0.60, 0.25, 0.30])
        )
        sim_h9 = resoudre_seir(params, ci_h9, (0.0, 180.0), t_eval=t_eval)
        eval_h9 = evaluer_surveillance_simulation(
            sim_h9, params, indices_humains=(0, 1, 2), fraction_consultation=0.10
        )
        assert eval_h9["mem"].niveau_max_corrige == "ligne_base"
        assert eval_h9["mass"].phase_max == "inter_epidemique"


class TestPariteJavaScriptSimulateur:
    """Vérifie la parité numérique exacte entre seuils_surveillance.py et simulateur_seir_h5n1.html."""

    def test_parite_mem_corrige_et_mass_avec_moteur_js_embarque(self, tmp_path) -> None:
        import json
        import shutil
        import subprocess
        from pathlib import Path

        node_bin = shutil.which("node")
        if node_bin is None:
            pytest.skip("Node.js indisponible pour la vérification de parité JS.")

        racine = Path(__file__).resolve().parent
        html_path = racine / "simulateur_seir_h5n1.html"
        if not html_path.exists():
            html_path = racine / "index.html"
        html = html_path.read_text(encoding="utf-8")

        # 1. Vérifie que tout le bloc <script> du simulateur est syntaxiquement valide
        script_start = html.index("<script>") + len("<script>")
        script_end = html.rindex("</script>")
        full_script_path = tmp_path / "full_script.js"
        full_script_path.write_text(html[script_start:script_end], encoding="utf-8")
        chk = subprocess.run(
            [node_bin, "--check", str(full_script_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert chk.returncode == 0, f"Erreur syntaxe JS: {chk.stderr}"

        # 2. Extrait SurveillanceEngine et compare chaque sortie à Python
        s_start = html.index("/* === MOTEUR_SURVEILLANCE_DEBUT === */")
        s_end = html.index("/* === MOTEUR_SURVEILLANCE_FIN === */")
        surv_src = html[s_start:s_end]

        t = np.arange(25, dtype=np.float64)
        courbe = (22.0 + 340.0 * np.exp(-0.5 * ((t - 11.0) / 2.5) ** 2)).tolist()
        saisons_json = saisons_historiques_vers_dict(SAISONS_HISTORIQUES_DEFAUT)

        payload_in = json.dumps({"saisons": saisons_json, "courbe": courbe})
        runner_path = tmp_path / "parity_surveillance.js"
        runner_path.write_text(
            surv_src
            + "\nconst inp = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
            + "const out = {\n"
            + "  t4_975: SurveillanceEngine.studentTQuantile(0.975, 4),\n"
            + "  t5_90: SurveillanceEngine.studentTQuantile(0.90, 5),\n"
            + "  t5_40: SurveillanceEngine.studentTQuantile(0.40, 5),\n"
            + "  memClean: SurveillanceEngine.evaluerTrajectoireMEM(inp.courbe, inp.saisons, true),\n"
            + "  memCovid: SurveillanceEngine.evaluerTrajectoireMEM(inp.courbe, inp.saisons, false),\n"
            + "  massClean: SurveillanceEngine.evaluerConsensusMASS(inp.courbe, inp.saisons, true, false, 22.0),\n"
            + "  massViro: SurveillanceEngine.evaluerConsensusMASS(inp.courbe, inp.saisons, true, true, 140.0),\n"
            + "};\n"
            + "process.stdout.write(JSON.stringify(out));\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [node_bin, str(runner_path)],
            input=payload_in,
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=True,
        )
        js = json.loads(proc.stdout)

        # Quantiles de Student exacts
        assert math.isclose(js["t4_975"], float(stats.t.ppf(0.975, df=4)), rel_tol=1e-9)
        assert math.isclose(js["t5_90"], float(stats.t.ppf(0.90, df=5)), rel_tol=1e-9)
        assert math.isclose(js["t5_40"], float(stats.t.ppf(0.40, df=5)), rel_tol=1e-9)

        # MEM corrigé et défaut (hors COVID et avec COVID)
        for key, excl in (("memClean", True), ("memCovid", False)):
            py_mem = evaluer_trajectoire_mem(courbe, exclure_covid=excl)
            js_mem = js[key]
            for attr_py, attr_js in (
                ("seuil_epidemique", "seuilEpidemique"),
                ("seuil_moyen", "seuilMoyen"),
                ("seuil_eleve", "seuilEleve"),
                ("seuil_tres_eleve", "seuilTresEleve"),
            ):
                assert math.isclose(
                    getattr(py_mem.seuils_corrige, attr_py),
                    js_mem["seuilsCorrige"][attr_js],
                    rel_tol=1e-7,
                )
                assert math.isclose(
                    getattr(py_mem.seuils_defaut, attr_py),
                    js_mem["seuilsDefaut"][attr_js],
                    rel_tol=1e-7,
                )
            assert js_mem["niveauMaxCorrige"] == py_mem.niveau_max_corrige
            assert js_mem["niveauMaxDefaut"] == py_mem.niveau_max_defaut
            assert js_mem["surclassificationDefaut"] == py_mem.surclassification_defaut

        # MASS consensus 3 flux x 3 modèles (avec et sans porte virologique)
        py_mass = evaluer_consensus_mass(courbe, exclure_covid=True, filtre_virologique_ecdc=False)
        js_mass = js["massClean"]
        assert js_mass["alarmesParSemaine"] == list(py_mass.alarmes_par_semaine)
        assert js_mass["phasesHebdo"] == list(py_mass.phases_hebdo)
        assert js_mass["phaseMax"] == py_mass.phase_max
        assert np.allclose(
            js_mass["seuilsSerflingSentinelles"],
            py_mass.seuils_serfling_sentinelles,
            rtol=1e-6,
            atol=1e-6,
        )

        py_mass_v = evaluer_consensus_mass(
            courbe, exclure_covid=True, filtre_virologique_ecdc=True, fond_non_grippal=140.0
        )
        assert js["massViro"]["alarmesParSemaine"] == list(py_mass_v.alarmes_par_semaine)
        assert js["massViro"]["phasesHebdo"] == list(py_mass_v.phases_hebdo)

