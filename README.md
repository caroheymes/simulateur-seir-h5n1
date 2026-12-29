# Simulateur SEIR multi-populations, grippe humaine et surveillance MEM/MASS

Accès direct à la visualisation en ligne: [https://caroheymes.github.io/simulateur-seir-h5n1/](https://caroheymes.github.io/simulateur-seir-h5n1/)

## 1. Objet et accès en ligne (Description)

Ce dépôt héberge un simulateur épidémiologique interactif couvrant à la fois la grippe aviaire zoonotique A(H5N1) (scénarios `H1` à `H5`) et la grippe humaine saisonnière et pandémique structurée par âge (scénarios `H6` à `H9`). L'application combine un modèle compartimental SEIR couplé à `n` sous-populations (2 à 4 hôtes ou classes d'âge), une analyse spectrale exacte de `K = F V^-1`, une carte dynamique de propagation par foyers géographiques et un moteur opérationnel de seuils d'alerte MEM corrigés (Bracher et Littek) et MASS (Santé publique France).

GitHub Pages publie l'interface en accès libre à l'adresse [https://caroheymes.github.io/simulateur-seir-h5n1/](https://caroheymes.github.io/simulateur-seir-h5n1/). Par défaut, la façade publique bilingue (`FR / EN`) expose exclusivement les données officielles observées (atlas mondial interactif en 3 cartes avec export PNG, suivi hebdomadaire issu de `historique_stats.json` et registre des 26 sources verrouillé avec lien de demande via LinkedIn). L'intégralité du simulateur mathématique (scénarios `H1` à `H9`, analyse spectrale, carte de flux spatiale et seuils MEM/MASS) reste accessible via `?mode=expert`.

La page [index.html](index.html) embarque les trois moteurs JavaScript (`SEIREngine`, `SEIRSpatialEngine` et `SurveillanceEngine`) ainsi que les fonds cartographiques vectoriels. Elle charge [stats_h5n1.json](stats_h5n1.json) et [historique_stats.json](historique_stats.json) en HTTP ou HTTPS et bascule sur un jeu de repli embarqué en ouverture locale `file://`.

REMARQUE: Les scénarios `H1` à `H9` constituent des hypothèses exploratoires et pédagogiques d'analyse de sensibilité calibrées sur la littérature scientifique. Ils ne remplacent pas une prévision sanitaire officielle.

## 2. Fonctionnalités de la visualisation (Description)

### 2.1 Carte dynamique de propagation par foyers

La carte métapopulationnelle couple `P` foyers géographiques à l'hypothèse multi-hôtes active. Un foyer unitaire isolé restitue exactement le rayon spectral `rho(K)` et le nombre de reproduction effectif `R_eff` du scénario sélectionné. Trois territoires pré-calibrés couvrent le Monde (12 foyers), les États-Unis (11 foyers) et l'Europe / France (10 foyers).

La propagation entre deux foyers associe deux mécanismes. Un noyau gravitaire utilise la distance orthodromique de Haversine et les effectifs locaux. Des couloirs explicites représentent les voies migratoires aviaires et les transferts inter-États de cheptels laitiers (ICVI).

L'interface affiche des arcs animés proportionnels au flux instantané de contagion entre foyers. Chaque nœud ajuste son rayon et sa teinte selon la prévalence active `I_p(t)`. L'utilisateur peut activer un cordon sanitaire local (-90 % sur la mobilité, -55 % sur la transmission locale). Il peut aussi implanter de nouveaux foyers par clic sur la carte.

### 2.2 Vues analytiques multi-hôtes et grippe humaine

Six vues couplées complètent la carte sous le bandeau des indicateurs spectraux. Les courbes temporelles affichent `S(t)`, `E(t)`, `I(t)` et `R(t)` avec un curseur de lecture synchronisé. Le panneau de surveillance opérationnelle convertit les infections humaines simulées en incidence hebdomadaire ILI pour 100 000 habitants, compare les seuils MEM corrigés selon Bracher et Littek (`n = 1` pic par saison, transformation logarithmique, quantiles prédictifs de Student, exclusion des saisons COVID-19 `2020-2022`) face à MEM par défaut (`n = 30/m`, loi normale) et calcule le consensus MASS (3 flux x 3 modèles: régression périodique de Serfling, régression robuste de Huber et modèle de Markov caché à 2 états, avec filtre optionnel de positivité virologique ECDC `>= 10 %`).

Le plan complexe positionne les valeurs propres de `K = F V^-1` autour du cercle critique `|lambda| = 1`. Le panneau de Perron-Frobenius détaille le vecteur propre à droite (répartition des nouvelles infections) et le vecteur propre à gauche (valeur reproductive relative). La carte thermique inspecte `K_reduite`, les élasticités, les sensibilités, `K (2n x 2n)` et le couple `F` et `V`. Enfin, le module de bifurcation balaye la couverture vaccinale, une liaison `beta[i, j]` ou le délai d'intervention `t_int`.

## 3. Architecture du dépôt (Description)

![Architecture du simulateur SEIR H5N1 et du pipeline automatisé de veille](docs/architecture.png)

Le tableau suivant répertorie les principaux fichiers du dépôt et leur rôle technique.

| Fichier | Rôle dans le dépôt |
| --- | --- |
| `index.html` | Application autonome (HTML, CSS, SVG vectoriel, vue publique FR/EN et moteurs JS `SEIREngine`, `SEIRSpatialEngine`, `SurveillanceEngine`) |
| `stats_h5n1.json` | Indicateurs H5N1, 26 sources officielles, 9 scénarios calibrés (`H1`-`H5` zoonose, `H6`-`H9` grippe humaine), atlas mondial, 3 territoires et historique MEM/MASS |
| `historique_stats.json` | Journal chronologique hebdomadaire (dédupliqué par date) alimentant les graphes d'évolution et l'export CSV |
| `seir_multihote.py` | Modèle Python NumPy/SciPy SEIR multi-hôtes et analyse spectrale `K = F V^-1` |
| `seir_spatial.py` | Extension métapopulationnelle spatiale par foyers (Haversine, couloirs et quarantaine) |
| `seuils_surveillance.py` | Moteur Python des seuils MEM (défaut vs corrigé Bracher-Littek) et du consensus MASS (3 flux x 3 modèles) |
| `actualiser_stats.py` | Collecteur automatisé des 8 sources publiques officielles (dont ADIS UE), garde-fou de monotonie et validation SciPy |
| `test_seir_multihote.py` | Suite de tests pytest vérifiant le modèle multi-hôtes et son spectre |
| `test_seir_spatial.py` | Suite de tests pytest vérifiant la diffusion spatiale et les cordons sanitaires |
| `test_seuils_surveillance.py` | Suite de tests pytest vérifiant MEM corrigé, MASS et la parité exacte Python/JavaScript |
| `docs/architecture.png` | Schéma d'architecture du pipeline de collecte, validation et publication statique |
| `skills-source/` | Copies sources des skills de veille (ECC, BMad, revue scientifique) et du plugin `science` |
| `.github/workflows/deploy-pages.yml` | Exécution de la suite pytest puis publication automatique sur GitHub Pages |
| `.github/workflows/refresh-stats.yml` | Actualisation planifiée chaque lundi (`03h43 UTC` + rattrapage idempotent `12h43 UTC`), archivage dans `historique_stats.json` et redéploiement |

## 4. Actualisation hebdomadaire et périmètre automatique (Description)

Le workflow `.github/workflows/refresh-stats.yml` démarre automatiquement chaque lundi matin à `03h43 UTC` (`04h43` en hiver et `05h43` en été à Paris), avec un créneau de rattrapage à `12h43 UTC` si le créneau matinal est ignoré ou retardé par l'ordonnanceur GitHub Actions. Un garde-fou vérifie `date_coupure` dans `stats_h5n1.json` pour sauter le second créneau si le relevé du jour a déjà abouti (un déclenchement manuel `workflow_dispatch` force toujours l'exécution). Le workflow exécute `actualiser_stats.py`, contrôle les tests pytest, enregistre `stats_h5n1.json` et `historique_stats.json` sur `main`, puis redéploie la page GitHub Pages à coût nul.

La collecte en ligne interroge huit sources publiques officielles: le CDC (cas humains américains et statut interhumain), le CHP de Hong Kong (dernier PDF hebdomadaire via `pypdf` pour le cumul humain mondial A(H5N1) et le détail 2024-2026), la WOAH / OMSA (dernier PDF mensuel *WOAH HPAI Situation Report* avec tableau des trois vagues saisonnières), l'API CSV ouverte FAO EMPRES-i+ (foyers animaux mondiaux des 30 derniers jours agrégeant WOAH WAHIS, licence CC BY 4.0), le Ministère de l'Agriculture français (DGAL, niveau de risque national et foyers saisonniers), la Commission européenne via ADIS (PDF hebdomadaire et annuel des notifications réglementaires IAHP pour la France: volailles, oiseaux captifs et faune sauvage), Europe PMC (publications 2024-2026) et l'ECDC (date de veille). Le script applique un garde-fou de monotonie sur les cumuls, recalcule les taux CFR et revalide chaque scénario et chaque territoire avec SciPy. Si une source ne répond pas, le script conserve la valeur précédente sans interrompre la publication.

Quatre paramètres restent sur leur dernière valeur validée sans mise à jour manuelle: les fermes laitières USDA, la ventilation américaine entre décès A(H5N1) et A(H5N5), la médiane `R_0` humain et la liste géographique des foyers (`carte_foyers`).

REMARQUE: GitHub suspend automatiquement les tâches planifiées `cron` après 60 jours consécutifs sans activité manuelle sur le dépôt. Un bouton dans l'onglet `Actions` permet de réactiver la planification en un clic.

## 5. Utiliser la visualisation en ligne (Procédure)

1. Ouvrez [https://caroheymes.github.io/simulateur-seir-h5n1/](https://caroheymes.github.io/simulateur-seir-h5n1/) dans un navigateur web récent.
2. Sélectionnez un jeu d'hypothèses dans la barre supérieure (`H1` à `H5` pour la zoonose H5N1, ou `H6` à `H9` pour la grippe humaine saisonnière et pandémique).
3. Choisissez un territoire cartographique (`Monde`, `États-Unis` ou `Europe / France`).
4. Cliquez sur `Lecture` ou déplacez le curseur temporel pour observer l'onde de propagation.
5. Cliquez sur un foyer pour modifier ses cas initiaux `I_0` ou activer un cordon sanitaire.
6. Activez `+ Planter foyer` puis cliquez sur la carte pour créer une nouvelle source connectée.
7. Cliquez sur `Exporter script Python` ou `Exporter Python spatial` pour reproduire l'hypothèse dans SciPy.

## 6. Exécuter le simulateur et les tests en local (Procédure)

1. Clonez le dépôt puis ouvrez un terminal à la racine du projet.
2. Lancez un serveur HTTP local pour activer le chargement dynamique de `stats_h5n1.json`:

```bash
python -m http.server 8080
```

3. Ouvrez `http://localhost:8080/` dans votre navigateur.
4. Installez les dépendances numériques et exécutez la suite complète des 42 tests pytest:

```bash
pip install -r requirements.txt pytest
pytest -v
```

5. Vérifiez que tous les tests affichent le statut `PASSED` sans avertissement.

## 7. Actualiser les statistiques manuellement (Procédure)

PRÉCAUTION: Vérifiez toujours les chiffres officiels (OMS, CDC, FAO, ECDC) avant toute surcharge manuelle.

1. Exécutez `actualiser_stats.py` en mode hors ligne avec vos valeurs à jour:

```bash
python actualiser_stats.py --offline --cas-us 78 --deces-us 2 --fermes-us 1250
```

2. Relancez `pytest -v` pour confirmer la validité mathématique des scénarios et des territoires.
3. Enregistrez `stats_h5n1.json` dans un commit puis poussez la branche `main` sur GitHub.
4. Vérifiez dans l'onglet `Actions` que le workflow `Deploy GitHub Pages` passe au vert.

## 8. Sources épidémiologiques et cartographiques (Description)

Les indicateurs épidémiologiques proviennent des bulletins officiels consolidés de l'OMS et du CHP de Hong Kong (*Avian Influenza Report* Vol. 22, suivi hebdomadaire automatisé: 1 011 cas humains et 480 décès A(H5N1), CFR 47,5 %), du CDC, de l'USDA-APHIS, de l'ECDC, de l'EFSA (rapports XXXVI-XXXVII), de la WOAH (WAHIS, *HPAI Situation Reports* et bilan OFFLU), de la DGAL France, de la Commission européenne (ADIS, notifications réglementaires hebdomadaires et annuelles), du MAFF Japon et de la FAO. Le volet interface féline s'appuie sur l'OMS (DON476), l'ANSES et Briand et al. (2023, *Emerg Infect Dis*), Bessière et al. (2025) et Duijvestijn et al. (2024, *Eurosurveillance*), Gomez et al. (2025, *One Health*) et CDC MMWR (février 2025). Les scénarios de grippe humaine et de surveillance s'appuient sur Santé publique France (SAGA, MASS, Pelat et al. 2017), Biggerstaff et al. (2014), Mills et al. (2004), Fraser et al. (2009), Yang et al. (2020), Loeb et al. (2010), Furuya-Kanamori et al. (2016) et Bracher et Littek (2024/2025, JRSS-A), ainsi que l'API Europe PMC. Les fonds cartographiques simplifiés proviennent des jeux de données du domaine public Natural Earth (110m et 50m) et US Census Bureau (`us-atlas`).

REMARQUE: Lors de l'audit du 8 décembre 2026, les sources secondaires non vérifiées (Wikipédia, résumés de presse comportant des imprécisions) et deux classeurs Excel générés par IA (comportant des valeurs contredites par CHP/USDA/EFSA/MAFF et des anachronismes 2020-2022) ont été écartés du jeu de données officiel et remplacés par les repères primaires ci-dessus.
