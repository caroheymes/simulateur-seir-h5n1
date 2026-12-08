# Simulateur SEIR multi-populations et carte dynamique H5N1

Interface autonome de simulation épidémiologique pour la grippe aviaire A(H5N1), combinant un modèle compartimental SEIR couplé à `n` sous-populations (2 à 4 hôtes), l'analyse spectrale exacte de la matrice de nouvelle génération `K = F V^-1` et une carte métapopulationnelle interactive de propagation par foyers.

Version publiée en ligne sur GitHub Pages: [https://caroheymes.github.io/simulateur-seir-h5n1/](https://caroheymes.github.io/simulateur-seir-h5n1/)

## Contenu de la visualisation

La page [index.html](index.html) embarque l'intégralité du moteur numérique (`SEIREngine` et `SEIRSpatialEngine`) ainsi que trois fonds cartographiques vectoriels simplifiés (Monde, États-Unis, Europe / France) issus de Natural Earth et US Census. Elle s'exécute sans dépendance externe et charge dynamiquement [stats_h5n1.json](stats_h5n1.json) lorsqu'elle est servie en HTTP ou HTTPS, avec repli embarqué en ouverture locale `file://`.

La carte dynamique couple `P` foyers géographiques à l'hypothèse multi-hôtes active (`H1` à `H5`, immunité initiale, facteur d'échelle sur `beta` et intervention sanitaire différée). La propagation entre foyers combine un noyau gravitaire fondé sur la distance orthodromique de Haversine et des couloirs épidémiologiques documentés (voies migratoires aviaires et transferts inter-États de cheptels laitiers ICVI). L'interface permet d'animer la vague jour par jour, d'inspecter les compartiments `S, E, I, R` par foyer, d'activer un cordon sanitaire local (-90 % sur la mobilité et -55 % sur la transmission locale), d'implanter de nouveaux foyers par clic sur la carte et d'exporter un script Python reproductible.

Les cinq vues analytiques situées sous la carte complètent l'exploration: trajectoires temporelles synchronisées par hôte, spectre de `K = F V^-1` dans le plan complexe autour du cercle critique `|lambda| = 1`, vecteurs propres dominants de Perron-Frobenius (répartition des nouvelles infections et valeur reproductive), matrices de nouvelle génération, sensibilités et élasticités, et courbes de bifurcation paramétrique.

## Architecture du dépôt

| Fichier | Rôle |
| --- | --- |
| `index.html` | Application web autonome (HTML, CSS, SVG vectoriel, moteurs SEIR et spatial JS) |
| `stats_h5n1.json` | Indicateurs épidémiologiques H5N1, cinq scénarios calibrés et trois territoires |
| `seir_multihote.py` | Implémentation Python NumPy/SciPy du modèle SEIR multi-hôtes et de `K = F V^-1` |
| `seir_spatial.py` | Extension métapopulationnelle spatiale par foyers (Haversine, couloirs, quarantaine) |
| `actualiser_stats.py` | Script hybride d'actualisation (CDC, Europe PMC, ECDC ou surcharges manuelles) avec validation SciPy |
| `test_seir_multihote.py` | 17 tests pytest validant les propriétés mathématiques du modèle multi-hôtes |
| `test_seir_spatial.py` | 8 tests pytest validant le modèle spatial, la conservation et les cordons sanitaires |
| `.github/workflows/deploy-pages.yml` | Publication automatique sur GitHub Pages après vérification des tests Python |
| `.github/workflows/refresh-stats.yml` | Actualisation hebdomadaire planifiée de `stats_h5n1.json` chaque lundi à 07h00 UTC |

## Utilisation locale et tests

L'interface s'ouvre directement dans un navigateur web via `index.html` ou depuis un serveur statique local afin d'activer le rechargement à chaud de `stats_h5n1.json`:

```bash
python -m http.server 8080
```

Pour exécuter la suite de tests NumPy/SciPy ou actualiser les statistiques manuellement en local:

```bash
pip install -r requirements.txt pytest
pytest -v
python actualiser_stats.py --offline --cas-us 78 --deces-us 2 --fermes-us 1250
```

## Sources épidémiologiques et cartographiques

Les ordres de grandeur et les fiches de foyers s'appuient sur les synthèses publiques de l'OMS (bilan cumulatif H5N1 2003-2026), du CDC (Bird Flu Situation Summary), de l'ECDC, de l'EFSA, de la FAO, de Santé publique France (protocole SAGA) et de l'API REST Europe PMC. Les contours géographiques simplifiés proviennent des jeux de données du domaine public Natural Earth (110m et 50m) et US Census Bureau (us-atlas). Les scénarios `H1` à `H5` constituent des paramétrisations pédagogiques et exploratoires d'analyse de sensibilité, et non des prévisions sanitaires officielles.
