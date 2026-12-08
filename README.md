# Simulateur SEIR multi-populations et carte dynamique H5N1

Accès direct à la visualisation en ligne: [https://caroheymes.github.io/simulateur-seir-h5n1/](https://caroheymes.github.io/simulateur-seir-h5n1/)

## 1. Objet et accès en ligne (Description)

Ce dépôt héberge un simulateur épidémiologique interactif pour la grippe aviaire A(H5N1). L'application combine un modèle compartimental SEIR couplé à `n` sous-populations (2 à 4 hôtes) et une analyse spectrale exacte de `K = F V^-1`. Elle intègre également une carte dynamique de propagation par foyers géographiques.

GitHub Pages publie l'interface en accès libre à l'adresse [https://caroheymes.github.io/simulateur-seir-h5n1/](https://caroheymes.github.io/simulateur-seir-h5n1/). La page [index.html](index.html) embarque les moteurs JavaScript (`SEIREngine` et `SEIRSpatialEngine`) ainsi que les trois fonds cartographiques vectoriels. Elle charge [stats_h5n1.json](stats_h5n1.json) en HTTP ou HTTPS et bascule sur un jeu de repli embarqué en ouverture locale `file://`.

REMARQUE: Les scénarios `H1` à `H5` constituent des hypothèses exploratoires d'analyse de sensibilité. Ils ne remplacent pas une prévision sanitaire officielle.

## 2. Fonctionnalités de la visualisation (Description)

### 2.1 Carte dynamique de propagation par foyers

La carte métapopulationnelle couple `P` foyers géographiques à l'hypothèse multi-hôtes active. Un foyer unitaire isolé restitue exactement le rayon spectral `rho(K)` et le nombre de reproduction effectif `R_eff` du scénario sélectionné. Trois territoires pré-calibrés couvrent le Monde (12 foyers), les États-Unis (11 foyers) et l'Europe / France (10 foyers).

La propagation entre deux foyers associe deux mécanismes. Un noyau gravitaire utilise la distance orthodromique de Haversine et les effectifs locaux. Des couloirs explicites représentent les voies migratoires aviaires et les transferts inter-États de cheptels laitiers (ICVI).

L'interface affiche des arcs animés proportionnels au flux instantané de contagion entre foyers. Chaque nœud ajuste son rayon et sa teinte selon la prévalence active `I_p(t)`. L'utilisateur peut activer un cordon sanitaire local (-90 % sur la mobilité, -55 % sur la transmission locale). Il peut aussi implanter de nouveaux foyers par clic sur la carte.

### 2.2 Vues analytiques multi-hôtes

Cinq vues couplées complètent la carte sous le bandeau des indicateurs spectraux. Les courbes temporelles affichent `S(t)`, `E(t)`, `I(t)` et `R(t)` avec un curseur de lecture synchronisé. Le plan complexe positionne les valeurs propres de `K = F V^-1` autour du cercle critique `|lambda| = 1`.

Le panneau de Perron-Frobenius détaille le vecteur propre à droite (répartition des nouvelles infections) et le vecteur propre à gauche (valeur reproductive relative). La carte thermique inspecte `K_reduite`, les élasticités, les sensibilités, `K (2n x 2n)` et le couple `F` et `V`. Enfin, le module de bifurcation balaye la couverture vaccinale, une liaison `beta[i, j]` ou le délai d'intervention `t_int`.

## 3. Architecture du dépôt (Description)

Le tableau suivant répertorie tous les fichiers du dépôt et leur rôle technique.

| Fichier | Rôle dans le dépôt |
| --- | --- |
| `index.html` | Tableau de bord autonome (HTML, CSS, SVG vectoriel, moteurs `SEIREngine` et `SEIRSpatialEngine`) |
| `stats_h5n1.json` | Indicateurs épidémiologiques H5N1, cinq scénarios calibrés et trois territoires |
| `seir_multihote.py` | Modèle Python NumPy/SciPy SEIR multi-hôtes et analyse spectrale `K = F V^-1` |
| `seir_spatial.py` | Extension métapopulationnelle spatiale par foyers (Haversine, couloirs et quarantaine) |
| `actualiser_stats.py` | Script hybride d'actualisation publique, de surcharges manuelles et de validation SciPy |
| `test_seir_multihote.py` | Suite de 17 tests pytest vérifiant le modèle multi-hôtes et son spectre |
| `test_seir_spatial.py` | Suite de 8 tests pytest vérifiant la diffusion spatiale et les cordons sanitaires |
| `skills-source/` | Copies sources des skills de veille (ECC, BMad, revue scientifique) et du plugin `science` |
| `.github/workflows/deploy-pages.yml` | Exécution des 25 tests Python puis publication automatique sur GitHub Pages |
| `.github/workflows/refresh-stats.yml` | Actualisation planifiée de `stats_h5n1.json` chaque lundi à 07h00 UTC et redéploiement |

## 4. Actualisation hebdomadaire et périmètre automatique (Description)

Le workflow `.github/workflows/refresh-stats.yml` démarre automatiquement chaque lundi vers 07h00 UTC (08h00 en hiver et 09h00 en été à Paris). Il exécute `actualiser_stats.py`, contrôle les 25 tests pytest, enregistre le nouveau `stats_h5n1.json` sur `main` puis redéploie la page GitHub Pages.

La collecte en ligne interroge trois sources publiques stables. Elle extrait les cas américains et le statut interhumain sur le CDC, les publications sur Europe PMC et la date de veille sur l'ECDC. Le script recalcule les taux CFR et revalide chaque scénario et chaque territoire avec SciPy. Si une source ne répond pas sous 12 secondes, le script conserve la valeur précédente sans interrompre la publication.

Plusieurs indicateurs restent sur leur dernière valeur validée sans mise à jour manuelle. Cette limite concerne le bilan cumulé OMS (diffusé en PDF), les fermes laitières USDA, les décès américains et la médiane `R_0` humain. Elle concerne aussi la liste géographique des foyers (`carte_foyers`).

REMARQUE: GitHub suspend automatiquement les tâches planifiées `cron` après 60 jours consécutifs sans activité manuelle sur le dépôt. Un bouton dans l'onglet `Actions` permet de réactiver la planification en un clic.

## 5. Utiliser la visualisation en ligne (Procédure)

1. Ouvrez [https://caroheymes.github.io/simulateur-seir-h5n1/](https://caroheymes.github.io/simulateur-seir-h5n1/) dans un navigateur web récent.
2. Sélectionnez un jeu d'hypothèses dans la barre supérieure (`H1` à `H5`).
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
4. Installez les dépendances numériques et exécutez la suite complète des 25 tests pytest:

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

Les indicateurs épidémiologiques proviennent des bulletins publics de l'OMS (2003-2026), du CDC, de l'ECDC, de l'EFSA et de la FAO. Ils intègrent aussi les synthèses de Santé publique France (SAGA) et les requêtes de l'API Europe PMC. Les fonds cartographiques simplifiés proviennent des jeux de données du domaine public Natural Earth (110m et 50m) et US Census Bureau (`us-atlas`).
