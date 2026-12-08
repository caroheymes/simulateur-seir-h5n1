# Sources des skills de veille et du plugin science

## 1. Objet du dossier (Description)

Ce dossier rassemble les copies exactes des skills et des connecteurs de plugin utilisés pour la veille épidémiologique H5N1. Il documente l'outillage d'extraction web, la méthodologie d'audit des sources et les requêtes biomédicales ouvertes. Aucune clé API ni aucune donnée personnelle ne figure dans ces fichiers.

## 2. Inventaire des composants embarqués (Description)

Le tableau ci-dessous présente chaque skill ou module de plugin et son rôle dans la chaîne de veille.

| Dossier | Origine | Rôle dans la veille H5N1 |
| --- | --- | --- |
| `ecc/research-ops/` | ECC | Orchestration de la veille et séparation faits sourcés, contexte et inférences |
| `ecc/deep-research/` | ECC | Découpage en sous-questions parallèles et lecture des sources primaires |
| `ecc/exa-search/` | ECC | Requêtes de recherche et d'extraction web via le serveur MCP `exa` |
| `bmad/bmad-deep-recon/` | BMad | Reconnaissance approfondie et profil `types/academic-lit.md` (canon et état de l'art) |
| `scientific-thinking/scientific-thinking-literature-review/` | Scientific Thinking | Protocole de revue biomédicale systématique et contrôle de fraîcheur |
| `plugins/science/skills/pubmed_database/` | Plugin `science` (Apache 2.0) | Interrogation de PubMed et extraction des résumés par PMID |
| `plugins/science/skills/literature_search_europepmc/` | Plugin `science` (Apache 2.0) | Recherche d'articles en libre accès sur Europe PMC triés par citations |
| `plugins/science/skills/literature_search_openalex/` | Plugin `science` (Apache 2.0) | Collecte bibliométrique OpenAlex avec statut de licence et nombre de citations |
| `plugins/science/skills/science_skills_common/` | Plugin `science` (Apache 2.0) | Client HTTP partagé avec limitation de débit et reprises exponentielles |
| `plugins/science/skills/uv/` | Plugin `science` (Apache 2.0) | Gestionnaire d'environnement `uv` requis pour exécuter les scripts Python |
| `plugins/science/licenses-notifications/` | Plugin `science` | Journaux de notification de licence générés lors des requêtes PubMed, Europe PMC et OpenAlex |

REMARQUE: Le fichier `plugins/science/LICENSE` (Apache 2.0) et le fichier `plugins/science/SKILL_LICENSES.md` préservent les mentions de licence d'origine.
