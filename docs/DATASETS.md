# Datasets

All data come from the [Open Targets Platform](https://platform.opentargets.org)
release **26.12** (CC0 1.0), downloaded as parquet from
`https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/output/`.
`tbench fetch` lists each dataset directory (Apache index page), streams every
parquet part to `data/raw/opentargets/26.12/<dataset>/` (skipping files
already present with the server's `Content-Length`; transient errors are
retried, the EBI mirror sometimes refuses connections) and records URL, bytes,
SHA-256, release and fetch time per file in `data/raw/MANIFEST.json`.
`configs/snapshot.yaml` is the single source of truth for the release and the
dataset list; datasets over 1.5 GB are refused.

## Downloaded (fetched 2026-12-09)

| Dataset | Parts | Bytes | Rows |
| --- | ---: | ---: | ---: |
| `target` | 1 | 21,482,174 | 78,733 |
| `target_tractability` | 1 | 132,631 | 528,332 |
| `disease` | 1 | 6,740,230 | 46,288 |
| `association_overall_direct` | 64 | 332,838,917 | 4,367,603 |
| `association_by_datatype_direct` | 64 | 341,154,700 | 4,591,855 |
| `drug_mechanism_of_action` | 1 | 433,290 | 8,526 |
| `drug_molecule` | 1 | 7,005,520 | 19,411 |
| `target_essentiality` | 1 | 188,635,074 | 18,453 |
| **Total** | 134 | 898,422,536 | |

Exact per-file sizes and hashes are in `data/raw/MANIFEST.json` (not
committed). The built store `data/targetbench.duckdb` is ~180 MB.

## Columns used (as found in 26.12)

Schemas were read with DuckDB `DESCRIBE` on the downloaded files. Only the
columns below are read by `targetbench.store`.

### `target`
`id` (Ensembl gene), `approvedSymbol`, `approvedName`, `biotype`,
`genomicLocation.chromosome`, `symbolSynonyms[].label`,
`obsoleteSymbols[].label`.

Approved symbols are **not unique** (78,733 rows, 77,124 symbols; e.g.
`Y_RNA` x756; among protein-coding genes the pseudo-autosomal X/Y pairs such
as `CSF2RA`). Symbol lookup prefers protein-coding genes off chromosome Y;
questions only use targets with a unique symbol.

### `target_tractability` (new: no longer nested in `target`)
Long format: `targetId`, `modality` (`SM`, `AB`, `PR`, `OC`), `category`
(e.g. `Approved Drug`, `Advanced Clinical`, `Phase 1 Clinical`,
`High-Quality Pocket`, `GO CC high conf`, ...), `value` (boolean). 18,869
targets x 28 modality/category buckets.

### `disease`
`id`, `name`, `description`, `therapeuticAreas` (ids), `exactSynonyms`,
`ontology.isTherapeuticArea`, `ontology.leaf`. Names are unique
(case-insensitive). Many common diseases now use MONDO ids, e.g. type 2
diabetes mellitus is `MONDO_0005148` (not `EFO_0001360`).

### `association_overall_direct`, `association_by_datatype_direct`
Same schema in both: `diseaseId`, `targetId`, `aggregationType`,
`aggregationValue`, `associationScore`, `evidenceCount`, `timeseries`,
`currentNovelty`. The score column is `associationScore` (formerly `score`)
and the datatype is in `aggregationValue` with `aggregationType =
'datatypeId'` (formerly a `datatypeId` column); overall rows have
`aggregationType = 'overall'`. `timeseries` (yearly score and novelty) is not
used yet.

Datatypes in 26.12: `genetic_association`, `genetic_literature` (new),
`somatic_mutation`, `known_drug`, `affected_pathway`, `rna_expression`,
`animal_model`, `literature`.

### `drug_molecule`
`id` (ChEMBL), `name`, `drugType`, `maximumClinicalStage`, `parentId`.
`maximumClinicalStage` is a string (`APPROVAL`, `PREAPPROVAL`, `PHASE_3`,
`PHASE_2_3`, `PHASE_2`, `PHASE_1_2`, `PHASE_1`, `EARLY_PHASE_1`, `IND`,
`PRECLINICAL`, `UNKNOWN`) replacing the former numeric
`maximumClinicalTrialPhase`/`isApproved`; `linkedTargets`/`linkedDiseases`
are gone.

### `drug_mechanism_of_action`
`mechanismOfAction`, `actionType`, `chemblIds[]`, `targetName`,
`targetType`, `targets[]` (Ensembl ids). Both lists are unnested: one store
row per drug x target x mechanism. 1,645 rows act on more than one target
(complexes, families).

### `target_essentiality`
Flat (formerly nested under `geneEssentiality`): `targetId`, `isEssential`,
`depMapEssentiality[]` with `tissueName` and `screens[]`
(`depmapId`, `cellLineName`, `geneEffect`, `expression`, ...). 18,453 targets,
1,361 distinct cell lines; the same cell line can appear twice for a gene
(one entry per mutation annotation), so the store keeps one gene effect per
target x cell line. Some classic pan-essential genes are absent (e.g.
`POLR2A`); the tool then reports `screened: false`.

## Store tables

See the module docstring of `targetbench.store` for the full list: `meta`
(release), `targets`, `target_aliases`, `tractability`, `diseases`,
`disease_aliases`, `assoc_overall`, `assoc_by_datatype`, `drugs`,
`mechanisms`, `essentiality`, `essentiality_by_tissue`.

## Licence

Open Targets Platform data are released under CC0 1.0. They integrate
sources with their own terms (e.g. ChEMBL CC BY-SA 3.0, DepMap CC BY 4.0);
cite Open Targets and the underlying sources when publishing results.
