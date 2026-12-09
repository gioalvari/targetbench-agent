"""Tiny synthetic Open Targets snapshot mirroring the 26.12 parquet schemas.

Only the columns the store reads are written. Layout::

    <raw>/opentargets/test/<dataset>/part-00000.parquet
"""

from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from targetbench.data.snapshot import SnapshotConfig

RELEASE = "test"
N_GENES = 12
N_DISEASES = 8
DATATYPES = ("genetic_association", "literature")


def gene_id(i: int) -> str:
    """Return a synthetic Ensembl id."""
    return f"ENSG{i:011d}"


def disease_id(d: int) -> str:
    """Return a synthetic disease id."""
    return f"EFO_{d:07d}"


FAMOUS = gene_id(99)
DUP_X = gene_id(90)
DUP_Y = gene_id(91)
LNC = gene_id(92)
MEASUREMENT = "EFO_0001444"
AREA = "OTAR_0000001"


def config() -> SnapshotConfig:
    """Return the snapshot config matching :func:`write_raw`."""
    return SnapshotConfig(
        source="opentargets",
        release=RELEASE,
        base_url="https://example.org/release/output/",
        datasets=[
            "target",
            "target_tractability",
            "disease",
            "association_overall_direct",
            "association_by_datatype_direct",
            "drug_mechanism_of_action",
            "drug_molecule",
            "target_essentiality",
        ],
    )


def _target(
    tid: str, symbol: str, biotype: str = "protein_coding", chrom: str = "1"
) -> dict[str, Any]:
    return {
        "id": tid,
        "approvedSymbol": symbol,
        "approvedName": f"{symbol.lower()} protein",
        "biotype": biotype,
        "genomicLocation": {"chromosome": chrom, "start": 1, "end": 2, "strand": 1},
        "symbolSynonyms": [{"label": f"{symbol}-ALIAS", "source": "uniprot"}],
        "obsoleteSymbols": [{"label": f"OLD{symbol}", "source": "HGNC"}],
    }


def _assoc(did: str, tid: str, kind: str, value: str, score: float) -> dict[str, Any]:
    return {
        "diseaseId": did,
        "targetId": tid,
        "aggregationType": kind,
        "aggregationValue": value,
        "associationScore": score,
        "evidenceCount": 3,
        "currentNovelty": 0.1,
    }


def write_raw(raw: Path) -> SnapshotConfig:
    """Write every dataset of the synthetic snapshot under ``raw``.

    Parameters
    ----------
    raw : Path
        Raw data root (``data/raw`` equivalent).

    Returns
    -------
    SnapshotConfig
        Matching configuration.
    """
    cfg = config()
    targets = [_target(gene_id(i), f"GENE{i}") for i in range(1, N_GENES + 1)]
    targets += [
        _target(FAMOUS, "FAMOUS"),
        _target(DUP_X, "DUP", chrom="X"),
        _target(DUP_Y, "DUP", chrom="Y"),
        _target(LNC, "LNC1", biotype="lncRNA"),
    ]
    tractability = [
        {"targetId": gene_id(1), "modality": "SM", "category": c, "value": v}
        for c, v in [("Approved Drug", True), ("High-Quality Pocket", True)]
    ] + [
        {
            "targetId": gene_id(1),
            "modality": "AB",
            "category": "GO CC high conf",
            "value": False,
        },
        {
            "targetId": gene_id(2),
            "modality": "AB",
            "category": "GO CC high conf",
            "value": True,
        },
    ]
    diseases = [
        {
            "id": AREA,
            "name": "synthetic area",
            "description": None,
            "therapeuticAreas": [],
            "ontology": {"isTherapeuticArea": True, "leaf": False},
            "exactSynonyms": [],
        },
        {
            "id": MEASUREMENT,
            "name": "measurement",
            "description": None,
            "therapeuticAreas": [],
            "ontology": {"isTherapeuticArea": True, "leaf": False},
            "exactSynonyms": [],
        },
    ]
    for d in range(1, N_DISEASES + 1):
        diseases.append(
            {
                "id": disease_id(d),
                "name": f"disease {d}",
                "description": f"Synthetic disease {d}.",
                "therapeuticAreas": [MEASUREMENT] if d == N_DISEASES else [AREA],
                "ontology": {"isTherapeuticArea": False, "leaf": True},
                "exactSynonyms": [f"syndrome {d}", "shared synonym"],
            }
        )
    overall: list[dict[str, Any]] = []
    by_type: list[dict[str, Any]] = []
    for d in range(1, N_DISEASES + 1):
        did = disease_id(d)
        # Disease 1 is "famous" (every gene); the others take a varying subset.
        genes = range(1, N_GENES + 1) if d == 1 else range(1, 7 + (d % 4))
        for i in genes:
            score = round(0.9 - 0.07 * i + 0.003 * d, 6)
            overall.append(_assoc(did, gene_id(i), "overall", "overall", score))
            by_type.append(
                _assoc(did, gene_id(i), "datatypeId", "genetic_association", score)
            )
            by_type.append(
                _assoc(did, gene_id(i), "datatypeId", "literature", score / 2)
            )
        overall.append(_assoc(did, FAMOUS, "overall", "overall", 0.95))
        by_type.append(_assoc(did, FAMOUS, "datatypeId", "literature", 0.5))
    overall.append(_assoc(disease_id(1), DUP_X, "overall", "overall", 0.01))
    molecules = [
        {
            "id": "CHEMBL1",
            "name": "DRUGONE",
            "drugType": "Small molecule",
            "maximumClinicalStage": "APPROVAL",
            "parentId": None,
        },
        {
            "id": "CHEMBL2",
            "name": "DRUGTWO",
            "drugType": "Antibody",
            "maximumClinicalStage": "PHASE_2",
            "parentId": None,
        },
    ]
    mechanisms = [
        {
            "mechanismOfAction": "GENE1 inhibitor",
            "actionType": "INHIBITOR",
            "chemblIds": ["CHEMBL1", "CHEMBL2"],
            "targetName": "Gene 1",
            "targetType": "single protein",
            "targets": [gene_id(1)],
        },
        {
            "mechanismOfAction": "GENE1/GENE2 complex binder",
            "actionType": "BINDING AGENT",
            "chemblIds": ["CHEMBL2"],
            "targetName": "complex",
            "targetType": "protein complex",
            "targets": [gene_id(1), gene_id(2)],
        },
    ]

    def screens(effects: list[float]) -> list[dict[str, Any]]:
        return [
            {"depmapId": f"ACH-{j:06d}", "geneEffect": e} for j, e in enumerate(effects)
        ]

    essentiality = [
        {
            "targetId": gene_id(1),
            "isEssential": True,
            "depMapEssentiality": [
                {
                    "tissueId": "T1",
                    "tissueName": "blood",
                    "screens": screens([-1.5, -1.2]),
                },
                # The same cell line listed twice must count once.
                {
                    "tissueId": "T2",
                    "tissueName": "lung",
                    "screens": [
                        {"depmapId": "ACH-000100", "geneEffect": -0.2},
                        {"depmapId": "ACH-000100", "geneEffect": -0.2},
                    ],
                },
            ],
        },
        {
            "targetId": gene_id(2),
            "isEssential": False,
            "depMapEssentiality": [
                {"tissueId": "T1", "tissueName": "blood", "screens": screens([0.1])}
            ],
        },
    ]
    tables = {
        "target": targets,
        "target_tractability": tractability,
        "disease": diseases,
        "association_overall_direct": overall,
        "association_by_datatype_direct": by_type,
        "drug_molecule": molecules,
        "drug_mechanism_of_action": mechanisms,
        "target_essentiality": essentiality,
    }
    for name, rows in tables.items():
        directory = raw / cfg.source / cfg.release / name
        directory.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), directory / "part-00000.parquet")
    return cfg
