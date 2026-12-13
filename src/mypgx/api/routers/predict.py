"""Health, metadata, the disclaimer, single-drug prediction and the risk gap.

The service's read surface. Every handler here is a thin translation between the
warehouse tables Phase 2 and 3 wrote and the pydantic contracts in
:mod:`mypgx.api.models` — no analysis happens in a request.
"""

from __future__ import annotations

import math
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, Depends, Query

from mypgx.api.dependencies import ServiceState
from mypgx.api.main import get_state
from mypgx.api.models import (
    Cohort,
    DisclaimerResponse,
    DrugListResponse,
    DrugMeta,
    GeneListResponse,
    GeneMeta,
    HealthResponse,
    PredictDrugRequest,
    PredictDrugResponse,
    ProvenanceRecord,
    RiskEstimate,
    RiskGapResponse,
    RiskGapRow,
)
from mypgx.logging_utils import get_logger

__all__ = ["build_predict_response", "router"]

logger = get_logger(__name__)

router = APIRouter(tags=["risk"])

StateDep = Annotated[ServiceState, Depends(get_state)]


def _finite_or_none(value: float) -> float | None:
    """Convert a non-finite float to None, so the body is valid JSON.

    Parameters
    ----------
    value : float
        A ratio that may be ``inf`` (the allele is absent from the European
        reference) or ``nan`` (absent from both).

    Returns
    -------
    float or None
        The value, or None when it is not finite.

    Notes
    -----
    JSON has no literal for infinity or NaN. Returning ``null`` with the
    meaning documented on the field is honest; substituting a large sentinel
    would put a fabricated ceiling into the published ratio, which is exactly
    the number a reader would quote.
    """
    return None if not math.isfinite(value) else float(value)


# ---------------------------------------------------------------------------
# Meta
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthResponse, tags=["meta"])
def health(state: StateDep) -> HealthResponse:
    """Liveness, build identity, and what is actually loaded.

    Reports the data mode first, because every number this service returns is
    qualified by it: on a fresh clone it is ``sample`` and the figures are
    synthetic.
    """
    return HealthResponse(
        version=state.cfg.version,
        data_mode=state.data_mode,  # type: ignore[arg-type]
        config_hash=state.cfg.hash,
        seed=state.cfg.seed,
        model_id=state.model_id,
        cohorts_simulated=sorted(state.cohorts),
        warehouse_rows={name: len(frame) for name, frame in sorted(state.tables.items())},
        disclaimer=state.disclaimer,
    )


@router.get("/disclaimer", response_model=DisclaimerResponse, tags=["meta"])
def disclaimer(state: StateDep) -> DisclaimerResponse:
    """The mandatory research disclaimer, verbatim from ``docs/disclaimer.md``.

    One file is the source of this text; the README, every API response and
    every app page read from it, so the wording cannot drift between surfaces.
    """
    return DisclaimerResponse(disclaimer=state.disclaimer, data_mode=state.data_mode)


@router.get("/meta/genes", response_model=GeneListResponse, tags=["meta"])
def genes(state: StateDep) -> GeneListResponse:
    """Genes and alleles the warehouse carries frequencies for.

    ``any_imputed`` is not incidental metadata: for most Malaysian autosomal
    frequencies it is true, because the only named Malaysian figures in open
    data are HLA-B. That gap is what the project exists to quantify.
    """
    frequencies = state.table("allele_frequencies")
    annotations = state.table("gene_drug_annotations")
    risk_models = state.cfg.gene_risk_models

    records: list[GeneMeta] = []
    for gene, group in frequencies.groupby("gene", sort=True):
        drugs = sorted(
            {
                str(d)
                for d in annotations.loc[
                    annotations["gene"].astype(str) == str(gene), "drug"
                ]
            }
        )
        records.append(
            GeneMeta(
                gene=str(gene),
                alleles=sorted({str(a) for a in group["allele"]}),
                populations=sorted({str(p) for p in group["population"]}),
                risk_model=risk_models.get(str(gene)),
                any_imputed=bool(group["is_imputed"].any()),
                drugs=drugs,
            )
        )
    return GeneListResponse(
        genes=records, data_mode=state.data_mode, disclaimer=state.disclaimer
    )


@router.get("/meta/drugs", response_model=DrugListResponse, tags=["meta"])
def drugs(
    state: StateDep,
    primary_evidence_only: Annotated[
        bool,
        Query(
            description=(
                "When true (default), only drugs with a primary-evidence pair. "
                "False includes the low-evidence pairs the ML layer trains on."
            )
        ),
    ] = True,
) -> DrugListResponse:
    """Drugs with pharmacogenomic pairs, and the genes behind each."""
    annotations = state.table("gene_drug_annotations")
    if primary_evidence_only:
        annotations = annotations.loc[annotations["is_primary_evidence"].fillna(False)]

    seed_pairs = state.tables.get("seed_gene_drug_pairs")
    metadata: dict[str, dict[str, str]] = {}
    if seed_pairs is not None:
        for row in seed_pairs.to_dict("records"):
            metadata.setdefault(
                str(row["drug"]),
                {
                    "indication": str(row.get("indication") or ""),
                    "severity_category": str(row.get("severity_category") or ""),
                },
            )

    records: list[DrugMeta] = []
    for drug, group in annotations.groupby("drug", sort=True):
        extra = metadata.get(str(drug), {})
        records.append(
            DrugMeta(
                drug=str(drug),
                genes=sorted({str(g) for g in group["gene"]}),
                evidence_levels=state.evidence_levels(str(drug)),
                indication=extra.get("indication", ""),
                severity_category=extra.get("severity_category", ""),
                any_imputed_input=True,
            )
        )
    return DrugListResponse(
        drugs=records, data_mode=state.data_mode, disclaimer=state.disclaimer
    )


# ---------------------------------------------------------------------------
# /predict-drug
# ---------------------------------------------------------------------------


def build_predict_response(
    state: ServiceState, request: PredictDrugRequest, *, drug: str | None = None
) -> PredictDrugResponse:
    """Assemble one drug's population risk response.

    Parameters
    ----------
    state : ServiceState
        Startup-loaded state.
    request : PredictDrugRequest
        The validated request.
    drug : str, optional
        An already-resolved drug name, so the polypharmacy router can reuse
        this builder without resolving each drug twice.

    Returns
    -------
    PredictDrugResponse
        The response, disclaimer included.

    Raises
    ------
    DrugNotFoundError
        When the drug is not in the vocabulary.
    StateNotReadyError
        When a needed pipeline stage has not been run.

    Notes
    -----
    ``include_imputed=False`` blanks the risk rather than omitting the drug:
    the caller asked for measured-only figures, and the honest answer for a pair
    resting on a continental proxy is "we have no Malaysian measurement", not a
    silently-dropped row. ``method`` says so.
    """
    name = drug if drug is not None else state.resolve_drug(request.drug)
    cohort = request.cohort
    risk = state.drug_risk(name, cohort)
    reference = state.drug_risk(name, "european")

    suppressed = bool(risk["any_imputed_input"]) and not request.include_imputed
    if suppressed:
        risk = {
            **risk,
            "value": 0.0,
            "ci_low": 0.0,
            "ci_high": 1.0,
            "method": "suppressed_imputed_input_excluded_by_request",
        }

    probability, contributions = state.ml_score(
        name, include_explanation=request.include_explanation
    )
    gap = float(risk["value"]) - float(reference["value"])
    ratio = (
        float("inf")
        if reference["value"] == 0.0 and risk["value"] > 0.0
        else (
            float("nan")
            if reference["value"] == 0.0
            else float(risk["value"]) / float(reference["value"])
        )
    )

    return PredictDrugResponse(
        drug=name,
        cohort=cohort,
        genes=list(risk["genes"]),
        population_risk=RiskEstimate(
            value=float(risk["value"]),
            ci_low=float(risk["ci_low"]),
            ci_high=float(risk["ci_high"]),
            method=str(risk["method"]),
        ),
        european_reference=RiskEstimate(
            value=float(reference["value"]),
            ci_low=float(reference["ci_low"]),
            ci_high=float(reference["ci_high"]),
            method=str(reference["method"]),
        ),
        absolute_gap=gap,
        risk_ratio=_finite_or_none(ratio),
        ml_actionability_probability=probability,
        ml_model_id=state.model_id if probability is not None else None,
        shap_contributions=contributions,
        evidence_levels=state.evidence_levels(name),
        provenance=[
            ProvenanceRecord(**record)
            for record in state.provenance_for(list(risk["genes"]), cohort)
        ],
        any_imputed_input=bool(risk["any_imputed_input"]),
        data_mode=state.data_mode,  # type: ignore[arg-type]
        disclaimer=state.disclaimer,
    )


@router.post("/predict-drug", response_model=PredictDrugResponse)
def predict_drug(request: PredictDrugRequest, state: StateDep) -> PredictDrugResponse:
    """Population risk for one drug in one cohort.

    Returns the cohort's risk probability with its bootstrap interval, the
    European reference, the gap and ratio between them, the ML actionability
    score with its SHAP contributions, and the provenance of every contributing
    frequency.

    This is a **population** statistic. It says what fraction of a cohort
    carries an actionable genotype for this drug; it says nothing whatever
    about any individual, and the request body has no field through which an
    individual could be described.
    """
    return build_predict_response(state, request)


# ---------------------------------------------------------------------------
# /risk-gap
# ---------------------------------------------------------------------------


@router.get("/risk-gap", response_model=RiskGapResponse)
def risk_gap(
    state: StateDep,
    gene: Annotated[str | None, Query(description="Filter by gene symbol.")] = None,
    drug: Annotated[str | None, Query(description="Filter by drug name.")] = None,
    cohort: Annotated[
        Cohort | None, Query(description="Filter by cohort.")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
) -> RiskGapResponse:
    """The Malaysia-versus-Europe comparison, filterable.

    Both measures of the disparity are returned, because they answer different
    questions: ``absolute_gap_pp`` drives population-level screening value,
    while ``risk_ratio`` conveys how unlike the guideline-derivation population
    a Malaysian cohort is at that locus.
    """
    frame = state.table("risk_gap")
    if gene:
        frame = frame.loc[frame["gene"].astype(str).str.lower() == gene.lower()]
    if drug:
        frame = frame.loc[frame["drug"].astype(str).str.lower() == drug.lower()]
    if cohort:
        frame = frame.loc[frame["cohort"].astype(str) == cohort]

    rows: list[RiskGapRow] = []
    for record in frame.head(limit).to_dict("records"):
        rows.append(
            RiskGapRow(
                gene=str(record["gene"]),
                allele_class=str(record["allele_class"]),
                drug=str(record["drug"]),
                indication=str(record.get("indication") or ""),
                cohort=str(record["cohort"]),
                risk_model=str(record["risk_model"]),
                q_lof=float(record["q_lof"]),
                risk_prob=float(record["risk_prob"]),
                ci_low=float(record["ci_low"]),
                ci_high=float(record["ci_high"]),
                european_risk_prob=float(record["european_risk_prob"]),
                absolute_gap=float(record["absolute_gap"]),
                absolute_gap_pp=float(record["absolute_gap_pp"]),
                risk_ratio=_finite_or_none(float(record["risk_ratio"])),
                any_imputed_input=bool(record["any_imputed_input"]),
                n_source_2n=_optional_int(record.get("n_source_2n")),
                ci_method=str(record.get("ci_method") or ""),
            )
        )
    return RiskGapResponse(
        rows=rows,
        n_rows=len(rows),
        filters={"gene": gene, "drug": drug, "cohort": cohort, "limit": str(limit)},
        data_mode=state.data_mode,
        disclaimer=state.disclaimer,
    )


def _optional_int(value: Any) -> int | None:
    """Coerce a possibly-null numeric cell to ``int`` or ``None``.

    Parameters
    ----------
    value : Any
        Cell from a nullable integer column.

    Returns
    -------
    int or None
        The integer, or None when the publisher recorded no sample size — which
        is also why that row's interval may be uninformative.
    """
    if value is None or pd.isna(value):
        return None
    return int(value)
