"""Cumulative regimen risk, with the correlation correction (Phase 7).

Wraps :func:`mypgx.polypharmacy.engine.assess_regimen`, which counts each
synthetic patient **once** across drugs that share a locus rather than
multiplying their probabilities. The naive product is returned alongside, so a
caller can see the size of the correction rather than having to trust that one
was applied.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends

from mypgx.api.dependencies import NATIONAL, ServiceState, StateNotReadyError
from mypgx.api.main import get_state
from mypgx.api.models import (
    PolypharmacyRequest,
    PolypharmacyResponse,
    PredictDrugRequest,
    RiskEstimate,
)
from mypgx.api.routers.predict import build_predict_response
from mypgx.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.polypharmacy.engine import PolypharmacyResult

__all__ = ["router"]

logger = get_logger(__name__)

router = APIRouter(tags=["polypharmacy"])

StateDep = Annotated[ServiceState, Depends(get_state)]


@router.post("/polypharmacy", response_model=PolypharmacyResponse)
def polypharmacy(
    request: PolypharmacyRequest, state: StateDep
) -> PolypharmacyResponse:
    """Cumulative pharmacogenomic risk across a 1-10 drug regimen.

    Returns the probability that a patient in the cohort has **at least one**
    actionable gene-drug interaction somewhere in the regimen, the naive
    independent product for comparison, and the correction between them.

    The correction arises from a shared **locus**, not a shared gene. Two drugs
    reading the same gene at different alleles — allopurinol at ``HLA-B*58:01``
    and carbamazepine at ``HLA-B*15:02`` — are independent, and their risks
    genuinely do multiply. Both groupings are returned so the distinction is
    visible: ``shared_gene_groups`` is informative, ``shared_locus_groups`` is
    what drives the arithmetic.

    Duplicate drugs are collapsed: a regimen listing the same drug twice is one
    exposure, and counting it twice would inflate the cumulative risk.
    """
    from mypgx.config import rng
    from mypgx.polypharmacy.engine import assess_regimen

    resolved = _unique(state.resolve_drug(name) for name in request.drugs)
    annotations = state.table("gene_drug_annotations")

    if request.cohort == NATIONAL:
        result = _national_assessment(state, resolved)
    else:
        cohort = state.cohort_result(request.cohort)
        result = assess_regimen(
            resolved, cohort, annotations, state.cfg, rng(state.cfg.seed)
        )

    per_drug = []
    if request.include_per_drug:
        for name in resolved:
            per_drug.append(
                build_predict_response(
                    state,
                    PredictDrugRequest(
                        drug=name,
                        cohort=request.cohort,
                        include_imputed=True,
                        include_explanation=False,
                    ),
                    drug=name,
                )
            )

    return PolypharmacyResponse(
        drugs=list(result.drugs),
        cohort=request.cohort,
        probability_at_least_one=RiskEstimate(
            value=float(result.p_at_least_one),
            ci_low=float(result.ci_low),
            ci_high=float(result.ci_high),
            method=str(result.ci_method),
        ),
        probability_naive_independent=float(result.p_naive_independent),
        correlation_correction=float(result.correlation_correction),
        correction_pct_of_naive=float(result.correction_pct_of_naive),
        shared_gene_groups=result.shared_gene_groups,
        shared_locus_groups=result.shared_locus_groups,
        explanation=result.explain_sharing(),
        expected_n_interactions=float(result.expected_n_interactions),
        per_drug=per_drug,
        drugs_without_evidence=list(result.drugs_without_pgx_evidence),
        any_imputed_input=bool(result.any_imputed_input),
        data_mode=state.data_mode,
        disclaimer=state.disclaimer,
    )


def _unique(names: Iterable[str]) -> list[str]:
    """De-duplicate drug names, preserving the caller's order.

    Parameters
    ----------
    names : iterable of str
        Resolved drug names.

    Returns
    -------
    list of str
        The same names with repeats removed.
    """
    seen: dict[str, None] = {}
    for name in names:
        seen.setdefault(str(name), None)
    return list(seen)


def _national_assessment(
    state: ServiceState, drugs: list[str]
) -> PolypharmacyResult:
    """Combine the three Malaysian cohorts into one national regimen result.

    Parameters
    ----------
    state : ServiceState
        Startup-loaded state.
    drugs : list of str
        Resolved regimen.

    Returns
    -------
    PolypharmacyResult
        A result whose scalars are share-weighted across the three cohorts.

    Raises
    ------
    StateNotReadyError
        When no population shares were resolved. Equal shares are never
        assumed.

    Notes
    -----
    Weighting the three cohorts' probabilities is **exact**, not an
    approximation: every person belongs to exactly one ethnic cohort, so the
    law of total probability applies directly to
    ``P(at least one actionable interaction)``. The gene and locus groupings
    are identical across cohorts — they depend on the annotation set, not on
    allele frequencies — so the shared-locus story is unchanged.
    """
    import dataclasses

    from mypgx.config import rng
    from mypgx.polypharmacy.engine import assess_regimen

    if not state.shares:
        raise StateNotReadyError(
            "The 'national' cohort needs census population shares, and none were "
            "resolved at startup. Equal ethnic shares are not assumed - see "
            "docs/assumptions.md A6.3. Ask for a specific cohort instead."
        )

    annotations = state.table("gene_drug_annotations")
    cohorts = [c for c in state.malaysian_cohorts() if c in state.cohorts]
    if not cohorts:
        raise StateNotReadyError(
            "No Malaysian cohort has been simulated. Run 'mypgx simulate' and "
            "restart the service."
        )
    total = float(sum(state.shares[c] for c in cohorts))
    weights = {c: state.shares[c] / total for c in cohorts}

    results = {
        cohort: assess_regimen(
            drugs,
            state.cohort_result(cohort),
            annotations,
            state.cfg,
            rng(state.cfg.seed),
        )
        for cohort in cohorts
    }
    template = results[cohorts[0]]

    def _weighted(attribute: str) -> float:
        return float(
            sum(weights[c] * float(getattr(results[c], attribute)) for c in cohorts)
        )

    return dataclasses.replace(
        template,
        cohort=NATIONAL,
        p_at_least_one=_weighted("p_at_least_one"),
        ci_low=_weighted("ci_low"),
        ci_high=_weighted("ci_high"),
        p_naive_independent=_weighted("p_naive_independent"),
        p_analytic_union=_weighted("p_analytic_union"),
        correlation_correction=_weighted("correlation_correction"),
        expected_n_interactions=_weighted("expected_n_interactions"),
        per_drug_risk={
            drug: float(
                sum(weights[c] * results[c].per_drug_risk.get(drug, 0.0) for c in cohorts)
            )
            for drug in drugs
        },
        any_imputed_input=any(results[c].any_imputed_input for c in cohorts),
    )
