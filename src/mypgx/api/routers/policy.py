"""The ranked National Screening Priority Index (Phase 7).

Serves what ``mypgx policy`` computed, rather than recomputing it: the index
rests on a share-weighted national figure and a curated severity judgement, and
recomputing per request would let the published CSV and the API disagree.
"""

from __future__ import annotations

from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, Depends, Query

from mypgx.api.dependencies import ServiceState
from mypgx.api.main import get_state
from mypgx.api.models import PriorityIndexResponse, PriorityRowModel
from mypgx.logging_utils import get_logger

__all__ = ["router"]

logger = get_logger(__name__)

router = APIRouter(tags=["policy"])

StateDep = Annotated[ServiceState, Depends(get_state)]


def _optional_float(value: Any) -> float | None:
    """Coerce a possibly-NaN cell to ``float`` or ``None``.

    Parameters
    ----------
    value : Any
        Cell from a float column.

    Returns
    -------
    float or None
        The value, or None when it is null — which for
        ``estimated_affected_patients`` means the adult-population denominator
        has not been sourced, and is reported rather than guessed.
    """
    if value is None or pd.isna(value):
        return None
    return float(value)


@router.get("/priority-index", response_model=PriorityIndexResponse)
def priority_index(
    state: StateDep,
    top_n: Annotated[
        int | None,
        Query(ge=1, le=500, description="Rows to return, highest priority first."),
    ] = None,
    gene: Annotated[str | None, Query(description="Filter by gene symbol.")] = None,
) -> PriorityIndexResponse:
    """Ranked screening priorities: ``P_MY x W_sev x Prev_MY``.

    Each row carries all three factors beside the score, so a reader can
    re-derive the index and see which of them is driving the rank. That matters
    because prevalence routinely outranks severity: a widely-prescribed drug
    with a moderate consequence can outrank a rare one with a catastrophic
    consequence, which is correct for a **population** screening budget and
    wrong for a bedside decision.

    ``estimated_affected_patients`` is null while the adult-population
    denominator is unsourced. It is the number most worth having and the one
    most dangerous to invent.
    """
    frame = state.table("priority_index")
    if gene:
        frame = frame.loc[frame["gene"].astype(str).str.lower() == gene.lower()]

    limit = top_n if top_n is not None else int(state.cfg.get("api.default_top_n", 20))
    ordered = frame.sort_values("rank", kind="stable").head(limit)

    rows = [
        PriorityRowModel(
            rank=int(record["rank"]),
            gene=str(record["gene"]),
            allele_class=str(record["allele_class"]),
            drug=str(record["drug"]),
            indication=str(record.get("indication") or ""),
            prevalence_indication=str(record.get("prevalence_indication") or ""),
            p_my=float(record["p_my"]),
            p_my_ci_low=float(record["p_my_ci_low"]),
            p_my_ci_high=float(record["p_my_ci_high"]),
            severity_category=str(record["severity_category"]),
            severity_weight=float(record["severity_weight"]),
            prevalence=float(record["prevalence"]),
            prevalence_source=str(record["prevalence_source"]),
            priority_index=float(record["priority_index"]),
            priority_index_ci_low=float(record["priority_index_ci_low"]),
            priority_index_ci_high=float(record["priority_index_ci_high"]),
            priority_score_0_100=float(record["priority_score_0_100"]),
            estimated_affected_patients=_optional_float(
                record.get("estimated_affected_patients")
            ),
            any_imputed_input=bool(record["any_imputed_input"]),
            prevalence_note=str(record.get("prevalence_note") or ""),
        )
        for record in ordered.to_dict("records")
    ]

    return PriorityIndexResponse(
        rows=rows,
        n_rows=len(rows),
        n_unscored=_unscored_count(state),
        data_mode=state.data_mode,
        disclaimer=state.disclaimer,
    )


def _unscored_count(state: ServiceState) -> int:
    """How many pairs ``mypgx policy`` reported without a score.

    Parameters
    ----------
    state : ServiceState
        Startup-loaded state.

    Returns
    -------
    int
        Row count of ``priority_index_missing_prevalence.csv``, or 0 when the
        file is absent.

    Notes
    -----
    Surfaced in the response so a caller reading seven ranked pairs is told
    that thirteen others exist and were *not* scored, rather than inferring
    that seven is the whole picture.
    """
    path = state.cfg.path("tables") / "priority_index_missing_prevalence.csv"
    if not path.is_file():
        return 0
    try:
        return len(pd.read_csv(path))
    except Exception:
        return 0
