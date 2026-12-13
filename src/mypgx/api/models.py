"""Pydantic v2 request and response contracts (Phase 7).

Every response model carries ``disclaimer`` and ``data_mode``. No request model
accepts a patient identifier, date of birth or genotype: extra fields are
rejected outright as a deliberate privacy boundary.

Privacy boundary
----------------
Every request model sets ``extra="forbid"``. A client posting ``ic_number``,
``patient_id``, ``dob`` or ``genotype`` alongside the fields this service does
accept receives a **422**, naming the offending field, instead of having it
quietly ignored.

Silently ignoring an unexpected field is the failure mode that matters here. A
client that sent an IC number and got a 200 back would have no way to know the
field was dropped, and would reasonably conclude the service accepts
identifiers. It does not: there is no patient identifier anywhere in the schema,
no request body is ever logged, and the service computes **population**
statistics only — it has no mechanism by which an individual's data could affect
a result even if one were sent.

Disclaimer
----------
``disclaimer`` is a required ``str`` on every response model, never
``str | None`` and never defaulted to ``""``. It is populated from
``docs/disclaimer.md`` through :attr:`mypgx.config.Config.disclaimer`, so the
text in an API response is byte-identical to the text in the README and the app.
A middleware re-checks each outgoing 2xx body and fails closed if the field is
absent, which catches a new endpoint whose author forgot it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "COHORT_VALUES",
    "Cohort",
    "DisclaimerResponse",
    "DrugListResponse",
    "DrugMeta",
    "GeneListResponse",
    "GeneMeta",
    "HealthResponse",
    "PolypharmacyRequest",
    "PolypharmacyResponse",
    "PredictDrugRequest",
    "PredictDrugResponse",
    "PriorityIndexResponse",
    "PriorityRowModel",
    "ProvenanceRecord",
    "RiskEstimate",
    "RiskGapResponse",
    "RiskGapRow",
]

#: Cohorts a caller may ask about. ``national`` is the population-share-weighted
#: combination of the three Malaysian cohorts, not a separately simulated one.
Cohort = Literal["malay", "chinese", "indian", "european", "national"]

#: The same values as a tuple, for runtime validation and error messages.
COHORT_VALUES: tuple[str, ...] = ("malay", "chinese", "indian", "european", "national")


class _Request(BaseModel):
    """Base for every request body: unknown fields are rejected, not ignored.

    See the module docstring for why this is a privacy boundary rather than
    mere strictness.
    """

    model_config = ConfigDict(extra="forbid")


class _Response(BaseModel):
    """Base for every response body.

    Response models are not strict about extra fields — a server adding a field
    must not break an older client — but every subclass is required to declare
    ``disclaimer`` and ``data_mode``, and the middleware enforces that at
    runtime.
    """

    model_config = ConfigDict(extra="allow")


# ---------------------------------------------------------------------------
# Shared value objects
# ---------------------------------------------------------------------------


class RiskEstimate(BaseModel):
    """A population risk probability with its interval and its method.

    Attributes
    ----------
    value : float
        The probability, in [0, 1]. A *population* frequency, never an
        individual's risk.
    ci_low, ci_high : float
        Interval bounds. ``(0, 1)`` with ``method`` naming it uninformative
        when a contributing locus has no recorded source sample size.
    method : str
        How the estimate and interval were produced, e.g.
        ``"monte_carlo_hwe_bootstrap"``.
    """

    model_config = ConfigDict(extra="forbid")

    value: float = Field(..., ge=0, le=1, examples=[0.371])
    ci_low: float = Field(..., ge=0, le=1, examples=[0.352])
    ci_high: float = Field(..., ge=0, le=1, examples=[0.390])
    method: str = Field(..., examples=["monte_carlo_hwe_bootstrap"])


class ProvenanceRecord(BaseModel):
    """Where one contributing number came from.

    Attributes
    ----------
    gene, allele, population : str
        What the frequency describes.
    frequency : float
        The allele frequency used, a proportion in [0, 1].
    source : str
        Publisher, e.g. ``AFND``, ``gnomAD``, ``CPIC`` or
        ``SYNTHETIC_SAMPLE``.
    source_url : str
        Where a human can check it.
    retrieved_date : str
        ISO-8601 date the file was downloaded.
    is_imputed : bool
        True when the figure is a continental proxy rather than a Malaysian
        measurement. This flag is the whole point of the provenance block.
    imputation_note : str
        Which proxy stood in, when one did.
    sample_size_2n : int or None
        Chromosomes behind the figure; ``None`` when the publisher gave none,
        which is also why an interval may be uninformative.
    """

    model_config = ConfigDict(extra="forbid")

    gene: str
    allele: str
    population: str
    frequency: float = Field(..., ge=0, le=1)
    source: str
    source_url: str = ""
    retrieved_date: str = ""
    is_imputed: bool
    imputation_note: str = ""
    sample_size_2n: int | None = None


# ---------------------------------------------------------------------------
# /health, /meta, /disclaimer
# ---------------------------------------------------------------------------


class HealthResponse(_Response):
    """Liveness, build identity and what the service actually has loaded."""

    status: Literal["ok"] = "ok"
    version: str = Field(..., examples=["0.1.0"])
    data_mode: Literal["sample", "real"]
    config_hash: str
    seed: int
    model_id: str | None = Field(
        None,
        description=(
            "Identifier of the loaded actionability model, or null when none has "
            "been trained yet. The ML fields of /predict-drug are null in that case."
        ),
    )
    cohorts_simulated: list[str]
    warehouse_rows: dict[str, int]
    disclaimer: str


class GeneMeta(BaseModel):
    """One gene and the alleles the warehouse carries frequencies for."""

    model_config = ConfigDict(extra="forbid")

    gene: str
    alleles: list[str]
    populations: list[str]
    risk_model: str | None = None
    any_imputed: bool
    drugs: list[str]


class DrugMeta(BaseModel):
    """One drug with at least one primary-evidence pharmacogenomic pair."""

    model_config = ConfigDict(extra="forbid")

    drug: str
    genes: list[str]
    evidence_levels: list[str]
    indication: str = ""
    severity_category: str = ""
    any_imputed_input: bool = True


class GeneListResponse(_Response):
    """``/meta/genes``."""

    genes: list[GeneMeta]
    data_mode: str
    disclaimer: str


class DrugListResponse(_Response):
    """``/meta/drugs``."""

    drugs: list[DrugMeta]
    data_mode: str
    disclaimer: str


class DisclaimerResponse(_Response):
    """``/disclaimer``: the mandatory text, verbatim from its single source."""

    disclaimer: str
    source: str = Field(
        "docs/disclaimer.md",
        description="The one file every copy of this text is read from.",
    )
    data_mode: str


# ---------------------------------------------------------------------------
# /predict-drug
# ---------------------------------------------------------------------------


class PredictDrugRequest(_Request):
    """Ask for one drug's population risk in one cohort.

    Notes
    -----
    There is no patient field, and there cannot be one: ``extra="forbid"``
    rejects anything not listed here with a 422.
    """

    drug: str = Field(..., min_length=1, max_length=128, examples=["clopidogrel"])
    cohort: Cohort = Field(..., examples=["malay"])
    include_imputed: bool = Field(
        True,
        description=(
            "When false, a pair resting entirely on a continental proxy frequency "
            "is refused rather than returned with its imputation flag set. Most "
            "Malaysian autosomal frequencies are proxies, so false returns very "
            "little - which is itself the finding."
        ),
    )
    include_explanation: bool = Field(
        True, description="Include the SHAP contributions behind the ML score."
    )


class PredictDrugResponse(_Response):
    """Population risk for one drug in one cohort."""

    drug: str
    cohort: str
    genes: list[str]
    population_risk: RiskEstimate
    european_reference: RiskEstimate
    absolute_gap: float = Field(
        ..., description="P_cohort - P_european, in probability units, not points."
    )
    risk_ratio: float | None = Field(
        None,
        description=(
            "P_cohort / P_european, or NULL where the ratio is infinite (the allele "
            "is absent from the European reference but present in the cohort - a "
            "real finding, not a defect) or undefined (absent from both). JSON has "
            "no literal for either, and a large sentinel would put a fabricated "
            "ceiling into the number a reader quotes. Use absolute_gap_pp when a "
            "finite comparison is needed."
        ),
    )
    ml_actionability_probability: float | None = None
    ml_model_id: str | None = None
    shap_contributions: dict[str, float] | None = None
    evidence_levels: list[str]
    provenance: list[ProvenanceRecord]
    any_imputed_input: bool
    data_mode: Literal["sample", "real"]
    disclaimer: str


# ---------------------------------------------------------------------------
# /polypharmacy
# ---------------------------------------------------------------------------


class PolypharmacyRequest(_Request):
    """Ask for a regimen's cumulative risk."""

    drugs: list[str] = Field(
        ...,
        min_length=1,
        max_length=10,
        examples=[["clopidogrel", "omeprazole", "simvastatin"]],
    )
    cohort: Cohort = Field(..., examples=["malay"])
    include_per_drug: bool = Field(
        True, description="Include the per-drug breakdown, one PredictDrugResponse each."
    )


class PolypharmacyResponse(_Response):
    """Cumulative risk across a regimen, with the correlation correction."""

    drugs: list[str]
    cohort: str
    probability_at_least_one: RiskEstimate
    probability_naive_independent: float = Field(
        ...,
        description=(
            "The product formula, for comparison only. It double-counts patients "
            "whose drugs share a locus."
        ),
    )
    correlation_correction: float = Field(
        ...,
        description=(
            "naive - corrected. Strictly positive when two drugs share a LOCUS, "
            "and approximately zero otherwise - including when they share a gene "
            "but act at different alleles."
        ),
    )
    correction_pct_of_naive: float = 0.0
    shared_gene_groups: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Genes more than one regimen drug depends on. Informative.",
    )
    shared_locus_groups: dict[str, list[str]] = Field(
        default_factory=dict,
        description=(
            "Loci more than one regimen drug depends on. THIS is what creates the "
            "correction: allopurinol and carbamazepine share HLA-B but act at "
            "B*58:01 and B*15:02, so their risks genuinely do multiply."
        ),
    )
    explanation: str = ""
    expected_n_interactions: float = 0.0
    per_drug: list[PredictDrugResponse] = Field(default_factory=list)
    drugs_without_evidence: list[str] = Field(default_factory=list)
    any_imputed_input: bool = True
    data_mode: str
    disclaimer: str


# ---------------------------------------------------------------------------
# /risk-gap and /priority-index
# ---------------------------------------------------------------------------


class RiskGapRow(BaseModel):
    """One row of the Malaysia-versus-Europe comparison."""

    model_config = ConfigDict(extra="forbid")

    gene: str
    allele_class: str
    drug: str
    indication: str = ""
    cohort: str
    risk_model: str
    q_lof: float
    risk_prob: float
    ci_low: float
    ci_high: float
    european_risk_prob: float
    absolute_gap: float
    absolute_gap_pp: float
    risk_ratio: float | None = Field(
        None,
        description=(
            "Null where the ratio is infinite or undefined; JSON has no literal "
            "for either, and a large sentinel would be a fabricated ceiling."
        ),
    )
    any_imputed_input: bool
    n_source_2n: int | None = None
    ci_method: str = ""


class RiskGapResponse(_Response):
    """``/risk-gap``."""

    rows: list[RiskGapRow]
    n_rows: int
    filters: dict[str, str | None] = Field(default_factory=dict)
    data_mode: str
    disclaimer: str


class PriorityRowModel(BaseModel):
    """One ranked screening priority."""

    model_config = ConfigDict(extra="forbid")

    rank: int
    gene: str
    allele_class: str
    drug: str
    indication: str = ""
    prevalence_indication: str = ""
    p_my: float
    p_my_ci_low: float
    p_my_ci_high: float
    severity_category: str
    severity_weight: float
    prevalence: float
    prevalence_source: str
    priority_index: float
    priority_index_ci_low: float
    priority_index_ci_high: float
    priority_score_0_100: float
    estimated_affected_patients: float | None = Field(
        None,
        description=(
            "Null while policy.adult_population is unsourced. The number is not "
            "invented: see docs/assumptions.md A6.4."
        ),
    )
    any_imputed_input: bool
    prevalence_note: str = ""


class PriorityIndexResponse(_Response):
    """``/priority-index``."""

    rows: list[PriorityRowModel]
    n_rows: int
    n_unscored: int = Field(
        0,
        description=(
            "Pairs reported without a score because an input was missing. Listed "
            "in outputs/tables/priority_index_missing_prevalence.csv with a reason "
            "against each, never assigned a guessed value."
        ),
    )
    severity_weights_are_a_judgement: bool = Field(
        True,
        description=(
            "Always true, and said out loud: the severity weights are a curated "
            "clinical judgement, not a measurement. Rank stability under +-25% "
            "perturbation is published alongside."
        ),
    )
    data_mode: str
    disclaimer: str
