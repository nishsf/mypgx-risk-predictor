"""Variant-drug pair feature matrix construction, with the leakage audit (Phase 5).

The unit of analysis is the **variant-drug pair**. One row is "this allele of
this gene, prescribed this drug", and the question asked of it is whether the
pair is clinically actionable.

Three rules shape everything here.

**No evidence-level feature.** The label is built from evidence level
(:mod:`mypgx.modeling.labels`), so every column that encodes it is excluded,
and :func:`~mypgx.modeling.labels.assert_no_leakage` is called on the finished
matrix before it is returned. A second, clearly-labelled *audit* matrix admits
the excluded-but-interesting columns so a reviewer can see exactly how much of
the model's apparent skill came from reading its own label.

**No pre-computed fill.** Every missing value is imputed by an estimator
*inside* the Pipeline (:mod:`mypgx.modeling.train`), never by a ``fillna`` here.
A median computed over the whole table and then cross-validated is a median
that saw the test fold.

**Missing is not zero.** A gene with no allele-frequency row gets ``NaN`` for
its frequency features, not ``0.0``. Zero means "this allele is absent from
this population", which is a measurement; ``NaN`` means "nobody has measured
it", which is the gap this project exists to quantify.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from mypgx.constants import HLA_GENES, PathwayClass, VariantFunction
from mypgx.logging_utils import get_logger
from mypgx.modeling.labels import (
    LABEL_COLUMN,
    assert_no_leakage,
    audit_only_features,
    build_actionability_label,
    leakage_columns,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = [
    "CATEGORICAL_FEATURES",
    "FEATURE_SPEC",
    "META_COLUMNS",
    "NUMERIC_FEATURES",
    "build_feature_matrix",
    "feature_importance_names",
    "malaysian_weights",
    "pathway_class",
    "readable_feature",
    "variant_functional_class",
]

logger = get_logger(__name__)

#: Every engineered feature mapped to a one-line description. Single source for
#: the model card, the docs table and the SHAP axis labels.
FEATURE_SPEC: dict[str, str] = {
    "phenotype_category": "PharmGKB phenotype category: toxicity, efficacy, dosage, metabolism/PK or other",
    "pathway_class": "Mechanistic class of the gene: CYP450, HLA, transporter, VKORC1-pharmacodynamic or other",
    "variant_functional_class": "CPIC allele function: no_function, decreased, normal, increased or unknown",
    "drug_atc_level1": "WHO ATC anatomical main group (first character of the ATC code)",
    "delta_af": "Malaysia-weighted minus European allele frequency (signed; the headline feature)",
    "abs_delta_af": "Magnitude of the Malaysia-Europe allele frequency difference",
    "af_ratio_log1p": "log1p of the Malaysia-to-Europe allele frequency ratio",
    "af_malaysia": "Population-share-weighted Malaysian allele frequency",
    "af_european": "European reference allele frequency",
    "max_subpop_af": "Highest allele frequency among the Malay, Chinese and Indian sub-populations",
    "min_subpop_af": "Lowest allele frequency among the Malay, Chinese and Indian sub-populations",
    "subpop_af_spread": "Spread between the highest and lowest Malaysian sub-population frequency",
    "any_input_imputed": "At least one contributing frequency was imputed from a continental proxy",
    "is_hla": "Gene is an HLA locus (immune-mediated hypersensitivity mechanism)",
    "is_cyp": "Gene is a cytochrome P450 enzyme",
    "n_genes_for_drug": "Number of distinct genes annotated for this drug",
    "n_drugs_for_gene": "Number of distinct drugs annotated for this gene",
    "is_chronic_therapy": "Drug's ATC group indicates long-term therapy",
    # Audit-only below this line. Never present in the primary matrix.
    "n_publications": "AUDIT ONLY: PharmGKB PMID count, which partly determines the evidence level",
    "evidence_count": "AUDIT ONLY: PharmGKB evidence-item count",
    "has_fda_label_flag": "AUDIT ONLY: a regulator's label carries a testing or dosing flag",
    "has_cpic_guideline": "AUDIT ONLY: CPIC publishes a guideline for the pair",
    "af_data_available": "AUDIT ONLY: any allele frequency was found, a surrogate for how well studied the gene is",
}

#: Categorical features, one-hot encoded inside the Pipeline.
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "phenotype_category",
    "pathway_class",
    "variant_functional_class",
    "drug_atc_level1",
)

#: Numeric and boolean features, median-imputed and (for the linear model)
#: scaled inside the Pipeline.
NUMERIC_FEATURES: tuple[str, ...] = (
    "delta_af",
    "abs_delta_af",
    "af_ratio_log1p",
    "af_malaysia",
    "af_european",
    "max_subpop_af",
    "min_subpop_af",
    "subpop_af_spread",
    "any_input_imputed",
    "is_hla",
    "is_cyp",
    "n_genes_for_drug",
    "n_drugs_for_gene",
    "is_chronic_therapy",
)

#: Identifier columns carried alongside ``X`` so a prediction can be traced back
#: to its pair. Never features.
META_COLUMNS: tuple[str, ...] = (
    "gene",
    "drug",
    "variant",
    "rsid",
    "pair_id",
    "gene_group",
)

#: Divide-by-zero floor for the frequency ratio. The European frequency of
#: HLA-B*15:02 is genuinely near zero, so an unguarded ratio is infinite; the
#: floor caps it at a large but finite value whose magnitude is recorded here
#: rather than buried in a function body.
_AF_RATIO_FLOOR = 1e-4


def pathway_class(gene: str, cfg: Config) -> str:
    """Classify a gene's mechanism from the configured prefix map.

    Parameters
    ----------
    gene : str
        HGNC gene symbol, e.g. ``"CYP2C19"``.
    cfg : Config
        Active configuration; read from ``modeling.pathway_classes``.

    Returns
    -------
    str
        One of :class:`~mypgx.constants.PathwayClass`'s values; ``"other"``
        when no prefix matches.

    Notes
    -----
    The longest matching prefix wins, so a future ``CYP2`` entry could not
    shadow a more specific one.

    Examples
    --------
    >>> from mypgx.config import load_config
    >>> pathway_class("SLCO1B1", load_config())
    'transporter'
    """
    mapping: Mapping[str, list[str]] = cfg.get("modeling.pathway_classes", {})
    best_class = str(PathwayClass.OTHER.value)
    best_length = -1
    symbol = gene.upper()
    for class_name, prefixes in sorted(mapping.items()):
        for prefix in prefixes:
            text = str(prefix).upper()
            if symbol.startswith(text) and len(text) > best_length:
                best_class, best_length = str(class_name), len(text)
    return best_class


def variant_functional_class(
    gene: str, variant: str, rsid: str, definitions: pd.DataFrame
) -> str:
    """Look up a variant's CPIC allele function.

    Parameters
    ----------
    gene : str
        HGNC gene symbol.
    variant : str
        Variant or haplotype as PharmGKB spells it, e.g. ``"CYP2C19*2"`` or
        ``"HLA-B*15:02"``.
    rsid : str
        dbSNP identifier, or ``""``.
    definitions : pandas.DataFrame
        ``cpic_allele_definitions``, with ``gene``, ``allele``, ``rsid`` and
        ``allele_function``.

    Returns
    -------
    str
        One of :class:`~mypgx.constants.VariantFunction`'s values;
        ``"unknown"`` when CPIC has no definition for the allele, which is the
        honest answer and not a defect.

    Notes
    -----
    Matched on the gene-stripped star allele first (``CYP2C19*2`` against
    CPIC's ``*2``), then on the rsID. HLA alleles carry their gene in the name
    and match verbatim.
    """
    if definitions.empty:
        return str(VariantFunction.UNKNOWN.value)

    candidates = {variant.strip(), _strip_gene_prefix(gene, variant)}
    gene_rows = definitions.loc[definitions["gene"].astype(str) == gene]
    for row in gene_rows.to_dict("records"):
        allele = str(row.get("allele") or "").strip()
        if allele and allele in candidates:
            return str(row.get("allele_function") or VariantFunction.UNKNOWN.value)
    if rsid:
        matched = gene_rows.loc[gene_rows["rsid"].astype(str) == rsid]
        if not matched.empty:
            return str(
                matched.iloc[0]["allele_function"] or VariantFunction.UNKNOWN.value
            )
    return str(VariantFunction.UNKNOWN.value)


def _strip_gene_prefix(gene: str, variant: str) -> str:
    """Reduce ``CYP2C19*2`` to ``*2`` so it matches CPIC's allele column.

    Parameters
    ----------
    gene : str
        HGNC gene symbol.
    variant : str
        Variant string, possibly prefixed with the gene symbol.

    Returns
    -------
    str
        The variant with a leading ``<gene>`` removed; unchanged for HLA
        alleles, which CPIC also spells with the gene in the name.
    """
    text = variant.strip()
    if gene in HLA_GENES:
        return text
    if text.upper().startswith(gene.upper()):
        return text[len(gene) :]
    return text


def malaysian_weights(
    cfg: Config, shares: pd.DataFrame | None = None
) -> tuple[dict[str, float], str]:
    """Resolve the population weights behind ``af_malaysia``.

    Parameters
    ----------
    cfg : Config
        Active configuration; ``cohorts.population_shares`` is consulted first.
    shares : pandas.DataFrame, optional
        The ``population_shares`` warehouse table, with ``population`` and
        ``share``. Used when the configured shares are null.

    Returns
    -------
    tuple of (dict, str)
        Mapping of cohort name to weight (summing to 1), and a provenance
        string naming where the weights came from: ``"config"``,
        ``"warehouse:<source>"`` or ``"equal_weights"``.

    Notes
    -----
    ``cohorts.population_shares`` ships as null on purpose, so that nothing
    silently assumes equal ethnic shares. Phase 6's weighted national risk
    *raises* on that null, because a national prevalence estimate is wrong
    without real demography. Here the weights only mix three allele
    frequencies into one ML feature whose discriminative content sits in the
    *difference* from Europe, so falling back to equal weights degrades the
    feature rather than fabricating a published figure. The fallback is
    recorded in the returned provenance string, in the model card and in
    ``docs/assumptions.md`` — see A5.2.
    """
    cohorts = [str(c) for c in cfg.get("cohorts.malaysian")]
    configured = cfg.get("cohorts.population_shares", {}) or {}
    values: dict[str, float] = {
        c: float(configured[c])
        for c in cohorts
        if configured.get(c) is not None
    }
    if len(values) == len(cohorts):
        total = float(sum(values.values()))
        return {c: values[c] / total for c in cohorts}, "config"

    if shares is not None and not shares.empty:
        lookup = {
            str(row["population"]): float(row["share"])
            for row in shares.to_dict("records")
            if row.get("share") is not None and not pd.isna(row["share"])
        }
        if all(c in lookup for c in cohorts):
            total = float(sum(lookup[c] for c in cohorts))
            if total > 0:
                source = str(shares.iloc[0].get("source", "warehouse"))
                return (
                    {c: lookup[c] / total for c in cohorts},
                    f"warehouse:{source}",
                )

    logger.warning(
        "No population shares available (cohorts.population_shares is null and the "
        "population_shares table does not cover %s); af_malaysia falls back to EQUAL "
        "weights across the three cohorts. See docs/assumptions.md A5.2.",
        cohorts,
    )
    return {c: 1.0 / len(cohorts) for c in cohorts}, "equal_weights"


def _frequency_lookup(freqs: pd.DataFrame) -> dict[tuple[str, str, str], dict[str, object]]:
    """Index the frequency table by ``(gene, allele-or-rsid, population)``.

    Parameters
    ----------
    freqs : pandas.DataFrame
        ``allele_frequencies`` from the warehouse.

    Returns
    -------
    dict
        Maps ``(gene, key, population)`` to ``{"frequency", "is_imputed",
        "sample_size_2n"}``, where ``key`` is both the allele spelling and, when
        present, the rsID — so a PharmGKB row naming only an rsID still
        resolves.
    """
    table: dict[tuple[str, str, str], dict[str, object]] = {}
    for row in freqs.to_dict("records"):
        gene = str(row.get("gene") or "")
        population = str(row.get("population") or "")
        payload = {
            "frequency": float(row["frequency"]),
            "is_imputed": bool(row.get("is_imputed", False)),
            "sample_size_2n": row.get("sample_size_2n"),
        }
        for key in (row.get("allele"), row.get("rsid")):
            text = str(key or "").strip()
            if text and text.lower() != "nan":
                table.setdefault((gene, text, population), payload)
    return table


def _resolve_frequencies(
    gene: str,
    variant: str,
    rsid: str,
    populations: list[str],
    lookup: dict[tuple[str, str, str], dict[str, object]],
) -> tuple[dict[str, float], bool, bool]:
    """Pull one pair's allele frequency in each requested population.

    Parameters
    ----------
    gene : str
        HGNC gene symbol.
    variant : str
        Variant or haplotype as annotated.
    rsid : str
        dbSNP identifier, or ``""``.
    populations : list of str
        Population keys to resolve, e.g. ``["malay", "chinese", "indian"]``.
    lookup : dict
        Output of :func:`_frequency_lookup`.

    Returns
    -------
    tuple of (dict, bool, bool)
        Mapping population to frequency (absent when unmeasured), whether any
        contributing row was imputed, and whether any frequency was found at
        all.
    """
    candidates = [
        text
        for text in (variant.strip(), _strip_gene_prefix(gene, variant), rsid.strip())
        if text and text.lower() != "nan"
    ]
    found: dict[str, float] = {}
    imputed = False
    for population in populations:
        for key in candidates:
            payload = lookup.get((gene, key, population))
            if payload is not None:
                found[population] = float(payload["frequency"])  # type: ignore[arg-type]
                imputed = imputed or bool(payload["is_imputed"])
                break
    return found, imputed, bool(found)


def build_feature_matrix(
    annotations: pd.DataFrame,
    freqs: pd.DataFrame,
    cfg: Config,
    *,
    definitions: pd.DataFrame | None = None,
    vocabulary: pd.DataFrame | None = None,
    shares: pd.DataFrame | None = None,
    cpic_pairs: pd.DataFrame | None = None,
    include_audit_features: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Engineer the variant-drug pair design matrix.

    Parameters
    ----------
    annotations : pandas.DataFrame
        ``gene_drug_annotations``, spanning evidence levels 1A to 4. Labelled
        in place by :func:`~mypgx.modeling.labels.build_actionability_label`
        when ``clinical_actionable`` is absent.
    freqs : pandas.DataFrame
        ``allele_frequencies``, supplying the Malaysia-versus-Europe features.
        Frequencies are proportions in [0, 1], not percentages.
    cfg : Config
        Active configuration.
    definitions : pandas.DataFrame, optional
        ``cpic_allele_definitions``, for ``variant_functional_class``. Absent,
        every variant is classed ``unknown``.
    vocabulary : pandas.DataFrame, optional
        ``drug_vocabulary``, for the ATC-derived features. Absent, the ATC
        group is ``unknown`` and ``is_chronic_therapy`` is False.
    shares : pandas.DataFrame, optional
        ``population_shares``, for the Malaysian weighting. See
        :func:`malaysian_weights`.
    cpic_pairs : pandas.DataFrame, optional
        ``cpic_pairs``, for the audit-only ``has_cpic_guideline`` feature.
    include_audit_features : bool, optional
        When True, build the **leakage-audit** matrix: the primary features
        plus ``modeling.audit_only_features``. Default False, which is the
        primary model and is checked by
        :func:`~mypgx.modeling.labels.assert_no_leakage`.

    Returns
    -------
    tuple of (pandas.DataFrame, pandas.Series, pandas.DataFrame)
        ``(X, y, meta)``. ``X`` holds only features; ``y`` is the 0/1
        ``clinical_actionable`` target; ``meta`` carries
        :data:`META_COLUMNS` plus ``gene_group`` (the CV grouping key) so a row
        can be traced to its pair. ``X.attrs`` records
        ``malaysia_weighting``, ``leakage_columns``, ``audit_only_features``
        and ``is_audit_matrix``.

    Raises
    ------
    LabelError
        If a leakage column, or an audit-only feature, reached the primary
        matrix.

    Notes
    -----
    ``n_genes_for_drug`` and ``n_drugs_for_gene`` are counted over the whole
    annotation set, so they encode dataset structure that a strictly
    inductive setup would recount per fold. They are also gene-level
    quantities, which the gene-grouped CV cannot neutralise: a model may learn
    "a gene with many annotated drugs is a well-studied gene, and well-studied
    genes are actionable". Both are kept because the build prompt specifies
    them and because the effect is real rather than circular, but the
    confound is recorded in ``docs/assumptions.md`` A5.3 and the SHAP bar plot
    is the place to check how much weight the model put on them.
    """
    labelled = (
        annotations
        if LABEL_COLUMN in annotations.columns
        else build_actionability_label(annotations, cfg)
    )

    malaysian = [str(c) for c in cfg.get("cohorts.malaysian")]
    reference = str(cfg.get("cohorts.reference")[0])
    weights, weighting_source = malaysian_weights(cfg, shares)
    lookup = _frequency_lookup(freqs)
    allele_definitions = (
        definitions if definitions is not None else pd.DataFrame(columns=["gene"])
    )

    atc: dict[str, str] = {}
    if vocabulary is not None and not vocabulary.empty:
        for row in vocabulary.to_dict("records"):
            code = str(row.get("atc_code") or "").strip()
            name = str(row.get("generic_name") or "").strip()
            if name and code:
                atc.setdefault(name, code)
    chronic_prefixes = tuple(
        str(prefix).upper() for prefix in cfg.get("modeling.chronic_atc_prefixes", [])
    )

    guideline_pairs: set[tuple[str, str]] = set()
    if cpic_pairs is not None and not cpic_pairs.empty:
        guideline_pairs = {
            (str(row["gene"]), str(row["drug"]))
            for row in cpic_pairs.to_dict("records")
            if str(row.get("guideline_url") or "").strip()
        }

    genes_per_drug = labelled.groupby("drug", sort=True)["gene"].nunique().to_dict()
    drugs_per_gene = labelled.groupby("gene", sort=True)["drug"].nunique().to_dict()

    records: list[dict[str, object]] = []
    for row in labelled.to_dict("records"):
        gene = str(row.get("gene") or "")
        drug = str(row.get("drug") or "")
        variant = str(row.get("variant") or "")
        rsid = "" if pd.isna(row.get("rsid")) else str(row.get("rsid") or "")

        found, imputed, available = _resolve_frequencies(
            gene, variant, rsid, [*malaysian, reference], lookup
        )
        subpop = [found[c] for c in malaysian if c in found]
        af_my = (
            sum(weights[c] * found[c] for c in malaysian if c in found)
            / sum(weights[c] for c in malaysian if c in found)
            if subpop
            else np.nan
        )
        af_eur = found.get(reference, np.nan)
        delta = (
            af_my - af_eur
            if not (pd.isna(af_my) or pd.isna(af_eur))
            else np.nan
        )
        ratio = (
            np.log1p(af_my / max(af_eur, _AF_RATIO_FLOOR))
            if not (pd.isna(af_my) or pd.isna(af_eur))
            else np.nan
        )
        code = atc.get(drug, "")

        record: dict[str, object] = {
            # --- meta -------------------------------------------------------
            "gene": gene,
            "drug": drug,
            "variant": variant,
            "rsid": rsid,
            "pair_id": f"{gene}|{variant or '-'}|{drug}",
            "gene_group": gene,
            # --- categorical features --------------------------------------
            "phenotype_category": str(row.get("phenotype_category") or "other"),
            "pathway_class": pathway_class(gene, cfg),
            "variant_functional_class": variant_functional_class(
                gene, variant, rsid, allele_definitions
            ),
            "drug_atc_level1": code[0].upper() if code else "unknown",
            # --- numeric features ------------------------------------------
            "delta_af": float(delta) if not pd.isna(delta) else np.nan,
            "abs_delta_af": float(abs(delta)) if not pd.isna(delta) else np.nan,
            "af_ratio_log1p": float(ratio) if not pd.isna(ratio) else np.nan,
            "af_malaysia": float(af_my) if not pd.isna(af_my) else np.nan,
            "af_european": float(af_eur) if not pd.isna(af_eur) else np.nan,
            "max_subpop_af": float(max(subpop)) if subpop else np.nan,
            "min_subpop_af": float(min(subpop)) if subpop else np.nan,
            "subpop_af_spread": float(max(subpop) - min(subpop)) if subpop else np.nan,
            "any_input_imputed": float(imputed),
            "is_hla": float(gene in HLA_GENES),
            "is_cyp": float(gene.upper().startswith("CYP")),
            "n_genes_for_drug": float(genes_per_drug.get(drug, 0)),
            "n_drugs_for_gene": float(drugs_per_gene.get(gene, 0)),
            "is_chronic_therapy": float(code.upper().startswith(chronic_prefixes))
            if code and chronic_prefixes
            else 0.0,
            # --- audit-only --------------------------------------------------
            "n_publications": _as_float(row.get("n_publications")),
            "evidence_count": _as_float(row.get("evidence_count")),
            "has_fda_label_flag": float(bool(row.get("has_fda_label_flag"))),
            "has_cpic_guideline": float((gene, drug) in guideline_pairs),
            "af_data_available": float(available),
            # --- target -----------------------------------------------------
            LABEL_COLUMN: int(row[LABEL_COLUMN]),
        }
        records.append(record)

    frame = pd.DataFrame.from_records(records)
    frame = frame.sort_values(["gene", "drug", "variant"], kind="stable").reset_index(
        drop=True
    )

    excluded = leakage_columns(cfg)
    audit_features = audit_only_features(cfg)
    feature_names = [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]
    if include_audit_features:
        feature_names = [*feature_names, *audit_features]

    x_matrix = frame.loc[:, feature_names].copy()
    y_target = frame[LABEL_COLUMN].astype("int64")
    y_target.name = LABEL_COLUMN
    meta = frame.loc[:, list(META_COLUMNS)].copy()

    assert_no_leakage(
        x_matrix.columns,
        excluded if include_audit_features else (*excluded, *audit_features),
        context="audit feature matrix" if include_audit_features else "feature matrix",
    )

    x_matrix.attrs = {
        "malaysia_weighting": weighting_source,
        "malaysia_weights": weights,
        "leakage_columns": list(excluded),
        "audit_only_features": list(audit_features),
        "is_audit_matrix": include_audit_features,
        "n_frequency_resolved": int(frame["af_data_available"].sum()),
    }
    logger.info(
        "Built %s matrix: %d pairs x %d features, %d with a resolved allele "
        "frequency, Malaysian weighting=%s",
        "AUDIT" if include_audit_features else "primary",
        len(x_matrix),
        x_matrix.shape[1],
        int(frame["af_data_available"].sum()),
        weighting_source,
    )
    return x_matrix, y_target, meta


def _as_float(value: object) -> float:
    """Coerce a possibly-null warehouse value to float, preserving missingness.

    Parameters
    ----------
    value : object
        Cell from a nullable Int64 or boolean column.

    Returns
    -------
    float
        The value as a float, or ``nan`` when null. Never 0.0 for a null: zero
        publications is a claim, absence of a count is not.
    """
    if value is None or pd.isna(value):
        return float("nan")
    return float(value)  # type: ignore[arg-type]


def feature_importance_names() -> dict[str, str]:
    """Human-readable labels for SHAP plots and the API payload.

    Returns
    -------
    dict
        Maps feature name (including one-hot expansions, which carry the
        category after the column name) to a readable label.

    Examples
    --------
    >>> feature_importance_names()["delta_af"]
    'Malaysia-Europe allele frequency difference'
    """
    readable = {
        "delta_af": "Malaysia-Europe allele frequency difference",
        "abs_delta_af": "Size of the Malaysia-Europe frequency difference",
        "af_ratio_log1p": "Malaysia-to-Europe frequency ratio (log)",
        "af_malaysia": "Malaysian allele frequency",
        "af_european": "European allele frequency",
        "max_subpop_af": "Highest Malaysian sub-population frequency",
        "min_subpop_af": "Lowest Malaysian sub-population frequency",
        "subpop_af_spread": "Spread across Malaysian sub-populations",
        "any_input_imputed": "Frequency imputed from a continental proxy",
        "is_hla": "HLA locus",
        "is_cyp": "Cytochrome P450 gene",
        "n_genes_for_drug": "Genes annotated for this drug",
        "n_drugs_for_gene": "Drugs annotated for this gene",
        "is_chronic_therapy": "Long-term therapy (ATC group)",
        "phenotype_category": "Phenotype category",
        "pathway_class": "Pathway class",
        "variant_functional_class": "CPIC allele function",
        "drug_atc_level1": "ATC anatomical group",
        "n_publications": "Supporting publications (AUDIT ONLY)",
        "evidence_count": "Evidence items (AUDIT ONLY)",
        "has_fda_label_flag": "Regulator label flag (AUDIT ONLY)",
        "has_cpic_guideline": "CPIC guideline exists (AUDIT ONLY)",
        "af_data_available": "Allele frequency available (AUDIT ONLY)",
    }
    return readable


def readable_feature(name: str) -> str:
    """Translate one encoded feature name, one-hot expansions included.

    Parameters
    ----------
    name : str
        Feature name as the fitted ColumnTransformer emits it, e.g.
        ``"cat__phenotype_category_toxicity"``.

    Returns
    -------
    str
        A readable label, e.g. ``"Phenotype category: toxicity"``; the input
        unchanged when nothing matches.

    Examples
    --------
    >>> readable_feature("cat__phenotype_category_toxicity")
    'Phenotype category: toxicity'
    >>> readable_feature("num__delta_af")
    'Malaysia-Europe allele frequency difference'
    """
    readable = feature_importance_names()
    bare = name.split("__", 1)[-1]
    if bare in readable:
        return readable[bare]
    for base in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
        if bare.startswith(f"{base}_"):
            return f"{readable.get(base, base)}: {bare[len(base) + 1 :]}"
    return bare
