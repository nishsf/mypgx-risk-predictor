"""Warehouse connection and model artifact loading, scoped to app startup (Phase 7).

Everything expensive is loaded **once**, by the lifespan context manager in
:mod:`mypgx.api.main`, and handed to request handlers as an immutable
:class:`ServiceState`. A request never reads Parquet, never simulates a cohort
and never fits anything: the 400,000 synthetic patients behind every probability
are drawn at startup, from the project seed, and reused.

That is a correctness requirement, not only a performance one. If each request
re-simulated, two identical requests could return different probabilities, and
the service would be contradicting the project's reproducibility guarantee at
its most visible surface.

The ML model is **optional**. A fresh clone that has not run ``mypgx train`` is
a valid state: ``/health`` reports ``model_id: null`` and the ML fields of
``/predict-drug`` come back null, rather than the service refusing to start.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from mypgx.config import Config, load_config, rng, set_global_seed
from mypgx.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.simulation.monte_carlo import CohortSimulationResult

__all__ = [
    "NATIONAL",
    "DrugNotFoundError",
    "ServiceState",
    "StateNotReadyError",
    "build_state",
]

logger = get_logger(__name__)

#: The synthetic cohort name meaning "share-weighted across the three Malaysian
#: cohorts". Not a separately simulated cohort: see
#: :meth:`ServiceState.drug_risk`.
NATIONAL = "national"

#: Warehouse tables the service needs to answer anything at all.
_REQUIRED_TABLES: tuple[str, ...] = (
    "gene_drug_annotations",
    "allele_frequencies",
    "drug_vocabulary",
    "seed_gene_drug_pairs",
)

#: Tables produced by later stages. Absent, the endpoints that need them return
#: 503 rather than the whole service failing to start.
_OPTIONAL_TABLES: tuple[str, ...] = (
    "risk_loci",
    "risk_gap",
    "drug_risk",
    "locus_risk_ci",
    "cohort_risk",
    "priority_index",
    "population_shares",
    "severity_weights",
    "ncd_prevalence",
    "cpic_allele_definitions",
    "cpic_pairs",
)


class DrugNotFoundError(LookupError):
    """Raised when a requested drug is not in the vocabulary.

    Attributes
    ----------
    drug : str
        The name as asked for.
    suggestions : list of str
        Closest matches from the vocabulary, for the 404 detail.
    """

    def __init__(self, drug: str, suggestions: list[str]) -> None:
        self.drug = drug
        self.suggestions = suggestions
        super().__init__(
            f"Unknown drug {drug!r}."
            + (f" Did you mean: {', '.join(suggestions)}?" if suggestions else "")
        )


class StateNotReadyError(RuntimeError):
    """Raised when an endpoint needs a pipeline stage that has not been run.

    The message names the command that produces the missing artifact, because
    "503 Service Unavailable" on its own tells a reader nothing they can act on.
    """


@dataclass(frozen=True)
class ServiceState:
    """Everything the API serves, loaded once at startup.

    Attributes
    ----------
    cfg : Config
        Active configuration.
    tables : dict of str to pandas.DataFrame
        Warehouse tables, keyed by logical name. Missing optional tables are
        simply absent.
    cohorts : dict of str to CohortSimulationResult
        Simulated cohorts, keyed by cohort name. Empty when ``mypgx simulate``
        has not been run.
    shares : dict of str to float
        Census population shares behind the ``national`` cohort.
    shares_source : str
        Where those shares came from.
    model : object or None
        The calibrated actionability pipeline, or None.
    model_id : str or None
        Identifier of the loaded model: its name, calibration method and the
        config hash it was trained under.
    model_card : dict
        The model card, for ``/health``.
    feature_matrix : pandas.DataFrame or None
        The design matrix the model was fitted on, so a drug can be scored
        without rebuilding it per request.
    feature_meta : pandas.DataFrame or None
        Identifier columns aligned to ``feature_matrix``.
    predictions : numpy.ndarray or None
        Pre-computed actionability probability per variant-drug pair.
    shap_values : numpy.ndarray or None
        Pre-computed SHAP attributions, aligned to ``feature_matrix``.
    shap_feature_names : list of str
        Encoded feature names matching ``shap_values``' columns.
    shap_base_value : float
        The explainer's expected value.
    """

    cfg: Config
    tables: dict[str, pd.DataFrame]
    cohorts: dict[str, CohortSimulationResult] = field(default_factory=dict)
    shares: dict[str, float] = field(default_factory=dict)
    shares_source: str = ""
    model: Any = None
    model_id: str | None = None
    model_card: dict[str, Any] = field(default_factory=dict)
    feature_matrix: pd.DataFrame | None = None
    feature_meta: pd.DataFrame | None = None
    predictions: np.ndarray | None = None
    shap_values: np.ndarray | None = None
    shap_feature_names: list[str] = field(default_factory=list)
    shap_base_value: float = 0.0

    # -- basic accessors ----------------------------------------------------

    @property
    def disclaimer(self) -> str:
        """The mandatory disclaimer, read from its single source file."""
        return self.cfg.disclaimer

    @property
    def data_mode(self) -> str:
        """``"sample"`` or ``"real"``."""
        return self.cfg.data_mode

    def table(self, name: str) -> pd.DataFrame:
        """Fetch a loaded warehouse table.

        Parameters
        ----------
        name : str
            Logical table name.

        Returns
        -------
        pandas.DataFrame
            The table.

        Raises
        ------
        StateNotReadyError
            When the table was not loaded, naming the command that writes it.
        """
        if name not in self.tables:
            raise StateNotReadyError(
                f"The {name!r} table is not available. Run '{_producer(name)}' and "
                "restart the service; the API reads what the pipeline wrote rather "
                "than recomputing it per request."
            )
        return self.tables[name]

    @property
    def drug_vocabulary(self) -> list[str]:
        """Every drug the service knows, sorted."""
        annotations = self.tables.get("gene_drug_annotations")
        names: set[str] = set()
        if annotations is not None:
            names.update(str(d) for d in annotations["drug"].dropna().unique())
        vocabulary = self.tables.get("drug_vocabulary")
        if vocabulary is not None:
            names.update(str(d) for d in vocabulary["generic_name"].dropna().unique())
        return sorted(name for name in names if name)

    def resolve_drug(self, drug: str) -> str:
        """Normalise a requested drug name, or raise with suggestions.

        Parameters
        ----------
        drug : str
            Name as the caller spelled it.

        Returns
        -------
        str
            The normalised generic name as the warehouse spells it.

        Raises
        ------
        DrugNotFoundError
            With the closest vocabulary matches, so a typo is self-correcting
            rather than a dead end.

        Examples
        --------
        A brand name or a misspelling comes back as a suggestion, not a guess:
        the service never silently substitutes a different drug.
        """
        from mypgx.etl.normalize_drugs import normalize_drug_name

        vocabulary = self.drug_vocabulary
        normalised = normalize_drug_name(drug)
        if normalised in vocabulary:
            return normalised
        lowered = {name.lower(): name for name in vocabulary}
        if normalised.lower() in lowered:
            return lowered[normalised.lower()]
        count = int(self.cfg.get("api.suggestion_count", 5))
        suggestions = difflib.get_close_matches(
            normalised or drug, vocabulary, n=count, cutoff=0.6
        )
        raise DrugNotFoundError(drug, suggestions)

    def cohort_result(self, cohort: str) -> CohortSimulationResult:
        """Fetch one simulated cohort.

        Parameters
        ----------
        cohort : str
            Cohort name; not ``national``, which is a weighted combination
            rather than a simulated cohort.

        Returns
        -------
        CohortSimulationResult
            The cohort.

        Raises
        ------
        StateNotReadyError
            When the cohort was not simulated.
        """
        if cohort not in self.cohorts:
            raise StateNotReadyError(
                f"Cohort {cohort!r} has not been simulated (available: "
                f"{sorted(self.cohorts) or 'none'}). Run 'mypgx simulate' and "
                "restart the service."
            )
        return self.cohorts[cohort]

    # -- risk lookups -------------------------------------------------------

    def malaysian_cohorts(self) -> list[str]:
        """The three Malaysian cohort names, from configuration."""
        return [str(c) for c in self.cfg.get("cohorts.malaysian")]

    def drug_risk(self, drug: str, cohort: str) -> dict[str, Any]:
        """Population risk for one drug in one cohort, with its interval.

        Parameters
        ----------
        drug : str
            Normalised generic name.
        cohort : str
            Cohort name, ``national`` included.

        Returns
        -------
        dict
            ``value``, ``ci_low``, ``ci_high``, ``method``, ``genes``,
            ``loci`` and ``any_imputed_input``. All-zero with
            ``method="no_primary_evidence_pair"`` for a drug with no
            actionable pair, which is a real answer and not an error.

        Notes
        -----
        The point estimate is the **empirical** per-patient rate from
        ``drug_risk.parquet``, so a drug depending on two loci (warfarin, on
        CYP2C9 and VKORC1) is counted once per patient rather than having its
        two locus probabilities multiplied.

        The interval is the closed-form union of the contributing loci's
        bootstrap bounds, ``1 - prod(1 - bound)``. It is an approximation in
        the same direction as the point estimate and is labelled as such in
        ``method``; computing a true empirical interval would require
        re-simulating the cohort per bootstrap replicate, which is the cost
        Phase 3 deliberately declined (see docs/assumptions.md A3.4).

        For ``national`` the three Malaysian figures are combined by census
        population share. That is exact rather than approximate: every person
        belongs to exactly one cohort, so the law of total probability applies
        directly.
        """
        if cohort == NATIONAL:
            return self._national_drug_risk(drug)

        rates = self.table("drug_risk")
        matched = rates.loc[
            (rates["drug"].astype(str) == drug) & (rates["cohort"].astype(str) == cohort)
        ]
        loci = (
            sorted(str(matched.iloc[0]["loci"]).split("|"))
            if not matched.empty and str(matched.iloc[0]["loci"])
            else []
        )
        if matched.empty or not loci:
            return {
                "value": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "method": "no_primary_evidence_pair",
                "genes": [],
                "loci": [],
                "any_imputed_input": False,
            }

        row = matched.iloc[0]
        low, high, method, imputed = self._locus_interval(loci, cohort)
        value = float(row["risk_prob"])
        return {
            "value": value,
            "ci_low": float(min(low, value)),
            "ci_high": float(max(high, value)),
            "method": method,
            "genes": sorted({locus.split("*")[0].split(" ")[0] for locus in loci}),
            "loci": loci,
            "any_imputed_input": bool(row["any_imputed_input"]) or imputed,
        }

    def _national_drug_risk(self, drug: str) -> dict[str, Any]:
        """Share-weighted combination of the three Malaysian cohort risks.

        Parameters
        ----------
        drug : str
            Normalised generic name.

        Returns
        -------
        dict
            Same shape as :meth:`drug_risk`, with ``method`` recording the
            weighting.

        Raises
        ------
        StateNotReadyError
            When no population shares were resolved at startup. Equal shares
            are never assumed: see docs/assumptions.md A6.3.
        """
        if not self.shares:
            raise StateNotReadyError(
                "The 'national' cohort needs census population shares, and none "
                "were resolved at startup. Set cohorts.population_shares in "
                "config.yaml or supply a population_shares table. Equal ethnic "
                "shares are not assumed - see docs/assumptions.md A6.3. Ask for a "
                "specific cohort instead."
            )
        parts = {
            cohort: self.drug_risk(drug, cohort) for cohort in self.malaysian_cohorts()
        }
        total = float(sum(self.shares[c] for c in parts))
        if total <= 0:  # pragma: no cover - defensive
            raise StateNotReadyError("Population shares sum to zero.")
        weights = {c: self.shares[c] / total for c in parts}
        genes = sorted({g for part in parts.values() for g in part["genes"]})
        loci = sorted({locus for part in parts.values() for locus in part["loci"]})
        if not loci:
            return {
                "value": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "method": "no_primary_evidence_pair",
                "genes": [],
                "loci": [],
                "any_imputed_input": False,
            }
        return {
            "value": sum(weights[c] * parts[c]["value"] for c in parts),
            "ci_low": sum(weights[c] * parts[c]["ci_low"] for c in parts),
            "ci_high": sum(weights[c] * parts[c]["ci_high"] for c in parts),
            "method": f"population_share_weighted({self.shares_source})",
            "genes": genes,
            "loci": loci,
            "any_imputed_input": any(part["any_imputed_input"] for part in parts.values()),
        }

    def _locus_interval(
        self, loci: list[str], cohort: str
    ) -> tuple[float, float, str, bool]:
        """Union the bootstrap intervals of a drug's contributing loci.

        Parameters
        ----------
        loci : list of str
            Locus identifiers the drug depends on.
        cohort : str
            Cohort name.

        Returns
        -------
        tuple
            ``(ci_low, ci_high, method, any_imputed)``. The method is
            ``uninformative_no_source_sample_size`` when any contributing locus
            lacked a sample size, because a drug's precision is bounded by its
            least-documented input.
        """
        table = self.tables.get("locus_risk_ci")
        if table is None:
            return 0.0, 1.0, "no_interval_available", True
        low_terms, high_terms = 1.0, 1.0
        imputed = False
        uninformative = False
        found = False
        for locus in loci:
            matched = table.loc[
                (table["locus"].astype(str) == locus)
                & (table["cohort"].astype(str) == cohort)
            ]
            if matched.empty:
                continue
            found = True
            row = matched.iloc[0]
            low_terms *= 1.0 - float(row["ci_low"])
            high_terms *= 1.0 - float(row["ci_high"])
            imputed = imputed or bool(row["any_imputed_input"])
            uninformative = uninformative or "uninformative" in str(row["ci_method"])
        if not found:
            return 0.0, 1.0, "no_interval_available", True
        method = (
            "uninformative_no_source_sample_size"
            if uninformative
            else "monte_carlo_hwe_bootstrap"
        )
        return 1.0 - low_terms, 1.0 - high_terms, method, imputed

    def provenance_for(self, genes: list[str], cohort: str) -> list[dict[str, Any]]:
        """Every frequency row behind a set of genes in one cohort.

        Parameters
        ----------
        genes : list of str
            Gene symbols.
        cohort : str
            Cohort name; ``national`` expands to the three Malaysian cohorts,
            because a national figure rests on all three.

        Returns
        -------
        list of dict
            One record per contributing frequency, sorted by
            ``(gene, allele, population)`` so two identical requests return
            byte-identical provenance.
        """
        frequencies = self.tables.get("allele_frequencies")
        if frequencies is None or not genes:
            return []
        populations = (
            self.malaysian_cohorts() if cohort == NATIONAL else [cohort]
        )
        matched = frequencies.loc[
            frequencies["gene"].astype(str).isin(genes)
            & frequencies["population"].astype(str).isin(populations)
        ].sort_values(["gene", "allele", "population"], kind="stable")
        records: list[dict[str, Any]] = []
        for row in matched.to_dict("records"):
            size = row.get("sample_size_2n")
            records.append(
                {
                    "gene": str(row["gene"]),
                    "allele": str(row["allele"]),
                    "population": str(row["population"]),
                    "frequency": float(row["frequency"]),
                    "source": str(row["source"]),
                    "source_url": str(row.get("source_url") or ""),
                    "retrieved_date": str(row.get("retrieved_date") or ""),
                    "is_imputed": bool(row.get("is_imputed", False)),
                    "imputation_note": str(row.get("imputation_note") or ""),
                    "sample_size_2n": None if pd.isna(size) else int(size),
                }
            )
        return records

    def evidence_levels(self, drug: str) -> list[str]:
        """Distinct evidence levels annotated for a drug.

        Parameters
        ----------
        drug : str
            Normalised generic name.

        Returns
        -------
        list of str
            Levels as ``"PharmGKB 1A"`` / ``"CPIC A"``, sorted and unique.
        """
        annotations = self.tables.get("gene_drug_annotations")
        if annotations is None:
            return []
        matched = annotations.loc[annotations["drug"].astype(str) == drug]
        levels: set[str] = set()
        for row in matched.to_dict("records"):
            pharmgkb = row.get("pharmgkb_level")
            cpic = row.get("cpic_level")
            if pharmgkb and not pd.isna(pharmgkb):
                levels.add(f"PharmGKB {pharmgkb}")
            if cpic and not pd.isna(cpic):
                levels.add(f"CPIC {cpic}")
        return sorted(levels)

    # -- machine learning ---------------------------------------------------

    def ml_score(
        self, drug: str, *, include_explanation: bool = True
    ) -> tuple[float | None, dict[str, float] | None]:
        """The actionability probability for a drug, and its SHAP breakdown.

        Parameters
        ----------
        drug : str
            Normalised generic name.
        include_explanation : bool, optional
            Whether to return the SHAP contributions.

        Returns
        -------
        tuple
            ``(probability, contributions)``, both None when no model is loaded
            or the drug has no variant-drug pair in the training matrix.

        Notes
        -----
        A drug may have several variant-drug pairs (clopidogrel has one per
        CYP2C19 allele). The **highest-scoring** pair is reported, because the
        question the score answers is "is there an actionable pharmacogenomic
        consideration for this drug", and one actionable allele is enough to
        make the answer yes. The explanation is that same pair's, so the
        probability and the contributions always describe one row rather than
        an average over several.
        """
        if (
            self.model is None
            or self.feature_meta is None
            or self.predictions is None
        ):
            return None, None
        scores = self.predictions
        positions = self.feature_meta.index[
            self.feature_meta["drug"].astype(str) == drug
        ].tolist()
        if not positions:
            return None, None
        best = max(positions, key=lambda i: float(scores[i]))
        probability = float(scores[best])
        if not include_explanation or self.shap_values is None:
            return probability, None
        from mypgx.modeling.explain import explain_single_pair

        payload = explain_single_pair(
            self.shap_values[best],
            self.shap_feature_names,
            probability,
            self.shap_base_value,
        )
        contributions = payload["contributions"]
        assert isinstance(contributions, dict)
        return probability, {str(k): float(v) for k, v in contributions.items()}


def _producer(table: str) -> str:
    """Name the CLI command that writes a given table.

    Parameters
    ----------
    table : str
        Logical table name.

    Returns
    -------
    str
        The command, for an actionable error message.
    """
    if table in {"risk_loci", "risk_gap", "drug_risk", "locus_risk_ci", "cohort_risk"}:
        return "mypgx simulate"
    if table == "priority_index":
        return "mypgx policy"
    return "mypgx etl"


def _load_tables(cfg: Config) -> dict[str, pd.DataFrame]:
    """Read every warehouse table the service can use.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    dict of str to pandas.DataFrame
        Required tables, plus whichever optional ones exist.

    Raises
    ------
    StateNotReadyError
        When a required table is absent, naming ``mypgx etl``.
    """
    from mypgx.etl.build_warehouse import read_table

    tables: dict[str, pd.DataFrame] = {}
    for name in _REQUIRED_TABLES:
        try:
            tables[name] = read_table(cfg, name)
        except FileNotFoundError as exc:
            raise StateNotReadyError(
                f"Required warehouse table {name!r} is missing. Run 'mypgx etl' "
                "before starting the API."
            ) from exc
    for name in _OPTIONAL_TABLES:
        try:
            tables[name] = read_table(cfg, name)
        except FileNotFoundError:
            logger.warning(
                "Optional table %r absent; endpoints needing it will answer 503 "
                "naming '%s'.",
                name,
                _producer(name),
            )
    return tables


def _load_model(cfg: Config) -> tuple[Any, str | None, dict[str, Any]]:
    """Load the calibrated actionability model, if one has been trained.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Returns
    -------
    tuple
        ``(estimator, model_id, card)``; ``(None, None, {})`` when no artifact
        exists, which is a valid state rather than an error.
    """
    import json

    path = cfg.path("models") / "actionability_model.joblib"
    if not path.is_file():
        logger.warning(
            "No model at %s; /predict-drug will return null ML fields. Run "
            "'mypgx train' to populate them.",
            path,
        )
        return None, None, {}

    import joblib

    estimator = joblib.load(path)
    card: dict[str, Any] = {}
    card_path = path.parent / "model_card.json"
    if card_path.is_file():
        card = json.loads(card_path.read_text(encoding="utf-8"))
    name = str(card.get("model_name", type(estimator).__name__))
    calibration = str(card.get("calibration_method", "none"))
    model_id = f"{name}+{calibration}@{str(card.get('config_hash', cfg.hash))[:12]}"
    return estimator, model_id, card


def build_state(cfg: Config | None = None) -> ServiceState:
    """Load everything the API serves.

    Parameters
    ----------
    cfg : Config, optional
        Active configuration. Loaded from ``config.yaml`` when omitted.

    Returns
    -------
    ServiceState
        The immutable service state.

    Raises
    ------
    StateNotReadyError
        When the warehouse itself is missing.

    Notes
    -----
    Called once, from the lifespan context manager. The global seed is set here
    so that anything downstream which still consults a library's global
    generator — SHAP's sampling plots, for instance — is seeded rather than
    left to the interpreter's start time.
    """
    import time

    started = time.perf_counter()
    configuration = cfg if cfg is not None else load_config()
    set_global_seed(configuration.seed)
    tables = _load_tables(configuration)

    cohorts: dict[str, CohortSimulationResult] = {}
    if "risk_loci" in tables:
        from mypgx.simulation.monte_carlo import simulate_all_cohorts

        cohorts = simulate_all_cohorts(configuration, tables["risk_loci"])

    shares: dict[str, float] = {}
    shares_source = ""
    try:
        from mypgx.policy.priority_index import resolve_population_shares

        shares, shares_source = resolve_population_shares(
            configuration, tables.get("population_shares")
        )
    except Exception as exc:
        logger.warning(
            "No population shares resolved (%s); the 'national' cohort will answer "
            "503 rather than assuming equal shares.",
            exc,
        )

    model, model_id, card = _load_model(configuration)
    feature_matrix: pd.DataFrame | None = None
    feature_meta: pd.DataFrame | None = None
    predictions: np.ndarray | None = None
    shap_values: np.ndarray | None = None
    shap_names: list[str] = []
    shap_base = 0.0

    if model is not None:
        from mypgx.modeling.explain import compute_shap
        from mypgx.modeling.features import build_feature_matrix
        from mypgx.modeling.labels import build_actionability_label
        from mypgx.modeling.train import load_training_frames

        frames = load_training_frames(configuration)
        labelled = build_actionability_label(frames["gene_drug_annotations"], configuration)
        feature_matrix, _, feature_meta = build_feature_matrix(
            labelled,
            frames["allele_frequencies"],
            configuration,
            definitions=frames["cpic_allele_definitions"],
            vocabulary=frames["drug_vocabulary"],
            shares=frames["population_shares"],
            cpic_pairs=frames["cpic_pairs"],
        )
        predictions = model.predict_proba(feature_matrix)[:, 1]
        try:
            shap_values, shap_names, shap_base = compute_shap(
                model, feature_matrix, rng(configuration.seed)
            )
        except Exception as exc:
            logger.warning(
                "SHAP explainer unavailable (%s); /predict-drug will return the ML "
                "probability without contributions.",
                exc,
            )

    state = ServiceState(
        cfg=configuration,
        tables=tables,
        cohorts=cohorts,
        shares=shares,
        shares_source=shares_source,
        model=model,
        model_id=model_id,
        model_card=card,
        feature_matrix=feature_matrix,
        feature_meta=feature_meta,
        predictions=predictions,
        shap_values=shap_values,
        shap_feature_names=shap_names,
        shap_base_value=shap_base,
    )
    logger.info(
        "Service state ready in %d ms: %d tables, %d cohorts, model=%s, mode=%s",
        int((time.perf_counter() - started) * 1000),
        len(tables),
        len(cohorts),
        model_id or "none",
        configuration.data_mode,
    )
    return state
