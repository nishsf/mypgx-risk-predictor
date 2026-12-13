"""Tests for Phase 7: the FastAPI service.

Three of these matter more than the rest.

:func:`test_every_endpoint_returns_a_non_empty_disclaimer` walks every endpoint
and asserts the research disclaimer is present and byte-identical to
``docs/disclaimer.md``. :func:`test_identifier_fields_are_rejected` posts the
patient identifiers this service must never accept and requires a 422 naming
each. :func:`test_a_response_without_a_disclaimer_fails_closed` mounts a
deliberately non-compliant endpoint and asserts the middleware turns it into a
500 rather than letting it out — the build prompt asks for a check that "fails
loudly in tests", and failing closed in production too is strictly safer.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mypgx.api.dependencies import DrugNotFoundError, build_state
from mypgx.api.main import _missing_disclaimer_fields, create_app
from mypgx.config import Config, load_config

# Every GET endpoint, for the sweeps that must hold across all of them.
GET_ENDPOINTS: tuple[str, ...] = (
    "/health",
    "/disclaimer",
    "/meta/genes",
    "/meta/drugs",
    "/risk-gap",
    "/priority-index",
)

#: Fields a caller might try to send that describe a person. None is accepted.
IDENTIFIER_FIELDS: tuple[str, ...] = (
    "patient_id",
    "ic_number",
    "nric",
    "dob",
    "date_of_birth",
    "name",
    "genotype",
    "mrn",
)


@pytest.fixture(scope="module")
def project_config(project_root: Path) -> Config:
    """Configuration loaded once per module."""
    return load_config(project_root / "config.yaml")


@pytest.fixture(scope="module")
def client(project_root: Path) -> Iterator[TestClient]:
    """A TestClient over the real app, started once for the module.

    Startup loads the warehouse, simulates 400,000 synthetic patients and loads
    the model, so it is done once rather than per test.
    """
    import os

    previous = Path.cwd()
    os.chdir(project_root)
    try:
        with TestClient(create_app()) as test_client:
            yield test_client
    finally:
        os.chdir(previous)


# ---------------------------------------------------------------------------
# Health and metadata
# ---------------------------------------------------------------------------


def test_health_reports_sample_mode_on_a_fresh_clone(client: TestClient) -> None:
    """ACCEPTANCE: `curl /health | jq .data_mode` returns "sample"."""
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["data_mode"] == "sample"
    assert body["status"] == "ok"


def test_health_reports_what_is_actually_loaded(client: TestClient) -> None:
    """The seed, config hash, cohorts and row counts, so a reader can verify."""
    body = client.get("/health").json()
    assert body["seed"] == 42
    assert len(body["config_hash"]) == 64
    assert set(body["cohorts_simulated"]) >= {"malay", "chinese", "indian", "european"}
    assert body["warehouse_rows"]["gene_drug_annotations"] > 0


def test_health_names_the_model_or_says_there_is_none(client: TestClient) -> None:
    """A clone that has not run `mypgx train` is a valid state, reported as null."""
    model_id = client.get("/health").json()["model_id"]
    assert model_id is None or "@" in model_id


def test_meta_genes_lists_alleles_and_the_imputation_flag(client: TestClient) -> None:
    """`any_imputed` is the finding, not incidental metadata."""
    genes = client.get("/meta/genes").json()["genes"]
    assert genes
    by_gene = {entry["gene"]: entry for entry in genes}
    assert "CYP2C19" in by_gene
    assert by_gene["CYP2C19"]["alleles"]
    assert by_gene["CYP2C19"]["risk_model"] == "additive_intermediate"
    assert any(entry["any_imputed"] for entry in genes)


def test_meta_drugs_defaults_to_primary_evidence(client: TestClient) -> None:
    """The default view is the one the simulations use."""
    primary = client.get("/meta/drugs").json()["drugs"]
    everything = client.get("/meta/drugs", params={"primary_evidence_only": False}).json()[
        "drugs"
    ]
    assert len(primary) <= len(everything)
    assert any(entry["drug"] == "clopidogrel" for entry in primary)


def test_meta_drugs_reports_evidence_levels(client: TestClient) -> None:
    """Every drug names the levels behind it, prefixed by their publisher."""
    drugs = {entry["drug"]: entry for entry in client.get("/meta/drugs").json()["drugs"]}
    levels = drugs["clopidogrel"]["evidence_levels"]
    assert levels
    assert all(level.startswith(("PharmGKB ", "CPIC ")) for level in levels)


# ---------------------------------------------------------------------------
# The disclaimer, on every surface
# ---------------------------------------------------------------------------


def test_every_endpoint_returns_a_non_empty_disclaimer(
    client: TestClient, project_config: Config
) -> None:
    """ACCEPTANCE: `disclaimer` is non-empty in every endpoint's response.

    And not merely non-empty: byte-identical to ``docs/disclaimer.md``, so the
    text cannot drift between the README, the API and the app.
    """
    expected = project_config.disclaimer
    assert expected.strip()

    for path in GET_ENDPOINTS:
        body = client.get(path).json()
        assert body["disclaimer"] == expected, path
        assert body["data_mode"] == "sample", path

    predict = client.post(
        "/predict-drug", json={"drug": "clopidogrel", "cohort": "malay"}
    ).json()
    assert predict["disclaimer"] == expected

    poly = client.post(
        "/polypharmacy", json={"drugs": ["clopidogrel", "omeprazole"], "cohort": "malay"}
    ).json()
    assert poly["disclaimer"] == expected


def test_disclaimer_endpoint_names_its_single_source(client: TestClient) -> None:
    """One file is the origin of this text, and the response says which."""
    body = client.get("/disclaimer").json()
    assert body["source"] == "docs/disclaimer.md"
    assert "never alter or discontinue prescribed medications" in body["disclaimer"]


def test_nested_per_drug_responses_carry_the_disclaimer(client: TestClient) -> None:
    """A nested response object is still a response object."""
    body = client.post(
        "/polypharmacy",
        json={"drugs": ["clopidogrel", "simvastatin"], "cohort": "malay"},
    ).json()
    assert body["per_drug"]
    for entry in body["per_drug"]:
        assert entry["disclaimer"].strip()
        assert entry["data_mode"] == "sample"


def test_missing_disclaimer_fields_detects_both_required_fields() -> None:
    """The middleware's predicate, unit-tested away from the stack."""
    assert _missing_disclaimer_fields(b'{"disclaimer": "x", "data_mode": "sample"}') == []
    assert _missing_disclaimer_fields(b'{"data_mode": "sample"}') == ["disclaimer"]
    assert _missing_disclaimer_fields(b'{"disclaimer": "x"}') == ["data_mode"]
    assert _missing_disclaimer_fields(b'{"disclaimer": "  ", "data_mode": "s"}') == [
        "disclaimer"
    ]
    assert _missing_disclaimer_fields(b"[1, 2]") == []


def test_a_response_without_a_disclaimer_fails_closed(project_root: Path) -> None:
    """A non-compliant endpoint becomes a 500 instead of reaching the caller.

    This is the check the build prompt asks to "fail loudly in tests". It fails
    loudly in production too: serving a clinical-looking probability with its
    qualification stripped off is worse than serving an error.
    """
    import os

    previous = Path.cwd()
    os.chdir(project_root)
    try:
        application = create_app()

        @application.get("/_noncompliant")
        def _noncompliant() -> dict[str, float]:
            return {"population_risk": 0.42}

        with TestClient(application) as offender:
            response = offender.get("/_noncompliant")
        assert response.status_code == 500
        assert "disclaimer" in response.json()["detail"]
    finally:
        os.chdir(previous)


def test_openapi_is_exempt_from_the_disclaimer_check(client: TestClient) -> None:
    """A machine schema is not an analytical result."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert "disclaimer" not in response.json()


# ---------------------------------------------------------------------------
# The privacy boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", IDENTIFIER_FIELDS)
def test_identifier_fields_are_rejected(client: TestClient, field: str) -> None:
    """ACCEPTANCE: an extra field is a 422, naming it, not a silently ignored key.

    Silently ignoring it is the failure that matters: a client that sent an IC
    number and got a 200 would reasonably conclude this service accepts
    identifiers. It does not, and says so with a status code.
    """
    response = client.post(
        "/predict-drug",
        json={"drug": "clopidogrel", "cohort": "malay", field: "whatever"},
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any(entry["type"] == "extra_forbidden" for entry in detail)
    assert any(field in entry["loc"] for entry in detail)


def test_polypharmacy_also_forbids_extra_fields(client: TestClient) -> None:
    """Every request model is strict, not just the first one."""
    response = client.post(
        "/polypharmacy",
        json={"drugs": ["clopidogrel"], "cohort": "malay", "patient_id": "A1"},
    )
    assert response.status_code == 422
    assert any(
        entry["type"] == "extra_forbidden" for entry in response.json()["detail"]
    )


def test_no_request_schema_declares_an_identifier_field(client: TestClient) -> None:
    """The contract itself contains no patient field, not merely a rejected one."""
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    requests = {
        name: schema
        for name, schema in schemas.items()
        if name.endswith("Request")
    }
    assert requests
    for name, schema in requests.items():
        properties = set(schema.get("properties", {}))
        assert not properties & set(IDENTIFIER_FIELDS), name
        assert schema.get("additionalProperties") is False, name


def test_request_bodies_are_not_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    """The access log records method, path, status and duration — never a body."""
    import logging

    with caplog.at_level(logging.INFO, logger="mypgx.api"):
        client.post(
            "/predict-drug", json={"drug": "clopidogrel", "cohort": "malay"}
        )
    messages = [record.getMessage() for record in caplog.records]
    request_lines = [line for line in messages if line.startswith("request ")]
    assert request_lines
    for line in request_lines:
        assert "path=/predict-drug" in line or "path=" in line
        assert "clopidogrel" not in line
        assert "cohort" not in line


# ---------------------------------------------------------------------------
# /predict-drug
# ---------------------------------------------------------------------------


def test_predict_drug_returns_a_population_risk(client: TestClient) -> None:
    """ACCEPTANCE: a successful /predict-drug."""
    response = client.post(
        "/predict-drug", json={"drug": "clopidogrel", "cohort": "malay"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["drug"] == "clopidogrel"
    assert body["cohort"] == "malay"
    assert body["genes"] == ["CYP2C19"]
    assert 0.0 <= body["population_risk"]["value"] <= 1.0
    assert body["population_risk"]["method"] == "monte_carlo_hwe_bootstrap"


def test_predict_drug_interval_brackets_its_estimate(client: TestClient) -> None:
    """An interval that does not contain its estimate is a reporting bug."""
    for drug in ("clopidogrel", "warfarin", "simvastatin"):
        body = client.post(
            "/predict-drug", json={"drug": drug, "cohort": "malay"}
        ).json()
        risk = body["population_risk"]
        assert risk["ci_low"] <= risk["value"] <= risk["ci_high"], drug


def test_predict_drug_reports_the_gap_against_europe(client: TestClient) -> None:
    """The comparison is the deliverable, so both measures are returned."""
    body = client.post(
        "/predict-drug", json={"drug": "clopidogrel", "cohort": "malay"}
    ).json()
    expected = body["population_risk"]["value"] - body["european_reference"]["value"]
    assert body["absolute_gap"] == pytest.approx(expected)
    assert body["risk_ratio"] == pytest.approx(
        body["population_risk"]["value"] / body["european_reference"]["value"]
    )


def test_predict_drug_carries_provenance_for_every_frequency(
    client: TestClient,
) -> None:
    """A number without its source is not publishable."""
    body = client.post(
        "/predict-drug", json={"drug": "clopidogrel", "cohort": "malay"}
    ).json()
    assert body["provenance"]
    for record in body["provenance"]:
        assert record["source"]
        assert record["gene"] == "CYP2C19"
        assert 0.0 <= record["frequency"] <= 1.0
        assert isinstance(record["is_imputed"], bool)


def test_predict_drug_flags_synthetic_provenance_in_sample_mode(
    client: TestClient,
) -> None:
    """In sample mode every figure must be visibly labelled synthetic."""
    body = client.post(
        "/predict-drug", json={"drug": "clopidogrel", "cohort": "malay"}
    ).json()
    assert body["data_mode"] == "sample"
    assert all(record["source"] == "SYNTHETIC_SAMPLE" for record in body["provenance"])


def test_predict_drug_includes_the_ml_score_and_shap(client: TestClient) -> None:
    """The ML layer's probability comes with the contributions behind it.

    Both states are valid and both are asserted rather than skipped past: with no
    model trained the three ML fields must be null *together*, and with one
    loaded they must all be populated. A half-populated response — a probability
    with no model id, say — would be the real defect.
    """
    body = client.post(
        "/predict-drug",
        json={"drug": "clopidogrel", "cohort": "malay", "include_explanation": True},
    ).json()
    probability = body["ml_actionability_probability"]
    if probability is None:
        assert body["ml_model_id"] is None
        assert body["shap_contributions"] is None
        return
    assert 0.0 <= probability <= 1.0
    assert body["ml_model_id"]
    assert body["shap_contributions"]
    assert all(
        isinstance(value, float) for value in body["shap_contributions"].values()
    )


def test_shap_contributions_are_suppressible(client: TestClient) -> None:
    """A caller that does not want the explanation does not pay for it."""
    body = client.post(
        "/predict-drug",
        json={"drug": "clopidogrel", "cohort": "malay", "include_explanation": False},
    ).json()
    assert body["shap_contributions"] is None


def test_excluding_imputed_input_suppresses_rather_than_hides(
    client: TestClient,
) -> None:
    """Honest refusal beats a silently dropped row.

    Almost every Malaysian autosomal frequency is a continental proxy, so
    `include_imputed=false` returns very little — which is itself the finding
    the project exists to report.
    """
    body = client.post(
        "/predict-drug",
        json={"drug": "clopidogrel", "cohort": "malay", "include_imputed": False},
    ).json()
    assert body["population_risk"]["method"].startswith("suppressed_")
    assert body["population_risk"]["value"] == 0.0
    assert body["any_imputed_input"] is True


def test_a_drug_with_no_primary_evidence_pair_is_zero_not_an_error(
    client: TestClient,
) -> None:
    """Absence of evidence is a reportable answer with its own method string."""
    # codeine is in the drug vocabulary but has no CYP2D6 frequency in the
    # sample warehouse, so it resolves and then has no risk locus - exactly the
    # case this endpoint must report rather than refuse.
    response = client.post("/predict-drug", json={"drug": "codeine", "cohort": "malay"})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["population_risk"]["value"] == 0.0
    assert payload["population_risk"]["method"] == "no_primary_evidence_pair"
    assert payload["genes"] == []
    assert payload["disclaimer"].strip()


@pytest.mark.parametrize("cohort", ["malay", "chinese", "indian", "european", "national"])
def test_every_documented_cohort_answers(client: TestClient, cohort: str) -> None:
    """The Literal in the contract and the cohorts on disk must not drift apart."""
    response = client.post(
        "/predict-drug", json={"drug": "clopidogrel", "cohort": cohort}
    )
    assert response.status_code == 200, response.text
    assert response.json()["cohort"] == cohort


def test_national_risk_is_share_weighted_not_an_average(client: TestClient) -> None:
    """`national` is a census-weighted combination, and the method says so.

    It must also lie within the range of the three cohorts it combines: a
    weighted mean cannot fall outside the values it averages.
    """
    national = client.post(
        "/predict-drug", json={"drug": "clopidogrel", "cohort": "national"}
    ).json()
    assert national["population_risk"]["method"].startswith(
        "population_share_weighted("
    )
    parts = [
        client.post("/predict-drug", json={"drug": "clopidogrel", "cohort": cohort})
        .json()["population_risk"]["value"]
        for cohort in ("malay", "chinese", "indian")
    ]
    assert min(parts) <= national["population_risk"]["value"] <= max(parts)


def test_an_unknown_cohort_is_a_422(client: TestClient) -> None:
    """The cohort is a Literal, so an unknown one never reaches a handler."""
    response = client.post(
        "/predict-drug", json={"drug": "clopidogrel", "cohort": "martian"}
    )
    assert response.status_code == 422


def test_unknown_drug_is_404_with_suggestions(client: TestClient) -> None:
    """ACCEPTANCE: unknown drug returns 404 with the closest matches."""
    response = client.post(
        "/predict-drug", json={"drug": "klopidogrel", "cohort": "malay"}
    )
    assert response.status_code == 404
    body = response.json()
    assert body["drug"] == "klopidogrel"
    assert "clopidogrel" in body["suggestions"]
    assert "clopidogrel" in body["detail"]


def test_an_unrecognisable_drug_is_404_without_false_suggestions(
    client: TestClient,
) -> None:
    """No near match means no suggestion: a wrong guess is worse than none."""
    response = client.post(
        "/predict-drug", json={"drug": "zzzzqqqq", "cohort": "malay"}
    )
    assert response.status_code == 404
    assert response.json()["suggestions"] == []


def test_an_empty_drug_name_is_a_422(client: TestClient) -> None:
    """min_length=1 keeps an empty string out of the vocabulary lookup."""
    response = client.post("/predict-drug", json={"drug": "", "cohort": "malay"})
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# /polypharmacy
# ---------------------------------------------------------------------------


def test_polypharmacy_correction_is_positive_for_a_shared_locus(
    client: TestClient,
) -> None:
    """ACCEPTANCE: a shared-gene regimen whose correction is positive.

    Clopidogrel and omeprazole both read CYP2C19 — one gene, one locus — so the
    naive product double-counts the patients who carry a loss-of-function
    allele, and the corrected probability is strictly lower.
    """
    body = client.post(
        "/polypharmacy",
        json={"drugs": ["clopidogrel", "omeprazole"], "cohort": "malay"},
    ).json()
    assert body["correlation_correction"] > 0.0
    assert (
        body["probability_at_least_one"]["value"]
        < body["probability_naive_independent"]
    )
    assert body["shared_locus_groups"] == {
        "CYP2C19": ["clopidogrel", "omeprazole"]
    }
    assert "CYP2C19" in body["explanation"]


def test_a_shared_gene_at_different_alleles_gets_no_correction(
    client: TestClient,
) -> None:
    """Allopurinol and carbamazepine share HLA-B but act at different alleles.

    B*58:01 and B*15:02 are independent loci, so their risks genuinely do
    multiply. Claiming a correction here would be wrong, and the response keeps
    the two groupings separate so the distinction is visible to a caller.
    """
    body = client.post(
        "/polypharmacy",
        json={"drugs": ["allopurinol", "carbamazepine"], "cohort": "malay"},
    ).json()
    assert body["shared_gene_groups"].get("HLA-B") == ["allopurinol", "carbamazepine"]
    assert body["shared_locus_groups"] == {}
    assert abs(body["correlation_correction"]) < 0.01
    assert body["explanation"] == ""


def test_polypharmacy_lists_drugs_without_evidence(client: TestClient) -> None:
    """A drug with no pharmacogenomic pair is listed, never silently dropped."""
    response = client.post(
        "/polypharmacy",
        json={"drugs": ["clopidogrel", "codeine"], "cohort": "malay"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "codeine" in payload["drugs"]
    assert "codeine" in payload["drugs_without_evidence"]


def test_polypharmacy_is_monotone_in_regimen_size(client: TestClient) -> None:
    """Adding a drug cannot reduce the cumulative probability."""
    smaller = client.post(
        "/polypharmacy", json={"drugs": ["clopidogrel"], "cohort": "malay"}
    ).json()["probability_at_least_one"]["value"]
    larger = client.post(
        "/polypharmacy",
        json={"drugs": ["clopidogrel", "simvastatin"], "cohort": "malay"},
    ).json()["probability_at_least_one"]["value"]
    assert larger >= smaller - 1e-9


def test_duplicate_drugs_are_collapsed(client: TestClient) -> None:
    """One drug listed twice is one exposure, not two."""
    once = client.post(
        "/polypharmacy", json={"drugs": ["clopidogrel"], "cohort": "malay"}
    ).json()
    twice = client.post(
        "/polypharmacy", json={"drugs": ["clopidogrel", "clopidogrel"], "cohort": "malay"}
    ).json()
    assert twice["drugs"] == ["clopidogrel"]
    assert twice["probability_at_least_one"]["value"] == pytest.approx(
        once["probability_at_least_one"]["value"]
    )


def test_an_eleven_drug_regimen_is_a_422(client: TestClient) -> None:
    """max_length=10 is in the schema, so /docs shows the limit."""
    response = client.post(
        "/polypharmacy",
        json={"drugs": [f"drug{i}" for i in range(11)], "cohort": "malay"},
    )
    assert response.status_code == 422


def test_an_empty_regimen_is_a_422(client: TestClient) -> None:
    """A regimen of nothing has no cumulative risk to report."""
    response = client.post("/polypharmacy", json={"drugs": [], "cohort": "malay"})
    assert response.status_code == 422


def test_polypharmacy_per_drug_breakdown_is_suppressible(client: TestClient) -> None:
    """A caller wanting only the headline figure does not pay for the breakdown."""
    body = client.post(
        "/polypharmacy",
        json={
            "drugs": ["clopidogrel", "omeprazole"],
            "cohort": "malay",
            "include_per_drug": False,
        },
    ).json()
    assert body["per_drug"] == []


def test_national_polypharmacy_lies_within_the_cohort_range(
    client: TestClient,
) -> None:
    """Weighting three cohorts is exact by total probability, and bounded by them."""
    regimen = {"drugs": ["clopidogrel", "simvastatin"]}
    national = client.post(
        "/polypharmacy", json={**regimen, "cohort": "national"}
    ).json()["probability_at_least_one"]["value"]
    parts = [
        client.post("/polypharmacy", json={**regimen, "cohort": cohort}).json()[
            "probability_at_least_one"
        ]["value"]
        for cohort in ("malay", "chinese", "indian")
    ]
    assert min(parts) - 1e-9 <= national <= max(parts) + 1e-9


# ---------------------------------------------------------------------------
# /risk-gap and /priority-index
# ---------------------------------------------------------------------------


def test_risk_gap_is_filterable(client: TestClient) -> None:
    """Filters compose, and the response echoes what it filtered on."""
    body = client.get(
        "/risk-gap", params={"gene": "CYP2C19", "cohort": "malay"}
    ).json()
    assert body["n_rows"] > 0
    assert all(row["gene"] == "CYP2C19" for row in body["rows"])
    assert all(row["cohort"] == "malay" for row in body["rows"])
    assert body["filters"]["gene"] == "CYP2C19"


def test_risk_gap_reports_both_measures_of_the_disparity(client: TestClient) -> None:
    """The absolute gap and the ratio answer different questions."""
    rows = client.get("/risk-gap", params={"limit": 20}).json()["rows"]
    assert rows
    for row in rows:
        assert row["absolute_gap_pp"] == pytest.approx(row["absolute_gap"] * 100, abs=1e-6)
        assert row["ci_low"] <= row["risk_prob"] <= row["ci_high"]


def test_risk_gap_nulls_a_non_finite_ratio(client: TestClient) -> None:
    """JSON has no literal for infinity, and a sentinel would be a fabrication."""
    rows = client.get("/risk-gap", params={"limit": 1000}).json()["rows"]
    for row in rows:
        assert row["risk_ratio"] is None or row["risk_ratio"] >= 0.0


def test_risk_gap_respects_its_limit(client: TestClient) -> None:
    """A caller can bound the payload."""
    body = client.get("/risk-gap", params={"limit": 3}).json()
    assert body["n_rows"] <= 3


def test_priority_index_is_ranked_and_complete(client: TestClient) -> None:
    """Every row carries the three factors behind its score."""
    body = client.get("/priority-index", params={"top_n": 5}).json()
    rows = body["rows"]
    assert rows
    assert [row["rank"] for row in rows] == sorted(row["rank"] for row in rows)
    for row in rows:
        assert row["prevalence_source"]
        assert row["priority_index"] == pytest.approx(
            row["p_my"] * row["severity_weight"] * row["prevalence"], rel=1e-6
        )


def test_priority_index_says_the_weights_are_a_judgement(client: TestClient) -> None:
    """Said out loud in the payload, not only in the docs."""
    body = client.get("/priority-index").json()
    assert body["severity_weights_are_a_judgement"] is True


def test_priority_index_reports_the_unscored_pairs(client: TestClient) -> None:
    """Seven ranked pairs is not the whole picture, and the response says so."""
    body = client.get("/priority-index").json()
    assert body["n_unscored"] > 0


def test_priority_index_nulls_the_unsourced_patient_count(client: TestClient) -> None:
    """policy.adult_population is null, so the count is null rather than invented."""
    rows = client.get("/priority-index").json()["rows"]
    assert rows
    assert all(row["estimated_affected_patients"] is None for row in rows)


def test_priority_index_top_n_bounds_the_rows(client: TestClient) -> None:
    """top_n is honoured, and out-of-range values are a 422."""
    assert client.get("/priority-index", params={"top_n": 2}).json()["n_rows"] <= 2
    assert client.get("/priority-index", params={"top_n": 0}).status_code == 422


# ---------------------------------------------------------------------------
# Determinism and documentation
# ---------------------------------------------------------------------------


def test_two_identical_requests_return_identical_numbers(client: TestClient) -> None:
    """Loading at startup is a correctness requirement, not an optimisation.

    If a request re-simulated the cohort, two identical requests could disagree
    and the service would contradict the project's reproducibility guarantee at
    its most visible surface.
    """
    payload = {"drug": "warfarin", "cohort": "malay"}
    first = client.post("/predict-drug", json=payload).json()
    second = client.post("/predict-drug", json=payload).json()
    assert first == second


def test_openapi_documents_every_endpoint(client: TestClient) -> None:
    """ACCEPTANCE: /docs serves all endpoints documented."""
    schema = client.get("/openapi.json").json()
    paths = set(schema["paths"])
    assert {
        "/health",
        "/meta/genes",
        "/meta/drugs",
        "/predict-drug",
        "/polypharmacy",
        "/risk-gap",
        "/priority-index",
        "/disclaimer",
    } <= paths


def test_docs_page_is_served(client: TestClient) -> None:
    """`uvicorn mypgx.api.main:app` must serve a readable /docs."""
    response = client.get("/docs")
    assert response.status_code == 200
    assert "swagger" in response.text.lower()


def test_openapi_examples_are_present_and_usable(client: TestClient) -> None:
    """The documented example must actually work, not merely render."""
    schema = client.get("/openapi.json").json()
    request_schema = schema["components"]["schemas"]["PredictDrugRequest"]
    example = request_schema["properties"]["drug"]["examples"][0]
    response = client.post("/predict-drug", json={"drug": example, "cohort": "malay"})
    assert response.status_code == 200


def test_openapi_description_states_the_privacy_boundary(client: TestClient) -> None:
    """A reader of /docs learns the boundary without reading the source."""
    raw = client.get("/openapi.json").json()["info"]["description"]
    # The description is hard-wrapped for readability, so compare on the text
    # with its line breaks normalised rather than on the wrapped form.
    description = " ".join(raw.split())
    assert "never an individual genetic diagnosis" in description
    assert "Request bodies are never logged" in description


# ---------------------------------------------------------------------------
# Startup behaviour
# ---------------------------------------------------------------------------


def test_cors_allow_list_is_localhost_only_by_default(
    project_config: Config,
) -> None:
    """Nothing but localhost is permitted unless .env says otherwise."""
    origins = [str(origin) for origin in project_config.get("api.cors_origins")]
    assert origins
    assert all(
        origin.startswith(("http://localhost", "http://127.0.0.1")) for origin in origins
    )


def test_cors_origins_are_overridable_from_the_environment(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A comma-separated .env value becomes a list, not one nonsense origin."""
    monkeypatch.chdir(project_root)
    monkeypatch.setenv("MYPGX_CORS_ORIGINS", "http://localhost:9000,http://127.0.0.1:9001")
    reloaded = load_config()
    assert reloaded.get("api.cors_origins") == [
        "http://localhost:9000",
        "http://127.0.0.1:9001",
    ]


def test_state_loads_cohorts_and_tables_once(project_config: Config) -> None:
    """build_state is the single place anything expensive is read."""
    state = build_state(project_config)
    assert state.tables["gene_drug_annotations"] is not None
    assert len(state.cohorts) >= 4
    assert state.shares
    assert state.disclaimer == project_config.disclaimer


def test_state_refuses_an_unknown_drug_with_suggestions(
    project_config: Config,
) -> None:
    """The resolver raises the error the 404 handler renders."""
    state = build_state(project_config)
    with pytest.raises(DrugNotFoundError) as caught:
        state.resolve_drug("clopidogril")
    assert "clopidogrel" in caught.value.suggestions


def test_national_cohort_refuses_without_shares(project_config: Config) -> None:
    """Equal ethnic shares are never assumed, not even to keep an endpoint up."""
    from mypgx.api.dependencies import StateNotReadyError

    raw = copy.deepcopy(project_config.raw)
    state = build_state(dataclasses.replace(project_config, raw=raw))
    stripped = dataclasses.replace(state, shares={})
    with pytest.raises(StateNotReadyError, match=r"population shares"):
        stripped.drug_risk("clopidogrel", "national")
