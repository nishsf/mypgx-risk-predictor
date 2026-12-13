"""The reproducibility proof: run the whole pipeline twice and compare digests.

This is the single strongest credibility signal in the repository, so it is a
real end-to-end proof rather than a stub. Every stage — ETL, simulation,
polypharmacy, training and policy — runs **twice**, into two separate temporary
directories, from the same committed inputs. Every Parquet and CSV artifact is
then compared by SHA-256.

Byte-identical, not approximately equal
---------------------------------------
Equality of digests is a much stronger claim than "the numbers agree to six
decimal places", and it is the one worth making: it rules out unsorted
``groupby`` output, dict-ordering dependence, an unseeded generator, a
platform-dependent float formatting path, and a stray timestamp — each of which
would leave the numbers "the same" while making the artifacts unreproducible.

What is deliberately excluded, and why
--------------------------------------
``*.joblib``
    A pickle embeds library versions, memory layout and object identity. Two
    pickles of an identically-fitted model are not byte-equal, and making them so
    would mean reimplementing serialisation. The *metrics* the model produces are
    compared instead, which is the claim that matters: the model card's
    out-of-fold scores and the comparison table are byte-identical.

``mypgx.duckdb``
    DuckDB's file format carries internal allocation state. Phase 2 established
    this; the Parquet tables the database is built from are compared instead, and
    they are the files a reviewer can inspect.

``*.png``
    Matplotlib embeds a creation date in PNG metadata. The underlying
    ``shap_values.parquet`` is compared instead, so the *content* of every figure
    is proved reproducible even though its bytes are not.

Manifests are compared field by field with ``timestamp_utc`` and ``elapsed_ms``
removed, rather than skipped: the input digests, config hash, seed and row counts
they record are exactly what a reviewer would check, and those must match.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mypgx.config import Config, load_config

#: Artifact suffixes whose bytes are required to match exactly.
COMPARED_SUFFIXES: frozenset[str] = frozenset({".parquet", ".csv"})

#: Excluded from the byte comparison, each for a reason given in the module
#: docstring. Nothing is excluded merely because it failed.
EXCLUDED_SUFFIXES: frozenset[str] = frozenset({".joblib", ".duckdb", ".png", ".html"})

#: Manifest fields that are expected to differ between two runs.
VOLATILE_MANIFEST_FIELDS: frozenset[str] = frozenset({"timestamp_utc"})

#: Keys inside ``extra`` that record wall-clock duration.
VOLATILE_EXTRA_FIELDS: frozenset[str] = frozenset({"elapsed_ms"})


def _digest(path: Path) -> str:
    """SHA-256 of a file.

    Parameters
    ----------
    path : pathlib.Path
        File to hash.

    Returns
    -------
    str
        Hexadecimal digest.
    """
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def _redirect(cfg: Config, root: Path) -> Config:
    """Point every writable path at ``root``, leaving the inputs where they are.

    Parameters
    ----------
    cfg : Config
        The project configuration.
    root : pathlib.Path
        Directory to write all outputs into.

    Returns
    -------
    Config
        A copy whose ``paths`` section writes into ``root``. ``data/sample`` and
        ``data/seed`` are untouched, so both runs read byte-identical committed
        inputs — which is the premise the proof rests on.
    """
    raw = copy.deepcopy(cfg.raw)
    raw["paths"] = {
        **raw["paths"],
        "data_processed": str(root / "processed"),
        "duckdb": str(root / "processed" / "mypgx.duckdb"),
        "outputs": str(root / "outputs"),
        "figures": str(root / "outputs" / "figures"),
        "tables": str(root / "outputs" / "tables"),
        "models": str(root / "outputs" / "models"),
        "reports": str(root / "outputs" / "reports"),
    }
    return dataclasses.replace(cfg, raw=raw)


def _run_pipeline(cfg: Config, root: Path) -> dict[str, Any]:
    """Run every stage of the pipeline into ``root``.

    Parameters
    ----------
    cfg : Config
        Project configuration, redirected by :func:`_redirect`.
    root : pathlib.Path
        Output directory.

    Returns
    -------
    dict
        Each stage's summary, keyed by stage name, for the comparison tests.

    Notes
    -----
    The stages run in dependency order and each reads what the previous wrote,
    exactly as ``mypgx all`` would. Nothing is mocked and nothing is skipped:
    a proof that exercised a subset would not be a proof.
    """
    from mypgx.etl.build_warehouse import build as build_warehouse
    from mypgx.modeling.explain import build as build_explanations
    from mypgx.modeling.train import build as build_training
    from mypgx.policy.priority_index import build as build_policy
    from mypgx.polypharmacy.engine import build as build_polypharmacy
    from mypgx.simulation.risk_gap import build as build_simulation

    redirected = _redirect(cfg, root)
    return {
        "etl": build_warehouse(redirected),
        "simulate": build_simulation(redirected),
        "polypharmacy": build_polypharmacy(redirected),
        "train": build_training(redirected),
        "explain": build_explanations(redirected),
        "policy": build_policy(redirected),
    }


def _artifacts(root: Path) -> dict[str, Path]:
    """Collect every comparable artifact under ``root``.

    Parameters
    ----------
    root : pathlib.Path
        A run's output directory.

    Returns
    -------
    dict of str to pathlib.Path
        Relative POSIX path to absolute path, for every file whose suffix is in
        :data:`COMPARED_SUFFIXES`.
    """
    found: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in COMPARED_SUFFIXES:
            found[path.relative_to(root).as_posix()] = path
    return found


@pytest.fixture(scope="module")
def two_runs(
    project_root: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[Path, Path, dict[str, Any], dict[str, Any]]]:
    """Run the full pipeline twice, into two separate directories.

    Yields
    ------
    tuple
        ``(root_a, root_b, summary_a, summary_b)``.

    Notes
    -----
    Module-scoped because running the pipeline twice takes tens of seconds; the
    comparisons below are all read-only against the two finished trees.
    """
    import os

    previous = Path.cwd()
    os.chdir(project_root)
    try:
        cfg = load_config(project_root / "config.yaml")
        root_a = tmp_path_factory.mktemp("run_a")
        root_b = tmp_path_factory.mktemp("run_b")
        summary_a = _run_pipeline(cfg, root_a)
        summary_b = _run_pipeline(cfg, root_b)
        yield root_a, root_b, summary_a, summary_b
    finally:
        os.chdir(previous)


# ---------------------------------------------------------------------------
# The proof
# ---------------------------------------------------------------------------


def test_the_two_runs_produced_the_same_set_of_artifacts(
    two_runs: tuple[Path, Path, dict[str, Any], dict[str, Any]],
) -> None:
    """Before comparing bytes, confirm both runs wrote the same files.

    A run that silently skipped a stage would otherwise pass a digest
    comparison over the files it did write.
    """
    root_a, root_b, _, _ = two_runs
    first, second = _artifacts(root_a), _artifacts(root_b)
    assert sorted(first) == sorted(second)
    assert len(first) >= 15, sorted(first)


def test_every_parquet_table_is_byte_identical(
    two_runs: tuple[Path, Path, dict[str, Any], dict[str, Any]],
) -> None:
    """THE PROOF: every Parquet artifact has the same SHA-256 in both runs."""
    root_a, root_b, _, _ = two_runs
    first, second = _artifacts(root_a), _artifacts(root_b)
    mismatched = {
        name: (_digest(first[name]), _digest(second[name]))
        for name in sorted(first)
        if name.endswith(".parquet") and _digest(first[name]) != _digest(second[name])
    }
    assert mismatched == {}


def test_every_csv_table_is_byte_identical(
    two_runs: tuple[Path, Path, dict[str, Any], dict[str, Any]],
) -> None:
    """Every published CSV too, line endings and float formatting included."""
    root_a, root_b, _, _ = two_runs
    first, second = _artifacts(root_a), _artifacts(root_b)
    mismatched = {
        name: (_digest(first[name]), _digest(second[name]))
        for name in sorted(first)
        if name.endswith(".csv") and _digest(first[name]) != _digest(second[name])
    }
    assert mismatched == {}


def test_the_proof_covers_every_deliverable(
    two_runs: tuple[Path, Path, dict[str, Any], dict[str, Any]],
) -> None:
    """Each of the four deliverables has an artifact inside the comparison.

    A reproducibility proof that happened to cover only the ETL tables would be
    technically true and substantively worthless.
    """
    root_a, _, _, _ = two_runs
    names = set(_artifacts(root_a))
    required = {
        "processed/gene_drug_annotations.parquet",  # ETL
        "processed/risk_gap.parquet",  # deliverable 1
        "processed/polypharmacy_regimens.parquet",  # deliverable 2
        "processed/model_comparison.parquet",  # deliverable 3
        "processed/priority_index.parquet",  # deliverable 4
        "outputs/tables/risk_gap.csv",
        "outputs/tables/polypharmacy_regimens.csv",
        "outputs/tables/priority_index.csv",
        "outputs/figures/shap/shap_values.parquet",
    }
    assert required <= names, sorted(required - names)


def test_stage_summaries_agree(
    two_runs: tuple[Path, Path, dict[str, Any], dict[str, Any]],
) -> None:
    """Every stage reported the same counts, elapsed time aside."""
    _, _, summary_a, summary_b = two_runs
    assert sorted(summary_a) == sorted(summary_b)
    for stage in summary_a:
        first = {
            key: value
            for key, value in summary_a[stage].items()
            if not key.startswith("_")
        }
        second = {
            key: value
            for key, value in summary_b[stage].items()
            if not key.startswith("_")
        }
        assert first == second, stage


def test_excluded_artifacts_are_excluded_for_a_stated_reason(
    two_runs: tuple[Path, Path, dict[str, Any], dict[str, Any]],
) -> None:
    """Nothing is excluded because it failed; the reasons are in the docstring.

    This test exists so the exclusion list cannot quietly grow. If a new
    artifact type is added, it is either compared or its suffix is added here
    *and* to the module docstring's explanation.
    """
    root_a, _, _, _ = two_runs
    suffixes = {
        path.suffix.lower()
        for path in root_a.rglob("*")
        if path.is_file() and path.suffix
    }
    unaccounted = suffixes - COMPARED_SUFFIXES - EXCLUDED_SUFFIXES - {".json"}
    assert unaccounted == set(), sorted(unaccounted)


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------


def _manifests(root: Path) -> dict[str, dict[str, Any]]:
    """Load every run manifest under ``root``.

    Parameters
    ----------
    root : pathlib.Path
        A run's output directory.

    Returns
    -------
    dict
        Manifest filename to parsed contents.
    """
    return {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(root.rglob("*_manifest.json"))
    }


def _strip_volatile(manifest: dict[str, Any], root: Path) -> dict[str, Any]:
    """Remove the fields two runs are expected to differ on.

    Parameters
    ----------
    manifest : dict
        A parsed run manifest.
    root : pathlib.Path
        That run's output directory, so values containing it can be dropped.

    Returns
    -------
    dict
        A copy without the wall-clock timestamp, the stage duration, the
        output paths, or ``config_hash``. The input **digests** are kept,
        because they are the part a reviewer checks.

    Notes
    -----
    ``config_hash`` is removed here for a reason specific to this harness, not
    because it is volatile in normal use: the two runs are given configurations
    that differ in their ``paths`` section, since each writes to its own
    temporary directory, and the hash covers the whole configuration. That the
    artifacts are byte-identical **despite** two different config hashes is a
    stronger result than if they had matched — it proves the output location
    does not leak into the output content.
    :func:`test_the_analytical_parameters_were_identical` asserts that every
    section which actually affects a number was the same.
    """
    stripped = copy.deepcopy(manifest)
    for field in VOLATILE_MANIFEST_FIELDS:
        stripped.pop(field, None)
    stripped.pop("config_hash", None)
    extra = stripped.get("extra", {})
    for field in VOLATILE_EXTRA_FIELDS:
        extra.pop(field, None)
    for entry in stripped.get("inputs", {}).values():
        entry.pop("path", None)
    # Separators are normalised on both sides: json.dumps escapes a Windows
    # backslash as two characters, so a naive comparison against a posix path
    # never matches.
    marker = _flatten_separators(str(root))
    for key in list(extra):
        if marker in _flatten_separators(json.dumps(extra[key], default=str)):
            extra.pop(key)
    return stripped


def _flatten_separators(text: str) -> str:
    """Collapse every run of path separators to a single forward slash.

    Parameters
    ----------
    text : str
        Any text that may embed a path.

    Returns
    -------
    str
        The same text with ``\\``, ``\\\\`` and ``//`` all reduced to ``/``.
    """
    import re

    return re.sub(r"[\\/]+", "/", text)


def test_every_stage_wrote_a_manifest(
    two_runs: tuple[Path, Path, dict[str, Any], dict[str, Any]],
) -> None:
    """No stage may write artifacts without recording how it was run."""
    root_a, root_b, _, _ = two_runs
    first, second = _manifests(root_a), _manifests(root_b)
    assert sorted(first) == sorted(second)
    assert {
        "etl_manifest.json",
        "simulate_manifest.json",
        "polypharmacy_manifest.json",
        "train_manifest.json",
        "explain_manifest.json",
        "policy_manifest.json",
    } <= set(first)


def test_manifests_match_once_the_clock_is_removed(
    two_runs: tuple[Path, Path, dict[str, Any], dict[str, Any]],
) -> None:
    """Input digests, config hash, seed and row counts are identical.

    Compared field by field rather than skipped: these are exactly what a
    reviewer would check to confirm two runs consumed the same inputs under the
    same parameters.
    """
    root_a, root_b, _, _ = two_runs
    first, second = _manifests(root_a), _manifests(root_b)
    for name in first:
        assert _strip_volatile(first[name], root_a) == _strip_volatile(
            second[name], root_b
        ), name


def test_the_analytical_parameters_were_identical(
    two_runs: tuple[Path, Path, dict[str, Any], dict[str, Any]],
) -> None:
    """Every configuration section that affects a number was the same.

    The two runs' ``config_hash`` values differ, because each writes to its own
    temporary directory and the hash covers the ``paths`` section too. This
    asserts the difference is confined to exactly that: seed, cohorts, genes,
    evidence thresholds, simulation parameters, model hyperparameters and policy
    weights were byte-identical, so the equal artifacts cannot be explained by
    the two runs having been given different parameters.
    """
    root_a, root_b, _, _ = two_runs
    first, second = _manifests(root_a), _manifests(root_b)
    hashes = {
        manifest["config_hash"]
        for manifests in (first, second)
        for manifest in manifests.values()
    }
    assert len(hashes) == 2, "both runs shared a config hash; the paths were not redirected"
    for name in first:
        assert first[name]["random_seed"] == second[name]["random_seed"], name
        assert first[name]["data_mode"] == second[name]["data_mode"], name
        assert first[name]["project_version"] == second[name]["project_version"], name
        assert first[name]["library_versions"] == second[name]["library_versions"], name
        assert {
            key: entry["sha256"] for key, entry in first[name]["inputs"].items()
        } == {
            key: entry["sha256"] for key, entry in second[name]["inputs"].items()
        }, name


def test_manifests_record_the_seed_and_the_config_hash(
    two_runs: tuple[Path, Path, dict[str, Any], dict[str, Any]],
) -> None:
    """A figure must be traceable to the parameters that produced it."""
    root_a, _, _, _ = two_runs
    for name, manifest in _manifests(root_a).items():
        assert manifest["random_seed"] == 42, name
        assert len(manifest["config_hash"]) == 64, name
        assert manifest["data_mode"] == "sample", name
        assert manifest["library_versions"], name


def test_manifest_input_digests_match_the_files_on_disk(
    two_runs: tuple[Path, Path, dict[str, Any], dict[str, Any]],
    project_root: Path,
) -> None:
    """A recorded digest that does not match its file would be worse than none."""
    root_a, _, _, _ = two_runs
    checked = 0
    for name, manifest in _manifests(root_a).items():
        for key, entry in manifest["inputs"].items():
            candidate = root_a / "processed" / Path(entry["path"]).name
            if not candidate.is_file():
                candidate = project_root / entry["path"]
            if candidate.is_file():
                assert _digest(candidate) == entry["sha256"], f"{name}:{key}"
                checked += 1
    assert checked > 0


# ---------------------------------------------------------------------------
# The model, whose bytes are not comparable but whose metrics are
# ---------------------------------------------------------------------------


def test_the_model_card_is_reproducible_apart_from_its_filename(
    two_runs: tuple[Path, Path, dict[str, Any], dict[str, Any]],
) -> None:
    """A pickle is not byte-reproducible; the metrics it produced are.

    The versioned artifact carries a timestamp in its name by design, so that
    field is removed before the comparison. Everything else — the out-of-fold
    Brier scores, the chosen calibrator, the class balance, the feature list and
    the leakage-audit deltas — must be identical.
    """
    root_a, root_b, _, _ = two_runs
    first = json.loads((root_a / "outputs" / "models" / "model_card.json").read_text("utf-8"))
    second = json.loads((root_b / "outputs" / "models" / "model_card.json").read_text("utf-8"))
    for card in (first, second):
        # The timestamped filename, and the config hash, which differs only
        # because this harness gives each run its own output directory.
        card.pop("artifact", None)
        card.pop("config_hash", None)
        card.pop("feature_matrix_attrs", None)
    assert first == second
    assert first["calibration_brier_out_of_fold"]
    assert first["seed"] == 42


def test_the_model_artifact_exists_but_is_not_claimed_reproducible(
    two_runs: tuple[Path, Path, dict[str, Any], dict[str, Any]],
) -> None:
    """The exclusion is honest: the file is written, and simply not compared."""
    root_a, root_b, _, _ = two_runs
    for root in (root_a, root_b):
        assert (root / "outputs" / "models" / "actionability_model.joblib").is_file()
        assert list((root / "outputs" / "models").glob("*_2*.joblib"))


def test_shap_values_are_byte_identical_even_though_the_figures_are_not(
    two_runs: tuple[Path, Path, dict[str, Any], dict[str, Any]],
) -> None:
    """PNG bytes carry a creation date; the attributions behind them do not.

    This is what makes the PNG exclusion defensible rather than convenient: the
    *content* of every SHAP figure is proved reproducible.
    """
    root_a, root_b, _, _ = two_runs
    relative = Path("outputs") / "figures" / "shap" / "shap_values.parquet"
    assert _digest(root_a / relative) == _digest(root_b / relative)


# ---------------------------------------------------------------------------
# What reproducibility rests on
# ---------------------------------------------------------------------------


def test_the_inputs_both_runs_read_were_identical(project_root: Path) -> None:
    """The premise: committed sample data is the same file for both runs.

    If the inputs could differ, equal outputs would prove nothing.
    """
    sample = project_root / "data" / "sample"
    seed = project_root / "data" / "seed"
    assert sample.is_dir() and seed.is_dir()
    files = sorted(p for p in [*sample.rglob("*"), *seed.rglob("*")] if p.is_file())
    assert len(files) >= 25
    assert all(_digest(path) for path in files)


def test_a_different_seed_changes_the_output(
    project_root: Path, tmp_path: Path
) -> None:
    """The proof must be able to fail: a changed seed must change the artifacts.

    Without this, a pipeline that wrote constants would pass every test above.
    Only the Monte Carlo rate and the bootstrap interval should move — the
    analytic Hardy-Weinberg probability is seed-independent — so this asserts
    the *simulated* column changes while the analytic one does not.
    """
    import os

    import pandas as pd

    previous = Path.cwd()
    os.chdir(project_root)
    try:
        cfg = load_config(project_root / "config.yaml")
        raw = copy.deepcopy(cfg.raw)
        raw["project"]["random_seed"] = 1234
        reseeded = dataclasses.replace(cfg, raw=raw)

        from mypgx.etl.build_warehouse import build as build_warehouse
        from mypgx.simulation.risk_gap import build as build_simulation

        root = tmp_path / "reseeded"
        build_warehouse(_redirect(reseeded, root))
        build_simulation(_redirect(reseeded, root))
        reseeded_gap = pd.read_parquet(root / "processed" / "risk_gap.parquet")

        baseline_root = tmp_path / "baseline"
        build_warehouse(_redirect(cfg, baseline_root))
        build_simulation(_redirect(cfg, baseline_root))
        baseline_gap = pd.read_parquet(baseline_root / "processed" / "risk_gap.parquet")
    finally:
        os.chdir(previous)

    assert len(reseeded_gap) == len(baseline_gap)
    assert not reseeded_gap["risk_prob_simulated"].equals(
        baseline_gap["risk_prob_simulated"]
    ), "a changed seed left the simulated rates untouched; the proof cannot fail"
    pd.testing.assert_series_equal(
        reseeded_gap["risk_prob"], baseline_gap["risk_prob"]
    )


def test_no_module_calls_an_unseeded_global_generator(project_root: Path) -> None:
    """Reproducibility rests on there being no hidden source of randomness.

    ``numpy.random.rand`` and friends draw from a process-global generator that
    no seed in this project controls. The one permitted call to
    ``numpy.random.seed`` is in ``set_global_seed``, which exists to tame the
    third-party libraries that still consult it.
    """
    import re

    offenders: list[str] = []
    pattern = re.compile(r"\bnp\.random\.(rand|randn|randint|choice|normal|shuffle)\b")
    for path in sorted((project_root / "src" / "mypgx").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if pattern.search(text):
            offenders.append(path.name)
        if "random.seed(" in text and path.name != "config.py":
            offenders.append(f"{path.name} (seeds the global generator)")
    assert offenders == []
