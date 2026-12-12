"""Tests for configuration loading, path resolution and seed management."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from mypgx.config import (
    Config,
    ConfigError,
    config_hash,
    find_project_root,
    load_config,
    rng,
    set_global_seed,
)

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def test_load_config_returns_frozen_config(cfg: Config) -> None:
    """The config object is immutable, so no stage can mutate shared state."""
    assert isinstance(cfg, Config)
    with pytest.raises(AttributeError):
        cfg.root = Path("/elsewhere")  # type: ignore[misc]


def test_seed_is_42(cfg: Config) -> None:
    """The documented global seed is 42."""
    assert cfg.seed == 42


def test_input_dir_is_sample_in_sample_mode(cfg: Config) -> None:
    """A fresh clone runs on committed synthetic data, never on data/raw."""
    assert cfg.data_mode == "sample"
    assert cfg.input_dir == cfg.path("data_sample")
    assert cfg.input_dir.name == "sample"


def test_input_dir_switches_to_raw_in_real_mode(cfg: Config) -> None:
    """Flipping data_mode to 'real' is the only switch needed to use downloads."""
    real = Config(raw={**cfg.raw, "data_mode": "real"}, root=cfg.root)
    assert real.input_dir == cfg.path("data_raw")


def test_env_var_overrides_data_mode(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MYPGX_DATA_MODE overrides config.yaml without editing the file."""
    monkeypatch.chdir(project_root)
    monkeypatch.setenv("MYPGX_DATA_MODE", "real")
    assert load_config().data_mode == "real"


def test_invalid_data_mode_raises(cfg: Config) -> None:
    """An unrecognised data_mode is a hard error, not a silent fallback."""
    bad = Config(raw={**cfg.raw, "data_mode": "production"}, root=cfg.root)
    with pytest.raises(ConfigError, match="data_mode"):
        _ = bad.data_mode


def test_missing_file_raises(tmp_path: Path) -> None:
    """An absolute path to a non-existent config is reported clearly."""
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_non_mapping_config_raises(tmp_path: Path) -> None:
    """A YAML file that is not a mapping is rejected at load time."""
    target = tmp_path / "config.yaml"
    target.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(target)


def test_missing_required_section_raises(cfg: Config, tmp_path: Path) -> None:
    """Dropping a required top-level section fails loudly and names it."""
    trimmed = {k: v for k, v in cfg.raw.items() if k != "simulation"}
    target = tmp_path / "config.yaml"
    target.write_text(yaml.safe_dump(trimmed), encoding="utf-8")
    with pytest.raises(ConfigError, match="simulation"):
        load_config(target)


# ---------------------------------------------------------------------------
# Dotted-key lookup
# ---------------------------------------------------------------------------


def test_get_dotted_key(cfg: Config) -> None:
    """Dotted paths reach nested values."""
    assert cfg.get("simulation.n_bootstrap") == 1000
    assert cfg.get("simulation.n_patients_per_cohort") == 100_000
    assert cfg.get("modeling.primary_metric") == "pr_auc"


def test_missing_dotted_key_without_default_raises_keyerror(cfg: Config) -> None:
    """A typo'd config key must fail, never silently return None."""
    with pytest.raises(KeyError, match=r"simulation\.n_bootstraps"):
        cfg.get("simulation.n_bootstraps")


def test_missing_dotted_key_with_default_returns_default(cfg: Config) -> None:
    """An explicit default is honoured, including an explicit None."""
    assert cfg.get("simulation.does_not_exist", 7) == 7
    assert cfg.get("simulation.does_not_exist", None) is None


def test_get_traverses_only_mappings(cfg: Config) -> None:
    """Descending into a scalar is a missing key, not a crash."""
    with pytest.raises(KeyError):
        cfg.get("project.version.major")


def test_require_rejects_null_population_shares(cfg: Config) -> None:
    """Census shares are deliberately null until sourced; require() refuses them."""
    with pytest.raises(ConfigError, match=r"population_shares\.malay"):
        cfg.require("cohorts.population_shares.malay", source_hint="the DOSM census")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def test_path_resolves_absolute_and_creates_directory(cfg: Config) -> None:
    """Directory-valued path keys are created on demand."""
    figures = cfg.path("figures")
    assert figures.is_absolute()
    assert figures.is_dir()
    assert figures == (cfg.root / "outputs" / "figures").resolve()


def test_path_for_file_creates_parent_only(cfg: Config) -> None:
    """A file-valued key creates its parent, not a directory of its own name."""
    db = cfg.path("duckdb")
    assert db.name == "mypgx.duckdb"
    assert db.parent.is_dir()
    assert not db.is_dir()


def test_unknown_path_key_raises(cfg: Config) -> None:
    """Asking for a path key that is not configured is an error."""
    with pytest.raises(KeyError, match=r"paths\.nowhere"):
        cfg.path("nowhere")


def test_find_project_root_from_subdirectory(project_root: Path) -> None:
    """Commands work from any subdirectory of the repository."""
    assert find_project_root(project_root / "src" / "mypgx") == project_root
    assert (project_root / "config.yaml").is_file()


# ---------------------------------------------------------------------------
# Derived properties
# ---------------------------------------------------------------------------


def test_genes_and_cohorts(cfg: Config) -> None:
    """The five seed pharmacogenes and the four modelled cohorts are configured."""
    assert cfg.genes == ["CYP2C19", "CYP2C9", "VKORC1", "SLCO1B1", "HLA-B"]
    assert cfg.cohorts == ["malay", "chinese", "indian", "european"]


def test_every_gene_has_a_risk_model(cfg: Config) -> None:
    """No gene may fall back to a hard-coded default risk model."""
    models = cfg.gene_risk_models
    assert set(models) >= set(cfg.genes)
    assert models["HLA-B"] == "dominant_carrier"
    assert set(models.values()) <= {
        "recessive",
        "dominant_carrier",
        "additive_intermediate",
    }


def test_disclaimer_loads_from_single_source_file(cfg: Config) -> None:
    """The disclaimer is read from docs/disclaimer.md, never inlined."""
    text = cfg.disclaimer
    assert text.startswith("**Research Disclaimer:**")
    assert "do not constitute medical advice" in text
    assert text == (cfg.root / "docs" / "disclaimer.md").read_text(
        encoding="utf-8"
    ).strip()


# ---------------------------------------------------------------------------
# Config hashing
# ---------------------------------------------------------------------------


def test_config_hash_is_order_independent() -> None:
    """The hash depends on content, not on key insertion order."""
    a = {"x": 1, "y": {"b": 2, "a": 3}}
    b = {"y": {"a": 3, "b": 2}, "x": 1}
    assert config_hash(a) == config_hash(b)


def test_config_hash_changes_with_content(cfg: Config) -> None:
    """Changing any parameter changes the recorded hash."""
    other = Config(raw={**cfg.raw, "data_mode": "real"}, root=cfg.root)
    assert cfg.hash != other.hash
    assert len(cfg.hash) == 64


# ---------------------------------------------------------------------------
# Seeds and generators
# ---------------------------------------------------------------------------


def test_rng_is_deterministic() -> None:
    """Two generators with the same seed produce identical draws."""
    assert np.array_equal(rng(42).random(100), rng(42).random(100))


def test_rng_differs_across_seeds() -> None:
    """Different seeds produce different draws, so the seed actually matters."""
    assert not np.array_equal(rng(42).random(100), rng(43).random(100))


def test_rng_defaults_to_config_seed(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Calling rng() with no argument uses project.random_seed."""
    monkeypatch.chdir(cfg.root)
    assert np.array_equal(rng().random(10), rng(cfg.seed).random(10))


def test_rng_returns_a_generator() -> None:
    """The project uses the modern Generator API, not the legacy RandomState."""
    assert isinstance(rng(42), np.random.Generator)


@pytest.mark.parametrize("bad_seed", [-1, -42])
def test_negative_seed_rejected(bad_seed: int) -> None:
    """A negative seed is a programming error, not a silently accepted value."""
    with pytest.raises(ValueError, match="non-negative"):
        rng(bad_seed)
    with pytest.raises(ValueError, match="non-negative"):
        set_global_seed(bad_seed)


def test_set_global_seed_is_reproducible() -> None:
    """The legacy-global backstop is itself deterministic."""
    import random as stdlib_random

    set_global_seed(42)
    first = [stdlib_random.random() for _ in range(5)]
    set_global_seed(42)
    assert [stdlib_random.random() for _ in range(5)] == first
