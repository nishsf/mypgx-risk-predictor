"""Shared pytest fixtures.

Tests always run against the repository's own ``config.yaml`` in sample mode, so
no test depends on a manual download. Tests that genuinely need the real
downloads are marked ``real_data``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from mypgx.config import Config, find_project_root, load_config, rng


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Absolute path to the repository root."""
    return find_project_root(Path(__file__).parent)


@pytest.fixture
def cfg(project_root: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    """The project configuration, pinned to sample mode.

    Environment overrides are cleared first so a developer's local ``.env``
    cannot change what the tests assert.
    """
    for key in ("MYPGX_CONFIG", "MYPGX_DATA_MODE", "MYPGX_API_PORT", "MYPGX_APP_PORT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(project_root)
    return load_config()


@pytest.fixture
def seeded_rng() -> np.random.Generator:
    """A generator seeded with the project seed, 42."""
    return rng(42)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Remove every ``MYPGX_*`` environment variable for the duration of a test."""
    for key in list(os.environ):
        if key.startswith("MYPGX_"):
            monkeypatch.delenv(key, raising=False)
    yield
