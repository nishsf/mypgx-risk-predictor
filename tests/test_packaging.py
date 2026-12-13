"""Tests for Phase 10: the disclaimer chain, the docs, Docker and the README.

Four of the Phase 10 acceptance criteria are checkable without a container
runtime, and each is a test here rather than a claim in a commit message:

- the disclaimer is **byte-identical** across `docs/disclaimer.md`, the README,
  the API `/disclaimer` endpoint and the Streamlit component, and is *loaded*
  from the one file rather than copy-pasted;
- no file in the repository contains a credential, and `.env.example` holds
  placeholders only;
- every relative link and image in the README resolves to a file that exists, so
  the page renders on GitHub rather than showing broken images;
- the Dockerfile and compose file say what they claim: non-root, a healthcheck
  against a real endpoint, read-only mounts for the serving services.

The one criterion that cannot be checked here is `docker compose up`, which needs
a Docker daemon.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from mypgx.config import Config, load_config

#: Files whose text is scanned for the disclaimer and for credentials.
TEXT_SUFFIXES: frozenset[str] = frozenset(
    {".py", ".md", ".yml", ".yaml", ".toml", ".cfg", ".txt", ".ps1", ".json"}
)

#: Directories excluded from the repository-wide scans.
SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "htmlcov",
        "node_modules",
        "outputs",
        "data",
    }
)


def _repo_files(root: Path) -> list[Path]:
    """Every text file in the repository worth scanning.

    Parameters
    ----------
    root : pathlib.Path
        Repository root.

    Returns
    -------
    list of pathlib.Path
        Text files, excluding caches, the virtualenv and generated output.
    """
    found: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if SKIP_DIRS & set(path.relative_to(root).parts):
            continue
        if path.suffix.lower() in TEXT_SUFFIXES:
            found.append(path)
    return found


@pytest.fixture(scope="module")
def cfg_module(project_root: Path) -> Config:
    """Configuration loaded once per module."""
    return load_config(project_root / "config.yaml")


# ---------------------------------------------------------------------------
# The disclaimer chain
# ---------------------------------------------------------------------------


def test_the_disclaimer_file_is_the_single_source(project_root: Path) -> None:
    """One file holds the text; everything else reads it."""
    path = project_root / "docs" / "disclaimer.md"
    assert path.is_file()
    text = path.read_text(encoding="utf-8").strip()
    assert text.startswith("**Research Disclaimer:**")
    assert "never alter or discontinue prescribed medications" in text


def test_the_readme_carries_the_disclaimer_verbatim_at_the_top(
    project_root: Path, cfg_module: Config
) -> None:
    """ACCEPTANCE: the banner is at the very top, byte-identical.

    Compared character for character, not merely "contains the gist": a reworded
    disclaimer is a different disclaimer.
    """
    readme = (project_root / "README.md").read_text(encoding="utf-8")
    expected = cfg_module.disclaimer.strip()
    assert expected in readme

    head = readme.split("\n\n")[:3]
    assert any(expected in block for block in head), "not in the first blocks"
    assert readme.index(expected) < 400, "the banner is not at the very top"


def test_the_api_endpoint_returns_the_same_bytes(cfg_module: Config) -> None:
    """ACCEPTANCE: `/disclaimer` is the file's contents, not a copy of them."""
    import os

    from fastapi.testclient import TestClient

    from mypgx.api.main import create_app

    previous = Path.cwd()
    os.chdir(cfg_module.root)
    try:
        with TestClient(create_app()) as client:
            body = client.get("/disclaimer").json()
    finally:
        os.chdir(previous)

    assert body["disclaimer"] == cfg_module.disclaimer
    assert body["source"] == "docs/disclaimer.md"


def test_the_streamlit_component_reads_the_same_source(project_root: Path) -> None:
    """ACCEPTANCE: the app renders `cfg.disclaimer`, not a literal of its own.

    A hard-coded copy would pass a "the text appears" test and still drift the
    moment the source file changed, so this asserts the *mechanism*.
    """
    text = (project_root / "app" / "components" / "disclaimer.py").read_text("utf-8")
    assert "cfg.disclaimer" in text
    assert "Research Disclaimer:" not in text, "the component hard-codes the text"


def test_no_surface_hard_codes_the_disclaimer_text(project_root: Path) -> None:
    """Only the one file, and the documents that quote it, may contain the text.

    Source modules must read it through `Config.disclaimer`. A literal copy in
    code is how four surfaces drift apart.
    """
    # Split so this file does not match its own check.
    marker = "MyPGx Risk Predictor is an independent " + "bioinformatics"
    offenders = [
        path.relative_to(project_root).as_posix()
        for path in _repo_files(project_root)
        if path.suffix == ".py" and marker in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_every_document_that_quotes_it_quotes_it_exactly(
    project_root: Path, cfg_module: Config
) -> None:
    """A doc may repeat the disclaimer, but only verbatim."""
    expected = cfg_module.disclaimer.strip()
    marker = "Research Disclaimer:"
    for path in sorted((project_root / "docs").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if marker not in text:
            continue
        normalised = " ".join(text.split())
        assert " ".join(expected.split()) in normalised, path.name


# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------


def test_no_file_contains_a_credential(project_root: Path) -> None:
    """ACCEPTANCE: nothing in the repository looks like a secret.

    This project needs no API key of any kind — every input is downloaded by a
    human and read from disk — so any match is a mistake rather than a necessary
    evil.
    """
    patterns = [
        re.compile(r"(?i)\b(api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}"),
        re.compile(r"(?i)\bpassword\s*[:=]\s*['\"][^'\"]{4,}['\"]"),
        re.compile(r"AKIA[0-9A-Z]{16}"),  # AWS access key id
        re.compile(r"ghp_[0-9A-Za-z]{30,}"),  # GitHub personal access token
        re.compile(r"-----BEGIN (RSA|OPENSSH|EC|PGP) PRIVATE KEY-----"),
    ]
    offenders: list[str] = []
    for path in _repo_files(project_root):
        if path.name == "test_packaging.py":
            continue  # the patterns themselves live here
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in patterns:
            if pattern.search(text):
                offenders.append(f"{path.relative_to(project_root).as_posix()}: {pattern.pattern[:40]}")
    assert offenders == []


def test_env_example_holds_placeholders_only(project_root: Path) -> None:
    """ACCEPTANCE: `.env.example` is a template, and names no secret.

    Every value in it is a path, a port, a mode or a boolean. There is no
    credential to template, and the file says so.
    """
    path = project_root / ".env.example"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "requires no API keys" in text

    values = {
        line.split("=", 1)[0]: line.split("=", 1)[1].strip()
        for line in text.splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    }
    assert values
    assert all(key.startswith("MYPGX_") for key in values), sorted(values)
    for key in values:
        assert not any(
            token in key.lower() for token in ("key", "secret", "token", "password")
        ), key


def test_a_real_env_file_is_gitignored(project_root: Path) -> None:
    """The template is committed; the real thing must never be."""
    ignore = (project_root / ".gitignore").read_text(encoding="utf-8")
    assert "\n.env\n" in ignore or ignore.startswith(".env\n")
    assert ".env.example" not in ignore.replace(".env.local", "")


# ---------------------------------------------------------------------------
# README links
# ---------------------------------------------------------------------------


def _readme_targets(readme: str) -> list[str]:
    """Extract every relative link and image target from the README.

    Parameters
    ----------
    readme : str
        README contents.

    Returns
    -------
    list of str
        Targets that are repository-relative, with anchors and external URLs
        dropped.
    """
    targets: list[str] = []
    for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", readme):
        target = match.group(1).split(" ")[0]
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        targets.append(target.split("#")[0])
    return [t for t in targets if t]


def test_every_relative_readme_link_resolves(project_root: Path) -> None:
    """ACCEPTANCE: the README renders on GitHub with no broken links.

    GitHub resolves relative links against the repository, so a link to a
    gitignored path renders as a 404 for every reader but the author.
    """
    readme = (project_root / "README.md").read_text(encoding="utf-8")
    targets = _readme_targets(readme)
    assert len(targets) >= 10, targets
    missing = [t for t in targets if not (project_root / t).exists()]
    assert missing == []


def test_every_readme_figure_is_committed(project_root: Path) -> None:
    """A figure under `outputs/` is gitignored, so GitHub cannot render it.

    This is why `mypgx report` writes to `docs/figures/` as well: the README's
    images have to live somewhere a clone carries.
    """
    readme = (project_root / "README.md").read_text(encoding="utf-8")
    images = [
        match.group(1)
        for match in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", readme)
        if not match.group(1).startswith("http")
    ]
    assert images, "the README shows no figures"
    for image in images:
        assert image.startswith("docs/figures/"), image
        assert (project_root / image).is_file(), image
        assert (project_root / image).stat().st_size > 5000, image


def test_the_readme_covers_every_required_section(project_root: Path) -> None:
    """The structure the build prompt specifies, in order."""
    readme = (project_root / "README.md").read_text(encoding="utf-8")
    for heading in (
        "## 1. The problem",
        "## 2. The four deliverables",
        "## 3. Architecture",
        "## 4. Quickstart",
        "## 5. Repository map",
        "## 6. Methodology summary",
        "## 7. Using real data",
        "## 8. Results summary",
        "## 9. Reproducibility",
        "## 11. Limitations and ethics",
        "## 12. Roadmap",
        "## 13. Citations and attribution",
    ):
        assert heading in readme, heading
    assert readme.index("## 1. The problem") < readme.index("## 8. Results summary")


def test_the_readme_labels_every_result_as_synthetic(project_root: Path) -> None:
    """A results table read out of context must still say what produced it."""
    readme = (project_root / "README.md").read_text(encoding="utf-8")
    results = readme[readme.index("## 8. Results summary") : readme.index("## 9. ")]
    assert results.lower().count("synthetic") >= 4
    for subsection in ("### 8.1", "### 8.2", "### 8.3", "### 8.4"):
        line_end = results.index("\n", results.index(subsection))
        assert "synthetic sample data" in results[results.index(subsection) : line_end].lower()


def test_the_readme_renders_the_mermaid_diagram(project_root: Path) -> None:
    """GitHub renders mermaid only inside a fenced ```mermaid block."""
    readme = (project_root / "README.md").read_text(encoding="utf-8")
    assert "```mermaid" in readme
    block = readme.split("```mermaid", 1)[1].split("```", 1)[0]
    assert "flowchart" in block
    for layer in ("Layer 0", "Layer 1", "Layer 2", "Layer 3"):
        assert layer in block
    assert block.count("-->") >= 8


# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dockerfile(project_root: Path) -> str:
    """The Dockerfile's text."""
    path = project_root / "Dockerfile"
    assert path.is_file()
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def compose(project_root: Path) -> dict[str, object]:
    """The parsed compose file."""
    path = project_root / "docker-compose.yml"
    assert path.is_file()
    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
    return parsed


def test_the_build_is_multi_stage(dockerfile: str) -> None:
    """A builder stage and a runtime stage, so no toolchain ships."""
    stages = re.findall(r"^FROM\s+(\S+)\s+AS\s+(\S+)", dockerfile, re.MULTILINE)
    assert [name for _, name in stages] == ["builder", "runtime"]
    assert "COPY --from=builder /opt/venv /opt/venv" in dockerfile
    assert "build-essential" in dockerfile.split("AS runtime")[0]
    assert "build-essential" not in dockerfile.split("AS runtime")[1]


def test_the_runtime_installs_from_the_lock_file(
    dockerfile: str, project_root: Path
) -> None:
    """The pinned set, not a fresh resolve, or the image is not reproducible."""
    assert "requirements.lock.txt" in dockerfile
    assert "pip install -r requirements.lock.txt" in dockerfile
    assert (project_root / "requirements.lock.txt").is_file()
    # The package itself goes in without re-resolving, so no pin can be lifted.
    assert "pip install --no-deps ." in dockerfile


def test_the_container_runs_as_a_non_root_user(dockerfile: str) -> None:
    """A web API running as root turns a container escape into host root."""
    assert re.search(r"^USER\s+mypgx", dockerfile, re.MULTILINE)
    assert "useradd" in dockerfile
    user_index = dockerfile.index("USER mypgx")
    assert dockerfile.index("CMD [") > user_index, "CMD precedes the USER switch"


def test_the_healthcheck_hits_a_real_endpoint(dockerfile: str) -> None:
    """`/health` exists and is served by the app the CMD starts."""
    assert "HEALTHCHECK" in dockerfile
    assert "/health" in dockerfile
    assert "start-period" in dockerfile, "no grace period for the lifespan"
    assert "mypgx.api.main:app" in dockerfile


def test_the_image_carries_the_committed_sample_data(dockerfile: str) -> None:
    """Zero downloads inside the container, as on a fresh clone."""
    assert "data/seed/" in dockerfile
    assert "data/sample/" in dockerfile
    assert "data/raw/README.md" in dockerfile


def test_compose_defines_the_two_services_and_their_ports(
    compose: dict[str, object]
) -> None:
    """ACCEPTANCE: `api` on 8000 and `app` on 8501."""
    services = compose["services"]
    assert isinstance(services, dict)
    assert {"api", "app"} <= set(services)
    assert any("8000:8000" in str(p) for p in services["api"]["ports"])
    assert any("8501:8501" in str(p) for p in services["app"]["ports"])


def test_compose_publishes_only_on_loopback(compose: dict[str, object]) -> None:
    """Neither service should be reachable from outside the host by default.

    A research prototype that returns population health figures has no business
    listening on every interface the moment someone runs `docker compose up`.
    """
    services = compose["services"]
    for name in ("api", "app"):
        for port in services[name]["ports"]:
            assert str(port).startswith("127.0.0.1:"), f"{name}: {port}"


def test_the_serving_services_mount_the_data_read_only(
    compose: dict[str, object]
) -> None:
    """ACCEPTANCE: a shared read-only mount of data/processed and outputs.

    Read-only is not decoration: a request that could rewrite the warehouse
    would make two identical requests capable of disagreeing.
    """
    services = compose["services"]
    for name in ("api", "app"):
        volumes = [str(v) for v in services[name]["volumes"]]
        assert any(v.endswith("/app/data/processed:ro") for v in volumes), name
        assert any(v.endswith("/app/outputs:ro") for v in volumes), name


def test_the_pipeline_service_builds_before_the_servers(
    compose: dict[str, object]
) -> None:
    """Without it the API comes up reporting every table missing.

    Technically working, and useless: the dashboard would show five "run mypgx
    etl" notices instead of the four deliverables.
    """
    services = compose["services"]
    assert "pipeline" in services
    assert services["pipeline"]["command"] == ["mypgx", "all"]
    for name in ("api", "app"):
        condition = services[name]["depends_on"]["pipeline"]["condition"]
        assert condition == "service_completed_successfully", name


def test_compose_pins_the_data_mode(compose: dict[str, object]) -> None:
    """A container must not silently differ from a local run."""
    services = compose["services"]
    for name in ("pipeline", "api", "app"):
        assert services[name]["environment"]["MYPGX_DATA_MODE"] == "sample", name


def test_dockerignore_excludes_secrets_and_generated_output(
    project_root: Path,
) -> None:
    """A build context is the working tree, not git, so .env must be excluded."""
    text = (project_root / ".dockerignore").read_text(encoding="utf-8")
    for pattern in (".env", ".git/", ".venv/", "outputs/", "data/processed/"):
        assert pattern in text, pattern
    # The committed inputs must NOT be excluded, or the image cannot run. Only
    # the directives are checked: the file's comments mention those paths in
    # order to explain why they are kept.
    directives = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert "data/sample/" not in directives
    assert "data/seed/" not in directives


def test_the_readme_marks_the_docker_path_as_unverified(project_root: Path) -> None:
    """The Docker path has never been executed, and the README must say so.

    Everything else in this README is a measured figure. A section that reads
    like the rest while being the one unexecuted claim would quietly devalue all
    of them, so the caveat is pinned here: if someone verifies the path, they
    update this test together with the README, which is the point at which the
    claim becomes true.
    """
    readme = (project_root / "README.md").read_text(encoding="utf-8")
    section = readme[readme.index("### Docker") : readme.index("## 5. Repository map")]
    assert "not yet run" in section
    assert "unverified" in section.lower()
    # And it must not show output as though it had been captured from a real run.
    assert "expect " in section, "example output is not marked as expected"
    assert "A10.4" in section


def test_the_base_image_matches_the_lock_files_interpreter(dockerfile: str) -> None:
    """The lock file is frozen under 3.13; a 3.11 image could not install it.

    The deviation from the build prompt's `python:3.11-slim` is deliberate and
    documented in docs/assumptions.md A10.1 — several pins publish no wheels for
    3.11, so that image would either fail to build or resolve to different
    versions, defeating the purpose of a lock file.
    """
    assert "python:3.13-slim" in dockerfile
    assert "A10.1" in dockerfile, "the deviation is not explained in the file"


# ---------------------------------------------------------------------------
# Documentation set
# ---------------------------------------------------------------------------


def test_the_licence_file_is_the_mit_text_and_nothing_else(
    project_root: Path,
) -> None:
    """GitHub's classifier needs LICENSE to match the MIT template closely.

    A data-licence note used to sit at the bottom of this file. It was correct
    and important, and it pushed the file below the similarity threshold, so
    GitHub reported the repository as `NOASSERTION` rather than MIT. The note
    now lives in NOTICE; this test keeps the licence file a licence.
    """
    text = (project_root / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License")
    assert text.rstrip().endswith("SOFTWARE.")
    assert "Permission is hereby granted, free of charge" in text
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in text
    # Nothing appended after the warranty paragraph.
    assert "---" not in text
    for stray in ("PharmGKB", "CC BY-SA", "gnomAD", "NOTE ON DATA"):
        assert stray not in text, f"{stray} belongs in NOTICE, not LICENSE"


def test_the_notice_file_carries_the_data_obligations(project_root: Path) -> None:
    """What LICENSE may not say, NOTICE must: the share-alike terms.

    Moving the note out of LICENSE only helps if it landed somewhere, so this
    asserts it did, and that the strongest obligation is stated as an
    obligation rather than a courtesy.
    """
    notice = project_root / "NOTICE"
    assert notice.is_file()
    text = notice.read_text(encoding="utf-8")
    assert "CC BY-SA 4.0" in text
    assert "SHARE-ALIKE" in text
    for source in ("PharmGKB", "CPIC", "AFND", "gnomAD", "DOSM", "NHMS"):
        assert source in text, source
    assert "NO third-party data files are redistributed" in text
    assert "SYNTHETIC" in text


def test_the_readme_links_to_both_licence_documents(project_root: Path) -> None:
    """A reader must reach the data terms from the licence section."""
    readme = (project_root / "README.md").read_text(encoding="utf-8")
    section = readme[readme.index("## 14. Licence") :]
    assert "(LICENSE)" in section
    assert "(NOTICE)" in section
    assert "share-alike" in section.lower()


def test_the_notice_quotes_the_disclaimer_verbatim(
    project_root: Path, cfg_module: Config
) -> None:
    """NOTICE is another surface the text appears on, so it must match too."""
    plain = " ".join(cfg_module.disclaimer.strip().replace("**", "").split())
    notice = " ".join(
        (project_root / "NOTICE").read_text(encoding="utf-8").split()
    )
    assert plain in notice


@pytest.mark.parametrize(
    "name",
    [
        "methodology.md",
        "data_provenance.md",
        "assumptions.md",
        "disclaimer.md",
        "progress.md",
    ],
)
def test_every_required_document_exists_and_is_substantial(
    project_root: Path, name: str
) -> None:
    """A stub document is worse than a missing one: it looks answered."""
    path = project_root / "docs" / name
    assert path.is_file(), name
    text = path.read_text(encoding="utf-8")
    if name == "disclaimer.md":
        # One paragraph, by design: it is the single source of a verbatim text,
        # not a document, and anything else in the file could be mistaken for
        # part of the disclaimer.
        assert len(text.split()) >= 40, name
        assert text.strip().startswith("**Research Disclaimer:**"), name
        return
    assert len(text.splitlines()) >= 5, name
    assert text.lstrip().startswith("#"), name


def test_the_methodology_explains_the_three_contested_choices(
    project_root: Path,
) -> None:
    """Gene-grouped CV, PR-AUC, and resampling source allele counts."""
    raw = (project_root / "docs" / "methodology.md").read_text(encoding="utf-8")
    # Emphasis markers removed: the doc writes "grouped by **gene**".
    text = raw.replace("*", "").replace("`", "")
    assert "grouped by gene" in text or "gene-grouped" in text.lower()
    assert "PR-AUC" in text
    assert "source allele counts" in text
    assert "Wahlund" in text, "HWE failure modes are not discussed"


def test_the_provenance_doc_carries_the_licence_conditions(
    project_root: Path,
) -> None:
    """CC BY-SA is a condition on redistribution, not a courtesy."""
    text = (project_root / "docs" / "data_provenance.md").read_text(encoding="utf-8")
    assert "CC BY-SA 4.0" in text
    assert "Whirl-Carrillo" in text
    assert "Gonzalez-Galarza" in text
    assert "share-alike" in text.lower()


def test_the_assumptions_doc_covers_every_phase(project_root: Path) -> None:
    """Each phase's judgement calls are recorded under its own heading."""
    text = (project_root / "docs" / "assumptions.md").read_text(encoding="utf-8")
    for phase in range(11):
        assert f"A{phase}." in text, f"no A{phase}.x assumptions recorded"
