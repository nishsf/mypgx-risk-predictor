"""Canonical Malaysian chronic-disease drug regimens of three to five drugs.

Each regimen names the condition it represents and marks which of its drugs are
pharmacogenomically relevant and which are realistic filler. The filler matters:
a regimen of nothing but PGx-relevant drugs would overstate how often a real
prescription triggers an actionable interaction, and it would hide the fact that
most drugs in a chronic-disease regimen have no actionable pharmacogenomic
guidance at all.

``pgx_relevant`` records the *expectation* of whoever curated the regimen. It is
documentation, not input: the engine resolves evidence from the warehouse's
primary-evidence pair table, which is the authoritative source. A test asserts
the two agree for the seed drugs, so a curation error surfaces rather than
silently diverging from the data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import yaml

from mypgx.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mypgx.config import Config

__all__ = ["Regimen", "canonical_regimens", "load_regimens", "regimens_to_frame"]

logger = get_logger(__name__)


@dataclass(frozen=True)
class Regimen:
    """One realistic concurrent-medication regimen.

    Attributes
    ----------
    name : str
        Stable snake_case identifier, used as a key in output tables.
    drugs : tuple of str
        Normalised generic drug names, in prescribing order.
    indication : str
        The clinical picture this regimen represents.
    typical_age_band : str or None
        Age band the regimen is typical of, e.g. ``"55-75"``. Descriptive only;
        the model holds no patient attributes and does not stratify by age.
    pgx_relevant : tuple of str
        Drugs the curator expects to carry actionable pharmacogenomic guidance.
    filler : tuple of str
        Drugs included because a real prescription contains them, not because
        they carry pharmacogenomic guidance.
    note : str
        Why this regimen is in the set.
    """

    name: str
    drugs: tuple[str, ...]
    indication: str
    typical_age_band: str | None = None
    pgx_relevant: tuple[str, ...] = field(default=())
    filler: tuple[str, ...] = field(default=())
    note: str = ""

    def __post_init__(self) -> None:
        """Validate internal consistency.

        Raises
        ------
        ValueError
            If the regimen is empty, contains duplicate drugs, or marks a drug
            as relevant or filler that is not actually in the regimen.
        """
        if not self.drugs:
            raise ValueError(f"Regimen {self.name!r} contains no drugs.")
        if len(set(self.drugs)) != len(self.drugs):
            raise ValueError(f"Regimen {self.name!r} lists a drug twice: {self.drugs}")
        declared = set(self.pgx_relevant) | set(self.filler)
        unknown = declared - set(self.drugs)
        if unknown:
            raise ValueError(
                f"Regimen {self.name!r} marks drugs not in the regimen: {sorted(unknown)}"
            )

    @property
    def size(self) -> int:
        """Number of concurrent drugs."""
        return len(self.drugs)


#: Regimens reflecting Malaysian chronic-disease prescribing. Each is 3-5 drugs,
#: the range the polypharmacy deliverable targets.
_CANONICAL: tuple[Regimen, ...] = (
    Regimen(
        name="post_pci_secondary_prevention",
        drugs=("clopidogrel", "aspirin", "simvastatin", "omeprazole", "metoprolol"),
        indication="Secondary prevention after percutaneous coronary intervention",
        typical_age_band="55-75",
        pgx_relevant=("clopidogrel", "simvastatin", "omeprazole"),
        filler=("aspirin", "metoprolol"),
        note=(
            "The regimen the project exists for: clopidogrel and omeprazole both "
            "depend on CYP2C19, and the proton pump inhibitor is routinely added "
            "for gastroprotection alongside dual antiplatelet therapy."
        ),
    ),
    Regimen(
        name="gastroprotected_antiplatelet",
        drugs=("clopidogrel", "omeprazole", "aspirin"),
        indication="Antiplatelet therapy with proton pump inhibitor gastroprotection",
        typical_age_band="55-75",
        pgx_relevant=("clopidogrel", "omeprazole"),
        filler=("aspirin",),
        note=(
            "Deliberately minimal, so the CYP2C19 correlation correction is "
            "visible without being diluted by independent loci."
        ),
    ),
    Regimen(
        name="t2dm_hypertension_dyslipidaemia",
        drugs=("metformin", "amlodipine", "simvastatin", "perindopril"),
        indication="Type 2 diabetes with hypertension and dyslipidaemia",
        typical_age_band="45-70",
        pgx_relevant=("simvastatin",),
        filler=("metformin", "amlodipine", "perindopril"),
        note=(
            "The commonest chronic-disease triad in Malaysian primary care. Most "
            "of the regimen has no actionable pharmacogenomic guidance, which is "
            "itself the point."
        ),
    ),
    Regimen(
        name="atrial_fibrillation_heart_failure",
        drugs=("warfarin", "bisoprolol", "furosemide", "simvastatin"),
        indication="Atrial fibrillation with heart failure",
        typical_age_band="60-80",
        pgx_relevant=("warfarin", "simvastatin"),
        filler=("bisoprolol", "furosemide"),
        note=(
            "Warfarin spans VKORC1 and CYP2C9, so this regimen exercises the "
            "multi-gene group path as well as the independent-group product."
        ),
    ),
    Regimen(
        name="epilepsy_with_gout",
        drugs=("carbamazepine", "allopurinol", "colchicine"),
        indication="Epilepsy with concurrent gout",
        typical_age_band="40-65",
        pgx_relevant=("carbamazepine", "allopurinol"),
        filler=("colchicine",),
        note=(
            "Two independent HLA-B risk alleles in one regimen: B*15:02 for "
            "carbamazepine and B*58:01 for allopurinol. Both are severe-cutaneous-"
            "reaction risks, and they are different alleles, so they combine as "
            "independent loci rather than as a shared gene."
        ),
    ),
    Regimen(
        name="gout_hypertension_dyslipidaemia",
        drugs=("allopurinol", "amlodipine", "atorvastatin", "hydrochlorothiazide"),
        indication="Gout with hypertension and dyslipidaemia",
        typical_age_band="50-75",
        pgx_relevant=("allopurinol",),
        filler=("amlodipine", "atorvastatin", "hydrochlorothiazide"),
        note=(
            "Thiazide diuretics raise urate and are commonly co-prescribed with "
            "allopurinol, which is the HLA-B*58:01 exposure."
        ),
    ),
    Regimen(
        name="t2dm_ihd_reflux",
        drugs=("metformin", "gliclazide", "clopidogrel", "pantoprazole", "simvastatin"),
        indication="Type 2 diabetes with ischaemic heart disease and reflux",
        typical_age_band="55-80",
        pgx_relevant=("clopidogrel", "simvastatin"),
        filler=("metformin", "gliclazide", "pantoprazole"),
        note=(
            "A five-drug regimen at the upper end of the target range, with a "
            "proton pump inhibitor other than omeprazole."
        ),
    ),
    Regimen(
        name="post_stroke_secondary_prevention",
        drugs=("clopidogrel", "atorvastatin", "perindopril", "amlodipine"),
        indication="Secondary prevention after ischaemic stroke",
        typical_age_band="60-80",
        pgx_relevant=("clopidogrel",),
        filler=("atorvastatin", "perindopril", "amlodipine"),
        note=(
            "Clopidogrel non-response after stroke is the recurrence pathway the "
            "CYP2C19 gap bears on most directly."
        ),
    ),
    Regimen(
        name="epilepsy_with_cardiovascular_comorbidity",
        drugs=("carbamazepine", "amlodipine", "simvastatin"),
        indication="Epilepsy with cardiovascular comorbidity",
        typical_age_band="45-70",
        pgx_relevant=("carbamazepine", "simvastatin"),
        filler=("amlodipine",),
        note="Two independent genes, HLA-B and SLCO1B1, with no shared locus.",
    ),
)


def canonical_regimens() -> list[Regimen]:
    """Return the built-in Malaysian chronic-disease regimens.

    Returns
    -------
    list of Regimen
        Nine regimens of three to five drugs, each documented with the
        condition it represents and with its filler drugs marked.
    """
    return list(_CANONICAL)


def load_regimens(path: Path | None = None, cfg: Config | None = None) -> list[Regimen]:
    """Read regimens from ``data/seed/regimens.yaml``, falling back to the built-ins.

    Parameters
    ----------
    path : Path, optional
        Explicit path to a regimens YAML file. When omitted and ``cfg`` is
        given, ``data/seed/regimens.yaml`` is used.
    cfg : Config, optional
        Active configuration, used to locate the seed directory and to validate
        regimen sizes against ``polypharmacy.regimen_size_range``.

    Returns
    -------
    list of Regimen
        Regimens from the file, or :func:`canonical_regimens` when no file
        exists.

    Raises
    ------
    ValueError
        If the file exists but is malformed, or if a regimen's size falls
        outside the configured range. A silently ignored malformed file would
        leave the analysis running on the built-ins while appearing to use the
        curated set.
    """
    if path is None and cfg is not None:
        path = cfg.seed_dir / "regimens.yaml"

    if path is None or not path.is_file():
        logger.info("No regimens file at %s; using the built-in canonical set", path)
        regimens = canonical_regimens()
    else:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "regimens" not in raw:
            raise ValueError(
                f"{path} must be a YAML mapping with a top-level 'regimens' key."
            )
        entries = raw["regimens"]
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"{path} lists no regimens.")
        regimens = [_regimen_from_mapping(entry, path) for entry in entries]
        logger.info("Loaded %d regimens from %s", len(regimens), path)

    if cfg is not None:
        low, high = (int(bound) for bound in cfg.get("polypharmacy.regimen_size_range"))
        for regimen in regimens:
            if not low <= regimen.size <= high:
                raise ValueError(
                    f"Regimen {regimen.name!r} has {regimen.size} drugs, outside the "
                    f"configured range [{low}, {high}] "
                    "(config.yaml:polypharmacy.regimen_size_range)."
                )
    return regimens


def _regimen_from_mapping(entry: Any, path: Path) -> Regimen:
    """Build a :class:`Regimen` from one YAML mapping.

    Parameters
    ----------
    entry : Any
        One item from the YAML ``regimens`` list.
    path : Path
        Source file, for the error message.

    Returns
    -------
    Regimen
        The parsed regimen.

    Raises
    ------
    ValueError
        If required keys are missing or of the wrong type.
    """
    if not isinstance(entry, dict):
        raise ValueError(f"{path}: each regimen must be a mapping, got {type(entry).__name__}")
    missing = [key for key in ("name", "drugs", "indication") if key not in entry]
    if missing:
        raise ValueError(f"{path}: regimen is missing required key(s): {missing}")
    drugs = entry["drugs"]
    if not isinstance(drugs, list) or not drugs:
        raise ValueError(f"{path}: regimen {entry['name']!r} has no drug list.")
    return Regimen(
        name=str(entry["name"]),
        drugs=tuple(str(drug).strip().lower() for drug in drugs),
        indication=str(entry["indication"]),
        typical_age_band=(
            str(entry["typical_age_band"]) if entry.get("typical_age_band") else None
        ),
        pgx_relevant=tuple(str(d).strip().lower() for d in entry.get("pgx_relevant", [])),
        filler=tuple(str(d).strip().lower() for d in entry.get("filler", [])),
        note=str(entry.get("note", "")),
    )


def regimens_to_frame(regimens: list[Regimen]) -> pd.DataFrame:
    """Render regimens as a DataFrame for the warehouse and the app.

    Parameters
    ----------
    regimens : list of Regimen
        Regimens to render.

    Returns
    -------
    pandas.DataFrame
        One row per regimen, with pipe-separated drug lists, sorted by name.
    """
    frame: pd.DataFrame = pd.DataFrame(
        [
            {
                "regimen": regimen.name,
                "indication": regimen.indication,
                "typical_age_band": regimen.typical_age_band,
                "n_drugs": regimen.size,
                "drugs": "|".join(regimen.drugs),
                "pgx_relevant": "|".join(regimen.pgx_relevant),
                "filler": "|".join(regimen.filler),
                "note": regimen.note,
            }
            for regimen in regimens
        ]
    )
    ordered: pd.DataFrame = frame.sort_values("regimen", kind="stable").reset_index(
        drop=True
    )
    return ordered
