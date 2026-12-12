"""Normalisation primitives for drug names, gene symbols, rsIDs and alleles.

Drug-name normalisation is the headline job: PharmGKB, CPIC and the regulator
labels each spell the same molecule differently, and a join on an unnormalised
name silently drops rows. The gene, rsID and allele normalisers live here too
because they share the same Unicode-cleaning helpers and because keeping every
"turn source text into a join key" rule in one module makes the harmonisation
protocol reviewable in one place.

Unmapped names are **written to** ``outputs/tables/unmapped_drugs.csv``, never
dropped silently: a drug that fails to map is a gap in the vocabulary, and a gap
that nobody sees becomes a missing risk estimate that looks like a zero.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

from mypgx.constants import HLA_GENES

__all__ = [
    "DOSE_FORM_TOKENS",
    "SALT_TOKENS",
    "load_synonyms",
    "map_to_vocabulary",
    "normalize_allele",
    "normalize_drug_name",
    "normalize_gene_symbol",
    "normalize_hla_allele",
    "normalize_rsid",
    "normalize_star_allele",
    "parse_float",
    "parse_int",
    "split_combination",
]

#: Pharmaceutical form and release-profile words carrying no molecular identity.
#: Removed from anywhere in the name, not only the end, because sources write
#: both "clopidogrel 75mg tablet" and "tablet, clopidogrel 75mg".
DOSE_FORM_TOKENS: frozenset[str] = frozenset(
    {
        "tablet", "tablets", "tab", "tabs", "caplet", "caplets",
        "capsule", "capsules", "cap", "caps",
        "injection", "injectable", "solution", "suspension", "syrup", "elixir",
        "cream", "ointment", "gel", "lotion", "patch", "patches",
        "suppository", "suppositories", "powder", "granules", "sachet",
        "inhaler", "inhalation", "spray", "drops", "vial", "ampoule", "ampule",
        "oral", "intravenous", "iv", "topical", "subcutaneous",
        "film", "coated", "film-coated", "sugar-coated", "enteric", "dispersible",
        "effervescent", "chewable", "prolonged", "modified", "delayed", "extended",
        "sustained", "immediate", "release",
        "er", "xr", "sr", "mr", "cr", "la", "xl", "odt",
    }
)

#: Counter-ions and hydration states. Stripped only from the **end** of a name,
#: and never when stripping would leave nothing but salt words behind — so
#: "metoprolol tartrate" becomes "metoprolol", while "valproic acid" is left
#: alone ("acid" is not a counter-ion) and "calcium carbonate" is not reduced to
#: a bare counter-ion.
SALT_TOKENS: frozenset[str] = frozenset(
    {
        "sodium", "potassium", "calcium", "magnesium", "zinc", "aluminium",
        "hydrochloride", "hcl", "dihydrochloride", "hydrobromide", "hydroiodide",
        "besylate", "besilate", "mesylate", "mesilate", "tosylate",
        "tartrate", "bitartrate", "succinate", "maleate", "fumarate", "malate",
        "sulfate", "sulphate", "bisulfate", "bisulphate", "hemisulfate",
        "phosphate", "diphosphate", "citrate", "acetate", "carbonate",
        "bicarbonate", "gluconate", "lactate", "nitrate", "oxalate", "stearate",
        "palmitate", "pamoate", "embonate", "valerate", "propionate", "benzoate",
        "erbumine", "arginine", "lysine", "olamine", "trometamol",
        "monohydrate", "dihydrate", "trihydrate", "hemihydrate", "anhydrous",
        "micronised", "micronized",
    }
)

#: Separators that indicate a combination product rather than one molecule.
_COMBINATION_SPLIT = re.compile(r"\s*[/+]\s*|\s+and\s+|\s*;\s*")

#: A dose with its unit, e.g. "75mg", "12.5 mg", "100 iu", "5mg/ml", "0.5%".
_DOSE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*"
    r"(?:mg|mcg|ug|µg|g|kg|ml|l|iu|u|units?|%|mmol|meq)"
    r"(?:\s*/\s*(?:ml|l|dose|day|kg|hr|h))?\b",
    flags=re.IGNORECASE,
)

#: Parenthesised or bracketed asides, usually a brand name or a qualifier.
_PARENTHETICAL = re.compile(r"[(\[{][^)\]}]*[)\]}]")

#: Unicode format characters (category Cf): zero-width space, soft hyphen,
#: directional marks. NFKC leaves these in place, and they make two visually
#: identical names compare unequal.
_FORMAT_CHARS = re.compile(r"[​-‏‪-‮⁠﻿­]")

#: Every Unicode dash that a source might use where ASCII "-" was meant.
_HYPHENS = re.compile(r"[-‐‑‒–—―]")

_RSID = re.compile(r"^rs(\d+)$")
_STAR_ALLELE = re.compile(r"\*\s*(\d+)([a-z]*)", flags=re.IGNORECASE)
_HLA_ALLELE = re.compile(
    r"^(?:hla[-\s]?)?(?P<locus>[a-z]+\d?)\s*\*\s*(?P<fields>\d{2,3}(?::\d{2,3})*)",
    flags=re.IGNORECASE,
)


def parse_float(value: object) -> float | None:
    """Parse one source cell into a float, or ``None`` when it is not a number.

    Used instead of :func:`pandas.to_numeric` on scalars: the cells come from
    ``DataFrame.to_dict("records")`` and are plain objects, so an explicit
    conversion says what is happening and keeps a blank cell distinguishable
    from a zero.

    Parameters
    ----------
    value : object
        Cell contents.

    Returns
    -------
    float or None
        The parsed value, or ``None`` for missing, blank or unparseable input.
    """
    if value is None:
        return None
    try:
        if pd.isna(value):  # type: ignore[arg-type]
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_int(value: object) -> int | None:
    """Parse one source cell into an int, or ``None`` when it is not a number.

    Parameters
    ----------
    value : object
        Cell contents.

    Returns
    -------
    int or None
        The parsed value truncated to an integer, or ``None`` for missing,
        blank or unparseable input.
    """
    parsed = parse_float(value)
    return None if parsed is None else int(parsed)


def _clean_text(raw: str) -> str:
    """Apply Unicode normalisation and whitespace collapsing to free text.

    Parameters
    ----------
    raw : str
        Source text, possibly containing non-breaking spaces, zero-width
        characters or full-width Latin letters.

    Returns
    -------
    str
        NFKC-normalised, lowercase text with format characters removed and all
        runs of whitespace collapsed to a single space, stripped at both ends.
    """
    text = unicodedata.normalize("NFKC", str(raw))
    text = _FORMAT_CHARS.sub("", text)
    text = text.replace(" ", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


def _strip_trailing_salts(tokens: list[str]) -> list[str]:
    """Remove counter-ion words from the end of a tokenised drug name.

    Stops when the remaining tokens would be empty or consist only of salt
    words, so a salt that *is* the active ingredient is not stripped away.

    Parameters
    ----------
    tokens : list of str
        Lowercase name tokens.

    Returns
    -------
    list of str
        Tokens with trailing counter-ions removed.
    """
    result = list(tokens)
    while len(result) > 1 and result[-1] in SALT_TOKENS:
        candidate = result[:-1]
        if all(token in SALT_TOKENS for token in candidate):
            break
        result = candidate
    return result


def _resolve_hyphens(text: str) -> str:
    """Drop pharmaceutical-form words out of hyphenated compounds, keep the rest.

    A hyphen joins form words ("film-coated", "prolonged-release") about as often
    as it is part of the molecule's own name ("peginterferon alfa-2a",
    "5-fluorouracil"). Splitting on every hyphen turns ``alfa-2a`` into
    ``alfa 2a``, where the bare-number filter then eats the ``2a`` and two
    different pegylated interferons collapse onto one name. So each hyphenated
    token is split, form words are dropped, and whatever remains keeps its hyphen.

    Parameters
    ----------
    text : str
        Cleaned lowercase text.

    Returns
    -------
    str
        Text with form words removed from inside hyphenated compounds.
    """
    resolved: list[str] = []
    for token in text.split(" "):
        if not _HYPHENS.search(token):
            resolved.append(token)
            continue
        parts = [part for part in _HYPHENS.split(token) if part]
        resolved.append("-".join(part for part in parts if part not in DOSE_FORM_TOKENS))
    return " ".join(part for part in resolved if part)


def normalize_drug_name(raw: str) -> str:
    """Normalise one drug name to a lowercase generic form.

    Lowercases, strips, collapses whitespace (including non-breaking and
    zero-width characters), removes parenthesised asides, dose strengths,
    pharmaceutical form and release-profile words, and trailing counter-ions.
    Does **not** split combination products — see :func:`split_combination` —
    and does **not** consult the controlled vocabulary — see
    :func:`map_to_vocabulary`.

    Parameters
    ----------
    raw : str
        Drug name exactly as it appears in a source file.

    Returns
    -------
    str
        Normalised name, or ``""`` when nothing identifiable remains.

    Examples
    --------
    >>> normalize_drug_name("Clopidogrel 75mg Tablet")
    'clopidogrel'
    >>> normalize_drug_name("metoprolol tartrate")
    'metoprolol'
    >>> normalize_drug_name("Valproic Acid")
    'valproic acid'
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    text = _clean_text(raw)
    if not text:
        return ""

    text = _PARENTHETICAL.sub(" ", text)
    text = _DOSE.sub(" ", text)
    text = _resolve_hyphens(text)
    text = re.sub(r"[^\w\s*:+/-]", " ", text)

    tokens = [t for t in re.split(r"\s+", text) if t]
    tokens = [t for t in tokens if t not in DOSE_FORM_TOKENS]
    # A bare number left over from a dose we could not match to a unit.
    tokens = [t for t in tokens if not re.fullmatch(r"\d+(?:[.,]\d+)?", t)]
    # Separators orphaned by removing what they joined, e.g. the "/" left behind
    # by "125mg/5ml". They are kept in the character class above because
    # split_combination needs them, so they are dropped here instead.
    tokens = [t for t in tokens if re.search(r"\w", t)]
    if not tokens:
        return ""

    tokens = _strip_trailing_salts(tokens)
    return " ".join(tokens).strip()


def split_combination(raw: str) -> list[str]:
    """Split a combination product into its component drug names.

    Combination products are written with ``/``, ``+``, ``;`` or the word
    ``and`` between components, e.g. ``"amlodipine/valsartan"``. Each component
    is normalised with :func:`normalize_drug_name`.

    Parameters
    ----------
    raw : str
        Possibly-combined drug name.

    Returns
    -------
    list of str
        Normalised component names in source order, duplicates removed, empty
        components dropped. A single-ingredient name yields a one-element list.

    Examples
    --------
    >>> split_combination("Amlodipine/Valsartan 5mg/160mg tablet")
    ['amlodipine', 'valsartan']
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []
    text = _clean_text(raw)
    if not text:
        return []

    # Remove doses before splitting, so "5mg/160mg" is not mistaken for a
    # component boundary.
    text = _PARENTHETICAL.sub(" ", text)
    text = _DOSE.sub(" ", text)

    parts = [normalize_drug_name(part) for part in _COMBINATION_SPLIT.split(text)]
    seen: dict[str, None] = {}
    for part in parts:
        if part:
            seen.setdefault(part, None)
    return list(seen)


def load_synonyms(path: Path) -> pd.DataFrame:
    """Read the controlled drug vocabulary from ``data/seed/drug_synonyms.csv``.

    Parameters
    ----------
    path : Path
        Path to the synonyms CSV.

    Returns
    -------
    pandas.DataFrame
        Columns ``raw_name``, ``generic_name``, ``rxnorm_cui``, ``atc_code``,
        ``needs_verification``. Missing identifier cells become ``""`` rather
        than ``NaN``, so that a blank ATC code is distinguishable from a
        genuinely absent column.
    """
    frame = pd.read_csv(path, keep_default_na=False, dtype=str)
    frame["needs_verification"] = (
        frame["needs_verification"].str.strip().str.lower().eq("true")
    )
    for column in ("raw_name", "generic_name"):
        frame[column] = frame[column].map(_clean_text)
    return frame


def map_to_vocabulary(names: pd.Series, synonyms: pd.DataFrame) -> pd.DataFrame:
    """Map source drug names onto the controlled generic vocabulary.

    Tries, in order: the cleaned source name, the fully normalised name, and the
    normalised name with trailing counter-ions already removed. Unmatched names
    are returned with ``matched=False`` and ``generic_name`` set to the
    normalised form, so a downstream join still has a usable key while the gap
    remains visible.

    Parameters
    ----------
    names : pandas.Series
        Drug names as they appear in a source file. Duplicates are collapsed.
    synonyms : pandas.DataFrame
        Vocabulary from :func:`load_synonyms`.

    Returns
    -------
    pandas.DataFrame
        Columns ``raw_name``, ``generic_name``, ``rxnorm_cui``, ``atc_code``,
        ``matched``. One row per distinct input name, sorted by ``raw_name`` so
        the output is byte-stable across runs.
    """
    lookup: dict[str, tuple[str, str, str]] = {}
    for row in synonyms.itertuples(index=False):
        entry = (str(row.generic_name), str(row.rxnorm_cui), str(row.atc_code))
        lookup.setdefault(str(row.raw_name), entry)
        # A generic name must resolve to itself, so normalisation is idempotent.
        lookup.setdefault(str(row.generic_name), entry)

    records: list[dict[str, object]] = []
    for original in sorted({str(n) for n in names.dropna().tolist()}):
        cleaned = _clean_text(original)
        normalised = normalize_drug_name(original)
        hit = lookup.get(cleaned) or lookup.get(normalised)
        if hit is None:
            records.append(
                {
                    "raw_name": original,
                    "generic_name": normalised,
                    "rxnorm_cui": "",
                    "atc_code": "",
                    "matched": False,
                }
            )
        else:
            generic, cui, atc = hit
            records.append(
                {
                    "raw_name": original,
                    "generic_name": generic,
                    "rxnorm_cui": cui,
                    "atc_code": atc,
                    "matched": True,
                }
            )

    frame = pd.DataFrame.from_records(
        records, columns=["raw_name", "generic_name", "rxnorm_cui", "atc_code", "matched"]
    )
    if frame.empty:
        frame = frame.astype({"matched": bool})
    ordered: pd.DataFrame = frame.sort_values("raw_name", kind="stable").reset_index(
        drop=True
    )
    return ordered


def normalize_gene_symbol(raw: str) -> str:
    """Normalise an HGNC gene symbol to uppercase canonical form.

    Parameters
    ----------
    raw : str
        Gene symbol as written by the source, e.g. ``"cyp2c19"``, ``"HLA B"``.

    Returns
    -------
    str
        Uppercase symbol, with HLA loci hyphenated as ``HLA-B``. Returns ``""``
        for missing input.

    Examples
    --------
    >>> normalize_gene_symbol("cyp2c19")
    'CYP2C19'
    >>> normalize_gene_symbol("hla b")
    'HLA-B'
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    text = _clean_text(raw).upper().replace(" ", "-").replace("_", "-")
    text = re.sub(r"-+", "-", text).strip("-")
    if text.startswith("HLA"):
        suffix = text[3:].lstrip("-")
        candidate = f"HLA-{suffix}" if suffix else "HLA"
        if candidate in HLA_GENES or suffix:
            return candidate
    return text


def normalize_rsid(raw: str | None) -> str | None:
    """Normalise a dbSNP identifier to lowercase ``rs`` plus digits.

    Parameters
    ----------
    raw : str or None
        Candidate rsID, e.g. ``"RS4244285"`` or ``"rs 4244285"``.

    Returns
    -------
    str or None
        ``"rs<digits>"``, or ``None`` when the input is missing or is not a
        well-formed rsID. Returning ``None`` rather than the original string is
        deliberate: a malformed rsID used as a join key matches nothing, and a
        null at least validates as "no rsID for this allele" (correct for HLA).

    Examples
    --------
    >>> normalize_rsid("RS4244285")
    'rs4244285'
    >>> normalize_rsid("not-an-rsid") is None
    True
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    text = _clean_text(raw).replace(" ", "")
    if not text:
        return None
    match = _RSID.match(text)
    return f"rs{int(match.group(1))}" if match else None


def normalize_star_allele(raw: str, gene: str = "") -> str:
    """Normalise a star allele to ``*N`` form.

    Parameters
    ----------
    raw : str
        Allele designation, e.g. ``"CYP2C19*2"``, ``"*02"``, ``"2"``.
    gene : str, optional
        Gene symbol, stripped from the front of the allele when present.

    Returns
    -------
    str
        ``"*N"`` with any letter suffix preserved (``"*2A"`` stays ``"*2A"``),
        or the cleaned input when no star-allele pattern is found.

    Examples
    --------
    >>> normalize_star_allele("CYP2C19*02")
    '*2'
    >>> normalize_star_allele("*17")
    '*17'
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    text = _clean_text(raw)
    if gene:
        text = text.removeprefix(_clean_text(gene)).strip()
    match = _STAR_ALLELE.search(text)
    if match:
        number = int(match.group(1))
        suffix = match.group(2).upper()
        return f"*{number}{suffix}"
    if re.fullmatch(r"\d+", text):
        return f"*{int(text)}"
    return text


def normalize_hla_allele(raw: str, gene: str = "") -> str:
    """Normalise an HLA allele to the four-digit ``HLA-B*15:02`` form.

    Parameters
    ----------
    raw : str
        Allele as written by the source, e.g. ``"B*1502"``, ``"B*15:02"``,
        ``"HLA-B*15:02:01"``.
    gene : str, optional
        Locus to assume when the allele string omits it, e.g. ``"HLA-B"``.

    Returns
    -------
    str
        ``"HLA-<locus>*<field1>:<field2>"``. Fields beyond the second
        (synonymous and non-coding subtypes) are dropped, because clinical
        association is reported at two-field resolution. Returns the cleaned
        input unchanged when no HLA pattern is found.

    Examples
    --------
    >>> normalize_hla_allele("B*1502")
    'HLA-B*15:02'
    >>> normalize_hla_allele("HLA-B*15:02:01:01")
    'HLA-B*15:02'
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    text = _clean_text(raw).replace(" ", "")
    if not text:
        return ""

    # A bare field pair such as "15:02" names no locus, so fall back to the
    # gene the caller is processing rather than returning an unjoinable string.
    default_locus = normalize_gene_symbol(gene).removeprefix("HLA-") if gene else ""
    if default_locus and re.fullmatch(r"\d{2,3}(?::\d{2,3})+", text):
        fields = text.split(":")
        return f"HLA-{default_locus}*{fields[0]}:{fields[1]}"

    # Colon-delimited form first. Without this ordering the field pattern
    # greedily eats three of the four digits in the compact form "B*1502" and
    # yields "HLA-B*150" -- a silently wrong allele rather than a visible error.
    if ":" in text:
        match = _HLA_ALLELE.match(text)
        if not match:
            return text
        locus = match.group("locus").upper()
        fields = match.group("fields").split(":")
    else:
        # Unpunctuated form, e.g. "B*1502" or "B1502".
        compact = re.match(
            r"^(?:hla-?)?([a-z]+\d?)\*?(\d{4,8})$", text, flags=re.IGNORECASE
        )
        if not compact:
            match = _HLA_ALLELE.match(text)
            if not match:
                return text
            locus = match.group("locus").upper()
            fields = match.group("fields").split(":")
        else:
            locus = compact.group(1).upper()
            digits = compact.group(2)
            fields = [digits[:2], digits[2:4]]

    if len(fields) < 2:
        return f"HLA-{locus}*{fields[0]}"
    return f"HLA-{locus}*{fields[0]}:{fields[1]}"


def normalize_allele(raw: str, gene: str) -> str:
    """Normalise an allele according to its gene's naming convention.

    Parameters
    ----------
    raw : str
        Allele designation from the source.
    gene : str
        Gene symbol; HLA loci use four-digit HLA nomenclature, everything else
        uses star-allele nomenclature.

    Returns
    -------
    str
        Normalised allele designation.
    """
    normalised_gene = normalize_gene_symbol(gene)
    if normalised_gene in HLA_GENES or normalised_gene.startswith("HLA"):
        return normalize_hla_allele(raw, normalised_gene)
    text = _clean_text(raw)
    # VKORC1 and other non-star loci are named by their variant, e.g. "-1639G>A".
    if "*" not in text and not re.fullmatch(r"\d+", text):
        return str(raw).strip()
    return normalize_star_allele(raw, normalised_gene)
