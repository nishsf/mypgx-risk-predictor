# Modelling assumptions

Every ambiguous biological or clinical modelling decision in this project is
recorded here, alongside the `# MODELLING ASSUMPTION:` comment that marks it in
the source. Where a choice was genuinely ambiguous, the conservative option was
taken.

## Phase 0 — configuration and reproducibility

### A0.1 Severity weights are a judgement call, not a measurement

`policy.severity_weights` in `config.yaml` assigns an ordinal 1-5 clinical
severity to each adverse-outcome category (SJS/TEN 5.0, major bleeding 4.5,
thrombotic event 4.0, myopathy/rhabdomyolysis 3.5, therapeutic failure 2.5,
altered clearance 2.0). These are an explicit modelling choice reflecting
mortality and reversibility, not a measured quantity, and no literature value
exists for them.

**Mitigation:** the Priority Index (Phase 6) is accompanied by a sensitivity
analysis that re-ranks under +-25% perturbation of every weight and reports rank
stability, and the Streamlit app (Phase 8) exposes the weights as live sliders
so the subjectivity is visible rather than hidden.

### A0.2 The intermediate-metaboliser weight defaults to 0.5

`simulation.intermediate_weight` weights heterozygotes under the
`additive_intermediate` risk model. 0.5 encodes "intermediate metabolisers carry
roughly half the actionable risk of poor metabolisers". This is a dose-response
simplification; the true relationship is drug- and endpoint-specific.

**Mitigation:** configurable, never hard-coded, and reported in every manifest
via the config hash.

### A0.3 Census-derived quantities are left null rather than guessed

`cohorts.population_shares` and `policy.adult_population` are `null` in
`config.yaml`. `Config.require()` raises an error naming the key and the DOSM
source rather than assuming equal ethnic shares or a plausible denominator.
A guessed denominator would be fabricated data presented as real.

## Phase 1 — inputs, schemas and the synthetic sample dataset

### A1.1 The seed table is normalised to one row per drug–gene pair

`data/seed/seed_gene_drug_pairs.csv` holds **seven** rows for six drugs, because
warfarin acts through both `VKORC1` (pharmacodynamic sensitivity) and `CYP2C9`
(clearance). The alternative — one row per drug with a multi-valued gene column —
would have made it impossible for Phase 4 to resolve a drug to its gene(s) by a
join, which is exactly what the polypharmacy engine does when it partitions a
regimen into gene groups.

**MODELLING ASSUMPTION:** the two warfarin rows are *not* independent risks to be
multiplied. Phase 4 treats warfarin as a single multi-gene group whose risk comes
empirically from the simulated cohort.

### A1.2 CPIC spreadsheets are converted to CSV by hand

CPIC publishes allele definition and frequency tables as XLSX. `data/raw/README.md`
documents a manual export-to-CSV step rather than adding a spreadsheet reader.
The conservative reason: every input to the pipeline is then plain text, so it is
diffable, hashable and reviewable, and a silent change to a hidden sheet or a
merged cell cannot alter a result unnoticed.

### A1.3 PharmGKB column headers are assumed, and the assumption is checked

The raw-source schemas encode PharmGKB's and CPIC's own column headers as
`alias=` values. These headers are revised from time to time, and this project
cannot verify them without a download. The schemas are therefore **non-strict**
(extra columns are fine) but **fail loudly on a renamed column**, so header drift
surfaces at `mypgx check-data` rather than as silently empty results three stages
later. The README instructs the human to update the `alias=` values, never to
rename the downloaded file's headers.

### A1.4 ATC codes are transcribed; RxNorm CUIs are omitted

`data/seed/drug_synonyms.csv` carries WHO ATC codes transcribed by hand, every
row flagged `needs_verification = true` and reported by `check-data`. `rxnorm_cui`
is left empty rather than guessed: a plausible-looking identifier that resolves
to the wrong drug is worse than a missing one.

### A1.5 Nullable dtypes are used for every provenance flag

`is_imputed`, `is_primary_evidence` and the other boolean provenance flags use
pandas' nullable `BOOL` dtype rather than numpy `bool`. With `coerce = True`, a
numpy `bool` column coerces a missing value silently to `False` — which for
`is_imputed` would turn "provenance unknown" into "this is a real, non-imputed
measurement". The nullable dtype keeps the null as `pd.NA`, where the column's
`nullable=False` rejects it. This is defended by
`test_null_provenance_is_rejected`.

### A1.6 Synthetic frequencies are directionally plausible but meaningless

Sample-mode frequencies were authored so that Southeast Asian loss-of-function
burden exceeds the European reference, which makes the charts legible. **No
sample value is a measurement of any real population.** Their `source_url` is a
deliberately non-resolving `example.invalid` address so a synthetic row can never
be mistaken for a cited one, and `check-data` fails outright if a sample-mode
frequency file claims a real source.

## Phase 2 — ETL, harmonisation and the warehouse

### A2.1 Malaysian autosomal frequencies are *always* continental proxies

Only AFND supplies frequencies for named Malaysian ethnic groups, and only for
`HLA-B`. For `CYP2C19`, `CYP2C9`, `VKORC1` and `SLCO1B1` there is no
Malaysian-specific open-access source, so every Malay, Chinese and Indian
frequency at those loci is a gnomAD East Asian or South Asian proxy, flagged
`is_imputed=True` with the proxy named.

**This is not a shortcoming of the implementation — it is the open-data gap the
project exists to quantify.** The honest alternative would be to report nothing
for those loci; the dishonest alternative would be to present an East Asian
frequency as a Malay measurement. The chosen option reports the estimate and
labels it, and `v_measured_frequencies` lets any consumer drop proxies entirely.

### A2.2 PharmGKB multi-gene annotations take the first gene

A PharmGKB clinical annotation occasionally lists several genes. The project
models a variant–drug pair at a single locus, so the **first** symbol is taken.

**MODELLING ASSUMPTION:** this loses the secondary locus rather than averaging
across loci or duplicating the row. Averaging would invent a frequency that
describes no real gene; duplicating would double-count the drug in the
polypharmacy engine. Dropping is the conservative option, and the count of
affected rows is small enough to inspect.

### A2.3 CPIC-only pairs are retained with a null PharmGKB level

A gene–drug pair that CPIC assigns level A but PharmGKB has not catalogued is
kept, with `pharmgkb_level` null. A CPIC level A pair is actionable whether or
not PharmGKB has a clinical annotation for it, and dropping it would understate
the screening case. The ML layer must therefore tolerate a null evidence level.

### A2.4 Source precedence is fixed and explicit

When the same `(gene, allele, population)` appears in more than one source:
measured beats imputed, then **AFND > gnomAD > CPIC**. AFND wins because it
names an actual Malaysian sample set; CPIC loses because its biogeographic
groups are the broadest aggregate. The ordering is a deliberate choice and is
applied as a deterministic sort, not by whichever source happened to load first.

### A2.5 Population shares are not renormalised to sum to 1

Malaysia's census includes Bumiputera groups and others this project does not
model, so the three modelled cohorts legitimately sum to less than 1 (0.873 in
the sample data). Renormalising would silently redistribute unmodelled
populations into the three modelled cohorts and overstate national figures.

### A2.6 Byte-identical output requires an explicit sort key per table

Every warehouse table is sorted on a declared key before writing, and
`write_table` **raises** for a table with no declared key rather than falling
back to input order. Groupby and merge ordering are not contractual across
pandas versions, so an unsorted table would silently break the Phase 9
reproducibility proof. The DuckDB file is excluded from that proof: it carries
internal allocation state, so the guarantee is made on the Parquet files, which
hold the data.

### A2.7 Two normalisation bugs worth recording

Both were caught by tests and both would have produced plausible-looking wrong
numbers rather than errors:

- **`"malay"` is a substring of `"Malaysia"`.** Resolving an AFND sample set by
  naive substring match assigned `"Malaysia Chinese"` and `"Malaysia Indian"` to
  the Malay cohort, collapsing all three ethnic groups into one. Resolution now
  prefers the mandated filename, and the keyword fallback strips the country
  name and requires word boundaries.
- **Blanket hyphen splitting corrupts molecule names.** Splitting every hyphen
  turned `peginterferon alfa-2a` into `peginterferon alfa 2a`, where the
  bare-number filter ate the `2a` and distinct interferons merged. Hyphenated
  tokens now have only pharmaceutical-form words removed from inside them.

---

*Assumptions for Phases 3-10 are appended to this file as those phases land.*
