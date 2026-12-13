# Data provenance

Every numeric frequency, prevalence and evidence level in this project carries
provenance columns — `source`, `population`, `is_imputed`, `source_url`,
`retrieved_date` — enforced by `AlleleFrequencySchema` in
[`src/mypgx/schemas.py`](../src/mypgx/schemas.py). Nothing enters the pipeline
without saying where it came from.

## Current state

| | |
|---|---|
| **Active data mode** | `sample` |
| **What that means** | Every figure in this repository is **synthetic** and labelled `SYNTHETIC_SAMPLE`. No real third-party data is committed or redistributed here. |
| **To use real data** | Follow [`data/raw/README.md`](../data/raw/README.md), then set `data_mode: real` in `config.yaml`. |

Run `mypgx check-data` to see the current files with their SHA-256 digests, row
counts and schema status.

---

## Source register

Fill the `Retrieved` and `Version` columns in when you download. The machine-
readable equivalent is `data/raw/provenance.csv`, which `check-data` validates
against `ProvenanceSchema`.

| Source | What it provides | Licence / attribution | Retrieved | Version |
|---|---|---|---|---|
| **PharmGKB** <br> <https://www.pharmgkb.org/downloads> | Clinical annotations (levels 1A–4), per-genotype allele annotations, regulator drug-label annotations | **CC BY-SA 4.0 — attribution required** wherever these data or derivatives are displayed. Research use; not a clinical decision-support product. | _not yet_ | _not yet_ |
| **CPIC** <br> <https://cpicpgx.org/genes-drugs/> | Gene–drug pair levels, per-gene allele definitions and allele frequencies by biogeographic group | Freely available for research and education; cite the specific guideline publication (DOI) per gene. | _not yet_ | _not yet_ |
| **AFND** <br> <http://www.allelefrequencies.net/> | HLA-B allele frequencies for Malaysian populations, with verbatim sample-set names and sample sizes | Free for academic and research use; cite the AFND publication **and** the original study behind each sample set. | _not yet_ | _not yet_ |
| **gnomAD** <br> <https://gnomad.broadinstitute.org/> | Population allele frequencies for the star-allele-defining variants; source of the EAS/SAS imputation proxies | CC0 / public domain, with a request to cite the gnomAD flagship publication. | _not yet_ | _not yet_ |
| **OpenDOSM / DOSM** <br> <https://open.dosm.gov.my> | Ethnic population shares; adult population denominator | Open data licence; attribute the Department of Statistics Malaysia. | _not yet_ | _not yet_ |
| **NHMS** (Institute for Public Health, MOH Malaysia) | National non-communicable disease prevalence, with ethnic breakdown where published | Cite the specific NHMS report and year. | _not yet_ | _not yet_ |

### Citation block

Reproduce these in the README and anywhere results are presented. The PharmGKB
and AFND attributions are licence conditions, not courtesies.

**PharmGKB.** Whirl-Carrillo M, Huddart R, Gong L, Sangkuhl K, Thorn CF, Whaley
R, Klein TE. "An Evidence-Based Framework for Evaluating Pharmacogenomics
Knowledge for Personalized Medicine." *Clinical Pharmacology & Therapeutics*
110(3):563-572 (2021). PharmGKB data are made available under the **Creative
Commons Attribution-ShareAlike 4.0 International licence (CC BY-SA 4.0)**;
<https://www.pharmgkb.org>.
*Licence condition:* any redistributed table derived from PharmGKB data must
carry the same CC BY-SA 4.0 licence and this attribution. That includes the
`gene_drug_annotations` table and anything downstream of it.

**CPIC.** Clinical Pharmacogenetics Implementation Consortium;
<https://cpicpgx.org>. CPIC is funded by the US National Institutes of Health.
Cite the **specific gene-drug guideline** consumed, not the consortium alone --
for this project's five genes those are the CPIC guidelines for
clopidogrel/CYP2C19, warfarin/CYP2C9-VKORC1, statins/SLCO1B1, allopurinol/HLA-B
and carbamazepine/HLA-B, each with its own DOI and version date.

**AFND.** Gonzalez-Galarza FF, McCabe A, Santos EJMD, Jones J, Takeshita L,
Ortega-Rivera ND, Cid-Pavon GMD, Ramsbottom K, Ghattaoraya G, Alfirevic A,
Middleton D, Jones AR. "Allele frequency net database (AFND) 2020 update: gold-
standard data classification, open access genotype data and new query tools."
*Nucleic Acids Research* 48(D1):D783-D788 (2020);
<http://www.allelefrequencies.net>.
*Licence condition:* cite **both** AFND and the original study behind each
population sample set used. AFND is an aggregator; the measurement belongs to
the contributing study, and citing only the aggregator misattributes it.

**gnomAD.** Chen S, Francioli LC, Goodrich JK, Collins RL, Kanai M, Wang Q, et
al. "A genomic mutational constraint map using variation in 76,156 human
genomes." *Nature* 625:92-100 (2024); <https://gnomad.broadinstitute.org>.
Released for free use without restriction, with a request to cite the flagship
publication. Record the **version** of each extract (for example v4.1) in
`provenance.csv`: allele frequencies change between releases, and a figure
without a version is not reproducible.

**DOSM / OpenDOSM.** Department of Statistics Malaysia, population and
demography releases; <https://open.dosm.gov.my>. Attribute the Department of
Statistics Malaysia and record the reference year.

**NHMS.** National Health and Morbidity Survey, Institute for Public Health,
Ministry of Health Malaysia. Cite the specific survey report and year, since the
prevalence of every indication in this project is survey-year-specific.

### What this project adds, and under what terms

The code is MIT (see `LICENSE`). The **derived tables are not**: anything
containing PharmGKB-derived evidence levels inherits CC BY-SA 4.0. In practice
that means `gene_drug_annotations.parquet`, `risk_gap.parquet`,
`priority_index.parquet` and the CSVs built from them are share-alike when the
pipeline runs in `real` mode. In `sample` mode they contain no third-party data
at all -- the synthetic rows are this project's own invention, and are labelled
as such precisely so the distinction stays legible.

---

## Synthetic sample dataset

`data/sample/` mirrors the filenames and column schemas of `data/raw/` exactly,
so the entire pipeline runs end to end on a fresh clone with zero downloads.

- Every row is tagged `source = SYNTHETIC_SAMPLE` and `is_imputed = True`.
- `source_url` is `https://example.invalid/synthetic-sample-data` — a
  deliberately non-resolving address, so a synthetic row can never be mistaken
  for one with a real citation.
- `retrieved_date` is the date the sample was authored, not a download date.
- Frequencies are **directionally plausible** — Southeast Asian loss-of-function
  burden exceeds the European reference, so charts look sensible — but no value
  is a measurement of any real population, and none should be quoted.
- `mypgx check-data` fails outright if any sample-mode frequency file claims a
  real source or carries `is_imputed = False`.

### Deliberate properties of the sample data

| Property | Why it is there |
|---|---|
| ~106 clinical annotations across 18 genes | Phase 5 groups CV folds by gene; five genes would not form five folds |
| Levels 1A/1B are a ~25% minority | Reproduces the real class imbalance that makes PR-AUC the primary metric |
| `clopidogrel` and `omeprazole` both map to `CYP2C19` | Makes the Phase 4 correlation correction non-trivial |
| `warfarin` maps to both `VKORC1` and `CYP2C9` | Exercises the multi-gene regimen group path |
| `B*58:01` absent from `afnd_hlab_indian.csv` | Forces Phase 2's gnomAD SAS proxy imputation path to run |
| Drugs present with no PGx evidence | Phase 4 must list them, never silently drop them |

---

## Identifiers transcribed by hand

`data/seed/drug_synonyms.csv` carries WHO ATC codes transcribed by hand. Every
such row is flagged `needs_verification = true`, and `mypgx check-data` reports
the count. They are **not** confirmed mappings until a human checks them against
the WHO ATC index.

`rxnorm_cui` is left **empty** rather than guessed. An invented identifier that
happens to resolve to the wrong drug is worse than a missing one, and Phase 5's
`drug_atc_level1` feature only needs the ATC letter.

---

## Imputation policy

When a Malaysian ethnic sub-group has no recorded frequency for a variant:

| Sub-group | Proxy |
|---|---|
| Malay | gnomAD East Asian (`eas`) |
| Chinese | gnomAD East Asian (`eas`) |
| Indian | gnomAD South Asian (`sas`) |

Imputed rows carry `is_imputed = True` and name the exact proxy in
`imputation_note` (e.g. `"gnomAD EAS proxy for malay"`). The schema **rejects**
an imputed row whose `imputation_note` is empty, because an unlabelled proxy is
indistinguishable from a measurement. Imputation never overwrites a real value,
and every downstream consumer can exclude imputed rows with that single flag.

**Orang Asli and the indigenous communities of Sabah and Sarawak are not
modelled and are not proxied.** Open-access allele frequency data for these
populations remain limited in global repositories. The gap is recorded as a
priority for local genomic initiatives rather than filled with a Peninsular
Malay or East Asian stand-in.
