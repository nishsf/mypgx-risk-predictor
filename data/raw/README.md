# Manual download instructions for `data/raw/`

**Nothing in this project downloads these files for you, and that is deliberate.**
PharmGKB requires accepting a licence before download. AFND requires interactive
per-population queries through a web form. Both publishers ask that their data
not be scraped. The only automation this repository performs around raw data is
checking that files are present, hashing them, and validating their schemas
(`mypgx check-data`).

A human follows the steps below, places the files at the exact paths given, and
records what they did in `provenance.csv` and `docs/data_provenance.md`.

---

## Before you start

1. Create the directory layout:

   ```
   data/raw/
   ├── provenance.csv                 # you fill this in — see "Provenance" below
   ├── pharmgkb/
   ├── cpic/
   ├── afnd/
   └── gnomad/
   data/external/                     # DOSM / NHMS tables
   ```

2. Run `mypgx check-data` at any point. It lists every expected file with
   present/absent, row count, SHA-256 and schema status, and exits 1 with a
   pointer back to this file while anything required is missing.

3. Leave `config.yaml` at `data_mode: sample` until the downloads are complete.
   Flip it to `real` only once `mypgx check-data` exits 0 in real mode.

---

## 1. PharmGKB

**Page:** <https://www.pharmgkb.org/downloads>

Download the *Clinical Annotations* and *Drug Labels* archives, unzip them, and
place these three files:

| Place at | From archive |
|---|---|
| `data/raw/pharmgkb/clinical_annotations.tsv` | `clinicalAnnotations.zip` |
| `data/raw/pharmgkb/clinical_ann_alleles.tsv` | `clinicalAnnotations.zip` |
| `data/raw/pharmgkb/drugLabels.tsv` | `drugLabels.zip` |

**Columns this project reads** (`clinical_annotations.tsv`): `Clinical Annotation ID`,
`Variant/Haplotypes`, `Gene`, `Level of Evidence`, `Phenotype Category`,
`PMID Count`, `Evidence Count`, `Drug(s)`, `Phenotype(s)`, `URL`.
PharmGKB revises its export headers from time to time. The schemas in
`src/mypgx/schemas.py` are non-strict — extra columns are fine — but a *renamed*
column will fail `check-data` loudly rather than producing silently empty
results. If that happens, update the `alias=` values in the `PharmGKB*` schemas,
do not rename the downloaded file's headers.

**Licence:** Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0).
Attribution is **required** wherever these data or anything derived from them is
displayed. PharmGKB data are for **research use** and are not a clinical
decision-support product. Record the citation in `docs/data_provenance.md`.

**Record:** download date, and the release/version string shown on the downloads
page.

---

## 2. CPIC

**Page:** <https://cpicpgx.org/genes-drugs/>

### 2a. Gene–drug pairs

Download the gene–drug pair table and place it at:

```
data/raw/cpic/cpic_gene-drug_pairs.csv
```

Columns read: `Gene`, `Drug`, `Guideline`, `CPIC Level`,
`PharmGKB Level of Evidence`, `PGx on FDA Label`.

### 2b. Per-gene allele definition and frequency tables

For **every gene listed in `config.yaml:genes`** — currently `CYP2C19`,
`CYP2C9`, `VKORC1`, `SLCO1B1`, `HLA-B` — download that gene's allele definition
table and allele frequency table from its CPIC gene page.

These are published as **XLSX spreadsheets**. There is one documented manual
conversion step: open each workbook and export the relevant sheet to CSV, so
that every input to the pipeline is plain text and therefore diffable and
hashable. Place them as:

```
data/raw/cpic/<GENE>_allele_definition_table.csv
data/raw/cpic/<GENE>_frequency_table.csv
```

with these columns (rename the spreadsheet headers to match):

- definition table: `gene`, `allele`, `rsid`, `allele_function`, `activity_value`
  — `allele_function` must be one of `no_function`, `decreased`, `normal`,
  `increased`, `unknown`
- frequency table: `gene`, `allele`, `population_group`, `frequency`,
  `sample_size_2n` — `frequency` is a proportion in `[0, 1]`, **not** a
  percentage, and `population_group` is CPIC's biogeographic group label
  verbatim (e.g. `East Asian`)

**Licence:** CPIC guidelines and supplementary tables are freely available for
research and educational use; cite the specific guideline publication for each
gene. Record the guideline DOI per gene in `docs/data_provenance.md`.

**Record:** download date and the guideline version/update date per gene.

---

## 3. AFND — Allele Frequency Net Database

**Page:** <http://www.allelefrequencies.net/> → *Classical HLA Alleles* →
*HLA Allele Frequency Search*

Run **one query per Malaysian population present in the database**, restricted to
locus `HLA-B`. At minimum the three the pipeline expects:

```
data/raw/afnd/afnd_hlab_malay.csv
data/raw/afnd/afnd_hlab_chinese.csv
data/raw/afnd/afnd_hlab_indian.csv
```

Also export any additional Malaysia-labelled sample sets you find, and add rows
for them to `provenance.csv`.

Columns read: `Allele`, `Population`, `Allele Frequency`, `Sample Size`
(and `Line` if your export includes it).

> **Record the exact sample-set name, the sample size, and the query date.**
> This is not bookkeeping. The Phase 3 bootstrap resamples the published allele
> count binomially to propagate *source sampling uncertainty* into every
> confidence interval. AFND reports **individuals (n)**; the pipeline needs
> **chromosomes (2n)**, so enter `sample_size_2n = 2 × n` in `provenance.csv`.
> A missing sample size silently narrows every CI the project reports.

**Licence:** AFND is free to use for academic and research purposes; the
database asks that you cite the AFND publication *and* the original study behind
each sample set. The sample-set names you record are what make that possible, so
copy them verbatim rather than tidying them.

---

## 4. gnomAD

**Page:** <https://gnomad.broadinstitute.org/>

Export per-variant population frequencies for the star-allele-defining variants:

| Gene | Allele | rsID | Place at |
|---|---|---|---|
| CYP2C19 | `*2` | rs4244285 | `data/raw/gnomad/gnomad_rs4244285.csv` |
| CYP2C19 | `*3` | rs4986893 | `data/raw/gnomad/gnomad_rs4986893.csv` |
| CYP2C19 | `*17` | rs12248560 | `data/raw/gnomad/gnomad_rs12248560.csv` |
| CYP2C9 | `*2` | rs1799853 | `data/raw/gnomad/gnomad_rs1799853.csv` |
| CYP2C9 | `*3` | rs1057910 | `data/raw/gnomad/gnomad_rs1057910.csv` |
| VKORC1 | `-1639G>A` | rs9923231 | `data/raw/gnomad/gnomad_rs9923231.csv` |
| SLCO1B1 | `*5` | rs4149056 | `data/raw/gnomad/gnomad_rs4149056.csv` |

Columns read: `variant_id`, `rsid`, `gene`, `genetic_ancestry_group`,
`allele_count`, `allele_number`, `allele_frequency`. Keep gnomAD's own group
identifiers (`eas`, `sas`, `nfe`, `afr`, `amr`, `mid`) — the imputation step maps
them, and rewriting them to friendlier names breaks that mapping.

`allele_number` **is** the chromosome count (2n) for that group; carry it
through unchanged.

> **Capture the gnomAD version** (for example `v4.1`) into the
> `source_version` column of `provenance.csv`. Allele frequencies move between
> gnomAD releases, so a result is not reproducible without it.

**Licence:** gnomAD data are released under CC0 / public domain, with a request
for citation of the gnomAD flagship publication.

---

## 5. OpenDOSM and NHMS — Malaysian prevalence and demography

**Pages:** <https://open.dosm.gov.my> and the National Health and Morbidity
Survey (NHMS) report from the Institute for Public Health, Ministry of Health
Malaysia.

### 5a. Disease prevalence

```
data/external/ncd_prevalence.csv
```

Columns: `indication`, `population`, `prevalence`, `age_band`, `source`,
`source_url`, `retrieved_date`, `reference_year`, `is_imputed`.

Needed for: hypertension, diabetes (type 2 diabetes mellitus),
hypercholesterolaemia, ischaemic heart disease and gout, plus the other
indications named in `data/seed/seed_gene_drug_pairs.csv`. Include the ethnic
breakdown where it is published, and use `population = national` otherwise.

`prevalence` is a **proportion in `[0, 1]`**, not a percentage. NHMS publishes
percentages — divide by 100.

> A gene–drug pair whose prevalence you cannot source must be left out, not
> estimated. Phase 6 reports such pairs with a null priority index and lists
> them in `outputs/tables/priority_index_missing_prevalence.csv`. That is the
> intended behaviour: a guessed prevalence would be fabricated data presented as
> real.

### 5b. Ethnic population shares

```
data/external/population_shares.csv
```

Columns: `population`, `share`, `population_count`, `reference_year`, `source`,
`source_url`, `retrieved_date`, `is_imputed`.

Then fill in `config.yaml`:

```yaml
cohorts:
  population_shares:
    malay: <share>
    chinese: <share>
    indian: <share>
policy:
  adult_population: <Malaysian adults 18+>
```

These are `null` on purpose. `Config.require()` raises an error naming the key
and this source rather than assuming equal ethnic shares, because an assumed
denominator would silently manufacture the headline "estimated affected
patients" figure.

---

## Provenance

Create `data/raw/provenance.csv` with one row per downloaded file:

| Column | Meaning |
|---|---|
| `file` | path relative to `data/raw/`, e.g. `afnd/afnd_hlab_malay.csv` |
| `source` | one of `PharmGKB`, `CPIC`, `AFND`, `gnomAD`, `DOSM`, `NHMS` |
| `source_url` | the exact page you opened |
| `retrieved_date` | ISO-8601, e.g. `2026-12-13` |
| `source_version` | release string, e.g. `v4.1`; blank if the source has none |
| `cohort_label` | verbatim sample-set name (AFND especially) |
| `sample_size_2n` | chromosomes sampled — **2 × individuals** for AFND |
| `licence_note` | the attribution condition attached to that source |

`data/sample/provenance.csv` is a worked example of the format. Copy its header.

Then mirror the same facts in `docs/data_provenance.md`, which is what the
Streamlit "Methods and Limitations" page renders for a reader.

---

## Known data gaps — do not paper over these

- **Orang Asli and the indigenous communities of Sabah and Sarawak** are poorly
  represented in all of the repositories above. This project does **not** model
  them. Do not substitute a Peninsular Malay or East Asian frequency for them:
  record the gap instead. It is documented in `docs/assumptions.md` and surfaced
  on the app's Methods page as a priority for local genomic initiatives.
- **Missing ethnic sub-populations** for a variant are filled with gnomAD East
  Asian (Malay, Chinese) or South Asian (Indian) proxies, flagged
  `is_imputed = True` with the proxy named in `imputation_note`, and excludable
  from every view by that single flag. A proxy is an approximation of
  convenience, never a measurement of a Malaysian population. The imputation step
  will never overwrite a real value with a proxy.

---

## Until these files are present

**Until these files are present, the project runs in `data_mode: sample` and
every number it produces is synthetic and labelled as such.**
