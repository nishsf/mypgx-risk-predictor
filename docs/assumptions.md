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

---

*Assumptions for Phases 1-10 are appended to this file as those phases land.*
