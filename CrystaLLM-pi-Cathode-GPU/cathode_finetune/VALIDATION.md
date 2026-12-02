# Energy-GNoME revision — 2026-11-19

The full-run command and notebook share the training and comparison functions. A simulated
full run exercised all six training jobs and 24 evaluations. It recovered from an interrupted
evaluation, reused completed jobs, and scored candidate estimates separately. The current
suite passed 17 software checks, excluding the two tests that fit a model or backpropagate.

The active notebook uses the published Energy-GNoME candidate labels. The v5 preparation and
discovery paths use three numerical inputs with working ion as metadata. The candidate scorer
matches independent estimates to the generated CIF by hash and checks ion compatibility.

The pinned download was exercised on the 413 published Li entries. Using the published π
configuration and tokenizer, preparation accepted 375 and logged 38 CIFs exceeding 1,024 tokens.
The resulting split counts were 263 train, 56 validation, and 56 test. A separate check took one
published CIF per ion through preparation. Eight fit the model context and one exceeded it.
The full release inventory was verified at the table and filename level across nine ions. The
all-ion prepared dataset and trained checkpoints are pending.

Checks also covered candidate preparation, repeated-material grouping, missing CIFs, matched
generation controls, candidate scoring, legacy MP checks, and a forward-only Prefix encoder check.
All 25 notebook cells and the Python modules passed validation. Model weights and full CUDA training
remain part of the remote run.

## Earlier Materials Project experiment design review

The model follows CrystaLLM-pi's numerical Prefix approach. It fine-tunes from
the published pi base on discharged CIFs paired with voltage, recorded-reaction
capacity and conventional energy above hull. The source is MP insertion-electrode
reactions across working ions. Carrier identity is recorded as metadata.

The notebook now runs a matched property-only discovery comparison across vanilla pi,
domain fine-tuning, correct Prefix conditions and shuffled Prefix conditions. The
default budget uses up to 12 distinct observed target triples and favours coverage
in normalized property space. Formula-prompted recovery remains a separate benchmark.
Independent property scoring checks structure correspondence, the carrier extraction
interval, capacity and declared hull reference. Results still require external reaction
evaluations on the generated structures.

Twelve software checks passed in 6.69 seconds. These included a forward-only
Prefix encoder check, fixture-based dataset preparation, a matched generation
orchestration check using mock models, and scoring checks for incompatible endpoint
pairs, capacity and hull reference. All 25 notebook cells validated and Python
modules compiled. From the saved real samples, 54/54 reaction capacities and host
compositions agreed with the endpoint formulas. One embedded KFePO4F CIF passed
pi augmentation and tokenization with 874 tokens and zero unknown tokens.

The full role-labelled cathode split, actual label coverage, trained model and independent
scores remain pending. No model training or live fetch ran during this review.

## Earlier checks

# Current verification: live source sampling, 2026-11-19

A small authenticated MP source inspection was completed, without training or a full source
download. See audit/MP_VS_LEMAT_SAMPLE_REVIEW.md: 54 distinct sampled reactions have all three
finite labels; ten structure joins parsed and matched formulas; source counts total 6,847
insertion electrodes across ten working ions. Both endpoint references were explicitly checked
for one complete real electrode. LeMat sample/schema inspection covered 93 BulkUnique rows
and 100 DFT-Hull-All rows. These samples do not establish full cathode-role coverage.

**11 software checks passed** in 6.64 seconds after fixes for omitted identifiers and null
reference metadata. Notebook schema and code-cell syntax validation and Python compilation
passed. No model fitting was run. Source samples contain no saved credential.

## Historical verification below

# Current revision: v4, exactly three numerical conditions

No training or live dataset download was run. **10 data/interface checks passed** in 7.15
seconds. Tests verify that working-ion metadata does not affect the conditioning vector,
that generation encoding works without working-ion input, and that the actual pi PrefixEncoder
accepts exactly three numerical channels in a tiny forward-only check (no fitting/backward).
Multi-ion/oxygen-free dataset preparation, charge-aware metadata checks, cathode-role manifests,
normalization, padding and independent evaluation joins were also checked with synthetic fixtures.
These are software checks, not scientific results. Notebook schema/code validation and Python
compilation passed. Older ion-conditioned checkpoint specifications are rejected.

See DATASET_STATUS.json: the source and schema are selected, but no authenticated source
population, actual role manifest, final counts or training-corpus adequacy have been verified.

## Historical checks below — not the current dataset specification

# Current revision: v3 multi-ion insertion, 2026-11-19

No training was run for this revision. **9 data/interface tests passed** in 6.02 seconds,
including data-only preparation of 32 oxygen-free fixture reactions across Li, Na, Mg and Al,
with cathode-role provenance, shared-host grouped splits, charge-corrected capacities, three
numerical conditions and a categorical ion vocabulary. These are synthetic software fixtures,
not a real multi-ion cathode corpus. Notebook validation and Python compilation passed.

Source role labels and actual multi-ion counts are not yet verified/downloaded. A sourced
role manifest is required; the export tool creates a blank review table and never guesses roles.
V3 checkpoints, model dimensions and per-ion target support have not been trained/benchmarked.
The revision covers insertion mechanisms only and makes no exhaustive cathode claim.

The sections below record historical validation of earlier scopes.

# Verification — cathode protocol v2, 2026-11-19

## This revision: no model training run

- Audited the unchanged `final_candidates.csv`: 29 configurations, 20 formulas, 20 negative
  reported hull energies, and 29/29 capacities numerically consistent with all-Li extraction
  within 0.2 mAh/g. Results and source hash are in audit/.
- **8 data/interface tests passed** in 6.00 seconds. These cover the three required labels,
  missing volume labels, nonfinite/negative hull rejection, host/Li checks without an oxygen
  requirement, transitive grouping, train-only scaling, reporting, condition-preserving padding,
  and independent-property joins/coverage.
- The data-only preparation regression uses explicitly synthetic fluoride fixtures (no oxygen),
  a mocked configuration download and no model object. It accepts all eight eligible fixtures,
  produces three normalized condition columns, preserves absent volume descriptors, and rejects
  a mismatched formation-energy reference. These fixtures are tests, never actual training data.
- Notebook nbformat schema validation passed: 23 cells. All code cells parse.
- Python compilation passed. No checkpoint was fitted, no generation campaign was run and no
  real dataset/model download was initiated for this revision.

Reproduce the checks without training:

```bash
python -m pytest tests/test_core.py tests/test_dataset_v2.py \
  tests/test_integration.py::test_collator_conditions_and_padding \
  tests/test_integration.py::test_independent_property_join_and_coverage -q
```

## Earlier v1 verification (historical, not v2 training evidence)

The earlier four-condition implementation passed 10 tests, including tiny model transfer,
backpropagation, save/reload, fixture training and generation. Those results do not establish
performance of this revised three-condition cathode task. No v1 checkpoint or scaler is reused.

## Not verified here

- Live authenticated MP population/counts and post-filter coverage: requires the user's key.
- Provenance of the shortlist's OCV and signed hull calculations: original reactions, energies
  and reference phase diagrams were not found in this workspace.
- Actual pi base checkpoint download/transfer in the revised workflow.
- Full real-data training, hardware fit, model accuracy, or independent battery-property/DFT
  evaluation. No real trained model results are included in the notebook.

Key installed versions are in tested-versions.txt. Upstream pymatgen/spglib issue deprecation
warnings in software tests. Use a separate Python environment on the remote GPU host.
