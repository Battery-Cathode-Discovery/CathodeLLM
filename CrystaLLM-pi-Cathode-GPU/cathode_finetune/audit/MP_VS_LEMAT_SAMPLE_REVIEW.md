# Live sample inspection: MP versus LeMat (2026-11-19)

No training run. Only small read-only source samples and software checks.

## What was inspected

- Official MP insertion-electrode API: 30 initial records plus five targeted records per
  working ion; **80 responses, 54 unique carrier/endpoint combinations** after deduplication.
- All **54/54** have finite average voltage, gravimetric capacity and discharged-state hull labels.
- Ten discharged structures were fetched from MP core: **10/10 parsed and matched the source
  formula**. A complete electrode record also contains original computed-entry structures.
- Twenty current thermo records for ten discharge IDs were compared: **10/10** discharge hull
  labels agree with GGA_GGA+U within 1e-4 eV/atom. Some also match the mixed r2SCAN family, so
  agreement alone does not make the two references interchangeable.
- Both endpoints of one full electrode record were explicitly verified against GGA_GGA+U.
  Its source entries also show GGA+U calculations and MP2020 corrections.
- LeMat-BulkUnique `unique_pbe`: actual first-rows response with **93 records** and schema.
- LeMat-Bulk-DFT-Hull-All `default/train`: actual first-rows response with **100 records** and schema.

## Additional offline checks

All 54 distinct sampled reactions passed formula-level host equivalence and capacity
recalculation using the recorded extraction interval and carrier charge. The saved KFePO4F
discharge structure was successfully converted, augmented and tokenized with the vendored pi
tokenizer (874 tokens and zero unknown tokens). This is a sample pipeline compatibility check.
Role selection, full-snapshot reference checks and post-preparation coverage remain open.

## Official API counts observed

These are **insertion electrode records**, not verified cathodes and not final training rows.

| Working ion | Source records |
|---|---:|
| Li | 2774 |
| Na | 416 |
| K | 164 |
| Mg | 1968 |
| Ca | 625 |
| Zn | 434 |
| Al | 143 |
| Rb | 83 |
| Cs | 81 |
| Y | 159 |
| Total | 6847 |

API schema version 0.88.3; complete sample builder metadata identifies database 2026.09.28.
Samples are not a statistically representative survey of all records. Their first-row ordering
can bias composition and stability distributions. Do not extrapolate acceptance rates.

## Which labels does LeMat have?

BulkUnique sample: structure coordinates/lattice/species, composition, energies, forces,
stress and related descriptors. No voltage, capacity or battery reaction columns.

The separate DFT-Hull-All sample has `dft_hull` and several MLIP hull/energy estimates, joined
by immutable_id. This can supply stability information, but it still has **no reaction voltage
or capacity**. It is inaccurate to say all LeMat datasets lack hull values; it is also inaccurate
to treat a general hull-labelled crystal as a battery-labelled cathode.

## Source decision

**Select MP insertion-electrode reactions with matched structures for the three-label task.**
Reuse the LeMaterial-pretrained pi base. LeMat remains a structural foundation or a possible
additional structure source with carefully matched reaction labels, not the ready-made source
of all three conditions. No Energy-GNoME data is used.

The source is now sample-verified as suitable in schema. A complete cathode training corpus
is not yet confirmed: role selection must exclude anodes/unknowns; verify full endpoint/reference
joins, deduplicate host families, then report final counts and property coverage.

## Issues found and code changes

The live API omitted its computed battery_id property and returned null thermo_type in all
54 unique sampled reactions. The extractor now provides an explicitly identified local stable
fingerprint when needed, preserving its origin. For null reference metadata it requires BOTH
endpoint hull labels to agree with the explicitly selected GGA_GGA+U reference; source nulls
and verification status remain recorded. Missing/ambiguous/mismatched references are rejected.
It does not infer a reference just from zero hull values or silently invent a method label.

## Reproducible evidence

Raw sampled electrode/thermo/structure JSONs: `mp_sample/`. No API credential is saved there.
Count summary: MP_LIVE_SAMPLE_SUMMARY.json. LeMat inspected schema: lemat_schema_inspection.json.
The original shortlist CSV remains unchanged. Software-only tests include the live schema edge
cases, but the actual full dataset preparation and training have not been run.

## Primary sources

- https://api.materialsproject.org/materials/insertion_electrodes/
- https://materialsproject.github.io/api/_modules/mp_api/client/routes/materials/electrodes.html
- https://huggingface.co/datasets/LeMaterial/LeMat-BulkUnique/viewer
- https://huggingface.co/datasets/LeMaterial/LeMat-Bulk-DFT-Hull-All
