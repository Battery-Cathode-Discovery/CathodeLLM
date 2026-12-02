# Candidate shortlist audit

Source: `final_candidates.csv` (SHA256 `457f74e26d254c46fb2fa903d54a0ac2f9ec465b2d2a9609c16eb59b92c5d298`). Original CSV is unchanged.

- 29 configurations; 20 formulas; 29 unique IDs.
- 29/29 capacities match the all-Li extraction upper bound to within 0.2 mAh/g.
- 20 negative reported hull values: do not equate these to conventional MP energy above hull.
- No CIF column. The table alone cannot train a CIF generator.

| Column | Minimum | Maximum |
|---|---:|---:|
| Theoretical_Capacity_mAh_g | 84.29 | 531.68 |
| Theoretical_Average_OCV_V | 2.368 | 4.033 |
| Formation_Energy_eV_atom | -2.2013 | -1.6326 |
| E_hull_eV_atom | -0.1867 | 0.0227 |

## Use with the current notebook

The shortlist describes the desired output. Energy-GNoME supplies candidate CIFs and the three
training conditions of theoretical capacity, estimated average voltage and estimated discharged-state
energy above hull. Its hull labels are nonnegative. The shortlist's original reference calculations
are unavailable, so the notebook preserves the signed values and uses published training values
when setting the target range.
[Energy-GNoME dataset audit](ENERGY_GNOME_REVIEW.md)
