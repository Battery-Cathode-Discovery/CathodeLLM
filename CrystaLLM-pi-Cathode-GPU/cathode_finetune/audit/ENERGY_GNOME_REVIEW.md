# Energy-GNoME, Materials Project electrodes and LeMat

Checked 2026-11-19.

## Public Energy-GNoME cathode release

We retrieved the nine `candidates.json` tables and their recursive Git tree manifests under
`data/final/cathodes/insertion`. By joining `Material Id` to the CIF filename within each ion
directory, we verified **21,243 candidate–ion rows** across **20,454 distinct material IDs**.
Every row had a matching CIF filename and finite values for all three relevant fields.
There were 772 material IDs in more than one ion group, and each repeated ID had the same
CIF Git blob across its groups.

| Working ion | Rows with all three fields and a matching CIF |
|---|---:|
| Al | 6,280 |
| Ca | 1,128 |
| Cs | 4,634 |
| K | 1,327 |
| Li | 413 |
| Mg | 888 |
| Na | 779 |
| Rb | 3,559 |
| Y | 2,235 |
| Total | 21,243 |

Al, Cs, and Rb account for 68.1% of the rows. We downloaded and parsed the first CIF listed
in each ion table. All nine matched the table's reduced composition. The remaining CIF checks
covered filename presence and Git blob identity for repeated IDs.

[Public release tables and CIFs](https://github.com/paolodeangelis/Energy-GNoME/tree/main/data/final/cathodes/insertion) · [Database counts](https://paolodeangelis.github.io/Energy-GNoME/about_db/)

## What the labels measure

| Public field | Label definition |
|---|---|
| `Average Voltage (V)` | Model prediction relative to the working-ion metal reference |
| `Gravimetric capacity (mAh/g)` | Theoretical capacity from the working-ion content and assigned charge in the crystal |
| `Stability discharge (eV/atom)` | Model prediction of discharged-state energy above hull |

The published tables provide a candidate CIF and these numerical labels. The capacity
calculation uses all working ions counted in the cell. The Materials Project workflow uses
the extraction interval of a documented insertion reaction between two endpoints. The paper
trained the Energy-GNoME property predictors on MP data and reports performance by ion.
For example, its held-out lithium discharged-state hull predictor had an R² of 0.263.
[Energy-GNoME paper, Tables 3–4 and Eq. 1](https://iris.polito.it/retrieve/0b5d3099-8fa7-401b-a173-a10684a6e59f/EnergyGNoME-main.pdf) · [Dashboard field definitions](https://paolodeangelis.github.io/Energy-GNoME/apps/cathodes/userguide/)

## Fit for the cathode fine-tune

The current notebook uses Energy-GNoME's published candidate labels. It trains on theoretical
capacity, predicted voltage, and predicted discharged-state hull energy. The release is pinned to
`19a73444729cf142aa46669a77fca675673b59c0`. In the full 413-row lithium subset, 375 CIFs fit the
base model's text context and 38 exceeded it. The prepared count across all nine ions is pending.
MP Insertion Electrodes also provides calculated reaction labels and both endpoint IDs.
[MP sample audit](MP_VS_LEMAT_SAMPLE_REVIEW.md) · [MP API definition](https://materialsproject.github.io/api/_modules/mp_api/client/routes/materials/electrodes.html)

LeMat-BulkUnique provides structures and energies. The separate DFT-Hull-All release provides
`dft_hull` by `immutable_id`. The inspected releases contain no ready-made reaction voltage
or capacity labels and give no count of cathodes with both labels. LeMat already supplies
structural knowledge through the pretrained CrystaLLM-π backbone.
[LeMat-BulkUnique](https://huggingface.co/datasets/LeMaterial/LeMat-BulkUnique/viewer) · [LeMat DFT-Hull-All](https://huggingface.co/datasets/LeMaterial/LeMat-Bulk-DFT-Hull-All) · [CrystaLLM-π paper](https://arxiv.org/html/2511.21299v3#S5)
