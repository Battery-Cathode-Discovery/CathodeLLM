# Cathode candidate fine-tuning with CrystaLLM-π

Open [Cathode_CrystaLLM_Finetuning.ipynb](Cathode_CrystaLLM_Finetuning.ipynb) on the remote GPU
host. The notebook prepares Energy-GNoME cathode candidate CIFs and continues training from the
released CrystaLLM-π base using its numerical Prefix attention. It compares vanilla π, cathode
fine-tuning, and Prefix with requested or shuffled targets.
[π conditioning paper](https://arxiv.org/html/2511.21299v3) · [π training docs](https://c-bone-ucl.github.io/CrystaLLM-pi/training/)

## Dataset and conditions

The pinned Energy-GNoME release has 21,243 candidate–ion rows across 20,454 distinct material IDs
and nine working ions. Every published row has the three fields below and a matching CIF filename.
Usable training counts depend on CIF and tokenizer checks.
[Full release audit](audit/ENERGY_GNOME_REVIEW.md) · [Published data](https://github.com/paolodeangelis/Energy-GNoME/tree/main/data/final/cathodes/insertion)

| Model input | Published field | Meaning |
|---|---|---|
| `average_voltage_V` | Average Voltage (V) | Model estimate relative to the working-ion metal |
| `capacity_mAh_g` | Gravimetric capacity (mAh/g) | Theoretical capacity from working-ion content and assigned charge |
| `ehull_discharge_eV_atom` | Stability discharge (eV/atom) | Model estimate of discharged-state energy above hull |

The three normalized numbers go into the Prefix encoder. Working ion, formation energy, classifier
confidence, and prediction deviations are available as metadata. The source spans Li, Na, Mg, K, Ca,
Cs, Al, Rb, and Y. The notebook treats the source entries as screened cathode candidates.
[Label definitions](https://paolodeangelis.github.io/Energy-GNoME/apps/cathodes/userguide/) · [Energy-GNoME paper](https://www.sciencedirect.com/science/article/pii/S2666546825001375)

The shortlist is a reference for the output format. Its theoretical capacities match the all-Li
extraction calculation. Twenty of its 29 rows have signed negative hull values. The Energy-GNoME
condition uses the published nonnegative values, so keep the reference convention in mind when
choosing targets. The previous evaluation archive provides hull and structure metrics.
[Shortlist audit](audit/CANDIDATE_DATASET_AUDIT.md)

## Run on the remote host

Copy this directory and sibling `CrystaLLM-pi` to the remote host. Create a Python 3.12 environment,
install a PyTorch build for the host CUDA version, and install `requirements.txt`. The Energy-GNoME
download uses Git and public access.

Run the complete experiment from this directory.

```sh
python -m pip install -r requirements.txt
python run_full.py
```

The command downloads and prepares Energy-GNoME, trains the cathode-only and Prefix models with
three seeds each, and compares the four π generation settings. It saves training runs under
`runs_energy_gnome/`, comparisons under `evaluation_energy_gnome/`, and custom-target generation
under `discovery/`. It uses an observed target triple for the discovery run. Rerunning reuses
completed jobs and resumes training where Trainer saved a checkpoint. Use `--work-dir PATH` for
separate experiment outputs.

Preparation checks CIF formula agreement, site ordering, carrier presence, finite labels and token
length. A long CIF is recorded in `rejected.json` with its reason. All rows sharing a material ID or
reduced composition stay in the same split. Normalization is fitted only on training rows. The
manifest records the source commit, table hashes, split counts, and checkpoint revision. Review the
counts and property ranges before choosing targets.

For interactive use, open the notebook in the same environment. Section 5 trains on CUDA.
Section 6 compares models on held-out requests. Section 7 generates CIFs from your three values
in physical units. Section 8 summarizes the supplied property estimates.

## Score candidate outputs

To score the three properties, place `candidate_results.parquet` beside each arm's
`generations.json`. Supply one row per scored generation.

| Field | Value |
|---|---|
| `generation_id` | ID from the generation manifest |
| `working_ion` | Ion used to estimate the candidate's properties |
| `method` | Identifier for the same documented estimator across comparison arms |
| `cif_sha256` | SHA-256 of the corresponding generated `<generation_id>.cif` |
| Three condition columns above | Estimates for that generated CIF, in physical units |

Use one scoring protocol across arms, with a documented ion selection rule and nonnegative hull
convention. The code validates the file hash and ion, then reports coverage, per-property error, and
the fraction of generation attempts that hit all three tolerances. The estimator is a separate input
to the scorer. After adding the estimates, run `python run_full.py --score-only` from this directory.

[Validation](VALIDATION.md) records the local checks. The earlier Materials Project workflow
remains available through `dataset.py` and `curate_roles.py`, with its own reaction-based labels.
