# Cathode candidate generation with CrystaLLM-π

## Goal

Give the model three target values and generate crystal structures as CIFs. Compare the generated
candidates with vanilla π to see whether fine-tuning improves structural quality and whether the
requested values steer the outputs.

## Data and model

**Energy-GNoME** supplies **21,243 candidate–ion rows across 20,454 distinct material IDs and nine
working ions**. Each published row has the three fields below and a matching CIF filename. The
theoretical capacity follows the same full working-ion-content approach as our shortlist. The
working ion, formation energy, and prediction deviations are available as metadata.
[Dataset audit](audit/ENERGY_GNOME_REVIEW.md)

| Input | Energy-GNoME field | Meaning |
|---|---|---|
| Voltage | `Average Voltage (V)` | Predicted average voltage relative to the working-ion metal |
| Capacity | `Gravimetric capacity (mAh/g)` | Theoretical capacity calculated from the working-ion content and assigned charge |
| Stability | `Stability discharge (eV/atom)` | Predicted discharged-state energy above hull |

The starting checkpoint is **`c-bone/CrystaLLM-pi_base`**, pretrained on cleaned LeMaterial CIFs.
We fine-tune it on the Energy-GNoME structures. In the conditioned model, π’s Prefix encoder
turns the three normalized values into attention keys and values. The model learns to predict
the next CIF token, with loss averaged per CIF.
[Model card](https://huggingface.co/c-bone/CrystaLLM-pi_base) · [π paper](https://arxiv.org/html/2511.21299v3)

## Prepare and train

1. Download the pinned Energy-GNoME release and join candidates to their CIFs by material ID
   within each ion table. Check formulas, site ordering, carrier presence, finite labels, and
   compatibility with π’s **1,024-token** context. Record rejected CIFs and their reasons.
2. Split by groups of shared material IDs and reduced formulas, using **70% train, 15% validation,
   and 15% test** as the target group proportions. Fit the property scaler on training rows.
3. Train the cathode-only and conditioned models with seeds **42, 43, and 44** for **six jobs**.
   Each job starts from the same π base, runs for up to **30 epochs**, and selects the best
   checkpoint by validation loss with early stopping. [Configuration](config.json)

## Compare and score

| Generation setting | What it measures |
|---|---|
| Vanilla π | Performance of the released checkpoint |
| Cathode-only π | Effect of fine-tuning on cathode CIF text |
| Conditioned π | Effect of supplying the requested properties |
| Conditioned π with shuffled targets | Sensitivity to the requested values, using the same trained Prefix checkpoint |

Each setting gets the same held-out examples and sampling budget. **Property-only generation**
uses up to 32 target triples. **Formula-prompted recovery** uses up to 64 held-out candidate rows.
Both use 10 attempts per example and seed. The script reports structural validity, uniqueness,
and novelty relative to the fine-tuning train split. Formula recovery also reports composition
and structure matches.

The three-property comparison uses independent estimates for each generated CIF. Put
`candidate_results.parquet` beside the corresponding `generations.json` with the generation ID,
working ion, scoring method, CIF SHA-256, and three property values. The scorer reports coverage,
per-property error, and how often a candidate meets all three tolerances (**0.25 V, 20 mAh/g,
and 0.025 eV/atom**). [Required scoring columns](README.md#score-candidate-outputs)

## Run on the GPU

Copy `cathode_finetune/` and `CrystaLLM-pi/` side by side. Run these commands from the project
directory on a CUDA host with Python 3.12, CUDA-enabled PyTorch, Git, and internet access.

```sh
cd cathode_finetune
python -m pip install -r requirements.txt
python run_full.py
```

The script downloads the checkpoint and dataset. It saves prepared splits in
`data/prepared_energy_gnome/`, checkpoints in `runs_energy_gnome/`, comparison results in
`evaluation_energy_gnome/`, and an example target-driven generation in `discovery/`. Once the
independent estimates are available, run `python run_full.py --score-only`.
[Full-run script](run_full.py) · [Notebook](Cathode_CrystaLLM_Finetuning.ipynb)

The public inventory and local preparation were checked. The lithium subset yielded
**375 usable CIFs out of 413**, and **17 software checks** passed. Full nine-ion preparation,
CUDA training, and target-hit results are pending. [Validation](VALIDATION.md)
