# CathodeLLM

CathodeLLM fine-tunes CrystaLLM-π on Energy-GNoME insertion cathodes to generate crystal structures in CIF format. **Domain** learns from cathode CIFs and can complete formula prompts. **Prefix** also accepts target voltage, theoretical capacity, and discharged-state energy above hull through a numerical attention prefix.

## Results

On the formula-guided benchmark, Domain recovered **42–43 of 64** held-out structures within ten attempts per target, compared with **10 of 64** for the base model. Strict structural validity rose from **34.3% to 69.4%**. In generation without a formula, **32.2%** of attempts with correct Prefix inputs were structurally valid and contained the target working ion, compared with **25.0%** with shuffled inputs. Independent voltage and joint three-property accuracy remain unmeasured.

Across the benchmarks and discovery run, **11,620** raw CIFs were generated, **7,368** passed structural checks, and **6,775** had MatterSim energies and relaxed CIFs.

- [GPU run analysis](CRYSTALLM_PI_CATHODE_GPU_RUN_ANALYSIS.md)
- [Full project progress report](CATHODE_MATERIAL_GENERATION_PROGRESS_REPORT.md)
- [Cathode fine-tuning notebook](CrystaLLM-pi-Cathode-GPU/cathode_finetune/Cathode_CrystaLLM_Finetuning.ipynb)
- [Training and evaluation code](CrystaLLM-pi-Cathode-GPU/cathode_finetune) and [Slurm workflow](CrystaLLM-pi-Cathode-GPU/HPC)
- [Benchmark outputs](CrystaLLM-pi-Cathode-GPU/cathode_finetune/evaluation_energy_gnome), [discovery run](CrystaLLM-pi-Cathode-GPU/cathode_finetune/discovery/targets_energy_gnome), and [MatterSim CIFs and tables](crystallm_mattersim_results)
- [Checkpoint metadata and download instructions](CrystaLLM-pi-Cathode-GPU/cathode_finetune/runs_energy_gnome)

## Reproduce the experiment

Open the notebook using a Python 3.12 environment with PyTorch installed for your GPU. To run the same pipeline from the command line in a fresh output directory:

```sh
cd CrystaLLM-pi-Cathode-GPU/cathode_finetune
python -m pip install -r requirements.txt
python run_full.py --work-dir ./local-run
```

The [experiment protocol](CrystaLLM-pi-Cathode-GPU/cathode_finetune/EXPERIMENT_PROCESS.md) describes the evaluation controls. The [dataset manifest](CrystaLLM-pi-Cathode-GPU/cathode_finetune/data/prepared_energy_gnome/dataset_manifest.json) records the data revision, split counts, and hashes. The prepared Parquet splits and scaler are included.

## Attribution

The vendored CrystaLLM-π source retains its [MIT license](CrystaLLM-pi-Cathode-GPU/CrystaLLM-pi/LICENSE). Fine-tuning starts from [CrystaLLM-π Base](https://huggingface.co/c-bone/CrystaLLM-pi_base), described in [Bone et al.](https://arxiv.org/abs/2511.21299).

The prepared splits, held-out reference CIFs, and benchmark target metadata derive from [Energy-GNoME](https://github.com/paolodeangelis/Energy-GNoME/tree/19a73444729cf142aa46669a77fca675673b59c0). Preparation standardizes and tokenizes CIFs, groups related entries into splits, and normalizes the three input properties. The source [CC BY 4.0 license](CrystaLLM-pi-Cathode-GPU/cathode_finetune/data/ENERGY_GNOME_LICENSE) and [citation](CrystaLLM-pi-Cathode-GPU/cathode_finetune/data/ENERGY_GNOME_CITATION.cff) are included.
