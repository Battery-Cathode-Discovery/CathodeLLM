# CathodeLLM checkpoints

Six runs are available for the completed experiment. Domain and Prefix each use seeds 42, 43, and 44. Each run keeps the model configuration, tokenizer files, dataset manifest, validation metrics, and training configuration here.

The `model.safetensors` files are packaged separately for distribution through [GitHub Releases](https://github.com/Battery-Cathode-Discovery/CathodeLLM/releases). Extract the selected archive from the repository root to place the weights and matching metadata in `CrystaLLM-pi-Cathode-GPU/cathode_finetune/runs_energy_gnome/<run>/`. Keep the tokenizer and model configuration in `final/` and keep `scaler.json` at the run root for Prefix inference.

The base model is [CrystaLLM-π Base](https://huggingface.co/c-bone/CrystaLLM-pi_base), revision `09d52e3dfc49b614e4ddc534b70e653d675f6147`, released under MIT. The normalized property inputs use the scaler from the [Energy-GNoME prepared dataset](../data/prepared_energy_gnome/).
