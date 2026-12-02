# Shared paths and environment for the HPC scripts. Sourced, not run:  source ./env.sh
# All paths below are derived from where this file sits, so another location also works.
# Override any of these by exporting it before sbatch / bash (sbatch passes your environment).

HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$HPC_DIR")"                 # .../CrystaLLM-pi-Cathode-GPU
FT_DIR="$PROJECT_DIR/cathode_finetune"
export CATHODE_FINETUNE_DIR="$FT_DIR"

# Same layout run_full.py uses, so its evaluation step finds the DDP-trained runs unchanged.
WORK_DIR="${WORK_DIR:-$FT_DIR}"
RAW_DIR="$WORK_DIR/data/raw_energy_gnome"
DATA_DIR="$WORK_DIR/data/prepared_energy_gnome"
RUNS_DIR="$WORK_DIR/runs_energy_gnome"

# Python 3.12 venv for CrystaLLM-pi (separate from the MatterGen venv, which pins other versions)
VENV="${VENV:-$PROJECT_DIR/.venv}"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
