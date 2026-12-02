#!/bin/bash
# One-time setup on the LOGIN node (needs internet; compute jobs run with HF_HUB_OFFLINE=1):
#   1. Python 3.12 venv with CUDA PyTorch + cathode_finetune/requirements.txt
#   2. Energy-GNoME cathode data (pinned git revision) -> data/raw_energy_gnome
#   3. dataset preparation (CIF checks, splits, scaler)  -> data/prepared_energy_gnome
#   4. CrystaLLM-pi base weights into $HF_HOME
# Rerunnable: finished steps are skipped.
#   cd .../CrystaLLM-pi-Cathode-GPU/HPC && bash 00_setup_login.sh
# Options:  PYTHON=/path/to/python3.12   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
#           PINNED=0 (use requirements ranges instead of tested-versions.txt)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.sh
echo "project $PROJECT_DIR | work $WORK_DIR | venv $VENV | HF_HOME $HF_HOME"

# ---- 1. environment ---------------------------------------------------------------------------
if [ ! -x "$VENV/bin/python" ]; then
    PYTHON="${PYTHON:-$(command -v python3.12 || true)}"
    if [ -n "$PYTHON" ]; then
        "$PYTHON" -m venv "$VENV"
    else
        # No python3.12 on PATH (the MatterGen venv is 3.10): let uv fetch a standalone 3.12
        UV="$(command -v uv || true)"
        if [ -z "$UV" ]; then
            python3 -m pip install --user --quiet uv
            UV="$HOME/.local/bin/uv"
        fi
        "$UV" venv --python 3.12 --seed "$VENV" || {
            echo "Could not get Python 3.12. Try 'module avail python' and rerun with PYTHON=/path/to/python3.12" >&2
            exit 1; }
    fi
fi
source "$VENV/bin/activate"
python - <<'EOF'
import sys
assert sys.version_info[:2] == (3, 12), f"venv is Python {sys.version.split()[0]}, need 3.12"
EOF
python -m pip install --upgrade pip
if ! python -c "import torch, sys; sys.exit(0 if torch.version.cuda else 1)" 2>/dev/null; then
    if [ -n "${TORCH_INDEX_URL:-}" ]; then
        python -m pip install "torch>=2.13,<3" --index-url "$TORCH_INDEX_URL"
    else
        python -m pip install "torch>=2.13,<3"      # PyPI Linux wheels ship with CUDA
    fi
fi
if [ "${PINNED:-1}" = 1 ]; then
    grep -v '^torch==' "$FT_DIR/tested-versions.txt" > "$VENV/constraints.txt"
    python -m pip install -r "$FT_DIR/requirements.txt" -c "$VENV/constraints.txt"
else
    python -m pip install -r "$FT_DIR/requirements.txt"
fi
python -c "import torch, transformers; print('torch', torch.__version__, 'CUDA', torch.version.cuda, '| transformers', transformers.__version__)"

# ---- 2 + 3. data ------------------------------------------------------------------------------
cd "$FT_DIR"
if [ ! -f "$DATA_DIR/dataset_manifest.json" ]; then
    python energy_gnome.py download --out "$RAW_DIR"
    python energy_gnome.py prepare --raw "$RAW_DIR" --out "$DATA_DIR" --config "$FT_DIR/config.json"
else
    echo "Prepared dataset already present: $DATA_DIR"
fi

# ---- 4. base model weights (the revision pinned by the prepared dataset) -----------------------
python - "$DATA_DIR" <<'EOF'
import json, sys
from pathlib import Path
from pi_bridge import resolve_runtime
data = Path(sys.argv[1])
cfg = resolve_runtime(json.loads((data / 'resolved_config.json').read_text()), data)
print('base weights:', cfg['base_snapshot'])
manifest = json.loads((data / 'dataset_manifest.json').read_text())
print('split sizes:', manifest['counts'], '| rejected:', manifest['rejected'])
EOF

echo
echo "Setup complete. Next:  cd $HPC_DIR && mkdir -p logs && sbatch 01_train_ddp.slurm"
