#!/bin/bash
# MatterSim relaxation + E_hull (mattergen-evaluate, MatterGen reference) of the valid CrystaLLM-pi
# generations and their real target materials, staged by stage_mattersim.py. Same pipeline and
# settings as the MatterGen / Na-ion / K-Ont runs, on 10 GPUs (gpu-small needs >= 10 GPUs).
# Chunks of 100 so one structure that mattergen-evaluate cannot handle loses little.
# Finished chunks are skipped and 'collect' reruns over everything, so if 6 h is not enough
# just sbatch again.
# Submit from HPC/ after stage_mattersim.py:   sbatch 03_mattersim_ehull.slurm
#SBATCH --job-name=cllm-ms
#SBATCH --partition=gpu-small
#SBATCH --nodes=10
#SBATCH --ntasks=10
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --mem=85G
#SBATCH --time=06:00:00
#SBATCH --output=logs/cllm-ms-%j.out
#SBATCH --error=logs/cllm-ms-%j.err

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f mattersim_pipeline.py ] || { echo "Submit from the HPC/ folder" >&2; exit 1; }
source ./env.sh                         # paths and HF_HOME only; the CrystaLLM venv is not used here
MS_DIR="$WORK_DIR/mattersim_ehull"
[ -f "$MS_DIR/staging_index.csv" ] || { echo "Run stage_mattersim.py first" >&2; exit 1; }

# MatterSim + mattergen-evaluate live in the MatterGen venv, exactly as in mattersim_na.slurm
: "${MATTERGEN_VENV:?Set MATTERGEN_VENV to the MatterGen virtual environment directory}"
source "$MATTERGEN_VENV/bin/activate"
export OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
# pipeline folders (its WORK_DIR is the MatterSim output, not the cathode_finetune work dir)
export GEN_DIR="$MS_DIR/gen" CHUNK_SIZE=${CHUNK_SIZE:-100}
export WORK_DIR="$MS_DIR/mattersim_relax"
echo "Job $SLURM_JOB_ID on $SLURM_JOB_NODELIST | GEN_DIR $GEN_DIR | out $WORK_DIR | HF_HOME $HF_HOME"
mkdir -p logs

python mattersim_pipeline.py prepare
rm -rf "$WORK_DIR/.claims" "$WORK_DIR"/metrics/tmp_*.json

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
for w in "${!NODES[@]}"; do
    srun -N1 -n1 -c24 --gres=gpu:1 -w "${NODES[$w]}" --export=ALL,WORKER_ID=$w \
        python -u mattersim_pipeline.py worker > "logs/cllm-ms-$SLURM_JOB_ID-$w.log" 2>&1 &
done
wait

python mattersim_pipeline.py collect --nproc 24
echo "chunks done: $(ls "$WORK_DIR"/metrics/chunk_*.json 2>/dev/null | wc -l) / $(ls -d "$WORK_DIR"/chunks/chunk_* | wc -l)"
grep -h "FAILED" logs/cllm-ms-$SLURM_JOB_ID-*.log || echo "no failed chunks"
