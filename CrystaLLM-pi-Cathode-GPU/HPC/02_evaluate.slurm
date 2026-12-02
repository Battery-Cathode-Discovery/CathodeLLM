#!/bin/bash
# After all six DDP runs are complete: the 24 comparison cases of run_full.py (evaluate.py, one GPU
# each) shared by 10 GPU workers, then run_full.py on one GPU to collect the structural summary,
# run the 100-CIF discovery generation and score what is available. gpu-small's QOS needs at least
# 10 GPUs / 240 CPUs per job, hence 10 nodes x 1 GPU here as well.
# Finished cases are skipped, so if 6 h is not enough just sbatch again.
# Submit from HPC/:   sbatch 02_evaluate.slurm
# or chain it:        sbatch --dependency=afterok:<train job id> 02_evaluate.slurm
#SBATCH --job-name=cllm-eval
#SBATCH --partition=gpu-small
#SBATCH --nodes=10
#SBATCH --ntasks=10
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --mem=85G
#SBATCH --time=06:00:00
#SBATCH --output=logs/cllm-eval-%j.out
#SBATCH --error=logs/cllm-eval-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f train_ddp.py ] || { echo "Submit from the HPC/ folder" >&2; exit 1; }
source ./env.sh
source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=24 MKL_NUM_THREADS=24

T0=$(date +%s)
# stop claiming new cases after 4 h 30 min; leaves time for the running cases and the final step
STOP_AT=$((T0 + ${STOP_AFTER:-16200}))

for RUN in domain_42 prefix_42 domain_43 prefix_43 domain_44 prefix_44; do
    STATE=$(python run_status.py "$DATA_DIR" "$RUNS_DIR/$RUN" "${RUN%_*}" "${RUN##*_}")
    [ "$STATE" = done ] || { echo "$RUN is '$STATE'; finish training (01_train_ddp.slurm) first." >&2; exit 1; }
done

echo "Job $SLURM_JOB_ID on $SLURM_JOB_NODELIST | work $WORK_DIR"
CLAIMS="$WORK_DIR/evaluation_energy_gnome/.claims"
mkdir -p logs "$WORK_DIR/evaluation_energy_gnome"
rm -rf "$CLAIMS"
mkdir -p "$CLAIMS"

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
for w in "${!NODES[@]}"; do
    srun -N1 -n1 -c24 --gres=gpu:1 -w "${NODES[$w]}" --export=ALL,WORKER_ID=$w \
        python -u eval_worker.py "$WORK_DIR" "$CLAIMS" --stop-at "$STOP_AT" \
        > "logs/eval-$SLURM_JOB_ID-$w.log" 2>&1 &
done
wait || true
rm -rf "$CLAIMS"

LEFT=$(python eval_worker.py "$WORK_DIR" "$CLAIMS" --count-missing)
echo "evaluation cases still missing: $LEFT / 24"
if [ "$LEFT" -gt 0 ]; then
    echo "Resubmit (sbatch 02_evaluate.slurm) to finish the remaining cases; see logs/eval-$SLURM_JOB_ID-*.log"
    exit 0
fi

# collect + discovery generation + scoring on one GPU (training and finished cases are skipped)
cd "$FT_DIR"
srun -N1 -n1 -c24 --gres=gpu:1 -w "${NODES[0]}" python -u run_full.py --work-dir "$WORK_DIR"
