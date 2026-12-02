#!/bin/bash
# Cathode fine-tuning of CrystaLLM-pi, data-parallel (DDP) over 10 GPUs = 10 nodes x 1 GPU.
# Trains the same six runs as run_full.py (domain + prefix, seeds 42/43/44) one after another,
# each one spread over all 10 GPUs. Finished runs are skipped, interrupted runs resume from their
# last checkpoint, so if 6 h is not enough just sbatch again.
# gpu-small QOS: at least 10 GPUs and 240 CPUs per job (10 x 24 here), at most 4 jobs per user.
# Submit from HPC/:   mkdir -p logs && sbatch 01_train_ddp.slurm
# Only some runs:     RUNS="prefix_42" sbatch 01_train_ddp.slurm
#SBATCH --job-name=cllm-ddp
#SBATCH --partition=gpu-small
#SBATCH --nodes=10
#SBATCH --ntasks=10
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --mem=85G
#SBATCH --time=06:00:00
#SBATCH --output=logs/cllm-ddp-%j.out
#SBATCH --error=logs/cllm-ddp-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f train_ddp.py ] || { echo "Submit from the HPC/ folder" >&2; exit 1; }
source ./env.sh
source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

T0=$(date +%s)
# checkpoint and stop at 5 h 30 min so the save finishes inside the 6 h limit
STOP_AFTER=${STOP_AFTER:-19800}
# do not start a run with less than 20 min left
MIN_START=${MIN_START:-1200}
DEADLINE=$((T0 + STOP_AFTER))
RUNS=${RUNS:-"domain_42 prefix_42 domain_43 prefix_43 domain_44 prefix_44"}

[ -f "$DATA_DIR/dataset_manifest.json" ] || { echo "No prepared data in $DATA_DIR; run 00_setup_login.sh" >&2; exit 1; }
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
export MASTER_ADDR=${NODES[0]}
NNODES=${#NODES[@]}
echo "Job $SLURM_JOB_ID on $SLURM_JOB_NODELIST | $NNODES GPUs | master $MASTER_ADDR | runs: $RUNS"
echo "data $DATA_DIR | runs $RUNS_DIR | HF_HOME $HF_HOME"
mkdir -p logs "$RUNS_DIR"

i=0
for RUN in $RUNS; do
    MODE=${RUN%_*}
    SEED=${RUN##*_}
    OUT="$RUNS_DIR/$RUN"
    STATE=$(python run_status.py "$DATA_DIR" "$OUT" "$MODE" "$SEED")
    if [ "$STATE" = done ]; then
        echo "$RUN: already complete"
        continue
    fi
    LEFT=$((DEADLINE - $(date +%s)))
    if [ "$LEFT" -lt "$MIN_START" ]; then
        echo "$RUN: only ${LEFT}s left, not starting. Resubmit to continue."
        break
    fi
    EXTRA=""
    [ "$STATE" = resume ] && EXTRA="--resume"
    export MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000 + i))
    i=$((i + 1))
    LOG="logs/train-$RUN-$SLURM_JOB_ID.log"
    echo "$(date '+%F %T') $RUN: $STATE on $NNODES GPUs -> $OUT (log $LOG)"

    rc=0
    srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
         --gres=gpu:1 --kill-on-bad-exit=1 --label \
         bash -c 'exec torchrun --nnodes="$SLURM_NNODES" --nproc-per-node=1 --node-rank="$SLURM_NODEID" \
                       --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
                       "$0" "$@"' \
         "$HPC_DIR/train_ddp.py" --data-dir "$DATA_DIR" --output-dir "$OUT" --mode "$MODE" --seed "$SEED" \
         --deadline "$DEADLINE" $EXTRA ${TRAIN_ARGS:-} \
         > "$LOG" 2>&1 || rc=$?

    STATE=$(python run_status.py "$DATA_DIR" "$OUT" "$MODE" "$SEED")
    if [ "$STATE" = done ]; then
        echo "$(date '+%F %T') $RUN: complete  $(python -c "import json,sys; print('eval_loss', json.load(open(sys.argv[1]))['eval_loss'])" "$OUT/validation_metrics.json")"
    elif [ "$rc" -eq 0 ] && [ "$STATE" = resume ]; then
        echo "$(date '+%F %T') $RUN: checkpointed at the time limit. Resubmit to resume."
        break
    else
        echo "$(date '+%F %T') $RUN: FAILED (srun exit $rc, state $STATE). See $LOG" >&2
        exit 1
    fi
done

echo "Run status:"
for RUN in domain_42 prefix_42 domain_43 prefix_43 domain_44 prefix_44; do
    echo "  $RUN: $(python run_status.py "$DATA_DIR" "$RUNS_DIR/$RUN" "${RUN%_*}" "${RUN##*_}")"
done
