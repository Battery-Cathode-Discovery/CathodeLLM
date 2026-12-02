# Cathode fine-tuning on PARAM Rudra (10 GPUs)

These scripts run the `cathode_finetune` training data-parallel over 10 GPUs. Each of the six runs
(`domain` and `prefix`, seeds 42/43/44) uses all 10 GPUs through PyTorch DDP: one `torchrun` per node,
one process per GPU. The runs go one after another. Nothing in `cathode_finetune/` is modified. The
outputs use the same layout as `run_full.py`, so evaluation and generation read them unchanged.

## Cluster settings used

The recorded run used ten one-GPU nodes, 24 CPUs and 85 GB per node, and a six-hour wall time. The job scripts request the `gpu-small` partition. Pass `--account` and `--partition` to `sbatch` as needed for your cluster. Set `HF_HOME` before setup if you use a shared Hugging Face cache. Training and evaluation use a dedicated Python 3.12 environment.

## Files

| File | Where it runs | What it does |
|---|---|---|
| `00_setup_login.sh` | login node, once | builds the venv (uses `uv` to get Python 3.12 if needed), installs dependencies, downloads and prepares Energy-GNoME, caches the base weights |
| `01_train_ddp.slurm` | gpu-small, 10 GPUs | trains the six runs with DDP; skips finished runs and resumes interrupted ones |
| `02_evaluate.slurm` | gpu-small, 10 GPUs | runs the 24 `evaluate.py` comparison cases shared by 10 GPU workers, then `run_full.py` on one GPU for the summary, discovery generation and scoring |
| `train_ddp.py` | (called by 01) | DDP version of `train.py` |
| `eval_worker.py` | (called by 02) | one evaluation worker; claims cases with `mkdir` |
| `run_status.py` | (helper) | reports `done` / `resume` / `fresh` for a run, with the same checks as `run_full.py` |
| `env.sh` | (sourced) | paths, venv, `HF_HOME` |

## Steps

From the repository root on your cluster's login node:

```sh
cd CrystaLLM-pi-Cathode-GPU/HPC
bash 00_setup_login.sh
mkdir -p logs
sbatch 01_train_ddp.slurm
# After training finishes:
sbatch 02_evaluate.slurm
```

To screen structures, run `stage_mattersim.py` and submit `03_mattersim_ehull.slurm` with `MATTERGEN_VENV` set to the path of your MatterGen environment.

To submit the next job so it starts when the current one ends, use
`sbatch --dependency=afterany:<jobid> 01_train_ddp.slurm`. To submit evaluation so it starts after
training succeeds, use `sbatch --dependency=afterok:<jobid> 02_evaluate.slurm`.

To check progress:

* `logs/cllm-ddp-<jobid>.out`: one line per run (started, complete with eval_loss, or checkpointed).
* `logs/train-<run>-<jobid>.log`: Trainer output, with each line labelled by its rank.
* `logs/cllm-eval-<jobid>.out` and `logs/eval-<jobid>-<worker>.log`: evaluation.

## What changes with 10 GPUs

* **Batch size.** The single-GPU configuration uses 2 CIFs × 16 accumulation steps = 32 CIFs per
  optimizer step. With 10 GPUs, `train_ddp.py` keeps the per-GPU batch at 2 and picks the
  accumulation count that brings the total closest to 32. That gives 2 × 10 GPUs × 2 = **40 CIFs per
  step**, with no other hyperparameter changes. The value used is stored in `run_spec.json` under
  `distributed`. To choose another value, set for example `TRAIN_ARGS="--global-batch 20"` on the
  `sbatch` line.
* **Time limit.** Every rank stops at the same step at `STOP_AFTER` (5 h 30 min) and saves a
  checkpoint. Submitting the job again resumes it. A run that is resumed must use the same number of
  GPUs and the same batch settings.
* **Files.** Only rank 0 writes `run_spec.json`, `environment.txt`, `final/` and the metrics.

## Settings you can change

Export these variables before running `sbatch`:

| Variable | Default | Purpose |
|---|---|---|
| `RUNS` | all six | e.g. `RUNS="prefix_42 prefix_43"` |
| `WORK_DIR` | `cathode_finetune/` | location of `data/`, `runs_energy_gnome/` and `evaluation_energy_gnome/` |
| `VENV` | `CrystaLLM-pi-Cathode-GPU/.venv` | Python environment |
| `STOP_AFTER` / `MIN_START` | 19800 s / 1200 s | when training checkpoints, and the shortest time left in which a new run may start (in 02, `STOP_AFTER` is when workers stop claiming cases; default 16200 s) |
| `TRAIN_ARGS` | – | extra `train_ddp.py` flags (`--global-batch`, `--micro-batch`, `--num-workers`, `--find-unused`) |
| `NCCL_DEBUG` | `WARN` | set `INFO` when the NCCL setup between nodes fails |

If a GPU node misbehaves, exclude it with `sbatch --exclude=cbgpuXXXX ...`, as the original
MatterGen job did.
