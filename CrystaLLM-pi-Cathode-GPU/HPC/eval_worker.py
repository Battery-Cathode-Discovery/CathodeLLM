"""One GPU worker of 02_evaluate.slurm: runs the same 24 evaluate.py cases as run_full.compare_all,
shared by all workers. Each case is claimed with an atomic mkdir; finished cases (output folder
present) are skipped. Outputs, staging and run_request.json are identical to run_full.py, so
run_full.py afterwards finds every case done and only collects, generates and scores.

Usage: python eval_worker.py WORK_DIR CLAIMS_DIR [--stop-at UNIX_TIME]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

FT = Path(os.environ.get('CATHODE_FINETUNE_DIR', Path(__file__).resolve().parents[1] / 'cathode_finetune'))
sys.path.insert(0, str(FT))
from core import sha256, write_json  # noqa: E402
from run_full import SAMPLES_PER_TARGET, SEEDS, TARGET_BUDGET, cases  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('work_dir', type=Path)
    p.add_argument('claims', type=Path)
    p.add_argument('--stop-at', type=float, default=0)
    p.add_argument('--count-missing', action='store_true', help='print how many cases are not done')
    a = p.parse_args()
    work = a.work_dir.resolve()
    data = work / 'data/prepared_energy_gnome'
    runs = work / 'runs_energy_gnome'
    evaluation = work / 'evaluation_energy_gnome'
    worker = os.environ.get('WORKER_ID', '0')
    manifest_hash = sha256(data / 'dataset_manifest.json')

    todo = []
    for prompt_mode, budget in TARGET_BUDGET.items():
        for seed in SEEDS:
            for out, checkpoint, control in cases(runs, evaluation, prompt_mode, seed):
                todo.append((prompt_mode, budget, seed, out, checkpoint, control))
    if a.count_missing:
        print(sum(not t[3].exists() for t in todo))
        return

    for prompt_mode, budget, seed, out, checkpoint, control in todo:
        name = f'{prompt_mode}__{out.name}'
        if out.exists():
            continue
        if a.stop_at and time.time() > a.stop_at:
            print(f'worker {worker}: time budget used, stopping', flush=True)
            break
        try:
            (a.claims / name).mkdir()
        except FileExistsError:
            continue
        sample_seed = 10000 + seed
        request = {'dataset_manifest_sha256': manifest_hash, 'checkpoint': str(checkpoint) if checkpoint else None,
                   'control': control, 'prompt_mode': prompt_mode, 'split': 'test', 'seed': sample_seed,
                   'samples': SAMPLES_PER_TARGET, 'max_targets': budget}
        argv = [sys.executable, 'evaluate.py', '--data-dir', str(data), '--prompt-mode', prompt_mode,
                '--split', 'test', '--samples', str(SAMPLES_PER_TARGET), '--seed', str(sample_seed),
                '--max-targets', str(budget), *(['--run-dir', str(checkpoint)] if checkpoint else []),
                '--control', control]
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f'worker {worker}: {name} started {time.strftime("%F %T")}', flush=True)
        with TemporaryDirectory(prefix=f'{out.name}-', dir=out.parent) as staging:
            pending = Path(staging) / 'results'
            rc = subprocess.run([*argv, '--output-dir', str(pending)], cwd=FT).returncode
            if rc != 0:
                print(f'worker {worker}: FAILED {name} (exit {rc}), moving on', flush=True)
                shutil.rmtree(a.claims / name, ignore_errors=True)
                continue
            write_json(pending / 'run_request.json', request)
            pending.rename(out)
        print(f'worker {worker}: {name} finished {time.strftime("%F %T")}', flush=True)


if __name__ == '__main__':
    main()
