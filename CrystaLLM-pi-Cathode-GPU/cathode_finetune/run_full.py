"""Run the full Energy-GNoME CrystaLLM-pi experiment on a CUDA host."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

from core import CONDITIONS, GNOME_PROTOCOL, sha256, write_json

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
TARGET_BUDGET = {'formula': 64, 'property-only': 32}
SAMPLES_PER_TARGET = 10


def command(*args):
    argv = [sys.executable, *map(str, args)]
    print(shlex.join(argv), flush=True)
    subprocess.run(argv, cwd=ROOT, check=True)


def train_all(data, runs):
    import torch
    from transformers.trainer_utils import get_last_checkpoint

    if not torch.cuda.is_available():
        raise RuntimeError('Run training in a CUDA-enabled Python environment.')

    manifest_hash = sha256(data / 'dataset_manifest.json')
    for seed in SEEDS:
        for mode in ('domain', 'prefix'):
            run = runs / f'{mode}_{seed}'
            resume = []
            if run.exists() and any(run.iterdir()):
                spec_path = run / 'run_spec.json'
                if not spec_path.is_file():
                    raise ValueError(f'{run} has no run specification. Use a fresh output location.')
                spec = json.loads(spec_path.read_text())
                expected = {'dataset_manifest_sha256': manifest_hash, 'mode': mode, 'seed': seed}
                if any(spec.get(key) != value for key, value in expected.items()):
                    raise ValueError(f'{run} belongs to a different training run.')
                if all((run / name).is_file() for name in (
                        'final/config.json', 'final/model.safetensors', 'validation_metrics.json',
                        'scaler.json', 'dataset_manifest.json')):
                    if sha256(run / 'dataset_manifest.json') != manifest_hash:
                        raise ValueError(f'{run} contains a different dataset manifest.')
                    print(f'Using completed training run {run}', flush=True)
                    continue
                if not get_last_checkpoint(str(run)):
                    raise RuntimeError(f'{run} has no resumable checkpoint. Choose a fresh output location.')
                resume = ['--resume']
            command('train.py', '--data-dir', data, '--output-dir', run, '--mode', mode, '--seed', seed,
                    *resume)


def cases(runs, evaluation, prompt_mode, seed):
    parent = evaluation / prompt_mode
    yield parent / f'base_{seed}', None, 'right'
    yield parent / f'domain_{seed}', runs / f'domain_{seed}', 'right'
    for control in ('right', 'shuffled'):
        yield parent / f'prefix_{seed}_{control}', runs / f'prefix_{seed}', control


def compare_all(data, runs, evaluation):
    manifest_hash = sha256(data / 'dataset_manifest.json')
    reports = []
    for prompt_mode, budget in TARGET_BUDGET.items():
        for seed in SEEDS:
            sample_seed = 10000 + seed
            common = ['--data-dir', data, '--prompt-mode', prompt_mode, '--split', 'test',
                      '--samples', SAMPLES_PER_TARGET, '--seed', sample_seed, '--max-targets', budget]
            for out, checkpoint, control in cases(runs, evaluation, prompt_mode, seed):
                request = {'dataset_manifest_sha256': manifest_hash, 'checkpoint': str(checkpoint) if checkpoint else None,
                           'control': control, 'prompt_mode': prompt_mode, 'split': 'test', 'seed': sample_seed,
                           'samples': SAMPLES_PER_TARGET, 'max_targets': budget}
                out.parent.mkdir(parents=True, exist_ok=True)
                if out.exists():
                    request_path = out / 'run_request.json'
                    if not request_path.is_file() or json.loads(request_path.read_text()) != request:
                        raise ValueError(f'{out} has no matching evaluation request. Use a fresh output location.')
                else:
                    with TemporaryDirectory(prefix=f'{out.name}-', dir=out.parent) as staging:
                        pending = Path(staging) / 'results'
                        model_args = ['--run-dir', checkpoint] if checkpoint else []
                        command('evaluate.py', *common, *model_args, '--control', control,
                                '--output-dir', pending)
                        write_json(pending / 'run_request.json', request)
                        pending.rename(out)
                reports.append(json.loads((out / 'summary.json').read_text()) | {'run': out.name})
    write_json(evaluation / 'structural_summary.json', reports)
    return reports


def score_available(runs, evaluation, discovery):
    from evaluate import score_candidate_properties

    reports = []
    destinations = [out for seed in SEEDS for out, _, _ in cases(runs, evaluation, 'property-only', seed)]
    for out in [*destinations, discovery]:
        generations = out / 'generations.json'
        estimates = out / 'candidate_results.parquet'
        if generations.is_file() and estimates.is_file():
            report = score_candidate_properties(generations, estimates, out / 'property_metrics.json')
            reports.append({'run': out.name, **report})
        elif generations.is_file():
            print(f'Waiting for independent property estimates at {estimates}', flush=True)
    comparison = [report for report in reports if report['run'] != discovery.name]
    if len({report['method'] for report in comparison}) > 1:
        raise ValueError('Use one property scoring method across the comparison.')
    if reports:
        write_json(evaluation / 'property_summary.json', reports)
    return reports


def run(work_dir, score_only=False):
    work_dir = Path(work_dir).resolve()
    runs = work_dir / 'runs_energy_gnome'
    evaluation = work_dir / 'evaluation_energy_gnome'
    discovery = work_dir / 'discovery/targets_energy_gnome'
    if score_only:
        score_available(runs, evaluation, discovery)
        return

    import numpy as np
    import pandas as pd
    import torch
    from energy_gnome import candidate_config
    from generate import generate
    from pi_bridge import setup

    if not torch.cuda.is_available():
        raise RuntimeError('Run the full experiment in a CUDA-enabled Python environment.')
    config = ROOT / 'config.json'
    cfg = candidate_config(config)
    setup(ROOT / cfg['pi_repo'])

    raw = work_dir / 'data/raw_energy_gnome'
    data = work_dir / 'data/prepared_energy_gnome'
    manifest_path = data / 'dataset_manifest.json'
    if not manifest_path.is_file():
        command('energy_gnome.py', 'download', '--out', raw)
        command('energy_gnome.py', 'prepare', '--raw', raw, '--out', data, '--config', config)
    resolved = json.loads((data / 'resolved_config.json').read_text())
    if resolved.get('protocol_version') != GNOME_PROTOCOL:
        raise ValueError(f'Expected a prepared Energy-GNoME dataset in {data}.')
    manifest = json.loads(manifest_path.read_text())
    if (any(resolved.get(key) != value for key, value in cfg.items() if key not in ('pi_repo', 'working_ions'))
            or list(manifest['source']['raw_counts_by_ion']) != cfg['working_ions']):
        raise ValueError('The prepared dataset uses an earlier configuration. Choose a fresh --work-dir.')
    for filename, expected in manifest['files'].items():
        if sha256(data / filename) != expected:
            raise ValueError(f'Prepared dataset file changed: {filename}')
    print(f'Prepared split sizes: {manifest["counts"]}', flush=True)
    train_all(data, runs)
    compare_all(data, runs, evaluation)

    if not (discovery / 'summary.json').is_file():
        train = pd.read_parquet(data / 'train.parquet')
        points = train[['norm_' + key for key in CONDITIONS]].to_numpy()
        central = int(np.argmin(np.linalg.norm(points - np.median(points, axis=0), axis=1)))
        targets = {key: float(train.iloc[central][key]) for key in CONDITIONS}
        discovery.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f'{discovery.name}-', dir=discovery.parent) as staging:
            pending = Path(staging) / 'results'
            generate(runs / f'prefix_{SEEDS[0]}', targets, pending, count=100, seed=2026)
            pending.rename(discovery)
    score_available(runs, evaluation, discovery)
    print(f'Full training and generation results: {evaluation}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=ROOT,
                        help='Location for downloads and experiment outputs (default: this folder)')
    parser.add_argument('--score-only', action='store_true',
                        help='Score available candidate_results.parquet files without training')
    run(**vars(parser.parse_args()))
