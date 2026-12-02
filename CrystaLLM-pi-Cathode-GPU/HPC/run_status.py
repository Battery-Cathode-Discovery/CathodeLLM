"""Print the state of one training run: done, resume or fresh (same rules as run_full.train_all).

Usage: python run_status.py DATA_DIR RUN_DIR MODE SEED
Exits non-zero, with a message, when RUN_DIR belongs to a different run and must not be touched.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cathode_finetune'))
from core import sha256  # noqa: E402

RESTARTABLE = {'run_spec.json', 'environment.txt'}
FINAL = ('final/config.json', 'final/model.safetensors', 'validation_metrics.json',
         'scaler.json', 'dataset_manifest.json')


def status(data, run, mode, seed):
    manifest_hash = sha256(data / 'dataset_manifest.json')
    if not run.exists() or not any(run.iterdir()):
        return 'fresh'
    spec_path = run / 'run_spec.json'
    if not spec_path.is_file():
        sys.exit(f'{run} has no run_spec.json; move it away or choose another WORK_DIR.')
    spec = json.loads(spec_path.read_text())
    expected = {'dataset_manifest_sha256': manifest_hash, 'mode': mode, 'seed': seed}
    if any(spec.get(k) != v for k, v in expected.items()):
        sys.exit(f'{run} belongs to a different training run.')
    if all((run / name).is_file() for name in FINAL):
        if sha256(run / 'dataset_manifest.json') != manifest_hash:
            sys.exit(f'{run} contains a different dataset manifest.')
        return 'done'
    if any(p.is_dir() and p.name.startswith('checkpoint-') for p in run.iterdir()):
        return 'resume'
    if {p.name for p in run.iterdir()} <= RESTARTABLE:
        return 'fresh'  # killed before its first checkpoint: start again
    sys.exit(f'{run} is incomplete and has no checkpoint; inspect it before rerunning.')


if __name__ == '__main__':
    data, run, mode, seed = sys.argv[1:5]
    print(status(Path(data), Path(run), mode, int(seed)))
