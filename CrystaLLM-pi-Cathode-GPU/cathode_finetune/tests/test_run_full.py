"""Verify the full-run command with simulated CUDA jobs."""
from collections import Counter
import json
from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import CONDITIONS, sha256, write_json
from energy_gnome import candidate_config
import evaluate
import generate
import run_full


def test_full_run_reuses_finished_jobs_and_scores_later(tmp_path, monkeypatch):
    calls = Counter()
    fail_once = True
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)

    def command(script, *args):
        nonlocal fail_once
        calls[script] += 1

        def value(flag):
            return args[args.index(flag) + 1]

        if script == 'energy_gnome.py' and args[0] == 'prepare':
            data = value('--out')
            cfg = candidate_config(value('--config'))
            write_json(data / 'resolved_config.json', cfg)
            fields = {key: 1.0 for key in CONDITIONS} | {'norm_' + key: 0.5 for key in CONDITIONS}
            pd.DataFrame([fields]).to_parquet(data / 'train.parquet', index=False)
            write_json(data / 'dataset_manifest.json', {
                'source': {'raw_counts_by_ion': dict.fromkeys(cfg['working_ions'], 1)},
                'files': {'train.parquet': sha256(data / 'train.parquet')}, 'counts': {'train': 1}})
        elif script == 'train.py':
            run, data = value('--output-dir'), value('--data-dir')
            write_json(run / 'run_spec.json', {
                'dataset_manifest_sha256': sha256(data / 'dataset_manifest.json'),
                'mode': value('--mode'), 'seed': value('--seed')})
            for name in ('final/config.json', 'validation_metrics.json', 'scaler.json'):
                write_json(run / name, {})
            (run / 'final/model.safetensors').touch()
            (run / 'dataset_manifest.json').write_bytes((data / 'dataset_manifest.json').read_bytes())
        elif script == 'evaluate.py':
            pending = value('--output-dir')
            write_json(pending / 'summary.json', {'sample_seed': value('--seed'),
                                                  'budget': value('--max-targets')})
            write_json(pending / 'generations.json', [])
            if calls[script] == 2 and fail_once:
                fail_once = False
                raise RuntimeError('interrupted evaluation')

    def discover(run, targets, out, **kwargs):
        calls['discover'] += 1
        assert run.name == 'prefix_42'
        assert targets == dict.fromkeys(CONDITIONS, 1.0)
        write_json(out / 'summary.json', {})
        write_json(out / 'generations.json', [])

    def score(generations, estimates, out):
        calls['score'] += 1
        assert generations.parent == estimates.parent == out.parent
        return {'method': 'fixture', 'evaluation_coverage': 1}

    monkeypatch.setattr(run_full, 'command', command)
    monkeypatch.setattr(generate, 'generate', discover)
    monkeypatch.setattr(evaluate, 'score_candidate_properties', score)

    with pytest.raises(RuntimeError, match='interrupted evaluation'):
        run_full.run(tmp_path)
    run_full.run(tmp_path)
    assert calls == {'energy_gnome.py': 2, 'train.py': 6, 'evaluate.py': 25, 'discover': 1}
    evaluation = tmp_path / 'evaluation_energy_gnome'
    structural = json.loads((evaluation / 'structural_summary.json').read_text())
    assert len(structural) == 24
    assert {result['budget'] for result in structural} == {32, 64}

    (evaluation / 'property-only/base_42/candidate_results.parquet').touch()
    run_full.run(tmp_path, score_only=True)
    assert calls['score'] == 1
    assert calls['train.py'] == 6
    assert (evaluation / 'property_summary.json').is_file()
