"""Collect the valid generated CIFs (and the real target materials) for MatterSim E_hull.

Writes <WORK_DIR>/mattersim_ehull/gen/<folder>/<name>.cif in the layout mattersim_pipeline.py
reads, plus staging_index.csv that maps every structure_id back to its case and generation.
  po.<case>/      property-only generations that passed strict validation
  fm.<case>/      formula-prompted generations that passed strict validation
  disc.prefix_42/ discovery generations (valid and containing a working ion)
  tgt/            the real Energy-GNoME CIFs of every held-out target that was requested:
                  MatterSim E_hull of these vs their published label calibrates the comparison
Rerunnable: an existing structure is not rewritten, so finished MatterSim chunks stay valid.

Run on the login node with the CrystaLLM venv:
  cd .../CrystaLLM-pi-Cathode-GPU/HPC && source env.sh && source "$VENV/bin/activate"
  python stage_mattersim.py "$WORK_DIR"
"""
import csv
import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cathode_finetune'))
from core import CONDITIONS  # noqa: E402

MODES = {'property-only': 'po', 'formula': 'fm'}


def group_of(run):
    if run.startswith('prefix'):
        return 'prefix_' + run.rsplit('_', 1)[1]
    return run.rsplit('_', 1)[0]


def main():
    work = Path(sys.argv[1] if len(sys.argv) > 1 else HERE.parent / 'cathode_finetune').resolve()
    evaluation = work / 'evaluation_energy_gnome'
    out = work / 'mattersim_ehull'
    gen = out / 'gen'
    data = work / 'data/prepared_energy_gnome'
    scaler = json.loads((data / 'scaler.json').read_text())
    rows, targets = [], {}

    def stage(folder, name, src_text, meta):
        sid = f'{folder}_{name}'
        dst = gen / folder / name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src_text)
        rows.append({'structure_id': sid, 'folder': folder, **meta})

    for mode, short in MODES.items():
        for case in sorted((evaluation / mode).iterdir()):
            gens = case / 'generations.json'
            if not gens.is_file():
                continue
            for r in json.loads(gens.read_text()):
                cif = case / f"{r['generation_id']}.cif"
                targets.setdefault(r['candidate_id'], set()).add(mode)
                if not (r['strict_valid'] and cif.is_file()):
                    continue
                used = r.get('used')
                fed = {k: used[i] * (scaler[k]['max'] - scaler[k]['min']) + scaler[k]['min']
                       for i, k in enumerate(CONDITIONS)} if used else {}
                meta = {'kind': 'generated', 'mode': mode, 'case': case.name, 'group': group_of(case.name),
                        'generation_id': r['generation_id'], 'candidate_id': r['candidate_id'],
                        'working_ion': r['target_source_working_ion'],
                        **{f'requested_{k}': r['requested_properties'][k] for k in CONDITIONS},
                        **{f'fed_{k}': fed.get(k) for k in CONDITIONS}}
                stage(f'{short}.{case.name}', cif.name, cif.read_text(), meta)

    disc = work / 'discovery/targets_energy_gnome'
    if (disc / 'generations.json').is_file():
        for r in json.loads((disc / 'generations.json').read_text()):
            cif = disc / f"{r['generation_id']}.cif"
            if cif.is_file():
                meta = {'kind': 'generated', 'mode': 'discovery', 'case': 'discovery', 'group': 'prefix_right',
                        'generation_id': r['generation_id'], 'candidate_id': None,
                        'working_ion': '/'.join(r.get('possible_working_ions', [])),
                        **{f'requested_{k}': r['requested_properties'][k] for k in CONDITIONS},
                        **{f'fed_{k}': r['requested_properties'][k] for k in CONDITIONS}}
                stage('disc.prefix_42', cif.name, cif.read_text(), meta)

    test = pd.read_parquet(data / 'test.parquet').set_index('candidate_id')
    for cid, modes in sorted(targets.items()):
        row = test.loc[cid]
        name = re.sub(r'[^A-Za-z0-9.-]+', '-', cid) + '.cif'
        meta = {'kind': 'target', 'mode': '+'.join(sorted(modes)), 'case': 'target', 'group': 'target',
                'generation_id': None, 'candidate_id': cid, 'working_ion': row['working_ion'],
                **{f'requested_{k}': row[k] for k in CONDITIONS}, **{f'fed_{k}': None for k in CONDITIONS}}
        stage('tgt', name, row['raw_cif'], meta)

    index = pd.DataFrame(rows)
    index.to_csv(out / 'staging_index.csv', index=False, quoting=csv.QUOTE_MINIMAL)
    summary = index.groupby(['kind', 'mode', 'group']).size().rename('structures')
    print(summary.to_string())
    print(f'\nTotal {len(index)} structures in {gen}')
    print(f'Index: {out / "staging_index.csv"}')
    print('Next: sbatch 03_mattersim_ehull.slurm')


if __name__ == '__main__':
    main()
