"""Download and prepare the public Energy-GNoME cathode candidate dataset."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess

from core import (CONDITIONS, GNOME_PROTOCOL, fit_scaler, optional_number, properties,
                  read_config, scale, sha256, split_components, validate_target_composition,
                  write_json)
from pi_bridge import preparation_tokenizer, prepare_cif

REPOSITORY = 'https://github.com/paolodeangelis/Energy-GNoME.git'
REVISION = '19a73444729cf142aa46669a77fca675673b59c0'
CATHODES = Path('data/final/cathodes/insertion')
IONS = ('Li', 'Na', 'Mg', 'K', 'Ca', 'Cs', 'Al', 'Rb', 'Y')
LABEL_SOURCE = 'Energy-GNoME'
CAPACITY_DEFINITION = 'theoretical capacity from working-ion content and assigned charge'
SOURCE_COLUMNS = dict(zip(CONDITIONS, (
    'Average Voltage (V)', 'Gravimetric capacity (mAh/g)', 'Stability discharge (eV/atom)')))
SPLITS = ('train', 'validation', 'test')


def _git(repo, *args, capture=False):
    return subprocess.run(['git', '-C', str(repo), *args], check=True, text=True,
                          capture_output=capture).stdout


def download(out):
    """Fetch the pinned cathode subtree without individual CIF downloads."""
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if not (out / '.git').is_dir():
        subprocess.run(['git', 'clone', '--filter=blob:none', '--depth=1', '--no-checkout',
                        REPOSITORY, str(out)], check=True)
    if _git(out, 'remote', 'get-url', 'origin', capture=True).strip() != REPOSITORY:
        raise ValueError(f'Use a dedicated Energy-GNoME checkout at {out}.')
    head = _git(out, 'rev-parse', 'HEAD', capture=True).strip()
    if head != REVISION:
        _git(out, 'fetch', '--depth=1', '--filter=blob:none', 'origin', REVISION)
    _git(out, 'sparse-checkout', 'set', '--cone', CATHODES.as_posix())
    _git(out, 'checkout', '--detach', REVISION)


def candidate_config(config):
    cfg = read_config(config)
    cfg.pop('cathode_roles_csv', None)
    cfg.pop('thermo_type', None)
    cfg.update(protocol_version=GNOME_PROTOCOL, label_source=LABEL_SOURCE,
               capacity_definition=CAPACITY_DEFINITION,
               working_ions=[ion for ion in cfg['working_ions'] if ion in IONS])
    if not cfg['working_ions']:
        raise ValueError('Select at least one working ion published by Energy-GNoME.')
    return cfg


def prepare(raw, out, config):
    import pandas as pd
    from pymatgen.core import Composition, Structure
    from pymatgen.io.cif import CifWriter

    cfg = candidate_config(config)
    raw, out = Path(raw).resolve(), Path(out).resolve()
    if _git(raw, 'rev-parse', 'HEAD', capture=True).strip() != REVISION:
        raise ValueError('Run the Energy-GNoME download step to check out the pinned dataset.')
    if _git(raw, 'diff', '--name-only', 'HEAD', '--', CATHODES.as_posix(), capture=True).strip():
        raise ValueError('The Energy-GNoME checkout has local changes. Prepare from the published files.')
    if (out / 'dataset_manifest.json').exists():
        raise FileExistsError('Prepared dataset is immutable. Select a new output directory.')

    tables, table_hashes = {}, {}
    for ion in cfg['working_ions']:
        path = raw / CATHODES / ion / 'candidates.json'
        table = pd.DataFrame(json.loads(path.read_text()))
        required = {'Material Id', 'Formula', *SOURCE_COLUMNS.values()}
        if required - set(table):
            raise ValueError(f'{ion} table is missing {required - set(table)}')
        ids = table['Material Id']
        if ids.empty or ids.duplicated().any() or not all(
                isinstance(value, str) and re.fullmatch(r'[0-9a-f]{10}', value) for value in ids):
            raise ValueError(f'{ion} table has missing, invalid, or duplicate material IDs.')
        cif_dir = path.parent / 'cif'
        cifs = {p.stem: p for p in cif_dir.iterdir() if p.suffix.lower() == '.cif' and p.is_file()}
        missing = set(ids) - cifs.keys()
        if missing:
            example = min(missing)
            raise FileNotFoundError(f'{ion} checkout is missing {len(missing)} CIFs, including {example}.')
        tables[ion] = (table, cifs)
        table_hashes[ion] = sha256(path)

    repo, snapshot, tok = preparation_tokenizer(cfg, config)
    out.mkdir(parents=True, exist_ok=True)
    rows, rejects = [], []
    for ion, (table, cifs) in tables.items():
        print(f'Preparing {len(table)} {ion} candidates', flush=True)
        for row in table.to_dict('records'):
            material_id = row['Material Id']
            candidate_id = f'{ion}:{material_id}'
            cif_path = cifs[material_id]
            cif_bytes = cif_path.read_bytes()
            try:
                values = properties({
                    'working_ion': ion, 'average_voltage': row[SOURCE_COLUMNS[CONDITIONS[0]]],
                    'capacity_grav': row[SOURCE_COLUMNS[CONDITIONS[1]]],
                    'stability_discharge': row[SOURCE_COLUMNS[CONDITIONS[2]]]}, cfg)
                crystal = Structure.from_str(cif_bytes.decode('utf-8'), fmt='cif')
                if not crystal.is_ordered:
                    raise ValueError('disordered CIF')
                comp = crystal.composition
                if comp.reduced_composition != Composition(row['Formula']).reduced_composition:
                    raise ValueError('candidate table and CIF formula mismatch')
                validate_target_composition(comp, ion)
                canonical = str(CifWriter(crystal, symprec=0.1))
                processed, length = prepare_cif(canonical, repo, tok, cfg['context_length'])
            except (ValueError, TypeError, KeyError, IndexError, RuntimeError) as exc:
                rejects.append({'candidate_id': candidate_id, 'reason': str(exc)})
                continue
            rows.append({'Database': LABEL_SOURCE, 'Material ID': material_id,
                         'Reduced Formula': comp.reduced_formula, 'material_ids': [material_id],
                         'candidate_id': candidate_id, 'working_ion': ion,
                         'role': 'cathode_candidate', 'CIF': processed, 'raw_cif': canonical,
                         'source_cif_path': str(cif_path.relative_to(raw)),
                         'source_cif_sha256': hashlib.sha256(cif_bytes).hexdigest(), 'token_count': length,
                         'capacity_definition': CAPACITY_DEFINITION,
                         'formation_energy_eV_atom': optional_number(row.get('Formation Energy (eV/atom)')),
                         'voltage_prediction_deviation_V': optional_number(row.get('Average Voltage (deviation) (V)')),
                         'hull_prediction_deviation_eV_atom': optional_number(row.get('Stability discharge (deviation) (eV/atom)')),
                         'source_cathode_confidence': optional_number(row.get('AI-experts confidence (-)')),
                         **values})
    write_json(out / 'rejected.json', rejects)
    rows = split_components(rows, cfg, formula_key='Reduced Formula', id_key='candidate_id')
    scaler = fit_scaler(rows)
    for row in rows:
        row.update({'norm_' + key: value for key, value in zip(CONDITIONS, scale(row, scaler))})

    frame = pd.DataFrame(rows)
    train_ions = set(frame.loc[frame.split == 'train', 'working_ion'])
    cfg.update(base_snapshot=str(snapshot), base_commit=snapshot.name, pi_repo=str(repo),
               data_dir=str(out), working_ions=[ion for ion in cfg['working_ions'] if ion in train_ions])
    for split in SPLITS:
        frame[frame.split == split].to_parquet(out / f'{split}.parquet', index=False)
    write_json(out / 'scaler.json', scaler)
    write_json(out / 'resolved_config.json', cfg)
    pi_git = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True)
    report = {
        'source': {'repository': REPOSITORY, 'revision': REVISION, 'tables_sha256': table_hashes,
                   'raw_counts_by_ion': {ion: len(table) for ion, (table, _) in tables.items()},
                   'source_columns': SOURCE_COLUMNS, 'capacity_definition': CAPACITY_DEFINITION},
        'base_commit': snapshot.name, 'pi_commit': pi_git.stdout.strip() or None,
        'accepted': len(rows), 'rejected': len(rejects),
        'rejection_reasons': dict(Counter(item['reason'] for item in rejects)),
        'counts': frame.groupby('split').size().to_dict(),
        'split_groups': frame.groupby('split').split_group.nunique().to_dict(),
        'distinct_materials': frame['Material ID'].nunique(),
        'ion_split_counts': frame.groupby(['working_ion', 'split']).size().rename('count').reset_index().to_dict('records'),
        'heldout_only_working_ions': sorted(set(frame['working_ion']) - train_ions),
        'condition_input_width': len(CONDITIONS),
        'files': {name: sha256(out / name) for name in (
                  'train.parquet', 'validation.parquet', 'test.parquet', 'scaler.json', 'resolved_config.json')}}
    write_json(out / 'dataset_manifest.json', report)
    print(json.dumps({key: report[key] for key in ('accepted', 'rejected', 'counts')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fetch = commands.add_parser('download')
    fetch.add_argument('--out', required=True)
    build = commands.add_parser('prepare')
    build.add_argument('--raw', required=True)
    build.add_argument('--out', required=True)
    build.add_argument('--config', default=Path(__file__).with_name('config.json'))
    args = vars(parser.parse_args())
    action = args.pop('command')
    {'download': download, 'prepare': prepare}[action](**args)
