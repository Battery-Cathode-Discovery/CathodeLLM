"""Download real MP electrodes, resolve exact IDs, prepare audited local datasets."""
import argparse
import json
import os
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from core import CONDITIONS, fit_scaler, properties, read_config, scale, sha256, split_components, write_json, validate_target_composition, optional_number, reaction_capacity, electrode_identifier, resolve_thermo_reference


def download(out):
    from mp_api.client import MPRester
    from monty.json import MontyEncoder
    from pymatgen.core import Element
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    key = os.environ.get('MP_API_KEY')
    if not key:
        raise RuntimeError('Set MP_API_KEY in the notebook using getpass; credentials are never saved.')
    electrode_path = out / 'electrodes.json'
    with MPRester(key) as mpr:
        version = str(mpr.get_database_version())
        manifest_path = out / 'download_manifest.json'
        if manifest_path.exists() and json.loads(manifest_path.read_text())['mp_database_version'] != version:
            raise RuntimeError('MP database changed. Use a NEW raw directory; do not mix versions.')
        if not electrode_path.exists():
            docs = mpr.materials.insertion_electrodes.search(all_fields=True)
            payload = []
            for d in docs:
                item = d.model_dump(mode='python') if hasattr(d, 'model_dump') else dict(d)
                if not item.get('battery_id'):
                    try:
                        computed = d.battery_id
                        if not computed:
                            raise ValueError('No computed battery identifier')
                        item['battery_id'] = str(computed)
                        item['battery_id_origin'] = 'document model computed property'
                    except (AttributeError, ValueError, TypeError):
                        item['battery_id'], item['battery_id_origin'] = electrode_identifier(item)
                payload.append(item)
            temp = electrode_path.with_suffix('.tmp')
            temp.write_text(json.dumps(payload, cls=MontyEncoder))
            temp.replace(electrode_path)
        # Freeze raw documents; preserve electrode objects for provenance/reconstruction.
        docs = json.loads(electrode_path.read_text())
        write_json(manifest_path, {'mp_database_version': version,
            'downloaded_at_utc': datetime.now(timezone.utc).isoformat(),
            'endpoint': 'materials/insertion_electrodes', 'working_ion': 'all available insertion-electrode ions',
            'electrode_count': len(docs), 'electrodes_sha256': sha256(electrode_path)})
        ids = sorted({str(d[k]) for d in docs for k in ('id_charge', 'id_discharge') if d.get(k)})
        directory = out / 'structures'
        directory.mkdir(exist_ok=True)
        missing = [x for x in ids if not (directory / f'{x}.json').exists()]
        # Client handles retry/backoff; completed structure batches survive interruptions.
        for start in range(0, len(missing), 100):
            batch = missing[start:start + 100]
            structures = mpr.materials.search(material_ids=batch, fields=['material_id', 'structure'])
            for doc in structures:
                write_json(directory / f'{doc.material_id}.json', doc.structure.as_dict())
        absent = [x for x in ids if not (directory / f'{x}.json').exists()]
        write_json(out / 'missing_endpoint_ids.json', absent)
        thermo_path = out / 'thermo.json'
        if not thermo_path.exists():
            thermo_rows = []
            for start in range(0, len(ids), 100):
                batch = mpr.materials.thermo.search(material_ids=ids[start:start+100],
                    fields=['material_id', 'thermo_type', 'formation_energy_per_atom', 'energy_above_hull'])
                for doc in batch:
                    thermo_rows.append(doc.model_dump(mode='python') if hasattr(doc, 'model_dump') else dict(doc))
            write_json(thermo_path, thermo_rows)

    print(f'Downloaded {len(docs)} electrode records; unresolved endpoint IDs: {len(absent)}')


def prepare(raw, out, config):
    import numpy as np
    import pandas as pd
    from monty.json import MontyDecoder
    from pymatgen.core import Composition, Structure
    from pymatgen.io.cif import CifWriter
    from pi_bridge import preparation_tokenizer, prepare_cif
    cfg = read_config(config)
    raw, out = Path(raw).resolve(), Path(out).resolve()
    if (out / 'dataset_manifest.json').exists():
        raise FileExistsError('Prepared dataset is immutable. Select a new output directory.')
    out.mkdir(parents=True, exist_ok=True)
    docs = json.loads((raw / 'electrodes.json').read_text())
    manifest = json.loads((raw / 'download_manifest.json').read_text())
    if sha256(raw / 'electrodes.json') != manifest['electrodes_sha256']:
        raise ValueError('Raw electrode snapshot hash mismatch')
    # Electrode records include anodes. Positive voltage alone is NOT a role label.
    roles_path = Path(cfg['cathode_roles_csv'])
    if not roles_path.is_absolute():
        roles_path = Path(config).resolve().parent / roles_path
    if not roles_path.exists():
        raise FileNotFoundError('Provide cathode_roles.csv with battery_id,role,source. '
                                'Do not silently use all electrode records as cathodes.')
    roles = pd.read_csv(roles_path, dtype=str).fillna('')
    if not {'battery_id', 'role', 'source'} <= set(roles):
        raise ValueError('Role manifest needs battery_id,role,source')
    if roles.battery_id.duplicated().any():
        raise ValueError('Role IDs must be unique')
    roles['role'] = roles.role.str.strip().str.lower()
    selected_roles = roles[roles.role.isin(('cathode', 'cathode_candidate'))]
    if selected_roles.empty:
        raise ValueError('No sourced cathode or cathode_candidate labels in the role manifest.')
    if not selected_roles.source.str.strip().all():
        raise ValueError('Each selected cathode label needs provenance.')
    roles = selected_roles.set_index('battery_id').to_dict('index')
    if not any(str(d.get('battery_id')) in roles for d in docs):
        raise ValueError('No cathode role IDs match the downloaded electrode snapshot.')
    repo, snapshot, tok = preparation_tokenizer(cfg, config)
    rows, rejected = [], []
    structure_hashes = {}
    def resolve(doc, field):
        mid = str(doc[field])
        # Prefer structures embedded in the electrode calculation entries.
        obj = doc.get('electrode_object')
        if isinstance(obj, dict):
            obj = MontyDecoder().process_decoded(obj)
        if hasattr(obj, 'get_all_entries'):
            for e in obj.get_all_entries():
                eid = str(e.data.get('material_id', e.entry_id))
                if eid == mid and getattr(e, 'structure', None) is not None:
                    return e.structure, 'electrode_calculation_entry'
        path = raw / 'structures' / f'{mid}.json'
        structure_hashes[mid] = sha256(path)
        return Structure.from_dict(json.loads(path.read_text())), 'MP_core_ID_join'
    thermo_path = raw / 'thermo.json'
    thermo_rows = json.loads(thermo_path.read_text()) if thermo_path.exists() else []
    seen = set()
    for d in docs:
        bid = str(d.get('battery_id', 'unknown'))
        try:
            if bid not in roles:
                raise ValueError('no documented cathode role in curated manifest')
            if bid in seen:
                raise ValueError('duplicate battery_id')
            ion = d.get('working_ion')
            if isinstance(ion, dict):
                ion = ion.get('element') or ion.get('symbol')
            if isinstance(ion, dict):
                ion = ion.get('value')
            ion = str(ion)
            if ion not in cfg['working_ions']:
                raise ValueError('working ion outside configured vocabulary')
            d['working_ion'] = ion
            source_thermo_type = d.get('thermo_type')
            reference, resolution = resolve_thermo_reference(d, thermo_rows, cfg.get('thermo_type'))
            d = dict(d, thermo_type=reference)
            props = properties(d, cfg)
            charged, csource = resolve(d, 'id_charge')
            discharged, dsource = resolve(d, 'id_discharge')
            for s, formula in [(charged, d['formula_charge']), (discharged, d['formula_discharge'])]:
                if not s.is_ordered:
                    raise ValueError('disordered endpoint: not supported by this representation')
                if s.composition.reduced_composition != Composition(formula).reduced_composition:
                    raise ValueError('endpoint structure/formula mismatch')
            comp = discharged.composition
            validate_target_composition(comp, ion)
            chost = Composition({str(e): n for e, n in charged.composition.items() if str(e) != ion})
            host = Composition({str(e): n for e, n in comp.items() if str(e) != ion})
            if chost.reduced_composition != host.reduced_composition:
                raise ValueError('endpoints do not share a normalized host composition')
            # A real insertion interval and discharged-mass capacity cross-check.
            fc = charged.composition.get_atomic_fraction(ion)
            fd = comp.get_atomic_fraction(ion)
            if fd <= fc:
                raise ValueError('no positive carrier insertion interval')
            nc = sum(chost.values()); nd = sum(host.values())
            delta_ions = comp[ion] - charged.composition.get(ion, 0) * nd / nc
            q_check = reaction_capacity(delta_ions, cfg['working_ion_charges'][ion], float(comp.weight))
            if not np.isclose(q_check, props['capacity_mAh_g'], rtol=0.03, atol=0.5):
                raise ValueError('capacity does not match endpoint stoichiometry/discharged mass')
            cif = str(CifWriter(discharged, symprec=0.1))
            processed, token_count = prepare_cif(cif, repo, tok, cfg['context_length'])
            r = {'Database': 'Materials Project', 'Material ID': str(d['id_discharge']),
                 'Reduced Formula': comp.reduced_formula, 'CIF': processed, 'raw_cif': cif,
                 'charged_cif': str(CifWriter(charged, symprec=0.1)),
                 'battery_id': bid, 'working_ion': ion, 'carrier_charge': cfg['working_ion_charges'][ion],
                 'role': roles[bid]['role'], 'role_source': roles[bid]['source'], 'framework_formula': host.reduced_formula,
                 'charged_material_id': str(d['id_charge']), 'discharged_material_id': str(d['id_discharge']),
                 'charged_formula': d['formula_charge'], 'discharged_formula': d['formula_discharge'],
                 'charged_structure_source': csource, 'discharged_structure_source': dsource,
                 'material_ids': sorted(set(map(str, d.get('material_ids') or [])) |
                                        {str(d['id_charge']), str(d['id_discharge'])}),
                 'num_steps': d.get('num_steps'), 'thermo_type': d.get('thermo_type'),
                 'source_thermo_type': source_thermo_type, 'thermo_resolution': resolution,
                 'battery_id_origin': d.get('battery_id_origin', 'source'),
                 'carrier_fraction_charge': fc, 'carrier_fraction_discharge': fd,
                 'carrier_per_host_charge': float(charged.composition.get(ion, 0) / nc * host.reduced_composition.num_atoms),
                 'carrier_per_host_discharge': float(comp[ion] / nd * host.reduced_composition.num_atoms),
                 'ehull_charge_eV_atom': d.get('stability_charge'), 'energy_Wh_kg': d.get('energy_grav'),
                 'source_volume_change_fraction': d.get('max_delta_volume'),
                 'volume_change_pct': 100 * optional_number(d['max_delta_volume']) if optional_number(d.get('max_delta_volume')) is not None else None,
                 'capacity_all_carrier_upper_bound_mAh_g': reaction_capacity(float(comp[ion]), cfg['working_ion_charges'][ion], float(comp.weight)),
                 'capacity_definition': 'recorded_full_electrode_path_discharge_mass',
                 'density_g_cm3': float(discharged.density), 'token_count': token_count,
                 'warnings_json': json.dumps(d.get('warnings') or []), **props}
            r['formation_energy_eV_atom'] = None
            r['formation_energy_status'] = 'no matching reference-consistent thermo record'
            matches = [t for t in thermo_rows if str(t.get('material_id')) == str(d['id_discharge'])
                       and str(t.get('thermo_type')) == str(d.get('thermo_type'))]
            if len(matches) == 1:
                t = matches[0]
                fe, eh = t.get('formation_energy_per_atom'), t.get('energy_above_hull')
                if fe is not None and eh is not None and np.isfinite(float(fe)) and np.isclose(float(eh), props['ehull_discharge_eV_atom'], atol=1e-4, rtol=0):
                    r['formation_energy_eV_atom'] = float(fe)
                    r['formation_energy_status'] = 'same material ID, thermo_type and matching hull value'
                else:
                    r['formation_energy_status'] = 'thermo mismatch: descriptor left missing'
            if not r['thermo_type']:
                raise ValueError('missing thermodynamic provenance')
            rows.append(r); seen.add(bid)
        except Exception as exc:
            rejected.append({'battery_id': bid, 'reason': str(exc)})
    write_json(out / 'rejected.json', rejected)
    if not rows:
        raise ValueError('No eligible rows; inspect rejected.json. No synthetic fallback is allowed.')
    # Freeze one explicit reference family; never combine inconsistent hull definitions.
    families = Counter(str(r['thermo_type']) for r in rows)
    if len(families) != 1:
        write_json(out / 'thermo_families.json', dict(families))
        raise ValueError('Multiple thermo_type values. Select one raw snapshot family explicitly before training.')
    rows = split_components(rows, cfg)
    train_ions = {r['working_ion'] for r in rows if r['split'] == 'train'}
    observed = {r['working_ion'] for r in rows}
    cfg['working_ions'] = [ion for ion in cfg['working_ions'] if ion in observed]
    cfg['condition_ranges_by_ion'] = {ion: {key: {
        'min': min(r[key] for r in rows if r['split']=='train' and r['working_ion']==ion),
        'max': max(r[key] for r in rows if r['split']=='train' and r['working_ion']==ion)}
        for key in CONDITIONS} for ion in cfg['working_ions'] if ion in train_ions}
    scaler = fit_scaler(rows)
    for r in rows:
        for k, v in zip(CONDITIONS, scale(r, scaler)):
            r['norm_' + k] = v
    frame = pd.DataFrame(rows)
    for split in ('train', 'validation', 'test'):
        frame[frame.split == split].to_parquet(out / f'{split}.parquet', index=False)
    write_json(out / 'scaler.json', scaler)
    cfg['base_snapshot'] = str(snapshot)
    cfg['base_commit'] = snapshot.name
    cfg['pi_repo'] = str(repo)
    cfg['data_dir'] = str(out)
    write_json(out / 'resolved_config.json', cfg)
    git = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    report = {'source': manifest, 'base_commit': snapshot.name, 'pi_commit': git.stdout.strip(),
        'selection_config': read_config(config), 'accepted': len(rows), 'rejected': len(rejected),
        'rejection_reasons': dict(Counter(r['reason'] for r in rejected)),
        'counts': frame.groupby('split').size().to_dict(),
        'host_groups': frame.groupby('split').split_group.nunique().to_dict(),
        'structure_sources': frame.discharged_structure_source.value_counts().to_dict(),
        'condition_summary': {s: frame[frame.split == s][list(CONDITIONS)].describe().to_dict() for s in frame.split.unique()},
        'structure_hashes': structure_hashes,
        'thermo_sha256': sha256(thermo_path) if thermo_path.exists() else None,
        'formation_energy_status': frame.formation_energy_status.value_counts().to_dict(),
        'role_manifest_sha256': sha256(roles_path),
        'heldout_only_working_ions': sorted(observed - train_ions),
        'condition_input_width': 3,
        'ion_split_counts': frame.groupby(['working_ion','split']).size().rename('count').reset_index().to_dict('records'),
        'files': {f'{s}.parquet': sha256(out / f'{s}.parquet') for s in ('train', 'validation', 'test')},
        'limitations': ['Computed insertion candidates, not verified cycling cathodes.',
            'MP_core_ID_join may resolve a newer representative than the electrode calculation; source is recorded.',
            'Grouping controls downstream split leakage, not overlap with base pretraining.',
            'Curated cathode roles and optional per-ion potential windows define scope; positive voltage alone does not establish cathode role.']}
    write_json(out / 'dataset_manifest.json', report)
    print(json.dumps({k: report[k] for k in ('accepted', 'rejected', 'counts', 'host_groups')}, indent=2))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('download'); a.add_argument('--out', required=True)
    a = sub.add_parser('prepare'); a.add_argument('--raw', required=True); a.add_argument('--out', required=True)
    a.add_argument('--config', default=str(Path(__file__).with_name('config.json')))
    args = vars(p.parse_args()); command = args.pop('command')
    globals()[command](**args)
