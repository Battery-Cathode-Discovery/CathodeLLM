"""Evaluate held-out generation and score separately evaluated candidate properties."""
import argparse
import json
from math import isclose
from pathlib import Path
from core import (CONDITIONS, GNOME_PROTOCOL, encode_conditions, finite, reaction_capacity,
                  sha256, validate_target_composition, write_json)
from pi_bridge import setup, prefix_classes, module, tokenizer, load_model, resolve_runtime


def run(data_dir, output_dir, run_dir=None, control='right', samples=10, seed=1001,
        prompt_mode='formula', split='test', max_targets=None):
    import numpy as np
    import pandas as pd
    import torch
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    from transformers import set_seed
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    if samples < 1 or prompt_mode not in ('formula', 'property-only') or split not in ('validation', 'test'):
        raise ValueError('Require positive samples, a supported prompt mode and a held-out split.')
    if max_targets is not None and max_targets < 1:
        raise ValueError('The target limit must be positive.')
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError('Use a fresh evaluation directory to preserve prior results.')
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((data_dir / 'resolved_config.json').read_text())
    cfg = resolve_runtime(cfg, data_dir)
    candidates = cfg.get('protocol_version') == GNOME_PROTOCOL
    id_key = 'candidate_id' if candidates else 'battery_id'
    manifest = json.loads((data_dir / 'dataset_manifest.json').read_text())
    for name, digest in manifest['files'].items():
        if sha256(data_dir / name) != digest:
            raise ValueError('Dataset hash mismatch')
    repo = setup(cfg['pi_repo'])
    conditional = False
    if run_dir:
        spec = json.loads((Path(run_dir) / 'run_spec.json').read_text())
        if spec['dataset_manifest_sha256'] != sha256(data_dir / 'dataset_manifest.json'):
            raise ValueError('Checkpoint and dataset are not paired')
        conditional = spec['mode'] == 'prefix'
        if conditional:
            _, Model = prefix_classes(repo)
            model = Model.from_pretrained(Path(run_dir) / 'final', attn_implementation='eager')
        else:
            from transformers import GPT2LMHeadModel
            model = GPT2LMHeadModel.from_pretrained(Path(run_dir) / 'final', attn_implementation='eager')
    else:
        model = load_model(repo, cfg['base_snapshot'], cfg, conditional=False)
    if control != 'right' and not conditional:
        raise ValueError('Condition controls apply to the Prefix model only.')
    tok = tokenizer(repo, model.config.vocab_size)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = model.to(device).eval()
    proc = module(repo / '_utils/processing.py', 'cathode_pi_processing')
    # validity.py imports processing through _utils; provide a namespace containing
    # just the actual upstream processing module to avoid optional metrics imports.
    import sys, types
    pkg = types.ModuleType('_utils'); pkg.__path__ = [str(repo / '_utils')]
    sys.modules['_utils'] = pkg
    sys.modules['_utils.processing'] = proc
    valid = module(repo / '_utils/validity.py', 'cathode_pi_validity')
    scaler = json.loads((data_dir / 'scaler.json').read_text())
    heldout = pd.read_parquet(data_dir / f'{split}.parquet').sort_values(id_key).reset_index(drop=True)
    eligible_targets = len(heldout)
    if prompt_mode == 'property-only':
        # Use real held-out property triples within the training marginal ranges.
        # Select the same distinct targets across model variants and generation seeds.
        cols = ['norm_' + key for key in CONDITIONS]
        in_range = heldout[cols].ge(0).all(axis=1) & heldout[cols].le(1).all(axis=1)
        heldout = heldout.loc[in_range].drop_duplicates(subset=list(CONDITIONS))
        eligible_targets = len(heldout)
        if max_targets is not None and not heldout.empty:
            heldout = select_diverse_targets(heldout, cols, max_targets, id_key)
    elif max_targets is not None and len(heldout) > max_targets:
        heldout = heldout.sample(n=max_targets, random_state=cfg['split_seed']).sort_values(id_key)
    if heldout.empty:
        raise ValueError(f'Empty {split} split')
    train = pd.read_parquet(data_dir / 'train.parquet')
    train_structures = {}
    for r in train.to_dict('records'):
        train_structures.setdefault(r['Reduced Formula'], []).append(Structure.from_str(r['raw_cif'], fmt='cif'))
    matcher = StructureMatcher()
    rng = np.random.default_rng(seed)
    # Compare against a distinct real training vector. Prefer the same carrier
    # so the control does not primarily shift the battery system's label distribution.
    train_rows = train.to_dict('records')
    train_by_ion = {}
    for row in train_rows:
        train_by_ion.setdefault(row['working_ion'], []).append(row)
    records, generated = [], {}
    for i, row in enumerate(heldout.to_dict('records')):
        desired = encode_conditions(row, scaler, cfg)
        used, control_ion = (desired, None) if conditional else (None, None)
        if control == 'shuffled':
            pool = train_by_ion.get(row['working_ion'], [])
            choices = [r for r in pool if encode_conditions(r, scaler, cfg) != desired]
            if not choices:
                choices = [r for r in train_rows if encode_conditions(r, scaler, cfg) != desired]
            if not choices:
                raise ValueError('No distinct training condition for shuffled control.')
            wrong = choices[rng.integers(len(choices))]
            used, control_ion = encode_conditions(wrong, scaler, cfg), wrong['working_ion']
        reference = None
        prompt = f'{tok.bos_token}\ndata_'
        if prompt_mode == 'formula':
            reference = Structure.from_str(row['raw_cif'], fmt='cif')
            formula = proc.extract_data_formula(row['CIF'])
            prompt += f'{formula}\n'
        inputs = tok(prompt, return_tensors='pt').to(device)
        # Training and upstream pi generation never pass token_type_ids; GPT-2 would add wte[0] to
        # every position, and PrefixGPT.generate rejects the argument outright.
        inputs.pop('token_type_ids', None)
        remaining = cfg['context_length'] - inputs['input_ids'].shape[1]
        kwargs = {'condition_values': torch.tensor([used], dtype=torch.float32, device=device)} if conditional else {}
        for j in range(samples):
            sample_seed = seed + i * samples + j
            set_seed(sample_seed)
            with torch.no_grad():
                seq = model.generate(**inputs, **kwargs, max_new_tokens=remaining,
                    do_sample=True, temperature=0.8, top_k=30, top_p=0.95,
                    eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            text = tok.decode(seq[0], skip_special_tokens=True)
            text = text.replace('[', '').replace(']', '')
            gid = f'{i:05d}_{j:03d}'
            (output_dir / f'{gid}.raw.cif').write_text(text)
            record = {'generation_id': gid, id_key: row[id_key], 'seed': sample_seed,
                      'working_ion': row['working_ion'] if reference is not None else None,
                      'target_source_working_ion': row['working_ion'], 'shuffled_source_working_ion': control_ion,
                      'carrier_charges': cfg['working_ion_charges'],
                      'control': control, 'desired': desired, 'used': used,
                      'requested_properties': {key: float(row[key]) for key in CONDITIONS},
                      'target_in_training_marginal_ranges': all(0 <= value <= 1 for value in desired),
                      'parsed': False, 'strict_valid': False, 'composition_match': None,
                      'matches_heldout': None, 'unique': False, 'novel_vs_finetune_train': False,
                      'property_status': 'not independently evaluated'}
            if candidates:
                record['target_label_source'] = cfg['label_source']
                record['possible_working_ions'] = []
            else:
                record['thermo_type'] = row['thermo_type']
            try:
                sg = proc.extract_space_group_symbol(text)
                if sg:
                    text = proc.replace_symmetry_operators(text, sg)
                text = proc.remove_atom_props_block(text)
                record['strict_valid'] = bool(valid.is_valid(text))
                structure = proc.cif_parser(text).parse_structures(primitive=False)[0]
                record['parsed'] = True
                if reference is not None:
                    record['composition_match'] = structure.composition.reduced_composition == reference.composition.reduced_composition
                    record['matches_heldout'] = bool(record['strict_valid'] and matcher.fit(structure, reference))
                if record['strict_valid']:
                    formula = structure.composition.reduced_formula
                    if candidates and len(structure.composition.elements) > 1:
                        record['possible_working_ions'] = [
                            ion for ion in cfg['working_ions'] if ion in structure.composition]
                    record['unique'] = not any(matcher.fit(structure, s) for s in generated.get(formula, []))
                    record['novel_vs_finetune_train'] = not any(matcher.fit(structure, s) for s in train_structures.get(formula, []))
                    generated.setdefault(formula, []).append(structure)
                    record['density_g_cm3'] = float(structure.density)
                    structure.to(filename=str(output_dir / f'{gid}.cif'))
            except Exception as exc:
                record['error'] = str(exc)
            records.append(record)
    write_json(output_dir / 'generations.json', records)
    summary = {'attempts': len(records),
               ('heldout_candidates' if candidates else 'heldout_electrodes'): len(heldout),
               ('samples_per_candidate' if candidates else 'samples_per_electrode'): samples,
               'eligible_targets_before_budget': eligible_targets,
               'prompt_mode': prompt_mode, 'split': split,
               'checkpoint': str(run_dir) if run_dir else cfg['base_snapshot'], 'control': control, 'seed': seed,
               'scope': 'structural metrics'}
    metrics = ['parsed', 'strict_valid', 'unique', 'novel_vs_finetune_train']
    if candidates:
        metrics.append('possible_working_ions')
    if prompt_mode == 'formula':
        metrics += ['composition_match', 'matches_heldout']
        matched = {r[id_key] for r in records if r['matches_heldout']}
        summary['candidate_match_at_k' if candidates else 'electrode_match_at_k'] = len(matched) / len(heldout)
    for key in metrics:
        summary[key + '_fraction_all_attempts'] = sum(bool(r[key]) for r in records) / len(records)
    summary['by_working_ion_metadata'] = {}
    for ion in sorted({r['target_source_working_ion'] for r in records}):
        subset = [r for r in records if r['target_source_working_ion'] == ion]
        summary['by_working_ion_metadata'][ion] = {'attempts': len(subset),
            'strict_valid_fraction': sum(r['strict_valid'] for r in subset)/len(subset)}
    write_json(output_dir / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


def select_diverse_targets(frame, columns, limit, id_key='battery_id'):
    """Choose observed triples from the centre outwards in normalized property space."""
    import numpy as np

    points = frame[columns].to_numpy()
    centre = np.median(points, axis=0)
    index = int(np.argmin(np.linalg.norm(points - centre, axis=1)))
    selected = []
    nearest = np.full(len(points), np.inf)
    for _ in range(min(limit, len(points))):
        selected.append(index)
        nearest = np.minimum(nearest, np.linalg.norm(points - points[index], axis=1))
        nearest[index] = -np.inf
        index = int(np.argmax(nearest))
    return frame.iloc[selected].sort_values(id_key)


def score_candidate_properties(generations, estimates, out):
    """Compare candidate-level estimates for the generated CIFs against requested targets."""
    import pandas as pd
    from pymatgen.core import Structure

    generations = Path(generations)
    attempts = json.loads(generations.read_text())
    lookup = {attempt['generation_id']: attempt for attempt in attempts}
    evaluated = pd.read_parquet(estimates)
    required = {'generation_id', 'working_ion', 'method', 'cif_sha256', *CONDITIONS}
    if required - set(evaluated):
        raise ValueError(f'Missing candidate evaluation fields: {required - set(evaluated)}')
    if evaluated.empty or evaluated.generation_id.duplicated().any():
        raise ValueError('Supply one evaluation per scored generation ID.')
    methods = evaluated.method.unique()
    if len(methods) != 1 or not isinstance(methods[0], str) or not methods[0].strip():
        raise ValueError('Use one documented evaluation method for all generated candidates.')

    tolerance = dict(zip(CONDITIONS, [0.25, 20.0, 0.025]))
    errors = {key: [] for key in CONDITIONS}
    joint = 0
    for row in evaluated.to_dict('records'):
        attempt = lookup.get(row['generation_id'])
        if (not attempt or not attempt['strict_valid'] or not attempt.get('requested_properties')
                or attempt.get('target_label_source') != 'Energy-GNoME'):
            raise ValueError('Evaluation must refer to a valid Energy-GNoME-conditioned candidate attempt.')
        ion = row['working_ion']
        if ion not in attempt.get('possible_working_ions', []) or (attempt.get('working_ion') and ion != attempt['working_ion']):
            raise ValueError('Evaluated working ion is incompatible with the generated candidate.')
        path = generations.parent / (attempt['generation_id'] + '.cif')
        if sha256(path) != row['cif_sha256']:
            raise ValueError('Candidate evaluation CIF hash does not match the generated CIF.')
        validate_target_composition(Structure.from_file(path).composition, ion)
        values = {key: finite(row[key], key) for key in CONDITIONS}
        if values['capacity_mAh_g'] <= 0 or values['ehull_discharge_eV_atom'] < 0:
            raise ValueError('Require positive theoretical capacity and nonnegative energy above hull.')
        passed = []
        for key in CONDITIONS:
            target = finite(attempt['requested_properties'][key], key)
            error = abs(values[key] - target)
            errors[key].append(error)
            passed.append(error <= tolerance[key])
        joint += all(passed)
    report = property_metrics(attempts, errors, joint, tolerance)
    report['method'] = methods[0]
    write_json(out, report)
    return report


def property_metrics(attempts, errors, joint, tolerance):
    n = len(errors[CONDITIONS[0]])
    return {'attempts': len(attempts), 'independently_evaluated': n,
            'evaluation_coverage': n / len(attempts), 'joint_hit_fraction_evaluated': joint / n,
            'joint_hits_per_all_generation_attempts': joint / len(attempts),
            'tolerances': tolerance,
            'mae': {k: sum(v) / n for k, v in errors.items()},
            'hit_fraction_evaluated': {k: sum(x <= tolerance[k] for x in v) / n for k, v in errors.items()}}


def score_properties(generations, measurements, scaler_path, out):
    """Score independently evaluated reactions with explicit evaluation coverage.

    Measurements must refer to actual generated discharged structures, not their
    nearest known database neighbour. Missing measurements remain unevaluated.
    """
    import pandas as pd
    from pymatgen.core import Composition, Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
    attempts = json.loads(Path(generations).read_text())
    measured = pd.read_parquet(measurements)
    required = {'generation_id', 'method', 'reaction_id', 'charged_cif', 'discharged_cif',
                'working_ion', 'thermo_type', *CONDITIONS}
    if not required <= set(measured.columns):
        raise ValueError(f'Missing independent measurement fields: {required - set(measured.columns)}')
    if measured.generation_id.duplicated().any():
        raise ValueError('Duplicate generation IDs in independent measurements')
    lookup = {r['generation_id']: r for r in attempts}
    scaler = json.loads(Path(scaler_path).read_text())
    tolerance = dict(zip(CONDITIONS, [0.25, 20.0, 0.025]))
    errors = {k: [] for k in CONDITIONS}; joint = 0
    matcher = StructureMatcher()
    for r in measured.to_dict('records'):
        if r['generation_id'] not in lookup:
            raise ValueError('Measurement does not correspond to a generated ID')
        original = lookup[r['generation_id']]
        if len(original.get('desired', [])) != len(CONDITIONS):
            raise ValueError('Generation must record all three numerical targets.')
        if original.get('working_ion') and r['working_ion'] != original['working_ion']:
            raise ValueError('Independent reaction has the wrong working ion')
        if not original.get('thermo_type') or r['thermo_type'] != original['thermo_type']:
            raise ValueError('Evaluate E_hull with the same reference family as the target.')
        if not original['strict_valid'] or not all(isinstance(r[k], str) and r[k].strip()
                for k in ('method', 'reaction_id', 'charged_cif', 'discharged_cif')):
            raise ValueError('Require a valid generated structure and documented independent reaction')
        path = Path(generations).parent / (r['generation_id'] + '.cif')
        generated = Structure.from_file(path)
        endpoint = Structure.from_str(r['discharged_cif'], fmt='cif')
        charged = Structure.from_str(r['charged_cif'], fmt='cif')
        ion = r['working_ion']
        discharge_comp, charge_comp = endpoint.composition, charged.composition
        if ion not in discharge_comp:
            raise ValueError('Evaluated discharged structure does not contain the reported carrier')
        if not matcher.fit(generated, endpoint):
            raise ValueError('Independent evaluation used a different discharged structure')
        discharge_host = Composition({el: n for el, n in discharge_comp.items() if str(el) != ion})
        charge_host = Composition({el: n for el, n in charge_comp.items() if str(el) != ion})
        if not charge_host or not discharge_host or charge_host.reduced_composition != discharge_host.reduced_composition:
            raise ValueError('Charged structure and generated endpoint must share an insertion host.')
        delta = discharge_comp[ion] - charge_comp[ion] * discharge_host.num_atoms / charge_host.num_atoms
        if delta <= 0:
            raise ValueError('Charged structure must contain less working ion per host than discharged structure.')
        measured_values = {key: finite(r[key], key) for key in CONDITIONS}
        charge = original.get('carrier_charges', {}).get(ion)
        if charge is None:
            raise ValueError('Working ion has no documented carrier charge in the experiment.')
        capacity = reaction_capacity(delta, charge, float(discharge_comp.weight))
        if not isclose(measured_values['capacity_mAh_g'], capacity, rel_tol=0.03, abs_tol=0.5):
            raise ValueError('Measured capacity is inconsistent with the supplied reaction interval.')
        if measured_values['ehull_discharge_eV_atom'] < 0:
            raise ValueError('This experiment uses conventional energy above the hull.')
        passed = []
        for key, normalized in zip(CONDITIONS, original['desired']):
            original_targets = original.get('requested_properties')
            target = (original_targets[key] if original_targets else
                      scaler[key]['min'] + normalized * (scaler[key]['max'] - scaler[key]['min']))
            error = abs(measured_values[key] - target)
            errors[key].append(error); passed.append(error <= tolerance[key])
        joint += all(passed)
    n = len(measured)
    if not n:
        raise ValueError('No independently evaluated reactions')
    report = property_metrics(attempts, errors, joint, tolerance)
    write_json(out, report)
    return report

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True); p.add_argument('--output-dir', required=True)
    p.add_argument('--run-dir'); p.add_argument('--control', choices=['right', 'shuffled'], default='right')
    p.add_argument('--samples', type=int, default=10); p.add_argument('--seed', type=int, default=1001)
    p.add_argument('--prompt-mode', choices=['formula', 'property-only'], default='formula')
    p.add_argument('--split', choices=['validation', 'test'], default='test')
    p.add_argument('--max-targets', type=int)
    run(**vars(p.parse_args()))
