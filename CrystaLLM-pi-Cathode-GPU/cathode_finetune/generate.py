"""Generate new candidate compositions and CIFs from physical-unit cathode targets."""
import argparse
import json
from pathlib import Path
from core import CONDITIONS, GNOME_PROTOCOL, MP_PROTOCOL, encode_conditions, finite, write_json
from pi_bridge import setup, prefix_classes, tokenizer, module


def generate(run_dir, targets, output_dir, count=100, seed=2026):
    import torch
    from transformers import set_seed
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    spec = json.loads((run_dir / 'run_spec.json').read_text())
    if (tuple(spec['conditions']) != CONDITIONS or spec.get('condition_input_width') != 3
            or spec.get('protocol_version') not in (GNOME_PROTOCOL, MP_PROTOCOL)):
        raise ValueError('Use a three-condition cathode checkpoint.')
    if spec['mode'] != 'prefix':
        raise ValueError('Property-guided discovery requires a trained Prefix run.')
    if set(targets) != set(CONDITIONS):
        raise ValueError('Supply exactly capacity, average voltage and E_hull; no working-ion conditioning input.')
    scaler = json.loads((run_dir / 'scaler.json').read_text())
    physical_targets = {key: finite(targets[key], key) for key in CONDITIONS}
    values = encode_conditions(physical_targets, scaler, spec, require_in_range=True)
    repo_path = Path(spec['pi_repo'])
    if not repo_path.exists():
        repo_path = Path(__file__).resolve().parents[1] / 'CrystaLLM-pi'
    repo = setup(repo_path)
    _, Model = prefix_classes(repo)
    model = Model.from_pretrained(run_dir / 'final', attn_implementation='eager')
    tok = tokenizer(repo, model.config.vocab_size)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model.to(device).eval()
    # Use pi's strict structure checks; parsing alone is not enough.
    import sys, types
    proc = module(repo / '_utils/processing.py', 'cathode_pi_processing')
    pkg = types.ModuleType('_utils'); pkg.__path__ = [str(repo / '_utils')]
    sys.modules['_utils'] = pkg; sys.modules['_utils.processing'] = proc
    validity = module(repo / '_utils/validity.py', 'cathode_pi_validity')
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError('Use a fresh generation directory.')
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = tok(tok.bos_token + '\ndata_', return_tensors='pt').to(device)
    inputs.pop('token_type_ids', None)  # never used in training or upstream pi generation
    records = []
    for i in range(count):
        set_seed(seed + i)
        with torch.no_grad():
            seq = model.generate(**inputs, condition_values=torch.tensor([values], dtype=torch.float32, device=device),
                max_new_tokens=spec['context_length'] - inputs['input_ids'].shape[1], do_sample=True,
                temperature=0.8, top_k=30, top_p=0.95, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        text = tok.decode(seq[0], skip_special_tokens=True)
        path = output_dir / f'{i:05d}.raw.cif'
        path.write_text(text)
        record = {'generation_id': f'{i:05d}', 'file': path.name, 'seed': seed + i,
                  'requested_properties': physical_targets, 'normalized_conditions': values, 'desired': values,
                  'carrier_charges': spec['working_ion_charges'],
                  'strict_valid': False, 'carrier_host_present': False, 'possible_working_ions': [],
                  'status': 'candidate properties pending independent evaluation'}
        if spec['protocol_version'] == GNOME_PROTOCOL:
            record['target_label_source'] = spec['label_source']
        else:
            record['thermo_type'] = spec.get('thermo_type')
        try:
            clean = text.replace('[', '').replace(']', '')
            sg = proc.extract_space_group_symbol(clean)
            if sg:
                clean = proc.replace_symmetry_operators(clean, sg)
            clean = proc.remove_atom_props_block(clean)
            record['strict_valid'] = bool(validity.is_valid(clean))
            structure = proc.cif_parser(clean).parse_structures(primitive=False)[0]
            record['possible_working_ions'] = [ion for ion in spec['working_ions'] if ion in structure.composition]
            record['carrier_host_present'] = bool(record['possible_working_ions']) and len(structure.composition.elements) > 1
            record['formula'] = structure.composition.reduced_formula
            if record['strict_valid'] and record['carrier_host_present']:
                structure.to(filename=str(output_dir / f'{i:05d}.cif'))
        except Exception as exc:
            record['error'] = str(exc)
        records.append(record)
    write_json(output_dir / 'generation_manifest.json', records)
    write_json(output_dir / 'generations.json', records)
    write_json(output_dir / 'summary.json', {'attempts': count,
        'strict_valid_and_carrier_host_present': sum(r['strict_valid'] and r['carrier_host_present'] for r in records),
        'battery_properties_independently_evaluated': 0})
    return records

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True); p.add_argument('--targets', required=True, help='JSON file in physical units')
    p.add_argument('--output-dir', required=True); p.add_argument('--count', type=int, default=100)
    a = p.parse_args()
    generate(a.run_dir, json.loads(Path(a.targets).read_text()), a.output_dir, a.count)
