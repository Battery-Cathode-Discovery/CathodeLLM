"""Dependency-free dataset invariants shared by extraction, training and tests."""
import hashlib
import json
import math
import random
from pathlib import Path

CONDITIONS = ('average_voltage_V', 'capacity_mAh_g', 'ehull_discharge_eV_atom')
GNOME_PROTOCOL = 'cathode-v5-energy-gnome'
MP_PROTOCOL = 'cathode-v4-three-numeric-conditions'

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    def clean(value):
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    tmp.write_text(json.dumps(clean(obj), indent=2, allow_nan=False, default=str) + '\n')
    tmp.replace(path)

def read_config(path):
    cfg = json.loads(Path(path).read_text())
    if not cfg.get('working_ions') or set(cfg['working_ions']) - set(cfg.get('working_ion_charges', {})):
        raise ValueError('Every working ion requires an explicit reaction charge convention.')
    if tuple(cfg['conditions']) != CONDITIONS:
        raise ValueError('Condition order must match the documented three-property schema.')
    return cfg

def finite(value, name):
    if isinstance(value, bool) or value is None:
        raise ValueError(f'{name}: missing/not numeric')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{name}: nonfinite')
    return value

def optional_number(value):
    """Auxiliary descriptors must not filter examples with complete target labels."""
    try:
        return finite(value, 'optional descriptor')
    except (ValueError, TypeError):
        return None

def properties(doc, cfg):
    v = finite(doc.get('average_voltage'), 'voltage')
    q = finite(doc.get('capacity_grav'), 'capacity')
    h = finite(doc.get('stability_discharge'), 'discharge stability')
    lo, hi = cfg.get('voltage_windows', {}).get(str(doc.get('working_ion')), [cfg['min_voltage'], cfg['max_voltage']])
    if v <= 0 or (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError('outside declared working-ion voltage window')
    if q <= 0 or h < 0:
        raise ValueError('nonpositive capacity or negative conventional energy above hull')
    return dict(zip(CONDITIONS, [v, q, h]))

def validate_target_composition(comp, working_ion):
    """Require the specified carrier and a host; no oxygen/anion requirement."""
    if float(comp.get(working_ion, 0)) <= 0 or not any(str(e) != working_ion for e in comp):
        raise ValueError('Target must contain the working ion and a non-carrier host framework')

def split_components(rows, cfg, *, formula_key='framework_formula', id_key='battery_id'):
    """Group related compositions and any shared material IDs transitively."""
    parent = list(range(len(rows)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owners = {}
    for i, r in enumerate(rows):
        keys = ['formula:' + r[formula_key]]
        keys += ['material:' + str(x) for x in r['material_ids']]
        for key in keys:
            if key in owners:
                parent[root(i)] = root(owners[key])
            else:
                owners[key] = i
    groups = {}
    for i in range(len(rows)):
        groups.setdefault(root(i), []).append(i)
    groups = list(groups.values())
    if len(groups) < 3:
        raise ValueError('Need at least three independent host groups for train/validation/test.')
    random.Random(cfg['split_seed']).shuffle(groups)
    # Allocate entire groups; achieved row proportions are reported, never hidden.
    n = len(groups)
    nt = max(1, round(n * cfg['test_fraction']))
    nv = max(1, round(n * cfg['validation_fraction']))
    if nt + nv >= n:
        raise ValueError('Split fractions leave no training groups.')
    for gidx, members in enumerate(groups):
        split = 'test' if gidx < nt else 'validation' if gidx < nt + nv else 'train'
        group_id = hashlib.sha256('|'.join(sorted(rows[i][id_key] for i in members)).encode()).hexdigest()[:16]
        for i in members:
            rows[i]['split'] = split
            rows[i]['split_group'] = group_id
    return rows

def fit_scaler(rows):
    train = [r for r in rows if r['split'] == 'train']
    if not train:
        raise ValueError('No training rows')
    result = {}
    for key in CONDITIONS:
        vals = [finite(r[key], key) for r in train]
        lo, hi = min(vals), max(vals)
        if hi <= lo:
            raise ValueError(f'{key} has no training variation; cannot learn its control.')
        result[key] = {'min': lo, 'max': hi}
    return result

def scale(values, scaler, require_in_range=False):
    out = []
    for key in CONDITIONS:
        v = finite(values[key], key)
        lo, hi = scaler[key]['min'], scaler[key]['max']
        if require_in_range and not lo <= v <= hi:
            raise ValueError(f'{key}={v} outside training range [{lo}, {hi}]')
        out.append((v - lo) / (hi - lo))  # Never clip validation/test values.
    return out

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode_conditions(values, scaler, cfg=None, require_in_range=False):
    """Exactly three numerical targets. Working ion and other metadata are not inputs."""
    return scale(values, scaler, require_in_range)


def reaction_capacity(delta_ions, carrier_charge, discharged_mass):
    return delta_ions * abs(carrier_charge) * 26801.481 / discharged_mass


def electrode_identifier(doc):
    """Stable local join key when the API omits its computed battery_id property."""
    if doc.get('battery_id'):
        return str(doc['battery_id']), 'source'
    content = {k: doc.get(k) for k in ('working_ion','id_charge','id_discharge','material_ids')}
    content['material_ids'] = sorted(map(str, content['material_ids'] or []))
    if not content['working_ion'] or not content['id_charge'] or not content['id_discharge']:
        raise ValueError('Cannot identify electrode without carrier and endpoint IDs')
    digest = hashlib.sha256(json.dumps(content,sort_keys=True,default=str).encode()).hexdigest()[:24]
    return 'electrode-' + digest, 'derived_local_fingerprint_not_MP_battery_id'


def resolve_thermo_reference(doc, thermo_rows, selected):
    """Never guess a missing reference family or infer it just because E_hull is zero."""
    explicit = doc.get('thermo_type')
    if explicit:
        if selected and str(explicit) != selected:
            raise ValueError('outside selected thermo_type')
        return str(explicit), 'explicit source thermo_type'
    if not selected:
        raise ValueError('Missing source thermo_type: select a reference and verify both endpoints')
    for state in ('charge','discharge'):
        candidates = [t for t in thermo_rows if str(t.get('material_id')) == str(doc.get('id_'+state))
                      and str(t.get('thermo_type')) == selected]
        if len(candidates) != 1:
            raise ValueError('Missing or ambiguous matching endpoint thermo record')
        label = finite(doc.get('stability_'+state), state+' source hull')
        current = finite(candidates[0].get('energy_above_hull'), state+' current hull')
        if abs(label-current) > 1e-4:
            raise ValueError('Electrode/current thermo hull mismatch; do not mix references')
    return selected, 'selected reference verified against both endpoint hull labels; source type missing'
