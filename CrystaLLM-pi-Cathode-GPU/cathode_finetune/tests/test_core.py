import json
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import CONDITIONS, properties, split_components, fit_scaler, scale, write_json
CFG = dict(min_voltage=2., max_voltage=5.5, split_seed=42, test_fraction=.15, validation_fraction=.15)

def test_required_properties_and_validation():
    d = dict(average_voltage=3.5, capacity_grav=170, stability_discharge=.03, max_delta_volume=.08)
    assert tuple(properties(d, CFG)) == CONDITIONS
    assert len(CONDITIONS) == 3
    from core import optional_number
    assert optional_number('unavailable') is None
    assert optional_number(float('nan')) is None
    assert optional_number(.05) == .05
    assert properties({k:v for k,v in d.items() if k != 'max_delta_volume'}, CFG) == properties(d, CFG)
    for field, value in [('capacity_grav', 0), ('stability_discharge', -.1), ('average_voltage', 1.), ('stability_discharge', float('nan'))]:
        with pytest.raises(ValueError):
            properties({**d, field: value}, CFG)

def test_transitive_groups_and_determinism():
    rows = [dict(battery_id=str(i), framework_formula=str(i), material_ids=[str(i)]) for i in range(12)]
    rows[1]['material_ids'] += ['0']; rows[2]['material_ids'] += ['1']
    rows[4]['framework_formula'] = rows[3]['framework_formula']
    a = split_components(rows, CFG)
    assert len({a[i]['split_group'] for i in (0, 1, 2)}) == 1
    assert a[3]['split_group'] == a[4]['split_group']
    for i in range(len(a)):
        for j in range(i):
            if set(a[i]['material_ids']) & set(a[j]['material_ids']):
                assert a[i]['split'] == a[j]['split']
    assert [x['split'] for x in a] == [x['split'] for x in split_components(rows, CFG)]

def test_scaler_uses_only_train_never_clips():
    rows = [{'split': s, **dict.fromkeys(CONDITIONS, v)} for s, v in [('train', 2), ('train', 4), ('test', 100)]]
    scaler = fit_scaler(rows)
    assert scaler[CONDITIONS[0]] == {'min': 2, 'max': 4}
    assert scale(rows[-1], scaler)[0] == 49
    with pytest.raises(ValueError):
        scale(rows[-1], scaler, require_in_range=True)

def test_reports_null_undefined_statistics(tmp_path):
    p = tmp_path / 'report.json'; write_json(p, {'std': float('nan')})
    assert json.loads(p.read_text()) == {'std': None}


def test_no_oxygen_requirement():
    from core import validate_target_composition
    validate_target_composition({'Li': 1, 'Fe': 1, 'F': 3}, 'Li')
    validate_target_composition({'Na': 1, 'Mn': 2, 'O': 4}, 'Na')
    for invalid in [{'Fe':1, 'F':3}, {'Li':1}]:
        with pytest.raises(ValueError):
            validate_target_composition(invalid, 'Li')


def test_ion_is_metadata_only_and_capacity_still_uses_charge():
    from core import encode_conditions, reaction_capacity
    cfg={'working_ions':['Li','Na','Mg']}
    scaler={c:{'min':0.,'max':10.} for c in CONDITIONS}
    values=dict.fromkeys(CONDITIONS,5.)
    a=encode_conditions(dict(values,working_ion='Li'),scaler,cfg)
    b=encode_conditions(dict(values,working_ion='Mg'),scaler,cfg)
    assert a == b == [.5,.5,.5]
    assert encode_conditions(values,scaler,cfg) == a  # Ion is not required for generation.
    assert reaction_capacity(1,2,100)==2*reaction_capacity(1,1,100)


def test_live_schema_missing_reference_requires_both_endpoints():
    from core import resolve_thermo_reference,electrode_identifier
    d={'working_ion':'Mg','id_charge':'mp-a','id_discharge':'mp-b','material_ids':['mp-a','mp-b'],
       'thermo_type':None,'stability_charge':.01,'stability_discharge':.02}
    ts=[{'material_id':'mp-'+i,'thermo_type':'GGA_GGA+U','energy_above_hull':v}
        for i,v in [('a',.01),('b',.02)]]
    assert resolve_thermo_reference(d,ts,'GGA_GGA+U')[0]=='GGA_GGA+U'
    with pytest.raises(ValueError):resolve_thermo_reference(d,ts[:1],'GGA_GGA+U')
    with pytest.raises(ValueError):resolve_thermo_reference(dict(d,stability_discharge=.5),ts,'GGA_GGA+U')
    a,origin=electrode_identifier(d)
    assert a.startswith('electrode-') and 'local' in origin
    assert electrode_identifier(dict(d,material_ids=['mp-b','mp-a']))[0]==a
