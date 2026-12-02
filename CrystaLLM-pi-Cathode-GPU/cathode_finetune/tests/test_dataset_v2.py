"""Data-only regression tests. No model creation, fitting, or network requests."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_prepare_accepts_oxygen_free_multi_ion_cathode_scope(tmp_path, monkeypatch):
    import huggingface_hub
    import pandas as pd
    from transformers import GPT2Config
    from pymatgen.core import Structure, Lattice
    from core import write_json, sha256, CONDITIONS
    from dataset import prepare
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root/'config.json').read_text())
    cfg['pi_repo'] = str(root.parent/'CrystaLLM-pi')
    cfg['thermo_type']='fixture_reference'
    cfg['cathode_roles_csv']=str(tmp_path/'roles.csv')
    config = tmp_path/'config.json'; write_json(config,cfg)
    snapshot = tmp_path/'fixture_snapshot'; snapshot.mkdir()
    monkeypatch.setattr(huggingface_hub,'snapshot_download',lambda *a,**kw:str(snapshot))
    monkeypatch.setattr(GPT2Config,'from_pretrained',lambda *a,**kw:SimpleNamespace(vocab_size=10000,n_positions=1024))
    raw=tmp_path/'raw'; (raw/'structures').mkdir(parents=True)
    docs=[]; thermos=[]
    for i,metal in enumerate(['Fe','Co','Ni','Mn','V','Cr','Ti','Cu']):
      for j,ion in enumerate(['Li','Na','Mg','Al']):
        positions=[[0,0,0],[.4,.4,.4],[.2,.3,.6],[.7,.8,.2],[.1,.7,.9]]
        discharge=Structure(Lattice.cubic(5+i*.01),[ion,metal,'F','F','F'],positions)
        charge=Structure(Lattice.cubic(4.9+i*.01),[metal,'F','F','F'],positions[1:])
        dc,cc=f'mp-{1000+i*10+j}',f'mp-{2000+i}'
        write_json(raw/'structures'/f'{dc}.json',discharge.as_dict())
        write_json(raw/'structures'/f'{cc}.json',charge.as_dict())
        docs.append(dict(battery_id=f'{cc}_{ion}',working_ion=ion,id_charge=cc,id_discharge=dc,
            material_ids=[cc,dc],formula_charge=charge.composition.reduced_formula,
            formula_discharge=discharge.composition.reduced_formula,average_voltage=1.5+i*.2,
            capacity_grav=cfg['working_ion_charges'][ion]*26801.481/float(discharge.composition.weight),
            stability_discharge=.01+i*.005,thermo_type='fixture_reference',num_steps=1))
        thermos.append(dict(material_id=dc,thermo_type='fixture_reference',
            formation_energy_per_atom=-2.,energy_above_hull=.01+i*.005))
    pd.DataFrame([{'battery_id':d['battery_id'],'role':'cathode_candidate','source':'test fixture, not a scientific label'}
                  for d in docs]).to_csv(cfg['cathode_roles_csv'],index=False)
    # Mismatched reference hull must not silently supply a formation descriptor.
    thermos[0]['energy_above_hull']=.9
    write_json(raw/'electrodes.json',docs); write_json(raw/'thermo.json',thermos)
    write_json(raw/'download_manifest.json',{'mp_database_version':'fixture',
        'electrodes_sha256':sha256(raw/'electrodes.json')})
    output=tmp_path/'prepared'; prepare(raw,output,config)
    report=json.loads((output/'dataset_manifest.json').read_text())
    assert report['accepted']==32,(output/'rejected.json').read_text()
    frame=pd.concat([pd.read_parquet(output/f'{s}.parquet') for s in ['train','validation','test']])
    assert len(CONDITIONS)==3
    assert frame['volume_change_pct'].isna().all()
    assert frame['formation_energy_eV_atom'].notna().sum()==31
    assert all('O' not in formula for formula in frame['Reduced Formula'])
    assert (frame['capacity_definition']=='recorded_full_electrode_path_discharge_mass').all()
    assert (frame['capacity_all_carrier_upper_bound_mAh_g']>0).all()

    resolved=json.loads((output/'resolved_config.json').read_text())
    assert set(resolved['working_ions'])=={'Li','Na','Mg','Al'}
    assert not frame['Reduced Formula'].str.contains('Li').all()

    assert resolved['condition_input_width'] == 3
    assert len([c for c in frame.columns if c.startswith('norm_')]) == 3
    from core import encode_conditions
    scaler=json.loads((output/'scaler.json').read_text())
    for row in frame.to_dict('records'):
        assert len(encode_conditions(row,scaler,resolved)) == 3
