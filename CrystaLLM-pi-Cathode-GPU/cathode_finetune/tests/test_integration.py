"""Small synthetic fixtures test code correctness, not material-generation performance."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def test_collator_conditions_and_padding():
    from train import collate
    batch = collate([{'input_ids':[1,2,3], 'condition_values':[0,0,0]},
                     {'input_ids':[4,5], 'condition_values':[1,1,1]}], pad_id=0)
    assert batch['labels'].tolist() == [[1,2,3], [4,5,-100]]
    assert batch['condition_values'].tolist() == [[0]*3, [1]*3]
    assert batch['attention_mask'].tolist() == [[1,1,1], [1,1,0]]

def test_prefix_transfer_gradient_save_reload_generate(tmp_path):
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    from pi_bridge import setup, load_model, prefix_classes
    repo = setup(Path(__file__).resolve().parents[2] / 'CrystaLLM-pi')
    cfg = GPT2Config(vocab_size=32, n_positions=24, n_ctx=24, n_embd=16, n_layer=2, n_head=2,
                     bos_token_id=1, eos_token_id=2, pad_token_id=0)
    base = GPT2LMHeadModel(cfg)
    base.save_pretrained(tmp_path / 'base')
    settings = {'n_prefix_tokens':2, 'n_hidden_cond':8, 'context_length':24, 'conditions':['average_voltage_V','capacity_mAh_g','ehull_discharge_eV_atom'], 'working_ions':['Li']}
    model = load_model(repo, tmp_path / 'base', settings)
    assert torch.equal(model.transformer.wpe.weight[2:], base.transformer.wpe.weight)
    assert torch.equal(model.transformer.h[0].attn.c_attn.weight, base.transformer.h[0].attn.c_attn.weight)
    ids = torch.tensor([[1,3,4,5,2]])
    cond = torch.tensor([[.1,.2,.3]])
    model.train(); result = model(input_ids=ids, labels=ids, condition_values=cond)
    assert result.loss.isfinite()
    result.loss.backward()
    assert model.conditioning.to_kv.weight.grad.abs().sum() > 0
    assert model.transformer.h[0].attn.c_attn.weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        a = model(input_ids=ids, condition_values=cond).logits
        b = model(input_ids=ids, condition_values=1-cond).logits
    assert not torch.allclose(a,b)
    model.save_pretrained(tmp_path / 'prefix')
    _, Model = prefix_classes(repo)
    restored = Model.from_pretrained(tmp_path / 'prefix', attn_implementation='eager').eval()
    with torch.no_grad():
        assert torch.allclose(a, restored(input_ids=ids, condition_values=cond).logits, atol=1e-6)
        output = restored.generate(input_ids=ids[:,:2], attention_mask=torch.ones_like(ids[:,:2]),
            condition_values=cond, max_new_tokens=3, do_sample=False)
    assert output.shape[1] > 2

def test_pi_preprocessing_and_tokenization():
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.cif import CifWriter
    from pi_bridge import setup, tokenizer, augment
    repo = setup(Path(__file__).resolve().parents[2] / 'CrystaLLM-pi')
    s = Structure(Lattice.cubic(4.2), ['Li','Fe','O','O'], [[0,0,0],[.4,.4,.4],[.2,.3,.6],[.7,.8,.2]])
    text = augment(str(CifWriter(s, symprec=.1)), repo)
    tok = tokenizer(repo, 10000)
    ids = tok(f'{tok.bos_token}\n{text}\n{tok.eos_token}')['input_ids']
    assert ids and tok.unk_token_id not in ids
    assert 'data_[' in text

def test_prepare_and_train_from_frozen_fixture(tmp_path, monkeypatch):
    import json
    import pandas as pd
    import huggingface_hub
    from pymatgen.core import Structure, Lattice
    from transformers import GPT2Config, GPT2LMHeadModel
    from pi_bridge import setup, tokenizer
    from core import write_json, sha256
    from dataset import prepare
    from train import run
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / 'config.json').read_text())
    repo = setup(root.parent / 'CrystaLLM-pi')
    tok = tokenizer(repo, 10000)
    base = tmp_path / 'base'
    GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_embd=16, n_layer=1, n_head=2,
        n_positions=1024, n_ctx=1024)).save_pretrained(base)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', lambda *a, **kw: str(base))
    cfg.update(thermo_type='fixture_reference', pi_repo=str(repo), epochs=1, micro_batch_size=2, gradient_accumulation_steps=1,
               n_hidden_cond=8, n_prefix_tokens=2)
    config = tmp_path / 'config.json'; write_json(config, cfg)
    raw = tmp_path / 'raw'; (raw / 'structures').mkdir(parents=True)
    docs = []
    for i, metal in enumerate(['Fe','Co','Ni','Mn','V','Cr','Ti','Cu']):
        positions = [[0,0,0],[.4,.4,.4],[.2,.3,.6],[.7,.8,.2]]
        discharge = Structure(Lattice.cubic(4.2 + i * .01), ['Li',metal,'O','O'], positions)
        charge = Structure(Lattice.cubic(4.1 + i * .01), [metal,'O','O'], positions[1:])
        dc, cc = f'mp-{i+100}', f'mp-{i+200}'
        write_json(raw / 'structures' / f'{dc}.json', discharge.as_dict())
        write_json(raw / 'structures' / f'{cc}.json', charge.as_dict())
        docs.append(dict(battery_id=f'{cc}_Li', id_charge=cc, id_discharge=dc,
            material_ids=[cc,dc], working_ion='Li', formula_charge=charge.composition.reduced_formula,
            formula_discharge=discharge.composition.reduced_formula, num_steps=1,
            average_voltage=2.5 + i * .2, capacity_grav=26801.481/float(discharge.composition.weight),
            stability_discharge=.01 + i*.005, stability_charge=.03, max_delta_volume=.02 + i*.01,
            thermo_type='fixture_reference', warnings=[]))
    cfg['cathode_roles_csv']=str(tmp_path/'roles.csv')
    write_json(config,cfg)
    pd.DataFrame([dict(battery_id=d['battery_id'],role='cathode_candidate',source='fixture only') for d in docs]).to_csv(cfg['cathode_roles_csv'],index=False)
    write_json(raw / 'electrodes.json', docs)
    write_json(raw / 'download_manifest.json', {'mp_database_version':'fixture-only',
        'electrodes_sha256':sha256(raw / 'electrodes.json')})
    out = tmp_path / 'prepared'
    prepare(raw, out, config)
    report = json.loads((out / 'dataset_manifest.json').read_text())
    assert report['accepted'] == 8, (out / 'rejected.json').read_text()
    assert all(report['counts'][s] > 0 for s in ['train','validation','test'])
    for mode in ['domain','prefix']:
        run(out, tmp_path / mode, mode=mode)
        assert (tmp_path / mode / 'final/config.json').exists()
        assert json.loads((tmp_path / mode / 'validation_metrics.json').read_text())['eval_loss'] > 0
    # Exercise the full held-out evaluation orchestration with deterministic,
    # explicitly fixture-generated text, not a claimed trained material result.
    from evaluate import run as evaluate_run
    reference_row = pd.read_parquet(out / 'test.parquet').iloc[0]
    output_ids = tok(f"{tok.bos_token}\n{reference_row['CIF']}\n{tok.eos_token}", return_tensors='pt')['input_ids']
    monkeypatch.setattr(GPT2LMHeadModel, 'generate', lambda self, **kwargs: output_ids.to(self.device))
    evaluate_run(out, tmp_path / 'evaluation', run_dir=tmp_path / 'prefix', samples=1)
    result = json.loads((tmp_path / 'evaluation/summary.json').read_text())
    assert result['attempts'] == 1
    assert result['parsed_fraction_all_attempts'] == 1
    from generate import generate
    from core import CONDITIONS
    frame = pd.read_parquet(out / 'train.parquet')
    targets = {c: float(frame[c].median()) for c in CONDITIONS}
    generated = generate(tmp_path / 'prefix', targets, tmp_path / 'discovery', count=1)
    assert len(generated) == 1
    assert (tmp_path / 'discovery/generations.json').exists()


def test_download_caches_real_route_contract(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pymatgen.core import Structure, Lattice
    import mp_api.client
    from dataset import download
    from core import read_config
    import json
    structure = Structure(Lattice.cubic(4), ['Li','O'], [[0,0,0],[.5,.5,.5]])
    electrode = dict(battery_id='mp-1_Li', id_charge='mp-1', id_discharge='mp-2')
    calls = []
    class FakeMP:
        def __init__(self, key):
            self.materials = SimpleNamespace(
                insertion_electrodes=SimpleNamespace(search=lambda **kw: [electrode]),
                search=self.structures, thermo=SimpleNamespace(search=lambda **kw: []))
        def structures(self, material_ids, fields):
            calls.append(material_ids)
            return [SimpleNamespace(material_id=x, structure=structure) for x in material_ids]
        def get_database_version(self): return 'fixture-version'
        def __enter__(self): return self
        def __exit__(self, *args): pass
    monkeypatch.setattr(mp_api.client, 'MPRester', FakeMP)
    monkeypatch.setenv('MP_API_KEY', 'fixture-not-a-real-key')
    download(tmp_path)
    download(tmp_path)
    assert len(calls) == 1
    assert json.loads((tmp_path / 'missing_endpoint_ids.json').read_text()) == []

def test_independent_property_join_and_coverage(tmp_path):
    import pandas as pd
    from pymatgen.core import Structure, Lattice
    from core import CONDITIONS, reaction_capacity, write_json
    from evaluate import score_properties
    s = Structure(Lattice.cubic(4.2), ['Li','Fe','O','O'], [[0,0,0],[.4,.4,.4],[.2,.3,.6],[.7,.8,.2]])
    s.to(filename=str(tmp_path / 'g0.cif'))
    cif = s.to(fmt='cif')
    charged = s.copy()
    charged.remove_species(['Li'])
    targets = dict(zip(CONDITIONS, [3.5, reaction_capacity(1, 1, float(s.composition.weight)), .04]))
    write_json(tmp_path / 'generations.json', [dict(generation_id='g0',strict_valid=True,desired=[.5]*3,
                                            working_ion='Li',thermo_type='GGA_GGA+U',carrier_charges={'Li':1},
                                            requested_properties=targets),
                                            dict(generation_id='g1',strict_valid=False,desired=[.5]*3,working_ion='Li')])
    write_json(tmp_path / 'scaler.json', {c:{'min':0.,'max':10.} for c in CONDITIONS})
    measured = pd.DataFrame([dict(generation_id='g0', method='fixture-only', reaction_id='fixture-reaction', working_ion='Li',
                                 thermo_type='GGA_GGA+U', charged_cif=charged.to(fmt='cif'),
                                 discharged_cif=cif, **targets)])
    measured.to_parquet(tmp_path / 'measurements.parquet')
    result = score_properties(tmp_path / 'generations.json', tmp_path / 'measurements.parquet',
                              tmp_path / 'scaler.json', tmp_path / 'score.json')
    assert result['evaluation_coverage'] == .5
    assert result['joint_hits_per_all_generation_attempts'] == .5
    assert all(v == 0 for v in result['mae'].values())
    for field, value, message in (
        ('charged_cif', cif, 'less working ion'),
        ('capacity_mAh_g', 5., 'capacity is inconsistent'),
        ('thermo_type', 'GGA_GGA+U_R2SCAN', 'same reference family'),
    ):
        measured.assign(**{field: value}).to_parquet(tmp_path / 'measurements.parquet')
        with pytest.raises(ValueError, match=message):
            score_properties(tmp_path / 'generations.json', tmp_path / 'measurements.parquet',
                             tmp_path / 'scaler.json', tmp_path / 'score.json')
    measured.loc[0,'generation_id'] = 'unknown'
    measured.to_parquet(tmp_path / 'measurements.parquet')
    with pytest.raises(ValueError, match='generated ID'):
        score_properties(tmp_path / 'generations.json', tmp_path / 'measurements.parquet',
                         tmp_path / 'scaler.json', tmp_path / 'score.json')


@pytest.mark.parametrize('candidate_source', [False, True])
def test_discovery_uses_same_prompt_targets_and_seeds_for_base_and_prefix(tmp_path, monkeypatch, candidate_source):
    import json
    from types import SimpleNamespace

    import pandas as pd
    import torch
    from pymatgen.core import Lattice, Structure

    import evaluate
    from core import CONDITIONS, GNOME_PROTOCOL, sha256, write_json

    structure = Structure(Lattice.cubic(5), ['Na', 'Fe', 'F'], [[0, 0, 0], [.4, .4, .4], [.2, .3, .6]])
    cif = structure.to(fmt='cif')
    data = tmp_path / 'data'
    data.mkdir()
    config = {'pi_repo': str(tmp_path), 'base_snapshot': str(tmp_path),
              'working_ion_charges': {'Na': 1}, 'context_length': 32, 'split_seed': 2}
    id_key = 'candidate_id' if candidate_source else 'battery_id'
    source_fields = {} if candidate_source else {'thermo_type': 'fixture'}
    if candidate_source:
        config.update(protocol_version=GNOME_PROTOCOL, label_source='Energy-GNoME', working_ions=['Na'])
    write_json(data / 'resolved_config.json', config)
    write_json(data / 'scaler.json', {key: {'min': 0, 'max': 10} for key in CONDITIONS})
    row = {id_key: 'test', 'working_ion': 'Na', **source_fields,
           'Reduced Formula': structure.composition.reduced_formula, 'raw_cif': cif, 'CIF': cif,
           **dict.fromkeys(CONDITIONS, 5), **{'norm_' + key: .5 for key in CONDITIONS}}
    pd.DataFrame([row]).to_parquet(data / 'test.parquet')
    other = dict(row, **{id_key: 'train'}, **dict.fromkeys(CONDITIONS, 2))
    pd.DataFrame([other]).to_parquet(data / 'train.parquet')
    manifest = data / 'dataset_manifest.json'
    write_json(manifest, {'files': {p.name: sha256(p) for p in data.glob('*.parquet')}})
    run_dir = tmp_path / 'prefix'
    write_json(run_dir / 'run_spec.json', {'mode': 'prefix', 'dataset_manifest_sha256': sha256(manifest)})

    prompts, conditions = [], []

    class FakeModel:
        config = SimpleNamespace(vocab_size=4)

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            condition = kwargs.get('condition_values')
            conditions.append(None if condition is None else condition.tolist()[0])
            return [torch.tensor([1])]

    class FakeTokenizer:
        bos_token = '<bos>'
        eos_token_id = pad_token_id = 1

        def __call__(self, prompt, **kwargs):
            prompts.append(prompt)
            return FakeEncoding(input_ids=torch.tensor([[1]]))

        def decode(self, *args, **kwargs):
            return cif

    class FakeEncoding(dict):
        def to(self, device):
            return self

    processing = SimpleNamespace(
        extract_space_group_symbol=lambda text: None, remove_atom_props_block=lambda text: text,
        cif_parser=lambda text: SimpleNamespace(parse_structures=lambda **kwargs: [structure]),
    )
    monkeypatch.setattr(evaluate, 'resolve_runtime', lambda cfg, _: cfg)
    monkeypatch.setattr(evaluate, 'setup', lambda _: tmp_path)
    monkeypatch.setattr(evaluate, 'load_model', lambda *a, **k: FakeModel())
    monkeypatch.setattr(evaluate, 'prefix_classes', lambda _: (
        None, SimpleNamespace(from_pretrained=lambda *a, **k: FakeModel())))
    monkeypatch.setattr(evaluate, 'tokenizer', lambda *a, **k: FakeTokenizer())
    monkeypatch.setattr(evaluate, 'module', lambda path, name: (
        processing if path.name == 'processing.py' else SimpleNamespace(is_valid=lambda text: True)))
    monkeypatch.setitem(sys.modules, '_utils', SimpleNamespace())
    monkeypatch.setitem(sys.modules, '_utils.processing', processing)

    arms = [('base', None, 'right'), ('prefix', run_dir, 'right'), ('shuffled', run_dir, 'shuffled')]
    outputs = []
    for name, checkpoint, control in arms:
        out = tmp_path / 'comparison' / name
        evaluate.run(data, out, run_dir=checkpoint, control=control, prompt_mode='property-only',
                     samples=1, seed=22, max_targets=1)
        outputs.append(json.loads((out / 'generations.json').read_text())[0])
    assert prompts == ['<bos>\ndata_'] * 3
    assert conditions[0] is None
    assert conditions[1] == [.5] * 3
    assert conditions[2] == pytest.approx([.2] * 3)
    assert all(r['requested_properties'] == dict.fromkeys(CONDITIONS, 5) for r in outputs)
    assert all(r['seed'] == 22 and r['working_ion'] is None for r in outputs)
    if candidate_source:
        assert all(r['candidate_id'] == 'test' and r['possible_working_ions'] == ['Na'] for r in outputs)
        comparison = tmp_path / 'comparison/prefix'
        estimates = comparison / 'candidate_results.parquet'
        score_file = comparison / 'property_metrics.json'
        score = dict(generation_id='00000_000', working_ion='Na', method='fixture score',
                     cif_sha256=sha256(comparison / '00000_000.cif'), **dict.fromkeys(CONDITIONS, 5))
        pd.DataFrame([score]).to_parquet(estimates)
        report = evaluate.score_candidate_properties(comparison / 'generations.json', estimates, score_file)
        assert report['joint_hits_per_all_generation_attempts'] == 1
        pd.DataFrame([dict(score, cif_sha256='different')]).to_parquet(estimates)
        with pytest.raises(ValueError, match='hash does not match'):
            evaluate.score_candidate_properties(comparison / 'generations.json', estimates, score_file)
