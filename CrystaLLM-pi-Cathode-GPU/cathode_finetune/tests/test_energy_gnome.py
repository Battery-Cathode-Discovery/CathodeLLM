"""Candidate ingestion regressions without model fitting or network access."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_candidate_preparation_keeps_repeated_materials_together(tmp_path, monkeypatch):
    import huggingface_hub
    import pandas as pd
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.cif import CifWriter
    from transformers import GPT2Config

    from core import CONDITIONS, GNOME_PROTOCOL, write_json
    import energy_gnome as source

    root = Path(source.__file__).parent
    config = json.loads((root / 'config.json').read_text())
    config.update(pi_repo=str(root.parent / 'CrystaLLM-pi'), working_ions=['Li', 'Na', 'Zn'])
    config_path = tmp_path / 'config.json'
    write_json(config_path, config)
    snapshot = tmp_path / 'fixture_snapshot'
    GPT2Config(vocab_size=10000, n_positions=1024).save_pretrained(snapshot)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', lambda *args, **kwargs: str(snapshot))
    monkeypatch.setattr(source, '_git', lambda repo, command, *args, **kwargs:
                        source.REVISION if command == 'rev-parse' else '')

    raw = tmp_path / 'source'
    shared_id = '0000000000'
    for ion in ['Li', 'Na']:
        cif_dir = raw / source.CATHODES / ion / 'cif'
        cif_dir.mkdir(parents=True)
        rows = []
        for index, metal in enumerate(['Fe', 'Co', 'Ni', 'Mn', 'V', 'Ti']):
            structure = Structure(Lattice.cubic(5), ['Li', 'Na', metal, 'F'],
                                  [[0, 0, 0], [.4, .4, .4], [.2, .3, .6], [.7, .8, .2]])
            material_id = shared_id if index == 0 else f'{ion == "Na":01x}{index:09x}'
            (cif_dir / f'{material_id}.CIF').write_text(str(CifWriter(structure, symprec=0.1)))
            props = dict(zip(CONDITIONS, [2.0 + index, 100 + index, .02 * index]))
            rows.append({'Material Id': material_id, 'Formula': structure.composition.reduced_formula,
                         **{source.SOURCE_COLUMNS[key]: value for key, value in props.items()}})
        write_json(cif_dir.parent / 'candidates.json', pd.DataFrame(rows).to_dict())

    output = tmp_path / 'prepared'
    source.prepare(raw, output, config_path)
    report = json.loads((output / 'dataset_manifest.json').read_text())
    cfg = json.loads((output / 'resolved_config.json').read_text())
    data = pd.concat([pd.read_parquet(output / f'{split}.parquet') for split in source.SPLITS])
    assert cfg['protocol_version'] == GNOME_PROTOCOL
    assert cfg['working_ions'] == ['Li', 'Na']
    assert report['accepted'] == 12
    assert report['distinct_materials'] == 11
    assert data['Material ID'].eq(shared_id).sum() == 2
    assert data.groupby('Material ID').split.nunique().eq(1).all()
    assert data.groupby('Reduced Formula').split.nunique().eq(1).all()
    assert set(data['split']) == set(source.SPLITS)
    assert set(name for name in data if name.startswith('norm_')) == {'norm_' + key for key in CONDITIONS}
    assert all('O' not in formula for formula in data['Reduced Formula'])

    (raw / source.CATHODES / 'Li' / 'cif' / (shared_id + '.CIF')).unlink()
    with pytest.raises(FileNotFoundError, match='checkout is missing 1 CIFs'):
        source.prepare(raw, tmp_path / 'missing', config_path)
