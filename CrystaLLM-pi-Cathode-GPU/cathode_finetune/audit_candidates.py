"""Read-only audit of the local shortlist; never interprets unresolved hull labels as MP E_hull."""
import argparse
import csv
import json
from pathlib import Path
from core import write_json, sha256


def audit(source, output_dir):
    from pymatgen.core import Composition
    source, out = Path(source), Path(output_dir)
    with source.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('Empty shortlist')
    numeric = ['Theoretical_Capacity_mAh_g', 'Theoretical_Average_OCV_V',
               'Formation_Energy_eV_atom', 'E_hull_eV_atom']
    findings = []
    for r in rows:
        comp = Composition(r['Formula'])
        q = float(comp.get('Li', 0)) * 26801.481 / float(comp.weight)
        reported = float(r['Theoretical_Capacity_mAh_g'])
        findings.append({'structure_id': r['structure_id'], 'formula': r['Formula'],
            'capacity_reported_mAh_g': reported, 'capacity_all_Li_upper_bound_mAh_g': q,
            'capacity_matches_all_Li_within_0p2_mAh_g': abs(q-reported) <= .2,
            'reported_hull_eV_atom': float(r['E_hull_eV_atom']),
            'hull_convention_unresolved': float(r['E_hull_eV_atom']) < 0})
    stats = {k: {'min': min(float(r[k]) for r in rows), 'max': max(float(r[k]) for r in rows)} for k in numeric}
    report = {'source_sha256': sha256(source), 'rows': len(rows),
        'unique_formulas': len({r['Formula'] for r in rows}),
        'unique_structure_ids': len({r['structure_id'] for r in rows}),
        'negative_reported_hull_rows': sum(r['hull_convention_unresolved'] for r in findings),
        'all_Li_capacity_matches': sum(r['capacity_matches_all_Li_within_0p2_mAh_g'] for r in findings),
        'contains_CIF_column': 'CIF' in rows[0], 'numeric_ranges': stats, 'row_audit': findings,
        'decision': 'Reference shortlist only. Not admitted to training: no CIFs, reaction definitions, or resolved hull provenance.'}
    write_json(out / 'candidate_audit.json', report)
    text = f'''# Candidate shortlist audit

Source: `{source.name}` (SHA256 `{report['source_sha256']}`). Original CSV is unchanged.

- {report['rows']} configurations; {report['unique_formulas']} formulas; {report['unique_structure_ids']} unique IDs.
- {report['all_Li_capacity_matches']}/{report['rows']} capacities match the all-Li extraction upper bound to within 0.2 mAh/g.
- {report['negative_reported_hull_rows']} negative reported hull values: do not equate these to conventional MP energy above hull.
- No CIF column. The table alone cannot train a CIF generator.

| Column | Minimum | Maximum |
|---|---:|---:|
'''
    for k, v in stats.items():
        text += f"| {k} | {v['min']} | {v['max']} |\n"
    text += '''
## Dataset decision

Use real Li insertion reaction records paired to endpoint structures, across anion chemistries.
Condition on average reaction voltage, capacity for the recorded Li interval, and conventional
discharged-state energy above hull. No oxygen requirement. Preserve formation energy as a
reference-consistent auxiliary descriptor. Volume change is optional screening metadata.

The shortlist's all-Li capacities are theoretical upper bounds, not evidence that complete Li
extraction is reversible. MP's recorded reaction interval can be partial; do not silently mix
these capacity definitions. Likewise, do not clip, negate, or reinterpret the shortlist's signed
hull values. Original energy calculations and reference phase diagrams are not present here.
The 29 shortlisted configurations are a desired-output reference, not a sufficiently established
training corpus. This audit does not classify them as experimentally proven cathodes.
'''
    out.mkdir(parents=True, exist_ok=True)
    (out / 'CANDIDATE_DATASET_AUDIT.md').write_text(text)
    return report

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default=str(Path(__file__).resolve().parents[1]/'final_candidates.csv'))
    p.add_argument('--output-dir', default=str(Path(__file__).resolve().parent/'audit'))
    a=p.parse_args(); r=audit(a.source,a.output_dir)
    print(json.dumps({k:r[k] for k in ['rows','unique_formulas','negative_reported_hull_rows','all_Li_capacity_matches']},indent=2))
