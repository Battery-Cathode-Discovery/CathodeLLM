"""Create a review table without inventing cathode labels for generic electrode records."""
import argparse
import csv
import json
from pathlib import Path


def export(raw, out):
    rows = json.loads((Path(raw) / 'electrodes.json').read_text())
    out = Path(out)
    if out.exists():
        raise FileExistsError('Will not overwrite curated roles')
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = ['battery_id','role','source','working_ion','formula_charge','formula_discharge',
               'average_voltage','capacity_grav','stability_discharge']
    with out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
        for r in rows:
            writer.writerow({c: '' if c in ('role','source') else r.get(c,'') for c in columns})
    print(f'Wrote {len(rows)} UNLABELLED electrode records to {out}. '
          'Assign cathode/cathode_candidate/anode/exclude and cite each role source before preparation.')

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', required=True);p.add_argument('--out', required=True)
    export(**vars(p.parse_args()))
