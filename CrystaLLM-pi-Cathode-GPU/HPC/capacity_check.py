"""Capacity check for the property-only evaluation: does the generated capacity follow the request?

Gravimetric capacity is a pure function of composition and working ion, so it can be computed
for every generated CIF without any simulation. For each property-only case this script compares
the capacity of each valid generated structure with:
  * the requested (held-out target) capacity, and
  * the capacity actually fed to the model ('used'): equal to the request for prefix *_right,
    a different training row's capacity for prefix *_shuffled; none for base/domain.
If the Prefix conditioning works, generated capacity tracks 'used': strongly in *_right, and in
*_shuffled it tracks the shuffled value rather than the held-out request.

Step 1 calibrates the capacity formula on the training rows (published Energy-GNoME labels),
trying a few conventions and keeping the one that reproduces the labels.

Step 3 repeats the comparison within each working ion. Capacity depends strongly on the ion
(light Li hosts give high capacity, heavy Cs hosts low), so pooled correlations partly reflect
getting the ion right; within one ion only genuine capacity control can create a correlation.

Run on the login node (CPU only, a few minutes):
  cd .../CrystaLLM-pi-Cathode-GPU/HPC && source env.sh && source "$VENV/bin/activate"
  python capacity_check.py "$WORK_DIR"
Writes evaluation_energy_gnome/capacity_check.csv (per generation) and capacity_summary.csv.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cathode_finetune'))
from core import CONDITIONS  # noqa: E402

warnings.filterwarnings('ignore')
FARADAY_MAH = 26801.481          # mAh per mol of electrons
CAP = 'capacity_mAh_g'
CAP_I = CONDITIONS.index(CAP)


def capacity(comp, ion, charge, convention):
    """Theoretical capacity (mAh/g) for extracting every working ion in the formula."""
    n = float(comp.get(ion, 0))
    if n <= 0:
        return np.nan
    z = charge if convention != 'one_electron' else 1
    if convention == 'charged_mass':
        mass = comp.weight - n * comp.__class__(ion).weight
    else:
        mass = comp.weight
    return n * z * FARADAY_MAH / float(mass)


def calibrate(data_dir, charges):
    from pymatgen.core import Composition, Structure
    train = pd.read_parquet(data_dir / 'train.parquet')
    sample = train.sample(n=min(2000, len(train)), random_state=0)
    comps = [Structure.from_str(c, fmt='cif').composition for c in sample['raw_cif']]
    rows = []
    for conv in ('discharged_mass', 'charged_mass', 'one_electron'):
        calc = np.array([capacity(Composition(c.formula), ion, charges[ion], conv)
                         for c, ion in zip(comps, sample['working_ion'])])
        rel = np.abs(calc - sample[CAP].to_numpy()) / sample[CAP].to_numpy()
        rows.append({'convention': conv, 'median_rel_err': np.nanmedian(rel),
                     'within_1pct': np.nanmean(rel < 0.01), 'within_5pct': np.nanmean(rel < 0.05)})
    table = pd.DataFrame(rows).sort_values('median_rel_err')
    print('Step 1 - capacity formula vs published training labels (2000 rows):')
    print(table.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    best = table.iloc[0]
    print(f"-> using '{best['convention']}' "
          f"({best['within_1pct']:.1%} of labels reproduced within 1%)\n")
    if best['within_5pct'] < 0.9:
        print('WARNING: no convention reproduces the labels well; treat results with caution.\n')
    return best['convention']


def group_of(run):
    if run.startswith('prefix'):
        return 'prefix_' + run.rsplit('_', 1)[1]          # prefix_right / prefix_shuffled
    return run.rsplit('_', 1)[0]                          # base / domain


def spearman(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 5:
        return np.nan
    return float(pd.Series(a[ok]).corr(pd.Series(b[ok]), method='spearman'))


def main():
    from pymatgen.core import Structure
    work = Path(sys.argv[1] if len(sys.argv) > 1 else HERE.parent / 'cathode_finetune').resolve()
    data = work / 'data/prepared_energy_gnome'
    evaluation = work / 'evaluation_energy_gnome'
    scaler = json.loads((data / 'scaler.json').read_text())[CAP]
    charges = json.loads((data / 'resolved_config.json').read_text())['working_ion_charges']
    convention = calibrate(data, charges)

    records = []
    for case in sorted((evaluation / 'property-only').iterdir()):
        gens = case / 'generations.json'
        if not gens.is_file():
            continue
        for r in json.loads(gens.read_text()):
            ion = r['target_source_working_ion']
            cif = case / f"{r['generation_id']}.cif"
            gen_cap, has_ion = np.nan, False
            if r['strict_valid'] and cif.is_file():
                comp = Structure.from_file(cif).composition
                has_ion = float(comp.get(ion, 0)) > 0 and len(comp.elements) > 1
                if has_ion:
                    gen_cap = capacity(comp, ion, charges[ion], convention)
            used = r.get('used')
            used_cap = (used[CAP_I] * (scaler['max'] - scaler['min']) + scaler['min']) if used else np.nan
            records.append({'case': case.name, 'group': group_of(case.name), 'generation_id': r['generation_id'],
                            'working_ion': ion, 'strict_valid': bool(r['strict_valid']), 'has_ion': has_ion,
                            'requested_capacity': r['requested_properties'][CAP],
                            'conditioned_capacity': used_cap, 'generated_capacity': gen_cap})
    df = pd.DataFrame(records)
    df.to_csv(evaluation / 'capacity_check.csv', index=False)

    def stats(g):
        v = g[g['generated_capacity'].notna()]
        gen, req, cond = (v[c].to_numpy(float) for c in ('generated_capacity', 'requested_capacity', 'conditioned_capacity'))
        out = {'attempts': len(g), 'valid_with_ion': len(v), 'frac_valid_with_ion': len(v) / len(g),
               'MAE_vs_requested': np.mean(np.abs(gen - req)) if len(v) else np.nan,
               'rho_vs_requested': spearman(gen, req),
               'within20pct_of_requested': np.mean(np.abs(gen - req) <= 0.2 * req) if len(v) else np.nan,
               'MAE_vs_conditioned': np.nan, 'rho_vs_conditioned': np.nan, 'within20pct_of_conditioned': np.nan}
        if len(v) and not np.isnan(cond).all():
            out.update({'MAE_vs_conditioned': np.mean(np.abs(gen - cond)),
                        'rho_vs_conditioned': spearman(gen, cond),
                        'within20pct_of_conditioned': np.mean(np.abs(gen - cond) <= 0.2 * cond)})
        return pd.Series(out)

    per_case = pd.DataFrame({k: stats(g) for k, g in df.groupby('case')}).T
    per_group = pd.DataFrame({k: stats(g) for k, g in df.groupby('group')}).T
    short = {'attempts': 'n', 'valid_with_ion': 'n_ok', 'frac_valid_with_ion': 'ok_frac',
             'MAE_vs_requested': 'MAE_req', 'rho_vs_requested': 'rho_req', 'within20pct_of_requested': 'w20_req',
             'MAE_vs_conditioned': 'MAE_fed', 'rho_vs_conditioned': 'rho_fed', 'within20pct_of_conditioned': 'w20_fed'}
    order = [g for g in ('base', 'domain', 'prefix_right', 'prefix_shuffled') if g in per_group.index]
    per_group = per_group.loc[order]
    pd.concat({'case': per_case, 'group': per_group}).to_csv(evaluation / 'capacity_summary.csv')

    pd.set_option('display.width', 200)
    fmt = lambda v: f'{v:.3f}' if abs(v) < 10 else f'{v:.1f}'
    print('Step 2 - property-only cases, valid generations containing the target working ion')
    print('(n = attempts, n_ok = valid + contains the ion, req = held-out request, fed = value given to the model,')
    print(' MAE in mAh/g, rho = Spearman rank correlation, w20 = fraction within 20%)')
    print('\nPer case:')
    print(per_case.rename(columns=short).to_string(float_format=fmt, na_rep='-'))
    print('\nPooled over the three seeds:')
    print(per_group.rename(columns=short).to_string(float_format=fmt, na_rep='-'))
    sh = df[df.group == 'prefix_shuffled']
    print(f"\nTargets: capacity requested {df.requested_capacity.min():.0f}-{df.requested_capacity.max():.0f} mAh/g; "
          f"in shuffled cases the fed capacity differs from the request by "
          f"{np.nanmedian(np.abs(sh.conditioned_capacity - sh.requested_capacity)):.0f} mAh/g (median).")
    print('Reading: conditioning works if rho_fed is clearly positive for both prefix groups, and in')
    print('prefix_shuffled rho_fed > rho_req (the output follows what was fed, not the held-out request).')
    # ---- Step 3: within each working ion, so the ion itself cannot create the correlation ----
    min_n = 15
    ok = df[df['generated_capacity'].notna()]
    rows = []
    for (ion, group), g in ok.groupby(['working_ion', 'group']):
        gen, req, fed = (g[c].to_numpy(float) for c in ('generated_capacity', 'requested_capacity', 'conditioned_capacity'))
        row = {'ion': ion, 'group': group, 'n_ok': len(g),
               'rho_req': spearman(gen, req) if len(g) >= min_n else np.nan,
               'medAE_req': float(np.median(np.abs(gen - req))),
               'rho_fed': np.nan, 'medAE_fed': np.nan, 'closer_to_fed': np.nan}
        if not np.isnan(fed).all():
            row['rho_fed'] = spearman(gen, fed) if len(g) >= min_n else np.nan
            row['medAE_fed'] = float(np.median(np.abs(gen - fed)))
            if group == 'prefix_shuffled':
                row['closer_to_fed'] = float(np.mean(np.abs(gen - fed) < np.abs(gen - req)))
        rows.append(row)
    by_ion = pd.DataFrame(rows)
    by_ion.to_csv(evaluation / 'capacity_by_ion.csv', index=False)
    counts = by_ion.pivot(index='ion', columns='group', values='n_ok').reindex(columns=order).fillna(0).astype(int)
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
    print(f'\nStep 3 - within each working ion (pooled seeds; rho shown when n_ok >= {min_n}, medAE = median |error| mAh/g)')
    print('\nValid generations containing the ion (n_ok):')
    print(counts.to_string())
    for metric in ('rho_req', 'medAE_req', 'rho_fed', 'medAE_fed'):
        table = by_ion.pivot(index='ion', columns='group', values=metric).reindex(index=counts.index, columns=order)
        table = table.dropna(axis=1, how='all')
        if not table.empty:
            print(f'\n{metric}:')
            print(table.to_string(float_format=fmt, na_rep='-'))
    sh_ion = by_ion[by_ion.group == 'prefix_shuffled'].set_index('ion')['closer_to_fed'].reindex(counts.index).dropna()
    if not sh_ion.empty:
        print('\nprefix_shuffled: fraction of samples closer to the fed capacity than to the held-out request')
        print('(same ion on both sides, so this is not an ion effect; 0.5 = no preference):')
        print(sh_ion.to_string(float_format=fmt))
    print('\nReading step 3: within one ion, base/domain rho_req is the no-conditioning baseline; prefix_right')
    print('rho_req clearly above it (and prefix_shuffled rho_fed > rho_req) is capacity control beyond the ion.')
    print(f"\nSaved {evaluation / 'capacity_check.csv'}, {evaluation / 'capacity_summary.csv'} and "
          f"{evaluation / 'capacity_by_ion.csv'}")


if __name__ == '__main__':
    main()
