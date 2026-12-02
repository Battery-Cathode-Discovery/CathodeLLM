"""E_hull results of the MatterSim run (03_mattersim_ehull.slurm) for the CrystaLLM-pi evaluation.

1. calibration: MatterSim E_hull of the real held-out targets vs their published Energy-GNoME
   label (the label is a model estimate on a different reference, so expect an offset; the rank
   correlation says whether the two agree on which materials are more stable)
2. stability of the generated structures per model: median E_hull, fraction <= 0 / 0.05 / 0.1 eV/atom
3. E_hull conditioning (property-only): does generated E_hull follow the requested / fed value,
   pooled and within each working ion (as in capacity_check.py)

Run on the login node with the CrystaLLM venv:
  cd .../CrystaLLM-pi-Cathode-GPU/HPC && source env.sh && source "$VENV/bin/activate"
  python ehull_check.py "$WORK_DIR"
Writes mattersim_ehull/ehull_merged.csv and ehull_by_ion.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = 'ehull_discharge_eV_atom'
ORDER = ['base', 'domain', 'prefix_right', 'prefix_shuffled']


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    return float(pd.Series(a[ok]).corr(pd.Series(b[ok]), method='spearman')) if ok.sum() >= 5 else np.nan


def fmt(v):
    return f'{v:.3f}'


def main():
    work = Path(sys.argv[1] if len(sys.argv) > 1 else HERE.parent / 'cathode_finetune').resolve()
    ms = work / 'mattersim_ehull'
    index = pd.read_csv(ms / 'staging_index.csv')
    hull = pd.read_csv(ms / 'mattersim_relax/mattersim_oxi_hull.csv')
    df = index.merge(hull[['structure_id', 'relaxed', 'e_above_hull_per_atom', 'formula_relaxed', 'oxi_relaxed']],
                     on='structure_id', how='left')
    df['ehull'] = pd.to_numeric(df['e_above_hull_per_atom'], errors='coerce')
    df.to_csv(ms / 'ehull_merged.csv', index=False)
    pd.set_option('display.width', 200)

    print('Coverage (structures staged / with a MatterSim E_hull):')
    cov = df.groupby(['kind', 'mode', 'group']).agg(staged=('structure_id', 'size'), with_ehull=('ehull', 'count'))
    print(cov.to_string())
    if df['ehull'].notna().sum() == 0:
        sys.exit('\nNo E_hull values yet: check the 03_mattersim_ehull.slurm logs.')

    # ---- 1. calibration on the real targets -------------------------------------------------
    t = df[(df.kind == 'target') & df.ehull.notna()]
    label = t[f'requested_{KEY}'].astype(float)
    print(f'\n1. Calibration: real held-out targets, MatterSim vs Energy-GNoME label (n = {len(t)})')
    if len(t):
        print(f'   Spearman rho {fmt(spearman(t.ehull, label))} | median MatterSim {fmt(t.ehull.median())}, '
              f'median label {fmt(label.median())}, median (MatterSim - label) {fmt((t.ehull - label).median())} eV/atom')
        print(f'   MatterSim <= 0.1 eV/atom: {np.mean(t.ehull <= 0.1):.1%} of targets '
              f'(label <= 0.1: {np.mean(label <= 0.1):.1%})')

    # ---- 2. stability of the generations ------------------------------------------------------
    def stability(g):
        e = g['ehull'].dropna()
        return pd.Series({'valid': len(g), 'with_ehull': len(e), 'median': e.median(),
                          'le_0.00': np.mean(e <= 0.0), 'le_0.05': np.mean(e <= 0.05), 'le_0.10': np.mean(e <= 0.1)})

    print('\n2. Stability of valid generations (MatterSim E_hull, eV/atom; le_x = fraction <= x)')
    for mode in ('property-only', 'formula', 'discovery'):
        sub = df[(df['mode'] == mode)]
        if sub.empty:
            continue
        table = pd.DataFrame({g: stability(s) for g, s in sub.groupby('group')}).T
        table = table.reindex([g for g in ORDER if g in table.index])
        print(f'\n{mode}:')
        print(table.to_string(float_format=fmt))
    if len(t):
        ref = stability(t)
        print(f"\nreal targets (reference): median {fmt(ref['median'])}, le_0.05 {fmt(ref['le_0.05'])}, "
              f"le_0.10 {fmt(ref['le_0.10'])}")

    # ---- 3. E_hull conditioning, property-only --------------------------------------------------
    po = df[(df['mode'] == 'property-only') & df.ehull.notna()].copy()
    req, fed = f'requested_{KEY}', f'fed_{KEY}'

    def control(g):
        out = {'n': len(g), 'rho_req': spearman(g.ehull, g[req]), 'medAE_req': np.median(np.abs(g.ehull - g[req])),
               'rho_fed': np.nan, 'medAE_fed': np.nan, 'closer_to_fed': np.nan}
        if g[fed].notna().any():
            out['rho_fed'] = spearman(g.ehull, g[fed])
            out['medAE_fed'] = np.median(np.abs(g.ehull - g[fed]))
            if (g.group == 'prefix_shuffled').all():
                out['closer_to_fed'] = np.mean(np.abs(g.ehull - g[fed]) < np.abs(g.ehull - g[req]))
        return pd.Series(out)

    print('\n3. E_hull conditioning, property-only (rho = Spearman of generated MatterSim E_hull vs the')
    print('   requested / fed label; labels and MatterSim differ by an offset, so read rho, not medAE)')
    pooled = pd.DataFrame({g: control(s) for g, s in po.groupby('group')}).T.reindex(ORDER)
    print('\npooled over ions and seeds:')
    print(pooled.to_string(float_format=fmt, na_rep='-'))
    rows = []
    for (ion, group), g in po.groupby(['working_ion', 'group']):
        r = control(g)
        if r['n'] < 15:
            r[['rho_req', 'rho_fed']] = np.nan
        rows.append({'ion': ion, 'group': group, **r})
    by_ion = pd.DataFrame(rows)
    by_ion.to_csv(ms / 'ehull_by_ion.csv', index=False)
    for metric in ('n', 'rho_req', 'rho_fed'):
        table = by_ion.pivot(index='ion', columns='group', values=metric).reindex(columns=ORDER)
        table = table.dropna(axis=1, how='all').dropna(axis=0, how='all')
        print(f'\nwithin ion, {metric}' + (' (n >= 15)' if metric != 'n' else '') + ':')
        print(table.to_string(float_format=(lambda v: f'{v:.0f}') if metric == 'n' else fmt, na_rep='-')
              if not table.empty else '   (no ion has >= 15 samples in any group)')
    print('\nReading: prefix_right rho_req above domain/base within an ion, and prefix_shuffled rho_fed > rho_req,')
    print('mean the requested E_hull steers stability; similar values mean it does not.')
    print(f"\nSaved {ms / 'ehull_merged.csv'} and {ms / 'ehull_by_ion.csv'}")


if __name__ == '__main__':
    main()
