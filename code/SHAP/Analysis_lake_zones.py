"""Numerical summaries for Figures 3–6. See SI Texts S3 and S7.

Use the released workbook by default. With --refit-dir, compute the SHAP
summaries from a new full-record refit instead. Particle reach always comes
from the independent simulations summarized in the workbook.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# Retained lake stations and river groups, Table S1. H has no direct river group.
LAKES = dict(A=[25, 26], B=[45, 46, 47, 48], C=[51], D=[49], E=[28, 31, 33, 42],
             F=[24, 30, 37, 40], G=[38], H=[27, 32, 34, 39, 41, 43, 44])
RIVERS = dict(A=[5, 11, 13, 16, 21, 22], B=[1, 6, 8, 12, 20], C=[4, 14],
              D=[9, 19], E=[3], F=[7, 10, 15], G=[2, 17, 18])
SEASONS = dict(Dry=[12, 1, 2], Normal=[3, 4, 5, 10, 11], Wet=[6, 7, 8, 9])
VARIABLES = ['WT', 'pH', 'DO', 'CODMn', 'NH3-N', 'TP', 'TN', 'Inflow', 'Outflow']
TARGETS = sorted(sum(LAKES.values(), []))
RIVER_IDS = sorted(sum(RIVERS.values(), []))
SOURCES = RIVER_IDS + TARGETS
ZONES = {'Lakewide': TARGETS, **LAKES}


def from_workbook(book):
    """Read means by variable and monthly contributions by station."""
    env = pd.read_excel(book, sheet_name='Environmental attribution')
    env = env.rename(columns={'Mean |SHAP| (µg/L)': 'Mean_abs_SHAP'})
    cols = ['Target zone', 'Season', 'Variable', 'Mean_abs_SHAP']
    src = pd.read_excel(book, sheet_name='Spatial attribution', parse_dates=['Month'])
    names = {f'{kind} {sid:02} ({zone})': sid
             for kind, groups in [('River', RIVERS), ('Lake', LAKES)]
             for zone, stations in groups.items() for sid in stations}
    src = src.rename(columns=names).set_index(['Target zone', 'Month'])[SOURCES]
    if not src.index.is_unique or src.isna().any().any():
        raise ValueError('Missing or duplicated monthly attribution data.')
    return env[cols].copy(), src.sort_index()


def from_refit(folder):
    """Aggregate absolute SHAP values before averaging across any dimension."""
    meta = json.loads((folder / 'shap_metadata.json').read_text(encoding='utf-8-sig'))
    arr = np.load(folder / 'shap_values_5d.npy', mmap_mode='r')
    dates = pd.DatetimeIndex(pd.to_datetime(meta['target_times']), name='Month')
    ts, ss = meta['target_station_ids'], meta['all_input_station_ids']
    if (set(ss) != set(range(1, 52)) or len(ss) != 51 or
            arr.shape != (len(ts), len(dates), 12, 6, 51)):
        raise ValueError('Expected the Taihu refit tensor in target, month, feature, lag, source order.')
    # The first nine channels follow INPUT_FEATURE_COLS. Exclude lake type and calendar encodings.
    if meta['feature_names'][-3:] != ['is_lake', 'month_sin', 'month_cos']:
        raise ValueError('Unexpected input order. Check the refit metadata.')
    cols = [ss.index(j) for j in SOURCES]
    per_variable, per_station, shares = {}, {}, {}
    for i in TARGETS:
        # Keep all sources for Figure 6b. Use the screened subset for Figures 3–5.
        mag = np.abs(arr[ts.index(i), :, :9]).astype(np.float64)
        strength = mag.mean(axis=(0, 1, 2))
        shares[i] = pd.Series(strength / strength.sum(), index=ss)
        per_variable[i] = mag[:, :, :, cols].mean(axis=(2, 3))
        per_station[i] = mag.mean(axis=(1, 2))[:, cols]
    env, monthly = [], {}
    for z, stations in ZONES.items():
        variables = np.mean([per_variable[i] for i in stations], axis=0)
        station_values = np.mean([per_station[i] for i in stations], axis=0)
        monthly[z] = pd.DataFrame(station_values, index=dates, columns=SOURCES)
        for season, months in {'All': range(1, 13), **SEASONS}.items():
            means = variables[dates.month.isin(months)].mean(axis=0)
            env.extend((z, season, v, val) for v, val in zip(VARIABLES, means))
    env = pd.DataFrame(env, columns=['Target zone', 'Season', 'Variable', 'Mean_abs_SHAP'])
    spatial = pd.concat(monthly, names=['Target zone', 'Month'])
    by_station = pd.DataFrame(shares).T
    group_share = {(z, g): by_station.loc[targets, rivers].sum(axis=1).mean()
                   for z, targets in LAKES.items() for g, rivers in RIVERS.items()}
    return env, spatial, group_share


def summarize(env, spatial, hydro, out):
    out.mkdir(exist_ok=True, parents=True)
    env['Rank'] = env.groupby(['Target zone', 'Season']).Mean_abs_SHAP.rank(
        method='min', ascending=False).astype(int)
    env.sort_values(['Target zone', 'Season', 'Rank']).to_csv(out / 'Figure_3.csv', index=False)
    external, seasonal = [], []
    for z, lake_ids in LAKES.items():
        frame = spatial.loc[z]
        top = frame.drop(columns=lake_ids).mean().nlargest(5)
        external.extend((z, k, i, v) for k, (i, v) in enumerate(top.items(), 1))
        totals = pd.DataFrame({
            'Local zone': frame[lake_ids].sum(axis=1),
            'Other lake zones': frame[sorted(set(TARGETS) - set(lake_ids))].sum(axis=1),
            'Rivers': frame[RIVER_IDS].sum(axis=1)})
        # Average across years within each calendar month before computing shares.
        cycle = totals.groupby(totals.index.month).mean()
        pct = cycle.div(cycle.sum(axis=1), axis=0) * 100
        wet, dry = SEASONS['Wet'], SEASONS['Dry']
        shift = pct.loc[wet].mean() - pct.loc[dry].mean()
        ratio = cycle.loc[wet].mean() / cycle.loc[dry].mean()
        for cat in totals:
            seasonal.append((z, cat, pct[cat].mean(), pct.loc[dry, cat].mean(),
                             pct.loc[wet, cat].mean(), shift[cat], ratio[cat]))
    pd.DataFrame(external, columns=['Zone', 'Rank', 'Station_ID', 'Mean_abs_SHAP']).to_csv(
        out / 'Figure_4.csv', index=False)
    lake = spatial.loc['Lakewide']
    groups = pd.DataFrame({g: lake[ids].sum(axis=1) for g, ids in RIVERS.items()})
    groups.to_csv(out / 'Figure_5a_monthly.csv')
    periods = {s: groups.loc[groups.index.month.isin(m)].mean() for s, m in SEASONS.items()}
    for start, end in [('2008', '2014'), ('2015', '2021'), ('2022', '2024')]:
        periods[start + '-' + end] = groups.loc[start:end].mean()
    pd.DataFrame(periods).to_csv(out / 'Figure_5a_means.csv', index_label='River group')
    pd.DataFrame(seasonal, columns=['Zone', 'Source', 'Annual_pct', 'Dry_pct', 'Wet_pct',
                                    'Wet_minus_dry_pp', 'Wet_to_dry_ratio']).to_csv(
        out / 'Figure_5bc.csv', index=False)
    hydro['Mean reach'] = hydro[['Reach 2016', 'Reach 2022']].mean(axis=1)
    for col, letter in [('SHAP share (51 sources)', 'b'), ('Mean reach', 'c')]:
        matrix = hydro.pivot(index='Target zone', columns='River group', values=col)
        (100 * matrix).to_csv(out / f'Figure_6{letter}_pct.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workbook', type=Path, default=ROOT / 'data' / 'Attribution_results.xlsx')
    parser.add_argument('--refit-dir', type=Path, help='Optional directory with SHAP values and metadata')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    with pd.ExcelFile(args.workbook) as book:
        hydro = pd.read_excel(book, sheet_name='Hydrodynamic comparison')
        if args.refit_dir:
            env, spatial, shares = from_refit(args.refit_dir)
            hydro['SHAP share (51 sources)'] = [shares[z, g] for z, g in
                zip(hydro['Target zone'], hydro['River group'])]
        else:
            env, spatial = from_workbook(book)
    out = args.output_dir or (ROOT / ('derived_refit' if args.refit_dir else 'derived'))
    summarize(env, spatial, hydro, out)


if __name__ == '__main__':
    main()
