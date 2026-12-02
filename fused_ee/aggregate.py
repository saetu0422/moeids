#!/usr/bin/env python3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

res = Path(sys.argv[1] if len(sys.argv) > 1 else 'results')
d = pd.concat(pd.read_csv(f) for f in sorted(res.glob('round_*/by_fold.csv')))
ee = pd.concat(pd.read_csv(f) for f in sorted(res.glob('round_*/early_exit_rate.csv'))).drop_duplicates()
chk = pd.concat(pd.read_csv(f) for f in sorted(res.glob('round_*/prediction_checks.csv')))
rounds = d['round'].nunique()

per_round = d.groupby(['harness', 'dataset', 'model', 'round'], as_index=False)[['p50_us', 'p95_us']].mean()
summary = per_round.groupby(['harness', 'dataset', 'model'], as_index=False).agg(
    p50_us=('p50_us', 'mean'), p95_us=('p95_us', 'mean'), p95_sd_across_rounds=('p95_us', 'std'))
summary.to_csv(res / 'summary.csv', index=False)

TARGET = sys.argv[2] if len(sys.argv) > 2 else 'LA-MoE · fused SIMD + EE'
RIVALS = ['Single MLP · SIMD', 'Fixed k=2 · fused SIMD + EE', 'Fixed k=2 · fused SIMD', 'LA-MoE · fused SIMD',
          'LA-MoE · fused SIMD + EE (seq)', 'Fixed k=3 · fused SIMD', 'LA-MoE · base C', 'Fixed k=2 · base C',
          'Fixed k=3 · base C', 'Full · base C', 'Single MLP · base C', 'Decision Tree · C']
rows = []
for (h, ds), g in d.groupby(['harness', 'dataset']):
    a = g.pivot_table(index=['round', 'fold'], columns='model', values='p95_us')
    r = per_round[(per_round.harness == h) & (per_round.dataset == ds)].pivot(index='round', columns='model',
                                                                                values='p95_us')
    for m in [m for m in RIVALS + ['Fixed k=3 · fused SIMD + EE (seq)', 'LA-MoE · fused SIMD + EE'] if m in a and m != TARGET]:
        diff = a[TARGET] - a[m]
        rd = r[TARGET] - r[m]
        lo, hi = stats.t.interval(0.95, len(rd) - 1, loc=rd.mean(), scale=stats.sem(rd))
        rows.append((h, ds, m, r[TARGET].mean(), r[m].mean(), rd.mean(), lo, hi,
                     100 * rd.mean() / r[m].mean(), int((diff < 0).sum()), len(diff), int((rd < 0).sum()), len(rd)))
pair = pd.DataFrame(rows, columns=['harness', 'dataset', 'rival', 'la_ee_p95_us', 'rival_p95_us', 'diff_us',
                                   'ci95_lo', 'ci95_hi', 'diff_pct', 'la_wins_fold_pairs', 'fold_pairs',
                                   'la_wins_rounds', 'rounds'])
pair.to_csv(res / 'paired_vs_la_ee.csv', index=False)

pd.set_option('display.width', 250)
print(f'rounds={rounds}  prediction checks: {int(chk.rows_checked.sum())} row-calls, {int(chk.mismatches.sum())} mismatches')
print('\nEarly exit after the first expert (timed rows):')
print(ee.groupby('dataset')[['ee_exit_after_1_timed', 'k3_share_timed']].mean().round(3).to_string())
for h in ('native', 'ctypes'):
    t = summary[summary.harness == h].pivot(index='model', columns='dataset', values=['p50_us', 'p95_us'])
    print(f'\n=== {h}: fold-mean p50/p95 (µs), mean over {rounds} rounds ===')
    print(t.sort_values(('p95_us', 'insdn')).round(3).to_string())
    p = pair[pair.harness == h].copy()
    p['ci95'] = p.apply(lambda x: f'[{x.ci95_lo:+.3f}, {x.ci95_hi:+.3f}]', axis=1)
    p['wins'] = p.apply(lambda x: f'{x.la_wins_fold_pairs}/{x.fold_pairs} pairs, {x.la_wins_rounds}/{x.rounds} rounds',
                        axis=1)
    print(f'\n--- {h}: {TARGET} minus rival, p95 (negative = LA-MoE faster) ---')
    print(p[['dataset', 'rival', 'diff_us', 'ci95', 'diff_pct', 'wins']].round(3).to_string(index=False))
