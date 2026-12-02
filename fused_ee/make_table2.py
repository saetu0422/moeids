#!/usr/bin/env python3
"""Revised Table II: F1 and batch-1 p95 latency from the same grouped 5-fold follow-up."""
import pandas as pd

f1 = pd.read_csv('f1_results/f1_by_fold.csv')
lat = pd.read_csv('results_v2/summary.csv')
lat = lat[lat.harness == 'native'].set_index(['dataset', 'model']).p95_us

ROWS = [  # label, implementation, F1 model name, latency row
    ('Decision Tree', 'C', 'Decision Tree', 'Decision Tree · C'),
    ('Random Forest$^\\dagger$', '--', 'Random Forest (stored, not re-run)', None),
    ('Single MLP', 'C/AVX2', 'Single MLP', 'Single MLP · SIMD'),
    ('MoE (top-2)', 'C', 'Fixed k=2', 'Fixed k=2 · base C'),
    ('MoE (top-3)', 'C', 'Fixed k=3', 'Fixed k=3 · base C'),
    ('MoE (full)', 'C', 'Full MoE', 'Full · base C'),
    ('LA-MoE', 'Ours$^\\ddagger$', 'LA-MoE (adaptive k=2/3)', 'LA-MoE · fused SIMD + EE (seq)'),
]
DS = ('insdn', 'cic')


def f1s(ds, m):
    v = f1[(f1.dataset == ds) & (f1.model == m)].macro_f1
    return v.mean(), v.std()


def cell(ds, row):
    return '--' if row is None else f'{lat[(ds, row)]:.3f}'


tex, md = [], []
for label, impl, fm, row in ROWS:
    parts, mparts = [], []
    for ds in DS:
        mu, sd = f1s(ds, fm)
        parts += [f'{mu:.3f}$\\pm${sd:.3f}', cell(ds, row)]
        mparts += [f'{mu:.3f} ± {sd:.3f}', cell(ds, row)]
    tex.append(f'{label} & {impl} & ' + ' & '.join(parts) + r' \\')
    plain = label.replace('$^\\dagger$', '†')
    pimpl = impl.replace('$^\\ddagger$', '‡')
    md.append(f'| {plain} | {pimpl} | ' + ' | '.join(mparts) + ' |')

body = '\n'.join(tex)
latex = r'''% Table II. Requires \usepackage{booktabs} in the preamble.
\begin{table}[t]
\caption{Detection Performance and Single-Flow Latency\\(Grouped 5-Fold Cross-Validation)}
\label{tab:detection}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}ll cc cc@{}}
\toprule
 & & \multicolumn{2}{c}{InSDN} & \multicolumn{2}{c}{CIC-DDoS2019} \\
\cmidrule(lr){3-4}\cmidrule(l){5-6}
Model & Impl. & F1 & p95 & F1 & p95 \\
\midrule
''' + body + r'''
\bottomrule
\end{tabular}
\par\vspace{3pt}
\parbox{\columnwidth}{\scriptsize
F1: macro-F1, mean$\pm$std over five grouped test folds (Section~IV-A).
p95: 95th-percentile single-flow latency in $\mu$s from a pre-scaled flow to its
predicted class on one pinned core of an Intel Core i9-14900HX, averaged over
five folds and ten runs; feature extraction, scaling and the SDN controller
are excluded.
$^\dagger$F1 from an earlier run on the same folds; not timed.
$^\ddagger$AVX2/FMA kernels with exact early exit (Section~IV-C); predictions
identical to the reference LA-MoE on every test flow. Fixed top-$k$ and full
MoE baselines use plain C.}
\end{table}
'''
mdtab = ('| Model | 구현 | InSDN F1 | InSDN p95 (µs) | CIC F1 | CIC p95 (µs) |\n'
         '|---|---|---|---|---|---|\n' + '\n'.join(md))
open('table2_revised.tex', 'w').write(latex)
open('table2_revised.md', 'w').write(mdtab + '\n')
print(latex)
print(mdtab)
