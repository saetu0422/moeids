#!/usr/bin/env python3
"""Revised Table II: F1 and batch-1 p95 latency from the same grouped 5-fold follow-up."""
import pandas as pd

f1 = pd.read_csv('f1_results/f1_by_fold.csv')
lat = pd.read_csv('results_v2/summary.csv')
lat = lat[lat.harness == 'native'].set_index(['dataset', 'model']).p95_us

ROWS = [  # label, implementation, F1 model name, latency row
    ('Decision Tree', 'C', 'Decision Tree', 'Decision Tree · C'),
    ('Random Forest$^\\dagger$', '--', 'Random Forest (stored, not re-run)', None),
    ('Single MLP', 'C (AVX2)', 'Single MLP', 'Single MLP · SIMD'),
    ('MoE (top-2)', 'C', 'Fixed k=2', 'Fixed k=2 · base C'),
    ('MoE (top-3)', 'C', 'Fixed k=3', 'Fixed k=3 · base C'),
    ('MoE (full)', 'C', 'Full MoE', 'Full · base C'),
    ('LA-MoE', 'Proposed$^\\ddagger$', 'LA-MoE (adaptive k=2/3)', 'LA-MoE · fused SIMD + EE (seq)'),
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
latex = r'''\begin{table}[t]
\caption{Detection performance and single-flow CPU latency (grouped 5-fold follow-up)}
\label{tab:detection}
\centering
\setlength{\tabcolsep}{3pt}
\begin{tabular}{ll cc cc}
\toprule
 & & \multicolumn{2}{c}{InSDN} & \multicolumn{2}{c}{CIC-DDoS2019} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Model & Impl. & F1-macro & p95 ($\mu$s) & F1-macro & p95 ($\mu$s) \\
\midrule
''' + body + r'''
\bottomrule
\end{tabular}

\vspace{2pt}
\parbox{\columnwidth}{\footnotesize
F1-macro: mean$\pm$std over five grouped held-out folds (full test folds). p95: one pre-scaled flow to a predicted class,
one pinned core of an Intel Core i9-14900HX, per-fold p95 over 3{,}600 calls averaged over five folds and ten runs;
feature extraction, scaling and the SDN controller are excluded.
$^\dagger$F1 from an earlier run on the same folds; not timed.
$^\ddagger$LA-MoE inference: AVX2/FMA fused kernels with exact early exit (remaining experts are skipped once they cannot change the predicted class); predictions are identical to the reference LA-MoE on every test row. Fixed top-$k$ baselines use plain C.}
\end{table}
'''
mdtab = ('| Model | 구현 | InSDN F1 | InSDN p95 (µs) | CIC F1 | CIC p95 (µs) |\n'
         '|---|---|---|---|---|---|\n' + '\n'.join(md))
open('table2_revised.tex', 'w').write(latex)
open('table2_revised.md', 'w').write(mdtab + '\n')
print(latex)
print(mdtab)
