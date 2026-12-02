#!/usr/bin/env python3
"""Full held-out-fold F1 recomputed locally; every C/SIMD kernel must reproduce the reference predictions."""
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

import run

warnings.filterwarnings('ignore')
run.ROOT = Path('/home/user/Downloads/la_moe_linux')
sys.path.insert(0, str(run.ROOT))
import eval_shared as ev

DATA = {'insdn': SimpleNamespace(data=Path('/home/user/Downloads/moeids'), cic=None),
        'cic': SimpleNamespace(data=None, cic=Path('/home/user/Downloads/cicddos2019'))}
out = Path(sys.argv[1] if len(sys.argv) > 1 else 'f1_results')
out.mkdir(parents=True, exist_ok=True)
libs, rb = run.build(out)
meths_all = run.METHODS

scores, perclass, checks = [], [], []
for tag in ('insdn', 'cic'):
    a = DATA[tag]
    name, X, y, rate, classes, meta = ev.load_data(SimpleNamespace(**vars(a), rate_column=None,
                                                                   allow_different_data=False))
    for fold in range(5):
        d = run.ROOT / 'fixtures' / tag / f'fold_{fold}'
        old = json.loads((d / 'manifest.json').read_text())['inputs']
        for key in ('inputs_in_order', 'feature_order', 'class_order'):
            if old[key] != meta[key]:
                raise SystemExit(f'{tag}: {key} differs from the archived original (SHA/order check failed)')
        i = np.load(d / 'indices.npz', allow_pickle=False)['test']
        scaler, gate, ex = joblib.load(d / 'moe.joblib')
        base = joblib.load(d / 'baseline.joblib')
        cfg = json.loads((d / 'config.json').read_text())
        xx = np.ascontiguousarray(scaler.transform(X[i]), dtype=np.float32)
        rr = np.ascontiguousarray(rate[i], dtype=np.float64)
        yt = y[i]

        gp = run.softmax(xx.astype(np.float64) @ gate.coef_.T + gate.intercept_)
        ep = np.stack([1 / (1 + np.exp(-(np.maximum(xx @ e.coefs_[0] + e.intercepts_[0], 0) @ e.coefs_[1]
                                         + e.intercepts_[1]).ravel())) for e in ex], 1)
        h = xx
        m = base['Single MLP']
        for j, (W, B) in enumerate(zip(m.coefs_, m.intercepts_)):
            h = h @ W + B
            if j < 2:
                h = np.maximum(h, 0)
        kf = lambda v: np.full(len(xx), v)
        ref = {'adaptive': ev.masked(gp, ep, np.where(rr < cfg['theta'], 3, 2)), 'k1': ev.masked(gp, ep, kf(1)),
               'k2': ev.masked(gp, ep, kf(2)), 'k3': ev.masked(gp, ep, kf(3)),
               'full': ev.masked(gp, ep, kf(len(ex))), 'mlp': h.argmax(1)}

        # Run every compiled kernel over the whole test fold through the native harness.
        f = run.load_fold(rb, tag, fold)
        meths = [mt for mt in run.methods_for(libs, f) if mt[3] is not None]
        mcount = len(meths)
        fns = (run.ct.c_void_p * mcount)(*[mt[4] for mt in meths])
        packs = (run.ct.c_void_p * mcount)(*[mt[2] for mt in meths])
        idx = np.arange(len(xx), dtype=np.int32)
        perm = np.tile(np.arange(mcount, dtype=np.int32), (len(xx), 1))
        cyc = np.zeros((len(xx), mcount), np.uint64)
        pred = np.zeros((len(xx), mcount), np.int32)
        c_void = run.ct.c_void_p
        libs['harn'].bench(mcount, fns, packs, xx.ctypes.data_as(c_void), xx.shape[1], rr.ctypes.data_as(c_void),
                           idx.ctypes.data_as(c_void), len(xx), perm.ctypes.data_as(c_void),
                           cyc.ctypes.data_as(c_void), pred.ctypes.data_as(c_void))
        dt_pred = pred[:, [mt[0] for mt in meths].index('Decision Tree · C')]
        ref['dt'] = dt_pred
        for j, (label, _, _, key, _) in enumerate(meths):
            checks.append((tag, fold, label, len(xx), int((pred[:, j] != ref[key]).sum())))

        normal = classes.index('Normal')
        for model, key in (('LA-MoE (adaptive k=2/3)', 'adaptive'), ('Fixed k=1', 'k1'), ('Fixed k=2', 'k2'),
                           ('Fixed k=3', 'k3'), ('Full MoE', 'full'), ('Single MLP', 'mlp'),
                           ('Decision Tree', 'dt')):
            p = ref[key]
            scores.append((tag, fold, model, len(i), f1_score(yt, p, average='macro', labels=range(len(classes))),
                           float(np.mean(p[yt == normal] != normal))))
            _, _, f1c, sup = precision_recall_fscore_support(yt, p, labels=range(len(classes)), zero_division=0)
            perclass += [(tag, fold, model, c, f1c[k], sup[k]) for k, c in enumerate(classes)]
        stored = pd.read_csv(d / 'scores.csv')
        for _, r in stored[stored.model.isin(['Random Forest'])].iterrows():
            scores.append((tag, fold, 'Random Forest (stored, not re-run)', len(i), r.macro_f1, r.normal_fpr))
        print(f'{tag} fold {fold}: {len(i)} test rows, kernels checked', flush=True)

S = pd.DataFrame(scores, columns=['dataset', 'fold', 'model', 'n_test', 'macro_f1', 'normal_fpr'])
P = pd.DataFrame(perclass, columns=['dataset', 'fold', 'model', 'class', 'f1', 'support'])
C = pd.DataFrame(checks, columns=['dataset', 'fold', 'kernel', 'rows', 'mismatches'])
S.to_csv(out / 'f1_by_fold.csv', index=False)
P.to_csv(out / 'f1_per_class_by_fold.csv', index=False)
C.to_csv(out / 'kernel_prediction_checks.csv', index=False)
summary = S.groupby(['dataset', 'model'], sort=False).agg(macro_f1_mean=('macro_f1', 'mean'),
                                                          macro_f1_std=('macro_f1', 'std'),
                                                          normal_fpr_mean=('normal_fpr', 'mean')).reset_index()
summary.to_csv(out / 'f1_summary.csv', index=False)
pcs = P.groupby(['dataset', 'model', 'class'], sort=False).f1.mean().unstack('class')
pcs.to_csv(out / 'f1_per_class_summary.csv')
pd.set_option('display.width', 220)
print(f'\nkernel checks: {int(C.rows.sum())} rows, {int(C.mismatches.sum())} mismatches')
print(C.groupby('kernel').mismatches.sum().to_string())
print('\n', summary.round(4).to_string(index=False))
print('\n', (pcs * 100).round(2).to_string())
