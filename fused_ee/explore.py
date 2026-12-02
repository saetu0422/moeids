#!/usr/bin/env python3
"""Quick native-only profiling: per-path latency and candidate kernels (not the reporting protocol)."""
import argparse
import ctypes as ct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run

p = argparse.ArgumentParser()
p.add_argument('--methods', nargs='+', required=True)
p.add_argument('--datasets', nargs='+', default=['cic'])
p.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
p.add_argument('--repeats', type=int, default=3)
p.add_argument('--out', type=Path, required=True)
o = p.parse_args()
run.ROOT = Path('/home/user/Downloads/la_moe_linux')
o.out.mkdir(parents=True, exist_ok=True)
libs, rb = run.build(o.out)
hz = run.tsc_hz(libs)
keep = {m[0]: m for m in run.METHODS}
run.METHODS[:] = [keep[m] for m in o.methods]
rows = []
for tag in o.datasets:
    for fold in o.folds:
        f = run.load_fold(rb, tag, fold)
        meths = run.methods_for(libs, f)
        bad = run.verify(meths, f)
        assert not any(bad.values()), bad
        us = run.time_native(libs, meths, f, o.repeats, 99 + fold, hz)
        idx = np.tile(f['plan'][f['cfg']['warmup']:], o.repeats)
        path = np.where(f['exit1'][idx], 'exit@1', np.where(f['low'][idx], 'k3 slow', 'k2 slow'))
        for j, m in enumerate(o.methods):
            rows += [(tag, fold, m, pth, t) for pth, t in zip(path, us[:, j])]
d = pd.DataFrame(rows, columns=['dataset', 'fold', 'model', 'path', 'us'])
q = lambda s: s.quantile(.95)
print(d.groupby(['dataset', 'model']).us.agg(p50='median', p95=q).round(3).to_string())
print(d.groupby(['dataset', 'model', 'path']).us.agg(n='size', p50='median', p95=q).round(3).to_string())
