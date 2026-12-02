#!/usr/bin/env python3
"""Fused-SIMD + early-exit LA-MoE vs baselines: batch-1 CPU latency on the frozen 5-fold fixtures."""
import argparse
import ctypes as ct
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path
from time import perf_counter_ns

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
warnings.filterwarnings('ignore')

BASE_FLAGS = ['-O3', '-std=c11', '-ffp-contract=off', '-shared', '-fPIC']
SIMD_FLAGS = ['-O3', '-std=c11', '-mavx2', '-mfma', '-shared', '-fPIC']
HARN_FLAGS = ['-O2', '-std=gnu11', '-shared', '-fPIC']

# (label, library, symbol, expected-key)
METHODS = [
    ('LA-MoE · base C', 'base', 'adaptive', 'adaptive'),
    ('Fixed k=2 · base C', 'base', 'fixed2', 'k2'),
    ('Fixed k=3 · base C', 'base', 'fixed3', 'k3'),
    ('Full · base C', 'base', 'full', 'full'),
    ('Single MLP · base C', 'base', 'mlp', 'mlp'),
    ('Decision Tree · C', 'base', 'dt', 'dt'),
    ('LA-MoE · fused SIMD', 'simd', 'adaptive_fused', 'adaptive'),
    ('LA-MoE · fused SIMD + EE', 'simd', 'adaptive_fused_ee', 'adaptive'),
    ('LA-MoE · fused SIMD + EE (seq)', 'simd', 'adaptive_fused_ee_seq', 'adaptive'),
    ('Fixed k=2 · fused SIMD', 'simd', 'fixed2_fused', 'k2'),
    ('Fixed k=2 · fused SIMD + EE', 'simd', 'fixed2_fused_ee', 'k2'),
    ('Fixed k=3 · fused SIMD', 'simd', 'fixed3_fused', 'k3'),
    ('Single MLP · SIMD', 'simd', 'mlp_simd', 'mlp'),
    ('LA-MoE · spec fused', 'simd', 'adaptive_spec', 'adaptive'),
    ('LA-MoE · spec prefetch', 'simd', 'adaptive_spec_pf', 'adaptive'),
    ('Fixed k=2 · spec fused', 'simd', 'fixed2_spec', 'k2'),
    ('Fixed k=2 · spec prefetch', 'simd', 'fixed2_spec_pf', 'k2'),
    ('Single MLP · SIMD + prefetch', 'simd', 'mlp_simd_pf', 'mlp'),
    ('Fixed k=3 · fused SIMD + EE (seq)', 'simd', 'fixed3_fused_ee_seq', 'k3'),
    ('LA-MoE · EE + zero-skip', 'simd', 'adaptive_ee_nz', 'adaptive'),
    ('Fixed k=2 · EE + zero-skip', 'simd', 'fixed2_ee_nz', 'k2'),
    ('Fixed k=3 · EE + zero-skip', 'simd', 'fixed3_ee_nz', 'k3'),
    ('Single MLP · SIMD + zero-skip', 'simd', 'mlp_simd_nz', 'mlp'),
    ('LA-MoE · fused SIMD + EE (no flush)', 'simd_raw', 'adaptive_fused_ee', 'adaptive'),
    ('Single MLP · SIMD (no flush)', 'simd_raw', 'mlp_simd', 'mlp'),
    ('Decision Tree · C branchless', 'base', 'dt_branchless', 'dt'),
    ('Decision Tree · SIMD blocks', 'dtsimd', 'dt_simd', 'dt'),
    ('Null call', 'harn', 'null_call', None),
]


class DTP(ct.Structure):
    _fields_ = [(k, ct.c_void_p) for k in ('feat', 'thr', 'desc', 'lut')]


def dt_blocks(tr):
    L, R, F, T = tr.children_left, tr.children_right, tr.feature, tr.threshold
    cls = tr.value[:, 0, :].argmax(1)
    leaf = L < 0
    kids = lambda n: (n, n) if leaf[n] else (L[n], R[n])
    t32 = T.astype(np.float32)
    up = t32.astype(np.float64) > T
    t32[up] = np.nextafter(t32[up], np.float32(-np.inf))
    ids, order, feats, thrs, descs = {0: 0}, [0], [], [], []
    for n in order:
        lanes = [n]
        for i in range(3):
            lanes += list(kids(lanes[i]))
        lanes = [lanes[0], lanes[1], lanes[2]] + [c for i in (1, 2) for c in kids(lanes[i])]
        feats.append([0 if leaf[l] else F[l] for l in lanes] + [0])
        thrs.append([np.inf if leaf[l] else t32[l] for l in lanes] + [np.inf])
        d = []
        for j in range(8):
            c = kids(lanes[3 + j // 2])[j % 2]
            if leaf[c]:
                d.append(-(int(cls[c]) + 1))
            else:
                if c not in ids:
                    ids[c] = len(order)
                    order.append(c)
                d.append(ids[c])
        descs.append(d)
    lut = np.zeros(128, np.uint8)
    for m in range(128):
        i = 0
        for _ in range(3):
            i = 2 * i + 1 if (m >> i) & 1 else 2 * i + 2
        lut[m] = i - 7
    return [aligned(feats, np.int32), aligned(thrs, np.float32), aligned(descs, np.int32), aligned(lut, np.uint8)]


class SP(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in ('n', 'c', 'h1', 'h2')] + [('theta', ct.c_double)] + [
        (k, ct.c_void_p) for k in ('gwT', 'gb', 'ew', 'eb', 'eo', 'ec', 'w0', 'b0', 'w1', 'b1', 'w2p', 'b2p')] + [
        ('tau', ct.c_double)]

TAU = 0.3


def aligned(a, dtype, pad_to=None, flush=False):
    a = np.array(a, dtype=dtype)
    if flush:
        a[np.abs(a) < np.finfo(dtype).tiny] = 0
    if pad_to is not None:
        z = np.zeros(a.shape[:-1] + (pad_to,), dtype=dtype)
        z[..., :a.shape[-1]] = a
        a = z
    buf = np.empty(a.nbytes + 64, np.uint8)
    off = (-buf.ctypes.data) % 64
    v = buf[off:off + a.nbytes].view(dtype).reshape(a.shape)
    v[...] = a
    return v


def build(out):
    sys.path.insert(0, str(ROOT))
    import remeasure_b1 as rb
    base_src = rb.SOURCE + 'int fixed2(const Pack *p,const float *x,double rate){(void)rate;return moe(p,x,2);}\n' + (
        'int dt_branchless(const Pack *p,const float *x,double rate){(void)rate;int n=0,l;'
        'while((l=p->left[n])>=0){int go=x[p->feat[n]]<=p->cut[n];int rr=p->right[n];n=rr+go*(l-rr);}'
        'return p->leaf[n];}\n')
    b = out / 'build'
    b.mkdir(parents=True, exist_ok=True)
    (b / 'base.c').write_text(base_src)
    libs = {}
    for name, src, flags in (('base', b / 'base.c', BASE_FLAGS), ('simd', HERE / 'simd.c', SIMD_FLAGS),
                             ('harn', HERE / 'harness.c', HARN_FLAGS)):
        so = b / f'{name}.so'
        subprocess.run(['cc', *flags, str(src), '-o', str(so), '-lm'], check=True)
        libs[name] = ct.CDLL(str(so))
    return libs, rb


def softmax(l):
    e = np.exp(l - l.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def load_fold(rb, tag, fold):
    import eval_shared as ev
    d = ROOT / 'fixtures' / tag / f'fold_{fold}'
    cfg = json.loads((d / 'config.json').read_text())
    _, gate, ex = joblib.load(d / 'moe.joblib')
    base = joblib.load(d / 'baseline.joblib')
    m, tree = base['Single MLP'], base['Decision Tree']
    with np.load(d / 'benchmark_inputs.npz', allow_pickle=False) as a:
        x, rate, plan = a['x'], a['rate'].astype(np.float64), a['b1'].ravel()
    ref = pd.read_csv(d / 'prediction_reference.csv')

    gp = softmax(x.astype(np.float64) @ gate.coef_.T + gate.intercept_)
    ep = np.stack([1 / (1 + np.exp(-(np.maximum(x @ e.coefs_[0] + e.intercepts_[0], 0) @ e.coefs_[1]
                                     + e.intercepts_[1]).ravel())) for e in ex], 1)
    h = x
    for i, (W, B) in enumerate(zip(m.coefs_, m.intercepts_)):
        h = h @ W + B
        if i < 2:
            h = np.maximum(h, 0)
    kfull = lambda v: np.full(len(x), v)
    exp = {'adaptive': ev.masked(gp, ep, np.where(rate < cfg['theta'], 3, 2)),
           'k2': ev.masked(gp, ep, kfull(2)), 'k3': ev.masked(gp, ep, kfull(3)),
           'full': ev.masked(gp, ep, kfull(len(ex))), 'mlp': h.argmax(1),
           'dt': ref['Decision Tree'].to_numpy()}
    # Guard: the numpy re-derivation must match the archived reference before it is used as ground truth.
    assert (exp['adaptive'] == ref['LA-MoE'].to_numpy()).all() and (exp['mlp'] == ref['Single MLP'].to_numpy()).all()
    o = np.argsort(-gp, 1)
    rows = np.arange(len(x))
    exit1 = ep[rows, o[:, 0]] > gp[rows, o[:, 1]] / gp[rows, o[:, 0]]

    keep = []
    tr = tree.tree_
    vals = [gate.coef_, gate.intercept_, tr.threshold,
            [e.coefs_[0] for e in ex], [e.intercepts_[0] for e in ex],
            [e.coefs_[1].ravel() for e in ex], [e.intercepts_[1][0] for e in ex],
            *(v for pair in zip(m.coefs_, m.intercepts_) for v in pair),
            tr.children_left, tr.children_right, tr.feature, tr.value[:, 0, :].argmax(1)]
    arrays = [np.ascontiguousarray(v, dtype=t) for v, t in zip(
        vals, ['float64'] * 3 + ['float32'] * 10 + ['int32'] * 4, strict=True)]
    keep += arrays
    n, c = gate.n_features_in_, len(ex)
    pack = rb.Pack(n, c, *m.hidden_layer_sizes, float(cfg['theta']), *(v.ctypes.data for v in arrays))
    assert m.hidden_layer_sizes == (64, 32) and c <= 8

    def simd_pack(fl):
        sv = [aligned(gate.coef_.T, np.float64, 8, fl), aligned(gate.intercept_, np.float64, 8, fl),
              aligned(np.stack([e.coefs_[0] for e in ex]), np.float32, None, fl),
              aligned(np.stack([e.intercepts_[0] for e in ex]), np.float32, None, fl),
              aligned(np.stack([e.coefs_[1].ravel() for e in ex]), np.float32, None, fl),
              aligned([e.intercepts_[1][0] for e in ex], np.float32, None, fl),
              aligned(m.coefs_[0], np.float32, None, fl), aligned(m.intercepts_[0], np.float32, None, fl),
              aligned(m.coefs_[1], np.float32, None, fl), aligned(m.intercepts_[1], np.float32, None, fl),
              aligned(m.coefs_[2], np.float32, 8, fl), aligned(m.intercepts_[2], np.float32, 8, fl)]
        keep.extend(sv)
        return SP(n, c, 64, 32, float(cfg['theta']), *(v.ctypes.data for v in sv), TAU)
    # Subnormal weights (|w| < FLT_MIN) are set to 0 for every SIMD model alike; raw copies kept for contrast.
    sp, sp_raw = simd_pack(True), simd_pack(False)
    dv = dt_blocks(tr)
    dtp = DTP(*(v.ctypes.data for v in dv))
    keep += [pack, sp, sp_raw, dtp] + dv
    return dict(cfg=cfg, x=x, rate=rate, plan=plan, exp=exp, pack=pack, sp=sp, sp_raw=sp_raw, dtp=dtp, keep=keep,
                exit1=exit1, low=rate < cfg['theta'])


def methods_for(libs, f):
    out = []
    for label, lib, sym, key in METHODS:
        fn = getattr(libs['simd' if lib in ('simd_raw', 'dtsimd') else lib], sym)
        fn.restype = ct.c_int
        fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_double]
        pack = {'base': f['pack'], 'simd': f['sp'], 'simd_raw': f['sp_raw'], 'dtsimd': f['dtp']}.get(lib)
        pack = ct.addressof(pack) if pack is not None else 0
        out.append((label, fn, pack, key, ct.cast(fn, ct.c_void_p).value))
    return out


def verify(meths, f):
    """Untimed pass over every archived row (not only the timed ones)."""
    x = f['x']
    bad = {}
    for label, fn, pack, key, _ in meths:
        if key is None:
            continue
        pred = np.array([fn(pack, x[i:i + 1].ctypes.data, float(f['rate'][i])) for i in range(len(x))])
        bad[label] = int((pred != f['exp'][key]).sum())
    return bad


def time_ctypes(meths, f, repeats, seed):
    x, rate, plan, warm = f['x'], f['rate'], f['plan'], f['cfg']['warmup']
    m = len(meths)
    res = np.zeros((repeats, len(plan) - warm, m), np.int64)
    for rep in range(repeats):
        rng = np.random.default_rng(seed + rep)
        for trial, i in enumerate(plan, start=-warm):
            addr = x[i:i + 1].ctypes.data
            r = float(rate[i])
            for j in rng.permutation(m):
                _, fn, pack, key, _ = meths[j]
                t0 = perf_counter_ns()
                y = fn(pack, addr, r)
                dt = perf_counter_ns() - t0
                if key is not None and y != f['exp'][key][i]:
                    raise RuntimeError(f'timed prediction mismatch: {meths[j][0]} row {i}')
                if trial >= 0:
                    res[rep, trial, j] = dt
    return res.reshape(-1, m).astype(np.float64) / 1000.0


def time_native(libs, meths, f, repeats, seed, tsc_hz):
    x, rate, plan, warm = f['x'], f['rate'], f['plan'], f['cfg']['warmup']
    m = len(meths)
    fns = (ct.c_void_p * m)(*[mt[4] for mt in meths])
    packs = (ct.c_void_p * m)(*[mt[2] for mt in meths])
    idx = np.ascontiguousarray(plan, np.int32)
    nt = len(idx)
    out = []
    for rep in range(repeats):
        rng = np.random.default_rng(seed + 500 + rep)
        perm = np.ascontiguousarray(np.stack([rng.permutation(m) for _ in range(nt)]), np.int32)
        cyc = np.zeros((nt, m), np.uint64)
        pred = np.zeros((nt, m), np.int32)
        libs['harn'].bench(m, fns, packs, x.ctypes.data_as(ct.c_void_p), x.shape[1],
                           rate.ctypes.data_as(ct.c_void_p), idx.ctypes.data_as(ct.c_void_p), nt,
                           perm.ctypes.data_as(ct.c_void_p), cyc.ctypes.data_as(ct.c_void_p),
                           pred.ctypes.data_as(ct.c_void_p))
        for j, (label, _, _, key, _) in enumerate(meths):
            if key is not None and (pred[:, j] != f['exp'][key][idx]).any():
                raise RuntimeError(f'native timed prediction mismatch: {label}')
        out.append(cyc[warm:])
    return np.concatenate(out).astype(np.float64) / tsc_hz * 1e6


def tsc_hz(libs):
    libs['harn'].tsc_now.restype = ct.c_uint64
    c0, t0 = libs['harn'].tsc_now(), perf_counter_ns()
    time.sleep(0.5)
    c1, t1 = libs['harn'].tsc_now(), perf_counter_ns()
    return (c1 - c0) / ((t1 - t0) * 1e-9)


def main():
    global ROOT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/home/user/Downloads/la_moe_linux'))
    p.add_argument('--round', type=int, required=True)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--folds', type=int, nargs='+', default=list(range(5)))
    p.add_argument('--datasets', nargs='+', default=['insdn', 'cic'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--only', nargs='+', help='subset of METHODS labels to time')
    o = p.parse_args()
    if o.only:
        missing = set(o.only) - {m[0] for m in METHODS}
        if missing:
            p.error(f'unknown methods: {missing}')
        METHODS[:] = [m for m in METHODS if m[0] in o.only]
    ROOT = o.root.resolve()
    out = o.out / f'round_{o.round}'
    if out.exists():
        p.error(f'{out} exists')
    out.mkdir(parents=True)
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    libs, rb = build(out)
    hz = tsc_hz(libs)
    meta = {'round': o.round, 'python': sys.version, 'platform': platform.platform(),
            'cpu_affinity': sorted(os.sched_getaffinity(0)), 'tsc_hz': hz,
            'compiler': subprocess.check_output(['cc', '--version'], text=True).splitlines()[0],
            'flags': {'base': BASE_FLAGS, 'simd': SIMD_FLAGS, 'harness': HARN_FLAGS},
            'repeats': o.repeats}
    (out / 'environment.json').write_text(json.dumps(meta, indent=2))
    rows, checks, ee = [], [], []
    for tag in o.datasets:
        for fold in o.folds:
            f = load_fold(rb, tag, fold)
            meths = methods_for(libs, f)
            bad = verify(meths, f)
            checks += [(tag, fold, k, len(f['x']), v) for k, v in bad.items()]
            if any(bad.values()):
                raise SystemExit(f'prediction mismatch {tag} fold {fold}: {bad}')
            timed = f['plan'][f['cfg']['warmup']:]
            ee.append((tag, fold, f['exit1'][timed].mean(), f['low'][timed].mean(),
                       f['exit1'].mean(), f['low'].mean()))
            seed = 7_000_000 + o.round * 100_000 + fold * 1000 + (0 if tag == 'insdn' else 500)
            for harness, us in (('ctypes', time_ctypes(meths, f, o.repeats, seed)),
                                ('native', time_native(libs, meths, f, o.repeats, seed, hz))):
                for j, (label, *_rest) in enumerate(meths):
                    a = us[:, j]
                    rows.append((o.round, tag, fold, harness, label, len(a), np.percentile(a, 50),
                                 np.percentile(a, 95), np.percentile(a, 99), a.mean()))
            print(f'round {o.round} {tag} fold {fold}: verified {len(f["x"])} rows x {len(bad)} models, 0 mismatches',
                  flush=True)
    cols = ['round', 'dataset', 'fold', 'harness', 'model', 'trials', 'p50_us', 'p95_us', 'p99_us', 'mean_us']
    pd.DataFrame(rows, columns=cols).to_csv(out / 'by_fold.csv', index=False)
    pd.DataFrame(checks, columns=['dataset', 'fold', 'model', 'rows_checked', 'mismatches']).to_csv(
        out / 'prediction_checks.csv', index=False)
    pd.DataFrame(ee, columns=['dataset', 'fold', 'ee_exit_after_1_timed', 'k3_share_timed',
                              'ee_exit_after_1_all', 'k3_share_all']).to_csv(out / 'early_exit_rate.csv', index=False)


if __name__ == '__main__':
    main()
