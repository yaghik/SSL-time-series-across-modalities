#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ablations/a4.py
----------------------------------------------------------------------
Ablation A4 -- MiniRocket dimensionality control.

The thesis baseline uses MiniRocket with num_kernels=10000 (~9996 features).
SSL methods produce 128-dim embeddings. A4 fits a MiniRocket variant with
num_kernels chosen so feature count ≈ 128, then re-runs H2 (label efficiency)
and H3 (geometry) for that variant.

Tests whether MiniRocket's behaviour comes from feature *count* or feature
*quality*: if A4 (≈128 features) still beats SSL at full labels on some
modality, MiniRocket's win is about quality; if it loses while full
MiniRocket wins, it was just a capacity issue.

Usage
-----
    python -u ablations/a4.py --dataset crowdsourced --seeds 0 1 2
"""

import os
import sys
import argparse
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thesis_utils import (
    eval_lr, eval_knn, nn_mismatch, safe_silhouette,
    LABEL_FRACS, LABEL_REPEATS, SPLIT_SEED,
    log, ensure_dir, write_csv,
)
from train_ssl import load_dataset


# Sktime's MiniRocketMultivariate produces ~num_kernels features (rounded to
# multiple of 84). Probe a few kernel counts and pick the one closest to 128.
TARGET_FEATURES     = 128
KERNEL_PROBE_VALUES = [84, 128, 168, 252]


def fit_minirocket(X_tr, num_kernels, seed):
    from sktime.transformations.panel.rocket import MiniRocketMultivariate
    X_BT = np.ascontiguousarray(X_tr.transpose(0, 2, 1).astype(np.float32))
    mrkt = MiniRocketMultivariate(num_kernels=num_kernels, random_state=seed)
    mrkt.fit(X_BT)
    return mrkt


def transform(mrkt, X):
    X_BT = np.ascontiguousarray(X.transpose(0, 2, 1).astype(np.float32))
    F = mrkt.transform(X_BT)
    if hasattr(F, 'values'):
        F = F.values
    return np.ascontiguousarray(F).astype(np.float32)


def calibrate_num_kernels(X_tr_small, seed):
    """Probe a few num_kernels values and pick the one closest to 128 features."""
    log(f'  Calibrating num_kernels on N={len(X_tr_small)} sample ...')
    best_k, best_diff, best_dim = None, float('inf'), None
    for k in KERNEL_PROBE_VALUES:
        try:
            mrkt = fit_minirocket(X_tr_small, num_kernels=k, seed=seed)
            f = transform(mrkt, X_tr_small[:8])
            dim = f.shape[1]
            diff = abs(dim - TARGET_FEATURES)
            log(f'    num_kernels={k:4d} -> feat_dim={dim:4d}  |Δ|={diff}')
            if diff < best_diff:
                best_k, best_diff, best_dim = k, diff, dim
        except Exception as e:
            log(f'    num_kernels={k}: FAILED ({e})')
    log(f'  -> using num_kernels={best_k}  (feat_dim={best_dim})')
    return best_k


def run_h2_a4(dataset, seed, F_tr, Y_tr, F_va, Y_va, F_te, Y_te, out_dir, feat_dim):
    log('\nA4 H2 (label efficiency) ...')
    rows = []
    for frac in LABEL_FRACS:
        rng_master = np.random.default_rng(SPLIT_SEED + seed)
        f1s = []
        for rep in range(LABEL_REPEATS):
            rng = np.random.default_rng(int(rng_master.integers(0, 10**8)) + rep)
            sel = []
            for cls in np.unique(Y_tr):
                idx = np.where(Y_tr == cls)[0]
                n_cls = max(1, int(round(len(idx) * frac)))
                sel.extend(rng.choice(idx, size=n_cls, replace=False).tolist())
            sel = np.array(sel)
            f1s.append(eval_lr(F_tr[sel], Y_tr[sel], F_va, Y_va, F_te, Y_te)['f1_macro'])
        rows.append({
            'dataset': dataset,
            'method':  f'MiniRocket-{feat_dim}f (A4)',
            'seed':    seed,
            'label_fraction': frac,
            'f1_macro_mean':  float(np.mean(f1s)),
            'f1_macro_std':   float(np.std(f1s)),
        })
    write_csv(os.path.join(out_dir, 'a4_h2_label_efficiency.csv'), rows)
    return rows


def run_h3_a4(dataset, seed, F_tr, Y_tr, F_va, Y_va, F_te, Y_te, out_dir, feat_dim):
    log('\nA4 H3 (geometry) ...')
    tv_e = np.concatenate([F_tr, F_va], axis=0)
    tv_y = np.concatenate([Y_tr, Y_va], axis=0)
    lr_r  = eval_lr(F_tr, Y_tr, F_va, Y_va, F_te, Y_te)
    knn_r = eval_knn(tv_e, tv_y, F_te, Y_te)
    mismatch, nn_dist = nn_mismatch(tv_e, tv_y, F_te, Y_te)
    sil = safe_silhouette(F_te, Y_te)
    row = {
        'dataset': dataset,
        'method':  f'MiniRocket-{feat_dim}f (A4)',
        'seed':    seed,
        'feat_dim':       feat_dim,
        'lr_f1_macro':    lr_r['f1_macro'],
        'lr_acc':         lr_r['acc'],
        'knn_f1_macro':   knn_r['f1_macro'],
        'knn_acc':        knn_r['acc'],
        'knn_lr_gap':     knn_r['f1_macro'] - lr_r['f1_macro'],
        'nn_mismatch':    mismatch,
        'mean_nn_cosine': nn_dist,
        'silhouette':     sil,
    }
    write_csv(os.path.join(out_dir, 'a4_h3_geometry.csv'), [row])
    return row


def main():
    p = argparse.ArgumentParser('A4: MiniRocket-128 dimensionality control')
    p.add_argument('--dataset', default='crowdsourced')
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--output_base', default='ablations/a4')
    args = p.parse_args()

    out_dir = os.path.join(args.output_base, args.dataset)
    ensure_dir(out_dir)

    X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B = load_dataset(args.dataset)

    # Calibrate num_kernels once with seed=args.seeds[0] using a small probe sample
    n_probe = min(2000, len(X_tr))
    num_kernels = calibrate_num_kernels(X_tr[:n_probe], seed=args.seeds[0])

    all_h2_rows, all_h3_rows = [], []
    for seed in args.seeds:
        log(f'\n{"="*70}')
        log(f'A4 seed={seed}')
        log(f'{"="*70}')
        t0 = time.time()
        log(f'  Fitting MiniRocketMultivariate(num_kernels={num_kernels}, seed={seed}) ...')
        mrkt = fit_minirocket(X_tr, num_kernels, seed)
        log(f'    fitted in {time.time()-t0:.1f}s')
        F_tr = transform(mrkt, X_tr)
        F_va = transform(mrkt, X_va)
        F_te = transform(mrkt, X_te)
        feat_dim = F_tr.shape[1]
        log(f'  Feature dim: {feat_dim}')

        seed_dir = os.path.join(out_dir, f'seed_{seed}')
        ensure_dir(seed_dir)
        np.save(os.path.join(seed_dir, 'features_train.npy'), F_tr)
        np.save(os.path.join(seed_dir, 'features_val.npy'),   F_va)
        np.save(os.path.join(seed_dir, 'features_test.npy'),  F_te)

        all_h2_rows.extend(
            run_h2_a4(args.dataset, seed,
                      F_tr, Y_tr, F_va, Y_va, F_te, Y_te,
                      seed_dir, feat_dim))
        all_h3_rows.append(
            run_h3_a4(args.dataset, seed,
                      F_tr, Y_tr, F_va, Y_va, F_te, Y_te,
                      seed_dir, feat_dim))

    write_csv(os.path.join(out_dir, 'a4_h2_label_efficiency_all.csv'), all_h2_rows)
    write_csv(os.path.join(out_dir, 'a4_h3_geometry_all.csv'), all_h3_rows)

    # Summary: F1 at 1% and 100% per seed
    summary = []
    for seed in args.seeds:
        sub_h3 = [r for r in all_h3_rows if r['seed'] == seed]
        if not sub_h3:
            continue
        r = sub_h3[0]
        sub_h2 = [x for x in all_h2_rows if x['seed'] == seed]
        f1_1   = next((x['f1_macro_mean'] for x in sub_h2 if x['label_fraction'] == 0.01), None)
        f1_100 = next((x['f1_macro_mean'] for x in sub_h2 if x['label_fraction'] == 1.00), None)
        summary.append({
            'dataset':     args.dataset,
            'seed':        seed,
            'feat_dim':    r['feat_dim'],
            'lr_f1_full':  r['lr_f1_macro'],
            'knn_f1_full': r['knn_f1_macro'],
            'f1_at_1pct':  f1_1,
            'f1_at_100pct': f1_100,
        })
    write_csv(os.path.join(out_dir, 'a4_summary.csv'), summary)
    log('\nA4 complete.')


if __name__ == '__main__':
    main()
