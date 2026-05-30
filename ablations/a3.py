#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ablations/a3.py
----------------------------------------------------------------------
Ablation A3 -- Projection-head removal. No retraining.

For each of the four custom methods, extract:
  - mean_pool                                   (pre-projection)
  - z = F.normalize(proj_head(mean_pool))        (post-projection)
LR eval on each. Δ = pre − post. Consistent positive Δ replicates Chen et al.
(2020) for time-series SSL.

Usage
-----
    python -u ablations/a3.py --dataset crowdsourced --seeds 0 1 2
"""

import os
import sys
import argparse
import gc

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thesis_utils import (
    eval_lr, get_device, load_all_models_for_seed,
    log, ensure_dir, write_csv, BATCH_EMB,
)
from train_ssl import load_dataset


@torch.no_grad()
def _pre_post_spectral(model, X, device, batch_size=BATCH_EMB):
    """SpectralOnly: avg per-timestep mean_pool -> PRE; proj_head + L2 -> POST."""
    model.eval()
    pre_chunks, post_chunks = [], []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i+batch_size]).float().to(device)
        n, T, B = xb.shape
        out = model(xb.reshape(n*T, B), band_mask=None)
        pre = out['mean_pool'].reshape(n, T, -1).mean(dim=1)
        post = F.normalize(model.proj_head(pre), dim=-1)
        pre_chunks.append(pre.cpu().numpy())
        post_chunks.append(post.cpu().numpy())
    return (np.concatenate(pre_chunks).astype(np.float32),
            np.concatenate(post_chunks).astype(np.float32))


@torch.no_grad()
def _pre_post_temporal(model, X, device, batch_size=BATCH_EMB):
    model.eval()
    pre_chunks, post_chunks = [], []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i+batch_size]).float().to(device)
        out = model(xb, timestamp_mask=None)
        pre_chunks.append(out['mean_pool'].cpu().numpy())
        post_chunks.append(out['z'].cpu().numpy())
    return (np.concatenate(pre_chunks).astype(np.float32),
            np.concatenate(post_chunks).astype(np.float32))


@torch.no_grad()
def _pre_post_spectemp(stage2, spec_frozen, X, device, batch_size=BATCH_EMB):
    stage2.eval(); spec_frozen.eval()
    pre_chunks, post_chunks = [], []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i+batch_size]).float().to(device)
        n, T, B = xb.shape
        S = spec_frozen(xb.reshape(n*T, B), band_mask=None)['mean_pool'].reshape(n, T, -1)
        S = F.normalize(S, dim=-1)
        out = stage2(S, timestamp_mask=None)
        pre_chunks.append(out['mean_pool'].cpu().numpy())
        post_chunks.append(out['z'].cpu().numpy())
    return (np.concatenate(pre_chunks).astype(np.float32),
            np.concatenate(post_chunks).astype(np.float32))


@torch.no_grad()
def _pre_post_joint(model, X, device, batch_size=BATCH_EMB):
    model.eval()
    pre_chunks, post_chunks = [], []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i+batch_size]).float().to(device)
        out = model(xb, mask=None)
        pre_chunks.append(out['mean_pool'].cpu().numpy())
        post_chunks.append(out['z'].cpu().numpy())
    return (np.concatenate(pre_chunks).astype(np.float32),
            np.concatenate(post_chunks).astype(np.float32))


def run_a3_for_seed(dataset, seed, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B,
                    results_root, device):
    log(f'\nA3 | {dataset} seed={seed}')
    loaded = load_all_models_for_seed(dataset, seed, T, B, results_root, device)
    rows = []

    extractors = {
        'SpectralOnly': lambda X: _pre_post_spectral(loaded['SpectralOnly'], X, device),
        'TemporalOnly': lambda X: _pre_post_temporal(loaded['TemporalOnly'], X, device),
        'SpecTemp-5A':  lambda X: _pre_post_spectemp(*loaded['SpecTemp-5A'], X, device),
        'JointCNN':     lambda X: _pre_post_joint(loaded['JointCNN'], X, device),
    }

    for name in ['SpectralOnly', 'TemporalOnly', 'SpecTemp-5A', 'JointCNN']:
        if name not in loaded:
            log(f'  [skip] {name}: not loaded')
            continue
        log(f'  -> {name} pre+post extraction ...')
        pre_tr, post_tr = extractors[name](X_tr)
        pre_va, post_va = extractors[name](X_va)
        pre_te, post_te = extractors[name](X_te)
        f1_pre  = eval_lr(pre_tr,  Y_tr, pre_va,  Y_va, pre_te,  Y_te)['f1_macro']
        f1_post = eval_lr(post_tr, Y_tr, post_va, Y_va, post_te, Y_te)['f1_macro']
        rows.append({
            'dataset': dataset, 'method': name, 'seed': seed,
            'lr_f1_pre_proj':  f1_pre,
            'lr_f1_post_proj': f1_post,
            'delta_pre_minus_post': f1_pre - f1_post,
        })
        log(f'    pre={f1_pre:.4f}  post={f1_post:.4f}  Δ={f1_pre - f1_post:+.4f}')

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return rows


def main():
    p = argparse.ArgumentParser('A3: pre vs post projection')
    p.add_argument('--dataset', default='crowdsourced')
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--output_base', default='ablations/a3')
    p.add_argument('--results_root', default='Master_thesis')
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    args = p.parse_args()

    device = get_device(args.device)
    out_dir = os.path.join(args.output_base, args.dataset)
    ensure_dir(out_dir)

    X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B = load_dataset(args.dataset)

    all_rows = []
    for seed in args.seeds:
        all_rows.extend(run_a3_for_seed(args.dataset, seed,
                                        X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B,
                                        args.results_root, device))

    write_csv(os.path.join(out_dir, 'a3_pre_vs_post.csv'), all_rows)

    # Per-method summary across seeds
    summary = []
    for m in sorted({r['method'] for r in all_rows}):
        sub = [r for r in all_rows if r['method'] == m]
        summary.append({
            'dataset': args.dataset, 'method': m, 'n_seeds': len(sub),
            'lr_f1_pre_mean':  float(np.mean([r['lr_f1_pre_proj']  for r in sub])),
            'lr_f1_post_mean': float(np.mean([r['lr_f1_post_proj'] for r in sub])),
            'delta_mean':      float(np.mean([r['delta_pre_minus_post'] for r in sub])),
            'delta_std':       float(np.std( [r['delta_pre_minus_post'] for r in sub])),
        })
    write_csv(os.path.join(out_dir, 'a3_summary.csv'), summary)
    log('\nA3 complete.')


if __name__ == '__main__':
    main()
