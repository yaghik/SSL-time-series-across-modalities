#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ablations/a2.py
----------------------------------------------------------------------
Ablation A2 -- Shallow SpectralOnly (receptive-field depth). Tests Mechanism B
(architectural inductive bias) for H1.

Trains a 2-layer SpectralOnly with dilations [1, 1] (deepest-layer RF ≈ 3
bands) using the same band mask token training as the original 8L variant.
A larger F1 drop in the shallow variant supports Mechanism B independently
of mask-token exposure.

Usage
-----
    python -u ablations/a2.py --dataset crowdsourced --seed 0
"""

import os
import sys
import argparse
import time
import copy
import gc

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.amp import autocast

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import train_ssl as cfg
from train_ssl import (
    set_train_seed, apply_batch_overrides, load_dataset,
    nt_xent_loss, count_params, _make_opt_sch,
    create_two_band_masks, SpectralTimestampDataset,
)
from models import SpectralOnlyCNN, rf
from thesis_utils import (
    sample_band_drop, eval_lr, get_device,
    load_all_models_for_seed, make_embed_fn,
    BAND_DROP_RATES, N_CORRUPTION_SEEDS,
    log, ensure_dir, write_csv,
)


SHALLOW_LAYERS    = 2
SHALLOW_DILATIONS = [1] * SHALLOW_LAYERS   # forces deepest-layer RF ≈ 3 bands


# --- Train --------------------------------------------------------------------
def train_a2(out_dir, T, B, X_tr, X_va, device):
    log(f'\n{"="*65}')
    log(f'A2 -- Shallow SpectralOnly ({SHALLOW_LAYERS}L, dil={SHALLOW_DILATIONS})')
    log(f'{"="*65}')
    log(f'  RF={rf(SHALLOW_DILATIONS)}/{B}  (vs full 8L which spans all {B} bands)')

    model = SpectralOnlyCNN(num_bands=B, num_layers=SHALLOW_LAYERS,
                            dilations=SHALLOW_DILATIONS).to(device)
    log(f'  Params: {count_params(model):,}')

    tr_ld = DataLoader(SpectralTimestampDataset(X_tr),
                       batch_size=cfg.BATCH_SPEC,
                       shuffle=True, drop_last=True, pin_memory=True)
    va_ld = DataLoader(SpectralTimestampDataset(X_va),
                       batch_size=cfg.BATCH_SPEC,
                       shuffle=False, pin_memory=True)

    opt, sch = _make_opt_sch(model)
    best_val, best_state, pat = float('inf'), None, 0
    t0 = time.time()

    for ep in range(1, cfg.NUM_EPOCHS + 1):
        model.train()
        ep_l = 0.
        for xb in tr_ld:
            xb = xb.to(device)
            m1, m2 = create_two_band_masks(xb.size(0), xb.size(1),
                                           cfg.MASK_PROB, device)
            opt.zero_grad(set_to_none=True)
            with autocast('cuda', dtype=torch.bfloat16,
                          enabled=(device.type == 'cuda')):
                o1 = model(xb, band_mask=m1)
                o2 = model(xb, band_mask=m2)
                loss = nt_xent_loss(o1['z'], o2['z'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            ep_l += loss.item()

        model.eval()
        vl = 0.
        with torch.no_grad():
            for xb in va_ld:
                xb = xb.to(device)
                m1, m2 = create_two_band_masks(xb.size(0), xb.size(1),
                                               cfg.MASK_PROB, device)
                with autocast('cuda', dtype=torch.bfloat16,
                              enabled=(device.type == 'cuda')):
                    o1 = model(xb, band_mask=m1)
                    o2 = model(xb, band_mask=m2)
                    vl += nt_xent_loss(o1['z'], o2['z']).item()

        avg_t, avg_v = ep_l / len(tr_ld), vl / len(va_ld)
        sch.step()
        tag = ''
        if avg_v < best_val:
            best_val   = avg_v
            best_state = copy.deepcopy(model.state_dict())
            pat = 0
            tag = '  *'
        else:
            pat += 1
        log(f'Ep {ep:3d}/{cfg.NUM_EPOCHS}  tr={avg_t:.4f}  va={avg_v:.4f}{tag}')
        if pat >= cfg.PATIENCE:
            log(f'Early stop at epoch {ep}')
            break

    log(f'A2 training done -- {(time.time()-t0)/60:.1f} min')
    model.load_state_dict(best_state)
    ckpt = os.path.join(out_dir, 'model.pt')
    torch.save({'model_state_dict': best_state,
                'config': dict(num_bands=B, num_layers=SHALLOW_LAYERS,
                               dilations=SHALLOW_DILATIONS,
                               d_model=cfg.D_MODEL)},
               ckpt)
    log(f'  saved {ckpt}')
    return model


# --- Eval ---------------------------------------------------------------------
@torch.no_grad()
def embed_shallow(model, X, device, dropped_bands=None, batch_size=256):
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i+batch_size]).float().to(device)
        n, T, B = xb.shape
        flat = xb.reshape(n*T, B)
        if dropped_bands:
            bm = torch.zeros(n*T, B, dtype=torch.bool, device=device)
            bm[:, list(dropped_bands)] = True
            out = model(flat, band_mask=bm)
        else:
            out = model(flat, band_mask=None)
        e = out['mean_pool'].reshape(n, T, -1).mean(dim=1)
        outs.append(e.cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


def run_a2_sweep(dataset, seed, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B,
                 shallow, out_dir, results_root, device):
    log(f'\nA2 sweep | {dataset} seed={seed}')
    rows = []

    # Shallow A2 variant
    log('  -> shallow (A2) ...')
    tr_e = embed_shallow(shallow, X_tr, device)
    va_e = embed_shallow(shallow, X_va, device)
    te_clean = embed_shallow(shallow, X_te, device)
    clean = eval_lr(tr_e, Y_tr, va_e, Y_va, te_clean, Y_te)['f1_macro']
    for rate in BAND_DROP_RATES:
        f1s = []
        for cs in range(N_CORRUPTION_SEEDS):
            bands = sample_band_drop(B, rate, seed=1000+cs*7, mode='random')
            te_e = te_clean if rate == 0 else embed_shallow(shallow, X_te, device,
                                                            dropped_bands=bands)
            f1s.append(eval_lr(tr_e, Y_tr, va_e, Y_va, te_e, Y_te)['f1_macro'])
        rows.append({
            'dataset': dataset,
            'method': f'SpectralOnly-{SHALLOW_LAYERS}L (A2)',
            'seed': seed, 'drop_rate': rate, 'f1_clean': clean,
            'f1_mean': float(np.mean(f1s)), 'f1_std': float(np.std(f1s)),
            'degradation': clean - float(np.mean(f1s)),
        })

    # Reference: full 8L SpectralOnly
    loaded = load_all_models_for_seed(dataset, seed, T, B, results_root, device)
    if 'SpectralOnly' in loaded:
        log('  -> SpectralOnly-8L (reference) ...')
        embed_fn = make_embed_fn('SpectralOnly', loaded['SpectralOnly'], device)
        tr_r = embed_fn(X_tr); va_r = embed_fn(X_va); te_r = embed_fn(X_te)
        clean_r = eval_lr(tr_r, Y_tr, va_r, Y_va, te_r, Y_te)['f1_macro']
        for rate in BAND_DROP_RATES:
            f1s = []
            for cs in range(N_CORRUPTION_SEEDS):
                bands = sample_band_drop(B, rate, seed=1000+cs*7, mode='random')
                te_e = te_r if rate == 0 else embed_fn(X_te, dropped_bands=bands)
                f1s.append(eval_lr(tr_r, Y_tr, va_r, Y_va, te_e, Y_te)['f1_macro'])
            rows.append({
                'dataset': dataset, 'method': 'SpectralOnly-8L (reference)',
                'seed': seed, 'drop_rate': rate, 'f1_clean': clean_r,
                'f1_mean': float(np.mean(f1s)), 'f1_std': float(np.std(f1s)),
                'degradation': clean_r - float(np.mean(f1s)),
            })
    else:
        log('  [warn] full 8L SpectralOnly checkpoint not found; skipping reference')

    write_csv(os.path.join(out_dir, 'a2_band_drop_curves.csv'), rows)
    return rows


def write_a2_summary(rows, dataset, path):
    drop50 = [r for r in rows if r['drop_rate'] == 0.5]
    summary = [{
        'dataset': dataset, 'method': r['method'],
        'f1_clean': r['f1_clean'], 'f1_at_50pct': r['f1_mean'],
        'degradation': r['degradation'],
    } for r in drop50]
    deg = {r['method']: r['degradation'] for r in drop50}
    a2k = f'SpectralOnly-{SHALLOW_LAYERS}L (A2)'
    if a2k in deg and 'SpectralOnly-8L (reference)' in deg:
        delta = deg[a2k] - deg['SpectralOnly-8L (reference)']
        summary.append({
            'dataset': dataset, 'method': 'Δ (shallow − full)',
            'f1_clean': '', 'f1_at_50pct': '', 'degradation': delta,
        })
    write_csv(path, summary)


def main():
    p = argparse.ArgumentParser('A2: shallow SpectralOnly')
    p.add_argument('--dataset', default='crowdsourced')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output_base', default='ablations/a2')
    p.add_argument('--results_root', default='Master_thesis')
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    args = p.parse_args()

    set_train_seed(args.seed)
    apply_batch_overrides(args.dataset)
    device = get_device(args.device)
    out_dir = os.path.join(args.output_base, args.dataset, f'seed_{args.seed}')
    ensure_dir(out_dir)

    X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B = load_dataset(args.dataset)
    shallow = train_a2(out_dir, T, B, X_tr, X_va, device)

    rows = run_a2_sweep(args.dataset, args.seed,
                        X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B,
                        shallow,
                        os.path.join(args.output_base, args.dataset),
                        args.results_root, device)
    write_a2_summary(rows, args.dataset,
                     os.path.join(args.output_base, args.dataset, 'a2_summary.csv'))

    shallow.cpu(); del shallow
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log('\nA2 complete.')


if __name__ == '__main__':
    main()
