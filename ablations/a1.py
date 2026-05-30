#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ablations/a1.py
----------------------------------------------------------------------
Ablation A1 -- Band-mask training for TemporalOnly. Tests Mechanism A
(training-time mask exposure) for H1.

Trains a TemporalOnly variant whose pretext task includes BOTH random timestep
masking AND random band masking, with separate learned mask tokens for each
axis. Evaluates on the H1 band-drop sweep, comparing to original TemporalOnly
(no band exposure) and SpectralOnly (in-distribution band token).

A large positive Δ (variant closes most of gap to SpectralOnly) supports
Mechanism A. A small Δ supports Mechanism B (architectural inductive bias).

Usage
-----
    python -u ablations/a1.py --dataset crowdsourced --seed 0
"""

import os
import sys
import argparse
import time
import copy
import gc

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import train_ssl as cfg
from train_ssl import (
    set_train_seed, apply_batch_overrides, load_dataset,
    nt_xent_loss, count_params, _make_opt_sch,
    mask_timestamps,
)
from models import CNNBlock, make_dilations, rf
from thesis_utils import (
    sample_band_drop, eval_lr, get_device,
    load_all_models_for_seed, make_embed_fn,
    BAND_DROP_RATES, N_CORRUPTION_SEEDS,
    log, ensure_dir, write_csv,
)


# --- Model: TemporalOnly with BOTH timestep AND band mask tokens -------------
class TemporalOnlyBothMasks(nn.Module):
    """
    Mask-token convention:
      - Timestep masking: learned (1, 1, d_model) token applied AFTER input_proj
                          (same as original TemporalOnly).
      - Band masking:     learned per-band fill values applied to the input
                          BEFORE input_proj.
    """
    def __init__(self, num_bands, timestamp,
                 d_model=cfg.D_MODEL, num_layers=cfg.NUM_LAYERS,
                 d_ff=cfg.D_FF, dropout=cfg.DROPOUT, proj_dim=cfg.PROJ_DIM,
                 dilations=None):
        super().__init__()
        if dilations is None:
            dilations = make_dilations(timestamp, num_layers)
        self.num_bands = num_bands
        self.d_model   = d_model
        self.input_proj = nn.Linear(num_bands, d_model)
        self.timestamp_emb = nn.Parameter(torch.randn(1, timestamp, d_model) * 0.02)
        self.timestep_mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.band_mask_value     = nn.Parameter(torch.zeros(num_bands))  # learned
        self.encoder = nn.Sequential(*[
            CNNBlock(d_model, kernel_size=3, dilation=d, d_ff=d_ff, dropout=dropout)
            for d in dilations
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, proj_dim),
        )

    def forward(self, x, timestamp_mask=None, band_mask=None):
        batch, T, B = x.shape
        if band_mask is not None:
            fill = self.band_mask_value.view(1, 1, -1).expand_as(x)
            x = torch.where(band_mask, fill, x)
        h = self.input_proj(x) + self.timestamp_emb[:, :T, :].to(x.device)
        if timestamp_mask is not None:
            tok = self.timestep_mask_token.expand(batch, T, self.d_model)
            h = torch.where(timestamp_mask.unsqueeze(-1), tok, h)
        tokens = self.final_norm(self.encoder(h))
        mean_pool = tokens.mean(dim=1)
        z = F.normalize(self.proj_head(mean_pool), dim=-1)
        return {'z': z, 'mean_pool': mean_pool, 'tokens': tokens}


class _SeqDS(Dataset):
    def __init__(self, X): self.X = torch.from_numpy(X).float()
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i]


def _make_band_mask(batch, T, B, prob, device):
    """(batch, T, B) bool -- same band(s) masked across all T per item."""
    num_mask = max(1, int(B * prob))
    noise = torch.rand(batch, B, device=device)
    bm = torch.zeros(batch, B, dtype=torch.bool, device=device)
    bm.scatter_(1, noise.topk(num_mask, dim=1, largest=False).indices, True)
    return bm.unsqueeze(1).expand(batch, T, B)


# --- Train --------------------------------------------------------------------
def train_a1(out_dir, T, B, X_tr, X_va, device):
    log(f'\n{"="*65}')
    log(f'A1 -- TemporalOnly + both-axis masking ({cfg.NUM_LAYERS}L)')
    log(f'{"="*65}')
    dilations = make_dilations(T, cfg.NUM_LAYERS)
    log(f'  Dilations={dilations}  RF={rf(dilations)}/{T}')

    model = TemporalOnlyBothMasks(num_bands=B, timestamp=T,
                                  dilations=dilations).to(device)
    log(f'  Params: {count_params(model):,}')

    tr_ld = DataLoader(_SeqDS(X_tr), batch_size=cfg.BATCH_SEQ,
                       shuffle=True, drop_last=True, pin_memory=True)
    va_ld = DataLoader(_SeqDS(X_va), batch_size=cfg.BATCH_SEQ,
                       shuffle=False, pin_memory=True)

    opt, sch = _make_opt_sch(model)
    best_val, best_state, pat = float('inf'), None, 0
    t0 = time.time()

    for ep in range(1, cfg.NUM_EPOCHS + 1):
        model.train()
        ep_l = 0.
        for x in tr_ld:
            x = x.to(device); bs = x.size(0)
            tm1, tm2 = mask_timestamps(bs, x.size(1), cfg.MASK_RATIO, device)
            bm1 = _make_band_mask(bs, x.size(1), x.size(2), cfg.MASK_PROB, device)
            bm2 = _make_band_mask(bs, x.size(1), x.size(2), cfg.MASK_PROB, device)
            opt.zero_grad(set_to_none=True)
            with autocast('cuda', dtype=torch.bfloat16,
                          enabled=(device.type == 'cuda')):
                o1 = model(x, timestamp_mask=tm1, band_mask=bm1)
                o2 = model(x, timestamp_mask=tm2, band_mask=bm2)
                loss = nt_xent_loss(o1['z'], o2['z'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            ep_l += loss.item()

        model.eval()
        vl = 0.
        with torch.no_grad():
            for x in va_ld:
                x = x.to(device); bs = x.size(0)
                tm1, tm2 = mask_timestamps(bs, x.size(1), cfg.MASK_RATIO, device)
                bm1 = _make_band_mask(bs, x.size(1), x.size(2), cfg.MASK_PROB, device)
                bm2 = _make_band_mask(bs, x.size(1), x.size(2), cfg.MASK_PROB, device)
                with autocast('cuda', dtype=torch.bfloat16,
                              enabled=(device.type == 'cuda')):
                    o1 = model(x, timestamp_mask=tm1, band_mask=bm1)
                    o2 = model(x, timestamp_mask=tm2, band_mask=bm2)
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

    log(f'A1 training done -- {(time.time()-t0)/60:.1f} min')
    model.load_state_dict(best_state)
    ckpt = os.path.join(out_dir, 'model.pt')
    torch.save({'model_state_dict': best_state,
                'config': dict(num_bands=B, timestamp=T, dilations=dilations,
                               d_model=cfg.D_MODEL, num_layers=cfg.NUM_LAYERS)},
               ckpt)
    log(f'  saved {ckpt}')
    return model


# --- Eval ---------------------------------------------------------------------
@torch.no_grad()
def embed_a1(model, X, device, dropped_bands=None, batch_size=256):
    """Dropped bands -> filled with the LEARNED band_mask_value (in-distribution)."""
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i+batch_size]).float().to(device)
        n, T, B = xb.shape
        if dropped_bands:
            bm = torch.zeros(n, T, B, dtype=torch.bool, device=device)
            bm[:, :, list(dropped_bands)] = True
            out = model(xb, band_mask=bm)
        else:
            out = model(xb)
        outs.append(out['mean_pool'].cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


def run_a1_sweep(dataset, seed, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B,
                 a1_model, out_dir, results_root, device):
    log(f'\nA1 sweep | {dataset} seed={seed}')
    rows = []

    # A1 variant
    log('  -> A1 variant ...')
    tr_e = embed_a1(a1_model, X_tr, device)
    va_e = embed_a1(a1_model, X_va, device)
    te_clean = embed_a1(a1_model, X_te, device)
    clean = eval_lr(tr_e, Y_tr, va_e, Y_va, te_clean, Y_te)['f1_macro']
    for rate in BAND_DROP_RATES:
        f1s = []
        for cs in range(N_CORRUPTION_SEEDS):
            bands = sample_band_drop(B, rate, seed=1000+cs*7, mode='random')
            te_e = te_clean if rate == 0 else embed_a1(a1_model, X_te, device, dropped_bands=bands)
            f1s.append(eval_lr(tr_e, Y_tr, va_e, Y_va, te_e, Y_te)['f1_macro'])
        rows.append({
            'dataset': dataset, 'method': 'TemporalOnly+bandmask (A1)',
            'seed': seed, 'drop_rate': rate, 'f1_clean': clean,
            'f1_mean': float(np.mean(f1s)), 'f1_std': float(np.std(f1s)),
            'degradation': clean - float(np.mean(f1s)),
        })

    # References
    loaded = load_all_models_for_seed(dataset, seed, T, B, results_root, device)
    for ref in ['TemporalOnly', 'SpectralOnly']:
        if ref not in loaded:
            log(f'  [skip] {ref} seed_{seed}: not available')
            continue
        log(f'  -> {ref} (reference) ...')
        embed_fn = make_embed_fn(ref, loaded[ref], device)
        tr_r = embed_fn(X_tr); va_r = embed_fn(X_va); te_r = embed_fn(X_te)
        clean_r = eval_lr(tr_r, Y_tr, va_r, Y_va, te_r, Y_te)['f1_macro']
        for rate in BAND_DROP_RATES:
            f1s = []
            for cs in range(N_CORRUPTION_SEEDS):
                bands = sample_band_drop(B, rate, seed=1000+cs*7, mode='random')
                te_e = te_r if rate == 0 else embed_fn(X_te, dropped_bands=bands)
                f1s.append(eval_lr(tr_r, Y_tr, va_r, Y_va, te_e, Y_te)['f1_macro'])
            rows.append({
                'dataset': dataset, 'method': f'{ref} (reference)',
                'seed': seed, 'drop_rate': rate, 'f1_clean': clean_r,
                'f1_mean': float(np.mean(f1s)), 'f1_std': float(np.std(f1s)),
                'degradation': clean_r - float(np.mean(f1s)),
            })

    write_csv(os.path.join(out_dir, 'a1_band_drop_curves.csv'), rows)
    return rows


def write_a1_summary(rows, dataset, path):
    drop50 = [r for r in rows if r['drop_rate'] == 0.5]
    summary = [{
        'dataset': dataset, 'method': r['method'],
        'f1_clean': r['f1_clean'], 'f1_at_50pct': r['f1_mean'],
        'degradation': r['degradation'],
    } for r in drop50]
    deg = {r['method']: r['degradation'] for r in drop50}
    if 'TemporalOnly+bandmask (A1)' in deg and 'TemporalOnly (reference)' in deg:
        delta = deg['TemporalOnly (reference)'] - deg['TemporalOnly+bandmask (A1)']
        summary.append({
            'dataset': dataset, 'method': 'Δ (orig − A1)',
            'f1_clean': '', 'f1_at_50pct': '', 'degradation': delta,
        })
    write_csv(path, summary)


def main():
    p = argparse.ArgumentParser('A1: TemporalOnly + band-mask training')
    p.add_argument('--dataset', default='crowdsourced')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output_base', default='ablations/a1')
    p.add_argument('--results_root', default='Master_thesis')
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    args = p.parse_args()

    set_train_seed(args.seed)
    apply_batch_overrides(args.dataset)
    device = get_device(args.device)
    out_dir = os.path.join(args.output_base, args.dataset, f'seed_{args.seed}')
    ensure_dir(out_dir)

    X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B = load_dataset(args.dataset)
    a1_model = train_a1(out_dir, T, B, X_tr, X_va, device)

    rows = run_a1_sweep(args.dataset, args.seed,
                        X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B,
                        a1_model,
                        os.path.join(args.output_base, args.dataset),
                        args.results_root, device)
    write_a1_summary(rows, args.dataset,
                     os.path.join(args.output_base, args.dataset, 'a1_summary.csv'))

    a1_model.cpu(); del a1_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log('\nA1 complete.')


if __name__ == '__main__':
    main()
