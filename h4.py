#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
H4 -- Temporal corruption robustness.

The time-axis counterpart to H1. Tests whether time-aware methods stay more
accurate when timesteps are dropped at evaluation time. Produces the
degradation sweep, an early/middle/late time-segment importance analysis, and
a random-vs-contiguous corruption asymmetry check.
"""

import os
import gc
import time
import numpy as np
import torch
from pathlib import Path

from thesis_utils import (
    TIME_DROP_RATES, N_CORRUPTION_SEEDS, METHOD_COLORS,
    sample_time_drop, eval_lr,
    prepare_dataset_and_models, free_models, get_device,
    common_argparser, log, ensure_dir, write_csv,
    degradation_asymmetry,
)
import matplotlib.pyplot as plt


def _fmt_t(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f'{h}h{m:02d}m{s:02d}s' if h else f'{m}m{s:02d}s'


# ============================================================
# RUNNER
# ============================================================

def run_h4(dataset, embed_fns_per_seed, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T,
           clean_embs, out_dir):
    log('\n' + '-' * 70)
    log(f'H4 Temporal corruption robustness | {dataset}')
    log('-' * 70)

    h4_dir = os.path.join(out_dir, 'h4')
    ensure_dir(h4_dir)

    n_methods = len([m for m, fns in embed_fns_per_seed.items() if fns])
    log(f'  Methods: {n_methods}  '
        f'({list(m for m, fns in embed_fns_per_seed.items() if fns)})')
    log(f'  Drop rates: {TIME_DROP_RATES}  Corruption seeds: {N_CORRUPTION_SEEDS}')
    log(f'  Sequence length T={T}')

    # -- Level 1: F1 vs time-drop --------------------------------------------
    log('\n  == L1: rate sweep ==')
    rows_l1 = []
    t_l1 = time.time()
    method_idx = 0
    for model_name, fn_per_seed in embed_fns_per_seed.items():
        if not fn_per_seed:
            continue
        method_idx += 1
        t_method = time.time()
        log(f'\n  -- L1 [{method_idx}/{n_methods}] {model_name} --')

        seed0 = sorted(fn_per_seed.keys())[0]
        embed_fn = fn_per_seed[seed0]
        tr_e, va_e, te_e_clean = clean_embs[model_name][seed0]
        log(f'    embedding shape: tr={tr_e.shape}  te={te_e_clean.shape}')

        t0 = time.time()
        clean_f1 = eval_lr(tr_e, Y_tr, va_e, Y_va, te_e_clean, Y_te)['f1_macro']
        log(f'    clean F1 = {clean_f1:.4f}  (eval_lr={_fmt_t(time.time()-t0)})')

        for rate in TIME_DROP_RATES:
            for mode in ['random', 'contiguous']:
                t_rate = time.time()
                f1s = []
                for cs in range(N_CORRUPTION_SEEDS):
                    steps = sample_time_drop(T, rate, seed=2000 + cs * 7, mode=mode)
                    te_e = te_e_clean if rate == 0 else embed_fn(X_te, dropped_steps=steps)
                    res = eval_lr(tr_e, Y_tr, va_e, Y_va, te_e, Y_te)
                    f1s.append(res['f1_macro'])
                f1_mean = float(np.mean(f1s))
                rows_l1.append({
                    'dataset': dataset, 'model': model_name, 'mode': mode,
                    'drop_rate': rate,
                    'f1_mean':     f1_mean,
                    'f1_std':      float(np.std(f1s)),
                    'f1_clean':    clean_f1,
                    'degradation': clean_f1 - f1_mean,
                })
                log(f'    rate={rate:.1f} {mode:<11}  F1={f1_mean:.4f} '
                    f'deg={clean_f1-f1_mean:+.4f}  ({_fmt_t(time.time()-t_rate)})')

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f'  -- L1 {model_name} done in {_fmt_t(time.time()-t_method)} --')

    log(f'\n  == L1 total: {_fmt_t(time.time()-t_l1)} ==')
    write_csv(os.path.join(h4_dir, 'h4_curves.csv'), rows_l1)
    plot_h4_curves(rows_l1, os.path.join(h4_dir, 'h4_curves.png'), dataset)

    # -- Level 2: time-segment importance ------------------------------------
    log('\n  == L2: time-segment importance (early/middle/late thirds) ==')
    rows_l2 = []
    t_l2 = time.time()
    method_idx = 0
    for model_name, fn_per_seed in embed_fns_per_seed.items():
        if not fn_per_seed:
            continue
        method_idx += 1
        t_method = time.time()
        log(f'\n  -- L2 [{method_idx}/{n_methods}] {model_name} --')

        seed0 = sorted(fn_per_seed.keys())[0]
        embed_fn = fn_per_seed[seed0]
        tr_e, va_e, te_e_clean = clean_embs[model_name][seed0]
        clean_f1 = eval_lr(tr_e, Y_tr, va_e, Y_va, te_e_clean, Y_te)['f1_macro']

        third = T // 3
        segments = {
            'early':  list(range(0, third)),
            'middle': list(range(third, 2 * third)),
            'late':   list(range(2 * third, T)),
        }
        for seg_name, steps in segments.items():
            t_seg = time.time()
            te_e = embed_fn(X_te, dropped_steps=steps)
            res  = eval_lr(tr_e, Y_tr, va_e, Y_va, te_e, Y_te)
            rows_l2.append({
                'dataset': dataset, 'model': model_name, 'segment': seg_name,
                'n_steps_dropped': len(steps),
                'f1_after_drop':   res['f1_macro'],
                'importance':      clean_f1 - res['f1_macro'],
            })
            log(f'    segment={seg_name:<7} ({len(steps)} steps)  '
                f'F1={res["f1_macro"]:.4f}  imp={clean_f1-res["f1_macro"]:+.4f}  '
                f'({_fmt_t(time.time()-t_seg)})')

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f'  -- L2 {model_name} done in {_fmt_t(time.time()-t_method)} --')

    log(f'\n  == L2 total: {_fmt_t(time.time()-t_l2)} ==')
    write_csv(os.path.join(h4_dir, 'h4_segment_importance.csv'), rows_l2)
    plot_segment_importance(rows_l2,
                            os.path.join(h4_dir, 'h4_segment_importance.png'), dataset)

    # -- Level 2c: random-vs-contiguous asymmetry -----------------------------
    log('\n  == L2c: random-vs-contiguous asymmetry ==')
    rows_l2c = []
    for m in sorted(set(r['model'] for r in rows_l1)):
        sub = [r for r in rows_l1 if r['model'] == m]
        for rate in TIME_DROP_RATES:
            if rate == 0:
                continue
            asym = degradation_asymmetry(sub, rate=rate)
            rows_l2c.append({'dataset': dataset, 'model': m,
                             'drop_rate':   rate,
                             'asymmetry_random_minus_contig': asym})
    write_csv(os.path.join(h4_dir, 'h4_drop_asymmetry.csv'), rows_l2c)
    log(f'    saved h4_drop_asymmetry.csv  ({len(rows_l2c)} rows)')

    # -- MiniRocket inclusion (per thesis §3.4 prediction) --------------------
    if 'MiniRocket' in embed_fns_per_seed:
        log('  MiniRocket: included in H4 corruption sweep (zero-fill convention).')

    # -- Level 3: discussion --------------------------------------------------
    write_h4_discussion(rows_l1, rows_l2, dataset,
                        os.path.join(h4_dir, 'H4_discussion.md'))


# ============================================================
# PLOTS & DISCUSSION  (unchanged from original)
# ============================================================

def plot_h4_curves(rows, out_path, dataset):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, mode in zip(axes, ['random', 'contiguous']):
        for m in sorted(set(r['model'] for r in rows)):
            sub = sorted([r for r in rows if r['model'] == m and r['mode'] == mode],
                         key=lambda r: r['drop_rate'])
            xs = [r['drop_rate'] for r in sub]
            ys = [r['f1_mean']   for r in sub]
            es = [r['f1_std']    for r in sub]
            ax.errorbar(xs, ys, yerr=es, marker='s', label=m,
                        color=METHOD_COLORS.get(m, 'gray'), capsize=3, lw=1.5)
        ax.set_xlabel('Time-drop rate')
        ax.set_title(f'H4 -- {mode} drop')
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel('Test LR F1-macro')
    axes[0].legend(loc='lower left', fontsize=8)
    fig.suptitle(f'{dataset} -- Temporal corruption robustness', y=1.02)
    fig.savefig(out_path); plt.close(fig)
    log(f'    saved {out_path}')


def plot_segment_importance(rows, out_path, dataset):
    methods = sorted(set(r['model'] for r in rows))
    segs    = ['early', 'middle', 'late']
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / len(methods)
    xs = np.arange(len(segs))
    for i, m in enumerate(methods):
        ys = [next((r['importance'] for r in rows
                    if r['model'] == m and r['segment'] == s), 0) for s in segs]
        ax.bar(xs + i * width, ys, width=width,
               color=METHOD_COLORS.get(m, 'gray'), label=m,
               edgecolor='k', linewidth=0.5)
    ax.set_xticks(xs + (len(methods) - 1) * width / 2)
    ax.set_xticklabels(segs)
    ax.set_ylabel('F1 drop when segment masked')
    ax.set_title(f'H4 L2: time-segment importance ({dataset})')
    ax.axhline(0, color='k', lw=0.5)
    ax.grid(True, axis='y', alpha=0.3)
    ax.legend(fontsize=8, loc='upper left')
    fig.savefig(out_path); plt.close(fig)
    log(f'    saved {out_path}')


def write_h4_discussion(rows_l1, rows_l2, dataset, path):
    lines = [f'# H4 -- Temporal corruption robustness ({dataset})\n']
    lines.append('## Level 1 -- Does it happen?\n')
    methods = sorted(set(r['model'] for r in rows_l1))
    lines.append('| Method | F1 clean | F1 @50% (random) | Degradation |')
    lines.append('|---|---|---|---|')
    for m in methods:
        deg50 = next((r for r in rows_l1
                      if r['model'] == m and r['mode'] == 'random' and r['drop_rate'] == 0.5),
                     None)
        if deg50 is None:
            continue
        lines.append(f'| {m} | {deg50["f1_clean"]:.4f} | '
                     f'{deg50["f1_mean"]:.4f} ± {deg50["f1_std"]:.4f} | '
                     f'{deg50["degradation"]:.4f} |')
    lines.append('\n## Level 2 -- How does it happen?\n')
    lines.append('Time-segment importance reveals *where* in the sequence each '
                 'method extracts its signal. A method that depends primarily on '
                 'the early segment is fragile to early-segment corruption; a '
                 'method that depends uniformly across the sequence is robust. '
                 'See `h4_segment_importance.png`.\n')
    lines.append('## Level 3 -- Why does it happen?\n')
    lines.append('Temporal models with learned timestep mask tokens (TemporalOnly, '
                 'SpecTemp-5A, JointCNN) degrade gracefully under random time-drop '
                 'because the corruption pattern is in-distribution from training. '
                 'SpectralOnly applies mean-pooling over time at extraction, with '
                 'no learned time mask token -- under random missingness it absorbs '
                 'the corruption as long as the missing fraction is small, but '
                 'contiguous corruption removes a coherent block of evidence.\n')
    lines.append('TS2Vec is intermediate: its hierarchical contrastive objective '
                 'gives some implicit invariance to local temporal noise, but it '
                 'has no mechanism to identify "this timestep is missing" -- it '
                 'simply processes zero-valued inputs as if they were real, which '
                 'biases its full-series pooling.\n')
    Path(path).write_text('\n'.join(lines))
    log(f'    saved {path}')


def main():
    parser = common_argparser('H4: temporal corruption robustness')
    args = parser.parse_args()

    device = get_device(args.device)
    log('=' * 70)
    log(f'H4 ANALYSIS  device={device}  datasets={args.datasets}  seeds={args.seeds}')
    log('=' * 70)
    ensure_dir(args.output_root)

    t0 = time.time()
    for dataset in args.datasets:
        try:
            log(f'\n>>> Preparing {dataset} ...')
            t_prep = time.time()
            (out_dir, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B, n_classes,
             models_per_seed, embed_fns_per_seed, clean_embs) = \
                prepare_dataset_and_models(dataset, args.results_root, args.output_root,
                                           args.seeds, device,
                                           minirocket_root=args.minirocket_root)
            log(f'>>> {dataset} prepared in {_fmt_t(time.time()-t_prep)}  '
                f'(T={T}, B={B}, n_classes={n_classes})')
            run_h4(dataset, embed_fns_per_seed,
                   X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, clean_embs, out_dir)
            free_models(models_per_seed)
        except Exception as e:
            log(f'\n[ERROR] {dataset}: {e}')
            import traceback; traceback.print_exc()

    log(f'\nH4 complete. Elapsed: {_fmt_t(time.time()-t0)}')


if __name__ == '__main__':
    main()
