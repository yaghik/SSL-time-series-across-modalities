#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
H1 -- Missing-band corruption robustness.

Tests whether band-aware SSL methods stay more accurate than band-blind
methods when input channels (bands) are dropped at evaluation time. Produces
the headline degradation sweep, per-band importance diagnostics, and a
mechanism discussion. Probing uses single-threaded logistic regression with
max_iter=1000 for stable convergence on the cluster.
"""

import os
import time
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr

from thesis_utils import (
    BAND_DROP_RATES, N_CORRUPTION_SEEDS, METHOD_COLORS,
    sample_band_drop, eval_lr,
    prepare_dataset_and_models, free_models, get_device,
    common_argparser, log, ensure_dir, write_csv,
    plot_method_agreement_heatmap,
    degradation_asymmetry,
)
import matplotlib.pyplot as plt


def _fmt_t(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f'{h}h{m:02d}m{s:02d}s' if h else f'{m}m{s:02d}s'


def importance_entropy(imp: np.ndarray) -> float:
    """
    Normalized Shannon entropy of an importance vector. Returns a value in
    [0, 1] where 1 = perfectly uniform (every band equally important) and
    0 = single-band concentration (one band carries everything).

    Used in H1 L2d to quantify how spread-out each method's per-band
    importance is.
    """
    p = np.abs(imp).astype(float)
    p = np.where(p < 1e-12, 0.0, p)
    s = p.sum()
    if s <= 0 or len(p) <= 1:
        return float('nan')
    p = p / s
    p_nz = p[p > 0]
    H = -np.sum(p_nz * np.log(p_nz))
    H_max = np.log(len(p))
    return float(H / H_max) if H_max > 0 else float('nan')


# ============================================================
# RUNNER
# ============================================================

def run_h1(dataset, embed_fns_per_seed, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B,
           clean_embs, out_dir):
    log('\n' + '-' * 70)
    log(f'H1 Missing-band robustness | {dataset}')
    log('-' * 70)

    h1_dir = os.path.join(out_dir, 'h1')
    ensure_dir(h1_dir)

    n_methods = len([m for m, fns in embed_fns_per_seed.items() if fns])
    log(f'  Methods to evaluate: {n_methods}  '
        f'({list(m for m, fns in embed_fns_per_seed.items() if fns)})')
    log(f'  Drop rates: {BAND_DROP_RATES}  Corruption seeds: {N_CORRUPTION_SEEDS}')

    # -- Level 1: F1 vs band-drop rate (random + contiguous) -----------------
    log('\n  == L1: rate sweep ==')
    rows_l1 = []
    t_l1_start = time.time()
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

        for r_idx, rate in enumerate(BAND_DROP_RATES):
            for mode in ['random', 'contiguous']:
                t_rate = time.time()
                f1s = []
                for cs in range(N_CORRUPTION_SEEDS):
                    bands = sample_band_drop(B, rate, seed=1000 + cs * 7, mode=mode)
                    if rate == 0:
                        te_e = te_e_clean
                    else:
                        te_e = embed_fn(X_te, dropped_bands=bands)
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

        log(f'  -- L1 {model_name} done in {_fmt_t(time.time()-t_method)} --')

    log(f'\n  == L1 total: {_fmt_t(time.time()-t_l1_start)} ==')
    write_csv(os.path.join(h1_dir, 'h1_curves.csv'), rows_l1)
    plot_h1_curves(rows_l1, os.path.join(h1_dir, 'h1_curves.png'), dataset)

    # -- Level 2a: per-band importance ----------------------------------------
    log(f'\n  == L2a: per-band importance (B={B} bands × {n_methods} methods) ==')
    log(f'      Total LR fits: {B * n_methods * 5} (5 LR fits per cell)')
    rows_l2a = []
    t_l2a_start = time.time()
    method_idx = 0
    for model_name, fn_per_seed in embed_fns_per_seed.items():
        if not fn_per_seed:
            continue
        method_idx += 1
        t_method = time.time()
        log(f'\n  -- L2a [{method_idx}/{n_methods}] {model_name} --')

        seed0 = sorted(fn_per_seed.keys())[0]
        embed_fn = fn_per_seed[seed0]
        tr_e, va_e, te_e_clean = clean_embs[model_name][seed0]
        clean_f1 = eval_lr(tr_e, Y_tr, va_e, Y_va, te_e_clean, Y_te)['f1_macro']

        for b in range(B):
            t_band = time.time()
            te_e = embed_fn(X_te, dropped_bands=[b])
            res  = eval_lr(tr_e, Y_tr, va_e, Y_va, te_e, Y_te)
            rows_l2a.append({
                'dataset': dataset, 'model': model_name, 'band_index': b,
                'f1_drop_one': res['f1_macro'],
                'importance':  clean_f1 - res['f1_macro'],
            })
            elapsed = time.time() - t_method
            est_remaining = elapsed / (b + 1) * (B - b - 1)
            log(f'    band {b+1:>3}/{B}  F1={res["f1_macro"]:.4f} '
                f'imp={clean_f1-res["f1_macro"]:+.4f}  '
                f'({_fmt_t(time.time()-t_band)} this; ETA {_fmt_t(est_remaining)})')

        log(f'  -- L2a {model_name} done in {_fmt_t(time.time()-t_method)} --')

    log(f'\n  == L2a total: {_fmt_t(time.time()-t_l2a_start)} ==')
    write_csv(os.path.join(h1_dir, 'h1_band_importance.csv'), rows_l2a)
    plot_band_importance_heatmap(rows_l2a, B,
                                 os.path.join(h1_dir, 'h1_band_importance.png'),
                                 dataset)

    # -- Level 2b: method-method agreement on band importance ----------------
    log('\n  == L2b: method-agreement matrix ==')
    methods = sorted(set(r['model'] for r in rows_l2a))
    agree_mat = np.zeros((len(methods), len(methods)))
    for i, m1 in enumerate(methods):
        v1 = np.array([r['importance'] for r in rows_l2a
                       if r['model'] == m1 and r['band_index'] is not None])
        for j, m2 in enumerate(methods):
            v2 = np.array([r['importance'] for r in rows_l2a
                           if r['model'] == m2 and r['band_index'] is not None])
            if i == j:
                agree_mat[i, j] = 1.0
            elif len(v1) >= 3 and len(v2) >= 3:
                rho, _ = spearmanr(v1, v2)
                agree_mat[i, j] = float(rho) if not np.isnan(rho) else 0.0
    plot_method_agreement_heatmap(methods, agree_mat,
                                  os.path.join(h1_dir, 'h1_method_agreement.png'),
                                  dataset,
                                  title='H1 L2b: Band-importance agreement (Spearman ρ)')
    np.savetxt(os.path.join(h1_dir, 'h1_method_agreement.csv'),
               agree_mat, delimiter=',', header=','.join(methods), comments='')
    log(f'    saved h1_method_agreement.csv/png')

    # -- Level 2d: importance entropy vs degradation -------------------------
    log('\n  == L2d: importance-entropy vs degradation ==')
    rows_l2d = []
    for m in sorted(set(r['model'] for r in rows_l2a)):
        imp = np.array([r['importance'] for r in rows_l2a if r['model'] == m])
        ent = importance_entropy(imp)
        deg50 = next((r['degradation'] for r in rows_l1
                      if r['model'] == m and r['mode'] == 'random'
                      and abs(r['drop_rate'] - 0.5) < 1e-9), None)
        if deg50 is not None:
            rows_l2d.append({'dataset': dataset, 'model': m,
                             'importance_entropy_norm': ent,
                             'f1_degradation_50pct': deg50})
            log(f'    {m:<14}  entropy={ent:.4f}  deg@50%={deg50:+.4f}')
    write_csv(os.path.join(h1_dir, 'h1_entropy_vs_degradation.csv'), rows_l2d)
    plot_entropy_vs_degradation(rows_l2d,
                                os.path.join(h1_dir, 'h1_entropy_vs_degradation.png'),
                                dataset)

    # -- Level 2e: random-vs-contiguous asymmetry ----------------------------
    log('\n  == L2e: random-vs-contiguous asymmetry ==')
    rows_l2e = []
    for m in sorted(set(r['model'] for r in rows_l1)):
        sub = [r for r in rows_l1 if r['model'] == m]
        for rate in BAND_DROP_RATES:
            if rate == 0:
                continue
            asym = degradation_asymmetry(sub, rate=rate)
            rows_l2e.append({'dataset': dataset, 'model': m,
                             'drop_rate': rate,
                             'asymmetry_random_minus_contig': asym})
    write_csv(os.path.join(h1_dir, 'h1_drop_asymmetry.csv'), rows_l2e)
    log(f'    saved h1_drop_asymmetry.csv  ({len(rows_l2e)} rows)')

    # -- Level 3: discussion --------------------------------------------------
    write_h1_discussion(rows_l1, rows_l2a, dataset,
                        os.path.join(h1_dir, 'H1_discussion.md'))


# ============================================================
# PLOTS & DISCUSSION  (unchanged from original)
# ============================================================

def plot_h1_curves(rows, out_path, dataset):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, mode in zip(axes, ['random', 'contiguous']):
        for m in sorted(set(r['model'] for r in rows)):
            sub = sorted([r for r in rows if r['model'] == m and r['mode'] == mode],
                         key=lambda r: r['drop_rate'])
            xs = [r['drop_rate'] for r in sub]
            ys = [r['f1_mean']   for r in sub]
            es = [r['f1_std']    for r in sub]
            ax.errorbar(xs, ys, yerr=es, marker='o', label=m,
                        color=METHOD_COLORS.get(m, 'gray'), capsize=3, lw=1.5)
        ax.set_xlabel('Band drop rate')
        ax.set_title(f'H1 -- {mode} drop')
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel('Test LR F1-macro')
    axes[0].legend(loc='lower left', fontsize=8)
    fig.suptitle(f'{dataset} -- Missing-band robustness', y=1.02)
    fig.savefig(out_path); plt.close(fig)
    log(f'    saved {out_path}')


def plot_band_importance_heatmap(rows, B, out_path, dataset):
    methods = sorted(set(r['model'] for r in rows))
    M = np.zeros((len(methods), B))
    for i, m in enumerate(methods):
        for r in rows:
            if r['model'] == m and r['band_index'] is not None:
                M[i, r['band_index']] = r['importance']
    fig, ax = plt.subplots(figsize=(min(20, 0.6 * B + 2), 0.5 * len(methods) + 2))
    vmax = max(0.5, float(np.nanmax(np.abs(M))))
    im = ax.imshow(M, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
    ax.set_xticks(range(B))
    ax.set_xticklabels(range(B), fontsize=7)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_xlabel('Band index')
    ax.set_title(f'H1 L2a: per-band importance ({dataset})')
    plt.colorbar(im, ax=ax, label='F1 drop when band masked')
    fig.savefig(out_path); plt.close(fig)
    log(f'    saved {out_path}')


def plot_entropy_vs_degradation(rows, out_path, dataset):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in rows:
        c = METHOD_COLORS.get(r['model'], 'gray')
        ax.scatter(r['importance_entropy_norm'], r['f1_degradation_50pct'],
                   s=180, color=c, edgecolors='k')
        ax.annotate(r['model'],
                    (r['importance_entropy_norm'], r['f1_degradation_50pct']),
                    xytext=(5, 5), textcoords='offset points', fontsize=9)
    ax.set_xlabel('Importance entropy (normalized)')
    ax.set_ylabel('F1 degradation @ 50% band drop')
    ax.set_title(f'H1 L2d: Distributed importance ↔ robustness\n({dataset})')
    ax.grid(True, alpha=0.3)
    fig.savefig(out_path); plt.close(fig)
    log(f'    saved {out_path}')


def write_h1_discussion(rows_l1, rows_l2a, dataset, path):
    lines = [f'# H1 -- Missing-band robustness ({dataset})\n']
    lines.append('## Level 1 -- Does it happen?\n')
    methods = sorted(set(r['model'] for r in rows_l1))
    lines.append('| Method | F1 clean | F1 @50% (random) | Degradation |')
    lines.append('|---|---|---|---|')
    for m in methods:
        deg50 = next((r for r in rows_l1
                      if r['model'] == m and r['mode'] == 'random'
                      and abs(r['drop_rate'] - 0.5) < 1e-9),
                     None)
        if deg50 is None:
            continue
        lines.append(f'| {m} | {deg50["f1_clean"]:.4f} | '
                     f'{deg50["f1_mean"]:.4f} ± {deg50["f1_std"]:.4f} | '
                     f'{deg50["degradation"]:.4f} |')
    lines.append('\n## Level 2 -- How does it happen?\n')
    lines.append('Per-band importance (`h1_band_importance.png`) shows which '
                 'channels each method depends on. Methods with concentrated '
                 'importance (one or two bands carrying most of the F1 budget) '
                 'are fragile to losing those specific bands.\n')
    lines.append('## Level 3 -- Why does it happen?\n')
    lines.append('Three mechanisms can produce missing-band robustness: '
                 '(A) training-time mask exposure, (B) architectural inductive '
                 'bias on the band axis, (C) data-side redundancy. The L2 '
                 'evidence helps disambiguate these.\n')
    Path(path).write_text('\n'.join(lines))
    log(f'    saved {path}')


def main():
    parser = common_argparser('H1: missing-band corruption robustness')
    args = parser.parse_args()

    device = get_device(args.device)
    log('=' * 70)
    log(f'H1 ANALYSIS  device={device}  datasets={args.datasets}  seeds={args.seeds}')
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
            run_h1(dataset, embed_fns_per_seed,
                   X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B, clean_embs, out_dir)
            free_models(models_per_seed)
        except Exception as e:
            log(f'\n[ERROR] {dataset}: {e}')
            import traceback; traceback.print_exc()

    log(f'\nH1 complete. Elapsed: {_fmt_t(time.time()-t0)}')


if __name__ == '__main__':
    main()