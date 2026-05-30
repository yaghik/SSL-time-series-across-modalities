#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
H2 -- Low-label efficiency.

Measures how much labelled data each method needs to reach strong downstream
performance. Trains logistic-regression probes on frozen embeddings at label
fractions from 1% to 100% and reports the low-label efficiency ratio
(F1 @ 1% / F1 @ 100%) and the 1-10% slope.
"""

import os
import time
import numpy as np
from pathlib import Path

from thesis_utils import (
    LABEL_FRACS, LABEL_REPEATS, METHOD_COLORS, SPLIT_SEED,
    eval_lr,
    prepare_dataset_and_models, free_models, get_device,
    common_argparser, log, ensure_dir, write_csv,
    labels_to_reach_ceiling,
)
import matplotlib.pyplot as plt


def _fmt_t(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f'{h}h{m:02d}m{s:02d}s' if h else f'{m}m{s:02d}s'


# ============================================================
# RUNNER
# ============================================================

def run_h2(dataset, Y_tr, Y_va, Y_te, clean_embs, out_dir):
    log('\n' + '-' * 70)
    log(f'H2 Low-label efficiency | {dataset}')
    log('-' * 70)

    h2_dir = os.path.join(out_dir, 'h2')
    ensure_dir(h2_dir)

    n_methods = len(clean_embs)
    n_seeds_total = sum(len(d) for d in clean_embs.values())
    total_cells = n_seeds_total * len(LABEL_FRACS)
    log(f'  Methods: {n_methods}  ({list(clean_embs.keys())})')
    log(f'  Label fractions: {LABEL_FRACS}  Repeats: {LABEL_REPEATS}')
    log(f'  Total (method, seed, fraction) cells: {total_cells}')
    log(f'  Total LR-fit calls: {total_cells * LABEL_REPEATS}  '
        f'(each = 5 internal LR fits = {total_cells * LABEL_REPEATS * 5} total fits)')

    # -- Level 1: full label-efficiency curve ---------------------------------
    log('\n  == L1: label-fraction sweep ==')
    rows = []
    t_l1 = time.time()
    cells_done = 0

    for method_idx, model_name in enumerate(clean_embs, 1):
        t_method = time.time()
        log(f'\n  -- L1 [{method_idx}/{n_methods}] {model_name} --')

        seeds = sorted(clean_embs[model_name].keys())
        for seed in seeds:
            tr_e, va_e, te_e = clean_embs[model_name][seed]
            log(f'    seed={seed}  tr={tr_e.shape}  te={te_e.shape}')

            for frac in LABEL_FRACS:
                t_frac = time.time()
                rng_master = np.random.default_rng(SPLIT_SEED + seed)
                f1s, accs = [], []
                for rep in range(LABEL_REPEATS):
                    rng = np.random.default_rng(int(rng_master.integers(0, 10**8)) + rep)
                    sel = []
                    for cls in np.unique(Y_tr):
                        idx = np.where(Y_tr == cls)[0]
                        n_cls = max(1, int(round(len(idx) * frac)))
                        sel.extend(rng.choice(idx, size=n_cls, replace=False).tolist())
                    sel = np.array(sel)
                    res = eval_lr(tr_e[sel], Y_tr[sel], va_e, Y_va, te_e, Y_te)
                    f1s.append(res['f1_macro'])
                    accs.append(res['acc'])

                f1_mean = float(np.mean(f1s))
                rows.append({
                    'dataset': dataset, 'model': model_name, 'seed': seed,
                    'label_fraction': frac, 'label_percent': frac * 100,
                    'repeats': LABEL_REPEATS,
                    'f1_macro_mean': f1_mean,
                    'f1_macro_std':  float(np.std(f1s)),
                    'acc_mean':      float(np.mean(accs)),
                })
                cells_done += 1
                elapsed = time.time() - t_l1
                eta = elapsed / cells_done * (total_cells - cells_done)
                log(f'    frac={frac:<5} (n_subsample≈{len(sel)})  '
                    f'F1={f1_mean:.4f}±{np.std(f1s):.4f}  '
                    f'({_fmt_t(time.time()-t_frac)} this; {cells_done}/{total_cells} '
                    f'cells; ETA {_fmt_t(eta)})')

        log(f'  -- L1 {model_name} done in {_fmt_t(time.time()-t_method)} --')

    log(f'\n  == L1 total: {_fmt_t(time.time()-t_l1)} ==')
    write_csv(os.path.join(h2_dir, 'h2_label_efficiency.csv'), rows)
    plot_h2_curves(rows, os.path.join(h2_dir, 'h2_label_efficiency.png'), dataset)

    # -- Level 2: slope + low-label ratio + labels-to-ceiling -----------------
    log('\n  == L2: slope + ratio + labels-to-ceiling ==')
    rows_slope = []
    for model_name in set(r['model'] for r in rows):
        for seed in set(r['seed'] for r in rows if r['model'] == model_name):
            sub = sorted([r for r in rows if r['model'] == model_name and r['seed'] == seed],
                         key=lambda r: r['label_fraction'])
            f1_at_1   = next((r['f1_macro_mean'] for r in sub if r['label_fraction'] == 0.01), None)
            f1_at_10  = next((r['f1_macro_mean'] for r in sub if r['label_fraction'] == 0.10), None)
            f1_at_100 = next((r['f1_macro_mean'] for r in sub if r['label_fraction'] == 1.00), None)
            if None in (f1_at_1, f1_at_10, f1_at_100):
                continue
            lbl_to_90 = labels_to_reach_ceiling(sub, ceiling_frac=0.90)
            lbl_to_95 = labels_to_reach_ceiling(sub, ceiling_frac=0.95)
            rows_slope.append({
                'dataset': dataset, 'model': model_name, 'seed': seed,
                'low_label_efficiency':  f1_at_1 / max(f1_at_100, 1e-9),
                'slope_1_to_10':         (f1_at_10 - f1_at_1) / 0.09,
                'f1_at_1pct':            f1_at_1,
                'f1_at_10pct':           f1_at_10,
                'f1_at_100pct':          f1_at_100,
                'labels_to_90pct_ceiling': lbl_to_90,
                'labels_to_95pct_ceiling': lbl_to_95,
            })
    write_csv(os.path.join(h2_dir, 'h2_slope.csv'), rows_slope)
    log(f'    saved h2_slope.csv  ({len(rows_slope)} rows)')
    plot_h2_efficiency_ratio(rows_slope,
                             os.path.join(h2_dir, 'h2_efficiency_ratio.png'), dataset)

    # -- Level 3: discussion --------------------------------------------------
    write_h2_discussion(rows, rows_slope, dataset,
                        os.path.join(h2_dir, 'H2_discussion.md'))


# ============================================================
# PLOTS & DISCUSSION  (unchanged from original)
# ============================================================

def plot_h2_curves(rows, out_path, dataset):
    fig, ax = plt.subplots(figsize=(7, 5))
    methods = sorted(set(r['model'] for r in rows))
    for m in methods:
        sub = [r for r in rows if r['model'] == m]
        fracs = sorted(set(r['label_fraction'] for r in sub))
        means = [float(np.mean([r['f1_macro_mean'] for r in sub if r['label_fraction'] == f]))
                 for f in fracs]
        stds  = [float(np.std( [r['f1_macro_mean'] for r in sub if r['label_fraction'] == f]))
                 for f in fracs]
        ax.errorbar(fracs, means, yerr=stds, marker='o',
                    label=m, color=METHOD_COLORS.get(m, 'gray'), capsize=3, lw=1.5)
    ax.set_xscale('log')
    ax.set_xlabel('Label fraction (log scale)')
    ax.set_ylabel('Test LR F1-macro')
    ax.set_title(f'H2 -- Label efficiency ({dataset})')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(loc='lower right', fontsize=8)
    fig.savefig(out_path); plt.close(fig)
    log(f'    saved {out_path}')


def plot_h2_efficiency_ratio(rows_slope, out_path, dataset):
    methods = sorted(set(r['model'] for r in rows_slope))
    fig, ax = plt.subplots(figsize=(7, 4))
    means = [float(np.mean([r['low_label_efficiency'] for r in rows_slope
                            if r['model'] == m])) for m in methods]
    stds  = [float(np.std( [r['low_label_efficiency'] for r in rows_slope
                            if r['model'] == m])) for m in methods]
    bars = ax.bar(methods, means, yerr=stds, capsize=4,
                  color=[METHOD_COLORS.get(m, 'gray') for m in methods],
                  edgecolor='k', linewidth=0.5)
    ax.set_ylabel('F1 @ 1% / F1 @ 100%')
    ax.set_title(f'H2 L2: Low-label efficiency ratio ({dataset})\nhigher = SSL helps more')
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color='k', lw=0.5, ls='--', label='ceiling')
    ax.grid(True, axis='y', alpha=0.3)
    plt.xticks(rotation=20, ha='right')
    fig.savefig(out_path); plt.close(fig)
    log(f'    saved {out_path}')


def write_h2_discussion(rows, rows_slope, dataset, path):
    lines = [f'# H2 -- Label efficiency ({dataset})\n']
    lines.append('## Level 1 -- Does it happen?\n')
    methods = sorted(set(r['model'] for r in rows))
    lines.append('| Method | F1 @1% | F1 @10% | F1 @100% | Low-label ratio |')
    lines.append('|---|---|---|---|---|')
    for m in methods:
        sub = [r for r in rows_slope if r['model'] == m]
        if not sub:
            continue
        f1_1   = float(np.mean([r['f1_at_1pct']   for r in sub]))
        f1_10  = float(np.mean([r['f1_at_10pct']  for r in sub]))
        f1_100 = float(np.mean([r['f1_at_100pct'] for r in sub]))
        ratio  = float(np.mean([r['low_label_efficiency'] for r in sub]))
        lines.append(f'| {m} | {f1_1:.4f} | {f1_10:.4f} | {f1_100:.4f} | {ratio:.3f} |')
    lines.append('')
    lines.append('## Level 2 -- How does it happen?\n')
    lines.append('A method that learns rich representations should hold more F1 '
                 'at very small label fractions (1%, 5%) -- measured by the '
                 '`low-label ratio` (F1 @ 1% / F1 @ 100%). Ratio close to 1 means '
                 'the method already extracts the key signal at 1% labels; ratio '
                 'near 0 means it needs all labels.\n')
    lines.append('The slope from 1% -> 10% gives a complementary view: a steep '
                 'positive slope means each additional label is highly informative; '
                 'a flat slope means representation quality is the bottleneck, '
                 'not label count.\n')
    lines.append('## Level 3 -- Why does it happen?\n')
    lines.append('SSL pretraining is hypothesised to help most when labels are '
                 'scarce, because the encoder has already discovered the signal '
                 'structure without supervision. A non-learned baseline like '
                 'MiniRocket has random kernels with no task-specific structure, '
                 'so it relies on the downstream classifier to find discriminative '
                 'directions in a wide feature space -- which requires more '
                 'labelled data. Where SSL methods plateau early and MiniRocket '
                 'catches up at 100% labels, that crossover point is itself '
                 'informative: it tells the practitioner *when* SSL pretraining '
                 'is worth its compute.\n')
    Path(path).write_text('\n'.join(lines))
    log(f'    saved {path}')


def main():
    parser = common_argparser('H2: low-label efficiency')
    args = parser.parse_args()

    device = get_device(args.device)
    log('=' * 70)
    log(f'H2 ANALYSIS  device={device}  datasets={args.datasets}  seeds={args.seeds}')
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
            run_h2(dataset, Y_tr, Y_va, Y_te, clean_embs, out_dir)
            free_models(models_per_seed)
        except Exception as e:
            log(f'\n[ERROR] {dataset}: {e}')
            import traceback; traceback.print_exc()

    log(f'\nH2 complete. Elapsed: {_fmt_t(time.time()-t0)}')


if __name__ == '__main__':
    main()
