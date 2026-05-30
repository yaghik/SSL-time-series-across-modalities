#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
H5 -- Modality-dependent behaviour (cross-modality).

Aggregates the per-dataset H3 results into a method x dataset performance
matrix, then measures whether method rankings agree more strongly within a
modality than across modalities (Spearman rank correlation). Produces the
correlation heatmap, per-modality radar plots, and a practitioner-guidance
table. CPU-only.

Usage
-----
    python -u h5.py
    python -u h5.py --datasets crowdsourced stew opportunity pamap2 tiselac timesen2crop
"""

import os
import csv
import time
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
import argparse

from thesis_utils import (
    DATASET_CONFIGS, METHOD_COLORS, MODALITY_ORDER,
    log, ensure_dir, write_csv,
)
import matplotlib.pyplot as plt


# ============================================================
# RUNNER
# ============================================================

def run_h5(datasets, output_root):
    log('\n' + '=' * 70)
    log('H5 Cross-modality Modality Hypothesis')
    log('=' * 70)

    cross_dir = os.path.join(output_root, 'cross_modality')
    ensure_dir(cross_dir)

    # -- Load h3_geometry.csv for each dataset --------------------------------
    all_h3_rows = []
    for ds in datasets:
        csv_path = os.path.join(output_root, ds, 'h3', 'h3_geometry.csv')
        if not os.path.exists(csv_path):
            log(f'  [skip] {ds}: missing {csv_path} -- run h3.py for it first.')
            continue
        with open(csv_path) as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                all_h3_rows.append({
                    'dataset':      row['dataset'],
                    'model':        row['model'],
                    'seed':         int(row.get('seed', 0)),
                    'lr_f1_macro':  float(row['lr_f1_macro']),
                    'knn_f1_macro': float(row['knn_f1_macro']),
                })
        log(f'  loaded {ds}: {sum(1 for r in all_h3_rows if r["dataset"] == ds)} rows')

    if not all_h3_rows:
        log('  [error] No H3 results found. Run h3.py first.')
        return

    # -- Build (method × dataset) F1 matrix, averaged over seeds --------------
    datasets_present = sorted(set(r['dataset'] for r in all_h3_rows),
                              key=lambda d: (MODALITY_ORDER.index(
                                  DATASET_CONFIGS[d]['modality']), d))
    methods          = sorted(set(r['model'] for r in all_h3_rows))
    F = np.full((len(methods), len(datasets_present)), np.nan)
    for m_i, m in enumerate(methods):
        for d_j, d in enumerate(datasets_present):
            sub = [r['lr_f1_macro'] for r in all_h3_rows
                   if r['model'] == m and r['dataset'] == d]
            if sub:
                F[m_i, d_j] = float(np.mean(sub))

    # Save F1 matrix
    rows_f1 = []
    for m_i, m in enumerate(methods):
        row = {'method': m}
        for d_j, d in enumerate(datasets_present):
            row[d] = F[m_i, d_j]
        rows_f1.append(row)
    write_csv(os.path.join(cross_dir, 'h5_f1_matrix.csv'), rows_f1,
              header=['method'] + list(datasets_present))

    # -- Level 2a: Spearman rank correlation between every pair of datasets ---
    rho = np.zeros((len(datasets_present), len(datasets_present)))
    for i in range(len(datasets_present)):
        for j in range(len(datasets_present)):
            if i == j:
                rho[i, j] = 1.0
            else:
                vi = F[:, i]; vj = F[:, j]
                m  = ~(np.isnan(vi) | np.isnan(vj))
                if m.sum() >= 3:
                    r_, _ = spearmanr(vi[m], vj[m])
                    rho[i, j] = float(r_) if not np.isnan(r_) else 0.0
    np.savetxt(os.path.join(cross_dir, 'h5_rank_correlation.csv'),
               rho, delimiter=',', header=','.join(datasets_present), comments='')

    plot_rank_correlation(datasets_present, rho,
                          os.path.join(cross_dir, 'h5_rank_correlation.png'))

    # -- Level 2b: pairwise correlation summary (within vs across modality) ---
    rows_l2 = []
    for i in range(len(datasets_present)):
        for j in range(i + 1, len(datasets_present)):
            mi = DATASET_CONFIGS[datasets_present[i]]['modality']
            mj = DATASET_CONFIGS[datasets_present[j]]['modality']
            rows_l2.append({
                'dataset_i':  datasets_present[i],
                'dataset_j':  datasets_present[j],
                'modality_i': mi,
                'modality_j': mj,
                'same_modality':     mi == mj,
                'rank_correlation':  rho[i, j],
            })
    write_csv(os.path.join(cross_dir, 'h5_pairwise_correlation.csv'), rows_l2)

    within = [r['rank_correlation'] for r in rows_l2 if r['same_modality']]
    across = [r['rank_correlation'] for r in rows_l2 if not r['same_modality']]
    summary = {
        'within_modality_mean':  float(np.mean(within)) if within else float('nan'),
        'within_modality_std':   float(np.std(within))  if within else float('nan'),
        'across_modality_mean':  float(np.mean(across)) if across else float('nan'),
        'across_modality_std':   float(np.std(across))  if across else float('nan'),
        'n_within_pairs':        len(within),
        'n_across_pairs':        len(across),
    }
    summary['gap_supports_h5'] = bool(
        summary['within_modality_mean'] > summary['across_modality_mean']
    )
    write_csv(os.path.join(cross_dir, 'h5_summary.csv'), [summary])

    # -- Level 2c: radar plots per modality -----------------------------------
    plot_method_radar_per_modality(F, methods, datasets_present,
                                   os.path.join(cross_dir, 'h5_radar.png'))

    # -- Level 3: discussion + practitioner table -----------------------------
    write_h5_discussion(F, methods, datasets_present, summary,
                        os.path.join(cross_dir, 'H5_discussion.md'))


# ============================================================
# PLOTS & DISCUSSION
# ============================================================

def plot_rank_correlation(datasets, rho, out_path):
    n = len(datasets)
    fig, ax = plt.subplots(figsize=(0.8 * n + 2, 0.8 * n + 2))
    im = ax.imshow(rho, cmap='RdBu_r', vmin=-1, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f'{rho[i,j]:.2f}', ha='center', va='center', fontsize=8,
                    color='black' if abs(rho[i,j]) < 0.5 else 'white')
    ax.set_xticks(range(n)); ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.set_yticks(range(n)); ax.set_yticklabels(datasets)
    # modality block boundaries
    seen = []
    for i, d in enumerate(datasets):
        m = DATASET_CONFIGS[d]['modality']
        if m not in seen:
            ax.axhline(i - 0.5, color='black', lw=1.5)
            ax.axvline(i - 0.5, color='black', lw=1.5)
            seen.append(m)
    ax.set_title('H5 L2a: Method-ranking Spearman ρ\n'
                 '(within-modality blocks expected to be redder)')
    plt.colorbar(im, ax=ax)
    fig.savefig(out_path); plt.close(fig)
    log(f'    saved {out_path}')


def plot_method_radar_per_modality(F, methods, datasets, out_path):
    modalities = sorted(set(DATASET_CONFIGS[d]['modality'] for d in datasets),
                        key=MODALITY_ORDER.index)
    fig, axes = plt.subplots(1, len(modalities),
                             figsize=(5 * len(modalities), 4.5),
                             subplot_kw={'projection': 'polar'})
    if len(modalities) == 1:
        axes = [axes]
    for ax, mod in zip(axes, modalities):
        ds_mod = [d for d in datasets if DATASET_CONFIGS[d]['modality'] == mod]
        ds_idx = [datasets.index(d) for d in ds_mod]
        n_axes = len(ds_mod)
        if n_axes == 0:
            continue
        if n_axes == 1:
            # radar with 1 axis -- just show as bar instead
            ax.set_visible(False)
            continue
        angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False).tolist()
        angles += angles[:1]
        for mi, m in enumerate(methods):
            vals = [F[mi, j] for j in ds_idx]
            if any(np.isnan(vals)):
                continue
            vals_loop = vals + vals[:1]
            ax.plot(angles, vals_loop, 'o-', label=m,
                    color=METHOD_COLORS.get(m, 'gray'), lw=1.2, markersize=4)
            ax.fill(angles, vals_loop, alpha=0.08, color=METHOD_COLORS.get(m, 'gray'))
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(ds_mod, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(mod.upper(), pad=20)
    axes[-1].legend(loc='upper right', bbox_to_anchor=(1.6, 1.0), fontsize=8)
    fig.suptitle('H5 L2c: Method profile per modality (LR F1-macro)', y=1.02)
    fig.savefig(out_path); plt.close(fig)
    log(f'    saved {out_path}')


def write_h5_discussion(F, methods, datasets, summary, path):
    lines = ['# H5 -- The Modality Hypothesis (cross-modality)\n']
    lines.append('## Level 1 -- Method × dataset F1 table\n')
    lines.append('| Method | ' + ' | '.join(datasets) + ' |')
    lines.append('|---' * (len(datasets) + 1) + '|')
    for i, m in enumerate(methods):
        cells = [m] + [f'{F[i,j]:.4f}' if not np.isnan(F[i,j]) else 'N/A'
                       for j in range(len(datasets))]
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.append('')
    lines.append('## Level 2 -- Within-modality vs across-modality consistency\n')
    lines.append(f'- **Within-modality** rank correlation (n={summary["n_within_pairs"]} pairs): '
                 f'{summary["within_modality_mean"]:.3f} ± {summary["within_modality_std"]:.3f}')
    lines.append(f'- **Across-modality** rank correlation (n={summary["n_across_pairs"]} pairs): '
                 f'{summary["across_modality_mean"]:.3f} ± {summary["across_modality_std"]:.3f}')
    if summary['gap_supports_h5']:
        lines.append('\n**The Modality Hypothesis is supported.** Method rankings '
                     'are more consistent within a modality than across modalities, '
                     'indicating that the optimal SSL strategy depends on '
                     'modality-level structure.\n')
    else:
        lines.append('\n**The Modality Hypothesis is not clearly supported by '
                     'the rank-correlation gap.** Method rankings are similar '
                     'across modalities -- possibly indicating universal SSL '
                     'preferences or insufficient modality diversity.\n')
    lines.append('## Level 3 -- Practitioner guidance\n')
    lines.append('Best method per modality (averaged over datasets in that modality):\n')
    lines.append('| Modality | Best method | Avg F1-macro |')
    lines.append('|---|---|---|')
    for mod in MODALITY_ORDER:
        ds_idx = [j for j, d in enumerate(datasets)
                  if DATASET_CONFIGS[d]['modality'] == mod]
        if not ds_idx:
            continue
        avg = np.nanmean(F[:, ds_idx], axis=1)
        if np.all(np.isnan(avg)):
            continue
        best_i = int(np.nanargmax(avg))
        lines.append(f'| {mod.upper()} | {methods[best_i]} | {avg[best_i]:.4f} |')
    lines.append('')
    lines.append('**Why these patterns emerge.** Modalities differ along three '
                 'axes that interact with SSL inductive biases: (a) sequence '
                 'length T, (b) channel count B, and (c) the structure of '
                 'redundancy between channels. EEG has medium T with '
                 'spatially-correlated channels; HAR has short T with high '
                 'channel count; satellite has variable T with relatively '
                 'few but informative bands. The method × modality table reveals '
                 'how these axes shape which inductive bias pays off.\n')
    Path(path).write_text('\n'.join(lines))
    log(f'    saved {path}')


def main():
    parser = argparse.ArgumentParser(description='H5: cross-modality aggregation')
    parser.add_argument('--datasets', nargs='+',
                        default=list(DATASET_CONFIGS.keys()),
                        choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument('--output_root', default='thesis_results')
    args = parser.parse_args()

    log('=' * 70)
    log(f'H5 ANALYSIS  datasets={args.datasets}')
    log('=' * 70)
    ensure_dir(args.output_root)

    t0 = time.time()
    run_h5(args.datasets, args.output_root)
    log(f'\nH5 complete. Elapsed: {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
