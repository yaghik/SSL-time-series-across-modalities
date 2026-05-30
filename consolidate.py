#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
consolidate.py
----------------------------------------------------------------------
Final aggregation step. Reads every per-dataset h*.csv produced by h1..h5
and produces consolidated master tables. CPU-only.

Inputs
------
    thesis_results/{dataset}/h1/h1_curves.csv
    thesis_results/{dataset}/h1/h1_band_importance.csv
    thesis_results/{dataset}/h1/h1_drop_asymmetry.csv
    thesis_results/{dataset}/h2/h2_label_efficiency.csv
    thesis_results/{dataset}/h2/h2_slope.csv
    thesis_results/{dataset}/h3/h3_geometry.csv
    thesis_results/{dataset}/h3/h3_per_class_accuracy.csv
    thesis_results/{dataset}/h4/h4_curves.csv
    thesis_results/{dataset}/h4/h4_segment_importance.csv
    thesis_results/{dataset}/h4/h4_drop_asymmetry.csv
    thesis_results/cross_modality/h5_f1_matrix.csv

Outputs
-------
    thesis_results/consolidated/
      --- all_h1_curves.csv             (concatenation across datasets)
      --- all_h1_band_importance.csv
      --- all_h1_asymmetry.csv
      --- all_h2_label_efficiency.csv
      --- all_h2_slope.csv
      --- all_h3_geometry.csv
      --- all_h3_per_class_accuracy.csv
      --- all_h4_curves.csv
      --- all_h4_segment_importance.csv
      --- all_h4_asymmetry.csv
      --- headline_table.csv            <- THESIS TABLE: method × dataset, mean±std
      --- headline_table_pivot.csv      <- wide format, one column per dataset
      --- README.md                      <- lists what's where

Usage
-----
    python -u consolidate.py                              # uses thesis_results/
    python -u consolidate.py --output_root thesis_results
"""

import os
import csv
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np


def log(msg):
    print(msg, flush=True)


def ensure_dir(path):
    if path:
        os.makedirs(path, exist_ok=True)


def load_csv(path):
    """Returns list of dicts, or [] if missing."""
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, header=None):
    if not rows:
        log(f'  [skip] {path}: no rows to write')
        return
    if header is None:
        # union of all keys, preserving first-seen order
        header = []
        seen = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    header.append(k)
                    seen.add(k)
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=header, extrasaction='ignore')
        w.writeheader()
        for row in rows:
            w.writerow(row)
    log(f'  saved {path} ({len(rows)} rows)')


def to_float(x):
    try:
        return float(x)
    except (ValueError, TypeError):
        return float('nan')


def aggregate_long_form(output_root, datasets, hypothesis, filename, dest):
    """Concatenate one CSV from every dataset into one long-form file."""
    rows = []
    for ds in datasets:
        path = os.path.join(output_root, ds, hypothesis, filename)
        sub = load_csv(path)
        if sub:
            for r in sub:
                if 'dataset' not in r:
                    r['dataset'] = ds
            rows.extend(sub)
    write_csv(dest, rows)
    return rows


# ============================================================
# HEADLINE TABLE (the one you'll actually paste into the thesis)
# ============================================================

def build_headline_table(output_root, datasets):
    """
    For each (dataset, method), aggregate across seeds:
      lr_f1_mean, lr_f1_std,
      knn_f1_mean, knn_f1_std,
      silhouette_mean, silhouette_std,
      knn_lr_gap_mean, knn_lr_gap_std,
      f1_at_1pct_mean, f1_at_1pct_std,
      labels_to_90pct_mean,
      degradation_band_50pct_mean (if applicable, else NaN),
      degradation_time_50pct_mean (if applicable, else NaN).
    Returns long-form rows.
    """
    bucket = defaultdict(lambda: defaultdict(list))   # bucket[(ds,method)][metric] = [val, ...]

    # -- H3 geometry - lr_f1, knn_f1, silhouette, knn_lr_gap ------------------
    for ds in datasets:
        for r in load_csv(os.path.join(output_root, ds, 'h3', 'h3_geometry.csv')):
            key = (ds, r['model'])
            bucket[key]['lr_f1'].append(to_float(r.get('lr_f1_macro')))
            bucket[key]['knn_f1'].append(to_float(r.get('knn_f1_macro')))
            bucket[key]['silhouette'].append(to_float(r.get('silhouette')))
            bucket[key]['knn_lr_gap'].append(to_float(r.get('knn_lr_gap')))
            bucket[key]['nn_mismatch'].append(to_float(r.get('nn_mismatch')))

    # -- H2 slope - f1_at_1pct, labels_to_90pct, low_label_ratio --------------
    for ds in datasets:
        for r in load_csv(os.path.join(output_root, ds, 'h2', 'h2_slope.csv')):
            key = (ds, r['model'])
            bucket[key]['f1_at_1pct'].append(to_float(r.get('f1_at_1pct')))
            bucket[key]['low_label_ratio'].append(to_float(r.get('low_label_efficiency')))
            ltc = to_float(r.get('labels_to_90pct_ceiling'))
            if not np.isnan(ltc):
                bucket[key]['labels_to_90pct'].append(ltc)

    # -- H1 curves - degradation @ 50% random band drop -----------------------
    for ds in datasets:
        for r in load_csv(os.path.join(output_root, ds, 'h1', 'h1_curves.csv')):
            if r.get('mode') == 'random' and to_float(r.get('drop_rate')) == 0.5:
                key = (ds, r['model'])
                bucket[key]['degradation_band_50pct'].append(to_float(r.get('degradation')))

    # -- H4 curves - degradation @ 50% random time drop -----------------------
    for ds in datasets:
        for r in load_csv(os.path.join(output_root, ds, 'h4', 'h4_curves.csv')):
            if r.get('mode') == 'random' and to_float(r.get('drop_rate')) == 0.5:
                key = (ds, r['model'])
                bucket[key]['degradation_time_50pct'].append(to_float(r.get('degradation')))

    metric_order = [
        'lr_f1', 'knn_f1', 'knn_lr_gap', 'silhouette', 'nn_mismatch',
        'f1_at_1pct', 'low_label_ratio', 'labels_to_90pct',
        'degradation_band_50pct', 'degradation_time_50pct',
    ]
    rows = []
    for (ds, method) in sorted(bucket.keys()):
        row = {'dataset': ds, 'method': method}
        for metric in metric_order:
            vals = [v for v in bucket[(ds, method)].get(metric, []) if not np.isnan(v)]
            if vals:
                row[f'{metric}_mean']  = float(np.mean(vals))
                row[f'{metric}_std']   = float(np.std(vals)) if len(vals) > 1 else 0.0
                row[f'{metric}_n']     = len(vals)
            else:
                row[f'{metric}_mean']  = float('nan')
                row[f'{metric}_std']   = float('nan')
                row[f'{metric}_n']     = 0
        rows.append(row)
    return rows


def pivot_headline(headline_rows, metric='lr_f1'):
    """
    Wide-form pivot: rows = method, cols = dataset. Values = mean ± std.
    Used for the canonical 'method × dataset' table you put in the thesis.
    """
    if not headline_rows:
        return []
    methods  = sorted(set(r['method']  for r in headline_rows))
    datasets = sorted(set(r['dataset'] for r in headline_rows))
    out = []
    for m in methods:
        row = {'method': m}
        for ds in datasets:
            sub = next((r for r in headline_rows
                        if r['method'] == m and r['dataset'] == ds), None)
            if sub is None:
                row[ds] = ''
                continue
            mean = sub.get(f'{metric}_mean', float('nan'))
            std  = sub.get(f'{metric}_std',  float('nan'))
            if np.isnan(mean):
                row[ds] = ''
            else:
                row[ds] = f'{mean:.4f} ± {std:.4f}'
        out.append(row)
    return out


# ============================================================
# README
# ============================================================

def write_consolidated_readme(consol_dir, headline_rows):
    methods  = sorted(set(r['method']  for r in headline_rows)) if headline_rows else []
    datasets = sorted(set(r['dataset'] for r in headline_rows)) if headline_rows else []
    text = f"""# Consolidated thesis results

Generated by `consolidate.py` after all hypotheses finished.

## Methods detected
{', '.join(methods) if methods else '(none)'}

## Datasets detected
{', '.join(datasets) if datasets else '(none)'}

## Files in this folder

| File | Long-form? | What's in it |
|---|---|---|
| `headline_table.csv`              | long | One row per (dataset, method). Mean ± std across seeds for the 10 key metrics. **This is the master table for your thesis.** |
| `headline_table_pivot.csv`        | wide | Same data but pivoted: rows=method, cols=dataset, value="mean ± std" of LR F1-macro. Drop straight into a thesis table. |
| `all_h1_curves.csv`               | long | Every H1 corruption-curve row from every dataset. |
| `all_h1_band_importance.csv`      | long | Per-band importance rows from every dataset. |
| `all_h1_asymmetry.csv`            | long | Random-vs-contiguous asymmetry across drop rates. |
| `all_h2_label_efficiency.csv`     | long | Every (dataset, method, seed, label_fraction) row. |
| `all_h2_slope.csv`                | long | Slope, low-label efficiency, labels-to-90/95%-ceiling. |
| `all_h3_geometry.csv`             | long | LR/KNN F1, gap, silhouette, NN-mismatch per (dataset, method, seed). |
| `all_h3_per_class_accuracy.csv`   | long | Per-class accuracy breakdown. |
| `all_h4_curves.csv`               | long | Every H4 corruption-curve row from every dataset. |
| `all_h4_segment_importance.csv`   | long | Early/middle/late segment importance per (dataset, method). |
| `all_h4_asymmetry.csv`            | long | Random-vs-contiguous asymmetry on the time axis. |

## Headline table -- what each metric means

| Metric | Source | Interpretation |
|---|---|---|
| `lr_f1`            | H3 | Linear-probe F1-macro on test set. Higher = better. |
| `knn_f1`           | H3 | KNN F1-macro (cosine, k=5) on test set. |
| `knn_lr_gap`       | H3 | KNN F1 − LR F1. Positive = local geometry stronger than global. |
| `silhouette`       | H3 | Cosine silhouette. Higher = tighter class clusters. |
| `nn_mismatch`      | H3 | Fraction of test points whose nearest train+val neighbour has wrong class. Lower = better. |
| `f1_at_1pct`       | H2 | F1 with only 1% labels. Higher = SSL signal worth more in low-label regime. |
| `low_label_ratio`  | H2 | F1@1% / F1@100%. Closer to 1 = method already extracts main signal at 1%. |
| `labels_to_90pct`  | H2 | Smallest label fraction reaching 90% of full-label F1. NaN if curve never crosses. |
| `degradation_band_50pct` | H1 | F1 drop from clean to 50% random band drop. SSL methods only. |
| `degradation_time_50pct` | H4 | F1 drop from clean to 50% random time drop. SSL methods only. |

## Reading the result

The two summary plots that matter most for your thesis:
1. `headline_table_pivot.csv` -- methods × datasets table of LR F1 (mean ± std).
2. `cross_modality/h5_f1_matrix.csv` -- same data but generated by H5 with the
   modality grouping. Cross-check that the numbers agree.

Where MiniRocket appears:
- [ok] `all_h2_*`, `all_h3_*`, `headline_table*` (clean baselines)
- [x] `all_h1_*`, `all_h4_*` (corruption sweeps -- MiniRocket excluded by design;
  see H1/H4 discussion files for why).
"""
    Path(os.path.join(consol_dir, 'README.md')).write_text(text)
    log(f'  saved {os.path.join(consol_dir, "README.md")}')


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Consolidate all hypothesis outputs')
    parser.add_argument('--output_root', default='thesis_results')
    parser.add_argument('--datasets', nargs='+', default=None,
                        help='Datasets to include. Defaults to whatever is found '
                             'under output_root.')
    args = parser.parse_args()

    if args.datasets is None:
        # Auto-detect from filesystem
        if not os.path.isdir(args.output_root):
            log(f'[error] {args.output_root} does not exist')
            return
        candidates = [d for d in sorted(os.listdir(args.output_root))
                      if os.path.isdir(os.path.join(args.output_root, d))
                      and d not in ('cross_modality', 'consolidated')]
        args.datasets = candidates
        log(f'Auto-detected datasets: {args.datasets}')

    if not args.datasets:
        log('[error] No datasets found. Did you run h1..h4 already?')
        return

    consol_dir = os.path.join(args.output_root, 'consolidated')
    ensure_dir(consol_dir)

    log('=' * 70)
    log(f'CONSOLIDATING from {args.output_root}')
    log(f'Datasets: {args.datasets}')
    log('=' * 70)

    # -- Long-form aggregations -----------------------------------------------
    log('\n[1/3] Concatenating per-dataset CSVs ...')
    aggregate_long_form(args.output_root, args.datasets, 'h1',
                        'h1_curves.csv',
                        os.path.join(consol_dir, 'all_h1_curves.csv'))
    aggregate_long_form(args.output_root, args.datasets, 'h1',
                        'h1_band_importance.csv',
                        os.path.join(consol_dir, 'all_h1_band_importance.csv'))
    aggregate_long_form(args.output_root, args.datasets, 'h1',
                        'h1_drop_asymmetry.csv',
                        os.path.join(consol_dir, 'all_h1_asymmetry.csv'))
    aggregate_long_form(args.output_root, args.datasets, 'h2',
                        'h2_label_efficiency.csv',
                        os.path.join(consol_dir, 'all_h2_label_efficiency.csv'))
    aggregate_long_form(args.output_root, args.datasets, 'h2',
                        'h2_slope.csv',
                        os.path.join(consol_dir, 'all_h2_slope.csv'))
    aggregate_long_form(args.output_root, args.datasets, 'h3',
                        'h3_geometry.csv',
                        os.path.join(consol_dir, 'all_h3_geometry.csv'))
    aggregate_long_form(args.output_root, args.datasets, 'h3',
                        'h3_per_class_accuracy.csv',
                        os.path.join(consol_dir, 'all_h3_per_class_accuracy.csv'))
    aggregate_long_form(args.output_root, args.datasets, 'h4',
                        'h4_curves.csv',
                        os.path.join(consol_dir, 'all_h4_curves.csv'))
    aggregate_long_form(args.output_root, args.datasets, 'h4',
                        'h4_segment_importance.csv',
                        os.path.join(consol_dir, 'all_h4_segment_importance.csv'))
    aggregate_long_form(args.output_root, args.datasets, 'h4',
                        'h4_drop_asymmetry.csv',
                        os.path.join(consol_dir, 'all_h4_asymmetry.csv'))

    # -- Headline table (the one for your thesis) -----------------------------
    log('\n[2/3] Building headline table ...')
    headline_rows = build_headline_table(args.output_root, args.datasets)
    write_csv(os.path.join(consol_dir, 'headline_table.csv'), headline_rows)

    # Wide pivot of lr_f1 -- drop directly into a thesis table.
    pivot = pivot_headline(headline_rows, metric='lr_f1')
    if pivot:
        ds_cols = sorted(set(r['dataset'] for r in headline_rows))
        write_csv(os.path.join(consol_dir, 'headline_table_pivot.csv'),
                  pivot, header=['method'] + ds_cols)

    # -- README ---------------------------------------------------------------
    log('\n[3/3] Writing README ...')
    write_consolidated_readme(consol_dir, headline_rows)

    # -- Summary print --------------------------------------------------------
    log('\n' + '=' * 70)
    log(f'CONSOLIDATION COMPLETE')
    log(f'  Output: {consol_dir}/')
    methods  = sorted(set(r['method']  for r in headline_rows))
    log(f'  Methods   : {methods}')
    log(f'  Datasets  : {sorted(set(r["dataset"] for r in headline_rows))}')
    log(f'  Total rows in headline_table.csv: {len(headline_rows)}')
    log('=' * 70)
    log('\nFor thesis writing, start here:')
    log(f'  cat {consol_dir}/headline_table_pivot.csv')


if __name__ == '__main__':
    main()
