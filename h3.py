#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
H3 -- Embedding geometry.

Compares each method's representation geometry using two probes: a
nearest-neighbour classifier (local structure) and logistic regression
(global linear separability). The KNN-LR gap, silhouette score, linear CKA
between methods, and t-SNE plots together characterise what each inductive
bias produces.

Usage
-----
    python -u h3.py --datasets crowdsourced --seeds 0 1 2
"""

import os
import time
import numpy as np
from pathlib import Path
from sklearn.manifold import TSNE

from thesis_utils import (
    METHOD_COLORS, SPLIT_SEED,
    eval_lr, eval_knn, nn_mismatch, safe_silhouette, linear_cka,
    prepare_dataset_and_models, free_models, get_device,
    common_argparser, log, ensure_dir, write_csv,
    plot_method_agreement_heatmap,
    per_class_accuracy,
)
import matplotlib.pyplot as plt


# ============================================================
# RUNNER
# ============================================================

def run_h3(dataset, Y_tr, Y_va, Y_te, clean_embs, out_dir):
    log('\n' + '-' * 70)
    log(f'H3 Geometry | {dataset}')
    log('-' * 70)

    h3_dir = os.path.join(out_dir, 'h3')
    ensure_dir(h3_dir)

    # -- Level 1 + Level 2a: per-method metrics + CKA -------------------------
    rows = []
    for model_name in clean_embs:
        for seed, (tr_e, va_e, te_e) in clean_embs[model_name].items():
            tv_e = np.concatenate([tr_e, va_e], axis=0)
            tv_y = np.concatenate([Y_tr, Y_va], axis=0)
            lr_r  = eval_lr(tr_e, Y_tr, va_e, Y_va, te_e, Y_te)
            knn_r = eval_knn(tv_e, tv_y, te_e, Y_te)
            mismatch, nn_dist = nn_mismatch(tv_e, tv_y, te_e, Y_te)
            sil = safe_silhouette(te_e, Y_te)
            rows.append({
                'dataset': dataset, 'model': model_name, 'seed': seed,
                'lr_f1_macro':    lr_r['f1_macro'],
                'lr_acc':         lr_r['acc'],
                'knn_f1_macro':   knn_r['f1_macro'],
                'knn_acc':        knn_r['acc'],
                'knn_lr_gap':     knn_r['f1_macro'] - lr_r['f1_macro'],
                'nn_mismatch':    mismatch,
                'mean_nn_cosine': nn_dist,
                'silhouette':     sil,
            })

    write_csv(os.path.join(h3_dir, 'h3_geometry.csv'), rows)
    plot_h3_geometry(rows, os.path.join(h3_dir, 'h3_geometry.png'), dataset)

    # -- Level 2a: CKA matrix ------------------------------------------------
    methods = sorted(set(r['model'] for r in rows))
    cka_mat = np.zeros((len(methods), len(methods)))
    for i, m1 in enumerate(methods):
        seed_i = sorted(clean_embs[m1].keys())[0]
        e1 = clean_embs[m1][seed_i][2]
        for j, m2 in enumerate(methods):
            seed_j = sorted(clean_embs[m2].keys())[0]
            e2 = clean_embs[m2][seed_j][2]
            n = min(len(e1), len(e2), 4000)
            cka_mat[i, j] = linear_cka(e1[:n], e2[:n])
    plot_method_agreement_heatmap(methods, cka_mat,
                                  os.path.join(h3_dir, 'h3_cka.png'),
                                  dataset,
                                  title='H3 L2a: Linear CKA (test embeddings)')
    np.savetxt(os.path.join(h3_dir, 'h3_cka.csv'),
               cka_mat, delimiter=',', header=','.join(methods), comments='')

    # -- Level 2c: per-class accuracy breakdown -------------------------------
    # A dataset-level F1 can hide that one method nails the majority class
    # while another helps the minorities. Per-class accuracy reveals whether
    # methods differ in *which* classes they get right, not just *how many*.
    rows_pc = []
    for model_name in clean_embs:
        seed0 = sorted(clean_embs[model_name].keys())[0]
        tr_e, va_e, te_e = clean_embs[model_name][seed0]
        tv_e = np.concatenate([tr_e, va_e], axis=0)
        tv_y = np.concatenate([Y_tr, Y_va], axis=0)
        per_cls = per_class_accuracy(tv_e, tv_y, te_e, Y_te)
        for cls, acc in per_cls.items():
            rows_pc.append({'dataset': dataset, 'model': model_name,
                            'class': cls, 'accuracy': acc})
    write_csv(os.path.join(h3_dir, 'h3_per_class_accuracy.csv'), rows_pc)

    # -- Level 2b: t-SNE per method ------------------------------------------
    plot_h3_tsne(clean_embs, Y_te, os.path.join(h3_dir, 'h3_tsne.png'), dataset)

    # -- Level 3: discussion --------------------------------------------------
    write_h3_discussion(rows, dataset, os.path.join(h3_dir, 'H3_discussion.md'))


# ============================================================
# PLOTS & DISCUSSION
# ============================================================

def plot_h3_geometry(rows, out_path, dataset):
    methods = sorted(set(r['model'] for r in rows))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for m in methods:
        sub = [r for r in rows if r['model'] == m]
        c = METHOD_COLORS.get(m, 'gray')
        lr_mean   = float(np.mean([r['lr_f1_macro']  for r in sub]))
        knn_mean  = float(np.mean([r['knn_f1_macro'] for r in sub]))
        gap_mean  = float(np.mean([r['knn_lr_gap']   for r in sub]))
        mm_mean   = float(np.mean([r['nn_mismatch']  for r in sub]))
        sil_mean  = float(np.mean([r['silhouette']   for r in sub]))
        axes[0].scatter(lr_mean, knn_mean, s=140, color=c, edgecolors='k', label=m)
        axes[1].scatter(mm_mean, gap_mean, s=140, color=c, edgecolors='k')
        axes[2].scatter(sil_mean, lr_mean, s=140, color=c, edgecolors='k')
    axes[0].set_xlabel('LR F1-macro'); axes[0].set_ylabel('KNN F1-macro')
    axes[0].set_title('Local vs global probe agreement')
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.3, lw=0.7)
    axes[0].legend(loc='lower right', fontsize=7)
    axes[1].set_xlabel('NN label mismatch')
    axes[1].set_ylabel('KNN − LR gap')
    axes[1].set_title('Mismatch vs gap')
    axes[1].axhline(0, color='k', lw=0.5)
    axes[2].set_xlabel('Silhouette (cosine)')
    axes[2].set_ylabel('LR F1-macro')
    axes[2].set_title('Cluster quality vs separability')
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.suptitle(f'H3 Geometry -- {dataset}', y=1.02)
    fig.savefig(out_path); plt.close(fig)
    log(f'    saved {out_path}')


def plot_h3_tsne(clean_embs, Y_te, out_path, dataset, max_pts=2000):
    methods = sorted(clean_embs.keys())
    cols    = 3
    rows_n  = int(np.ceil(len(methods) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(4 * cols, 3.5 * rows_n))
    axes = axes.ravel() if len(methods) > 1 else [axes]
    rng = np.random.default_rng(SPLIT_SEED)
    if len(Y_te) > max_pts:
        idx = rng.choice(len(Y_te), size=max_pts, replace=False)
    else:
        idx = np.arange(len(Y_te))
    y_sub = Y_te[idx]
    for ax, m in zip(axes, methods):
        seed0 = sorted(clean_embs[m].keys())[0]
        e_te  = clean_embs[m][seed0][2][idx]
        try:
            ts = TSNE(n_components=2, perplexity=30, init='pca',
                      random_state=SPLIT_SEED, learning_rate='auto')
            X2 = ts.fit_transform(e_te)
            ax.scatter(X2[:, 0], X2[:, 1], c=y_sub, cmap='tab10', s=4, alpha=0.7)
        except Exception as e:
            ax.text(0.5, 0.5, f't-SNE failed:\n{e}', ha='center', va='center')
        ax.set_title(m); ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[len(methods):]:
        ax.axis('off')
    fig.suptitle(f'H3 L2b: t-SNE of test embeddings -- {dataset}', y=1.0)
    fig.savefig(out_path); plt.close(fig)
    log(f'    saved {out_path}')


def write_h3_discussion(rows, dataset, path):
    lines = [f'# H3 -- Geometry ({dataset})\n']
    lines.append('## Level 1 -- Does it happen?\n')
    methods = sorted(set(r['model'] for r in rows))
    lines.append('| Method | LR F1 | KNN F1 | KNN−LR gap | Silhouette | NN mismatch |')
    lines.append('|---|---|---|---|---|---|')
    for m in methods:
        sub = [r for r in rows if r['model'] == m]
        lr = float(np.mean([r['lr_f1_macro']  for r in sub]))
        kn = float(np.mean([r['knn_f1_macro'] for r in sub]))
        gp = float(np.mean([r['knn_lr_gap']   for r in sub]))
        si = float(np.mean([r['silhouette']   for r in sub]))
        ms = float(np.mean([r['nn_mismatch']  for r in sub]))
        lines.append(f'| {m} | {lr:.4f} | {kn:.4f} | {gp:+.4f} | {si:.4f} | {ms:.4f} |')
    lines.append('\n## Level 2 -- How does it happen?\n')
    lines.append('Linear CKA between methods (`h3_cka.png`) shows which methods '
                 'learn qualitatively similar representations. High off-diagonal '
                 'CKA = similar geometries -- typically expected between SpecTemp-5A '
                 'and TemporalOnly because they share the temporal CNN backbone. '
                 'Low CKA across all pairs would indicate idiosyncratic '
                 'representation.\n')
    lines.append('t-SNE plots (`h3_tsne.png`) show the same evidence visually: '
                 'tight class clusters indicate strong local geometry; spread-out '
                 'clusters with linear separators indicate strong global '
                 'separability.\n')
    lines.append('## Level 3 -- Why does it happen?\n')
    lines.append('A large positive KNN−LR gap means embeddings have clear local '
                 'neighbourhoods but no clean global linear structure. This '
                 'typically arises from contrastive objectives that pull positives '
                 'close without organising the wider embedding space. A small or '
                 'negative gap (LR > KNN) indicates linear separability dominates '
                 '-- common in objectives that disperse classes more uniformly.\n')
    lines.append('The relative positions of methods on these axes reveal what each '
                 'inductive bias buys: local cluster tightness vs global linear '
                 'separability are not the same property and should not be '
                 'conflated.\n')
    Path(path).write_text('\n'.join(lines))
    log(f'    saved {path}')


def main():
    parser = common_argparser('H3: geometry')
    args = parser.parse_args()

    device = get_device(args.device)
    log('=' * 70)
    log(f'H3 ANALYSIS  device={device}  datasets={args.datasets}  seeds={args.seeds}')
    log('=' * 70)
    ensure_dir(args.output_root)

    t0 = time.time()
    for dataset in args.datasets:
        try:
            (out_dir, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B, n_classes,
             models_per_seed, embed_fns_per_seed, clean_embs) = \
                prepare_dataset_and_models(dataset, args.results_root, args.output_root,
                                           args.seeds, device,
                                           minirocket_root=args.minirocket_root)
            run_h3(dataset, Y_tr, Y_va, Y_te, clean_embs, out_dir)
            free_models(models_per_seed)
        except Exception as e:
            log(f'\n[ERROR] {dataset}: {e}')
            import traceback; traceback.print_exc()

    log(f'\nH3 complete. Elapsed: {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
