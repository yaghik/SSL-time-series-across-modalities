#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_minirocket.py

MiniRocket baseline for all six datasets across three modalities.

Uses MiniRocketMultivariate, which consumes (N, B, T) arrays directly, with
StandardScaler(with_mean=False) on the PPV features and RidgeClassifierCV
alongside logistic regression and KNN. The --train_seed flag varies kernel
selection and classifier randomness so MiniRocket is reported in the same
"mean +/- std over 3 seeds" format as the SSL methods. The 80/10/10 split is
fixed by SPLIT_SEED=42, identical to the SSL training pipeline.

Datasets   EEG: crowdsourced, stew | HAR: opportunity, pamap2 |
           Satellite: tiselac, timesen2crop (subsampled to 150k)

Usage
-----
    python -u train_minirocket.py --datasets crowdsourced --train_seed 0
"""

import os
import csv
import time
import argparse
import warnings
import random

import numpy as np
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, silhouette_score

warnings.filterwarnings('ignore')

# -- MiniRocket import -- match the working sample exactly ----------------------
try:
    from sktime.transformations.panel.rocket import MiniRocketMultivariate
    MINIROCKET_BACKEND = 'sktime'
except ImportError:
    raise ImportError(
        'MiniRocketMultivariate not found. Install via:\n'
        '  pip install sktime\n'
    )


# ============================================================
# LOGGING
# ============================================================

def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# ============================================================
# DATASET CONFIGURATION  (identical to eeg_train_thesis.py)
# ============================================================

DATASET_CONFIGS = {
    # -- EEG -------------------------------------------------------------------
    'crowdsourced': {
        'repo_id':  'monster-monash/CrowdSourced',
        'X_file':   'CrowdSourced_X.npy',
        'y_file':   'CrowdSourced_y.npy',
        'modality': 'eeg',
    },
    'stew': {
        'repo_id':  'monster-monash/STEW',
        'X_file':   'STEW_X.npy',
        'y_file':   'STEW_y.npy',
        'modality': 'eeg',
    },
    # -- Human Activity Recognition --------------------------------------------
    'opportunity': {
        'repo_id':  'monster-monash/Opportunity',
        'X_file':   'Opportunity_X.npy',
        'y_file':   'Opportunity_y.npy',
        'modality': 'har',
    },
    'pamap2': {
        'repo_id':  'monster-monash/PAMAP2',
        'X_file':   'PAMAP2_X.npy',
        'y_file':   'PAMAP2_y.npy',
        'modality': 'har',
    },
    # -- Satellite -------------------------------------------------------------
    'tiselac': {
        'repo_id':  'monster-monash/Tiselac',
        'X_file':   'Tiselac_X.npy',
        'y_file':   'Tiselac_y.npy',
        'modality': 'satellite',
    },
    'timesen2crop': {
        'repo_id':    'monster-monash/TimeSen2Crop',
        'X_file':     'TimeSen2Crop_X.npy',
        'y_file':     'TimeSen2Crop_y.npy',
        'modality':   'satellite',
        'subsample_n': 150_000,
    },
}

# -- Evaluation constants -------------------------------------------------------
SPLIT_SEED    = 42                       # FIXED across all seeds -- same as SSL pipeline
KNN_K         = 5
C_GRID        = [0.01, 0.1, 1.0, 10.0]   # for LR
RIDGE_ALPHAS  = np.logspace(-3, 3, 10)   # for RidgeClassifierCV (working sample)
LABEL_FRACS   = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
LABEL_REPEATS = 3
NUM_KERNELS   = 10_000   # do NOT reduce for thesis runs

# -- CSV headers ---------------------------------------------------------------
_RESULTS_HEADER = [
    'dataset', 'modality', 'train_seed',
    'lr_acc', 'lr_f1_mac', 'lr_f1_wt', 'lr_best_C',
    'knn_acc', 'knn_f1_mac',
    'ridge_acc', 'ridge_f1_mac', 'ridge_f1_wt',
    'nn_label_mismatch_rate', 'mean_nn_cosine_distance',
    'test_silhouette_cosine',
    'feature_dim', 'n_train', 'n_val', 'n_test', 'n_classes',
    'feature_extract_min', 'eval_min',
]

_LABEL_EFF_HEADER = [
    'dataset', 'modality', 'train_seed', 'label_fraction', 'label_percent',
    'repeats', 'acc_mean', 'acc_std', 'f1_macro_mean', 'f1_macro_std',
]


# ============================================================
# DATA LOADING  (identical protocol to eeg_train_thesis.py)
# ============================================================

def stratified_subsample(X: np.ndarray, Y: np.ndarray,
                         n_target: int, seed: int) -> tuple:
    """
    Stratified random sampling preserving class ratios. Each class contributes
    round(class_count * n_target / total) samples (≥1 per class). Result is
    shuffled. Uses split-seed (NOT train-seed) so the subsample is identical
    across all train_seed runs -- only kernel/classifier randomness differs.
    """
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(Y, return_counts=True)
    total = len(Y)
    if n_target >= total:
        log(f'  Subsample n_target={n_target:,} >= N={total:,}; using full dataset.')
        return X, Y
    selected = []
    for cls, cls_n in zip(classes, counts):
        cls_idx = np.where(Y == cls)[0]
        n_per   = max(1, int(round(cls_n * n_target / total)))
        n_per   = min(n_per, len(cls_idx))
        selected.append(rng.choice(cls_idx, size=n_per, replace=False))
    selected = np.concatenate(selected)
    rng.shuffle(selected)
    log(f'  Stratified subsample: {len(selected):,} / {total:,} '
        f'(target {n_target:,}, {len(classes)} classes preserved)')
    return X[selected], Y[selected]


def load_dataset(dataset_name: str):
    """
    Load one dataset from HuggingFace Hub.

    Returns (X_train, Y_train, X_val, Y_val, X_test, Y_test, T, B)
    where X arrays are (N, B, T) float32 -- channels-first layout, matching
    MiniRocketMultivariate's expected input.

    Per-channel normalization uses TRAIN statistics only (no leakage).
    All classes are kept and remapped to contiguous [0..K-1].
    TimeSen2Crop is stratified-subsampled to 150k (uses SPLIT_SEED).
    """
    cfg = DATASET_CONFIGS[dataset_name.lower()]
    log(f'\n{"="*65}')
    log(f'Dataset : {dataset_name}  (modality={cfg["modality"]})')
    log(f'{"="*65}')

    path_x = hf_hub_download(
        repo_id=cfg['repo_id'], filename=cfg['X_file'], repo_type='dataset')
    path_y = hf_hub_download(
        repo_id=cfg['repo_id'], filename=cfg['y_file'], repo_type='dataset')

    # MONSTER convention is (N, B, T) -- exactly what MiniRocketMultivariate wants.
    X_all = np.asarray(np.load(path_x, mmap_mode='r')).astype(np.float32)
    Y_all = np.asarray(np.load(path_y, mmap_mode='r'))

    log(f'Full dataset: N={len(X_all):,}  B={X_all.shape[1]}  '
        f'T={X_all.shape[2]}  classes={len(np.unique(Y_all))}')

    # Optional stratified subsample (TimeSen2Crop only)
    sub_n = cfg.get('subsample_n', None)
    if sub_n:
        X_all, Y_all = stratified_subsample(X_all, Y_all, sub_n, SPLIT_SEED)

    # Remap labels to contiguous [0..K-1]
    classes_kept = np.unique(Y_all)
    label_map    = {c: i for i, c in enumerate(classes_kept)}
    Y_all        = np.vectorize(label_map.get)(Y_all).astype(np.int64)
    log(f'Label remap: {label_map}')

    # 80/10/10 split -- fixed SPLIT_SEED so all train_seeds see same split
    rng = np.random.default_rng(SPLIT_SEED)
    idx = rng.permutation(len(X_all))
    X, Y = X_all[idx], Y_all[idx]

    N = len(X)
    n_train = int(0.80 * N)
    n_val   = int(0.10 * N)
    X_train, Y_train = X[:n_train],              Y[:n_train]
    X_val,   Y_val   = X[n_train:n_train+n_val], Y[n_train:n_train+n_val]
    X_test,  Y_test  = X[n_train+n_val:],        Y[n_train+n_val:]

    # Per-(channel, time) normalization from train stats only.
    # X has shape (N, B, T) -> mean/std are (1, B, T).
    mean = X_train.mean(axis=0, keepdims=True).astype(np.float32)
    std  = X_train.std( axis=0, keepdims=True).astype(np.float32) + 1e-6
    X_train = (X_train - mean) / std
    X_val   = (X_val   - mean) / std
    X_test  = (X_test  - mean) / std

    B, T = X_train.shape[1], X_train.shape[2]
    log(f'Split: train={X_train.shape}  val={X_val.shape}  test={X_test.shape}')
    log(f'Classes: {len(np.unique(Y_train))} | '
        f'Train dist: {dict(zip(*np.unique(Y_train, return_counts=True)))}')
    return X_train, Y_train, X_val, Y_val, X_test, Y_test, T, B


# ============================================================
# MINIROCKET FEATURE EXTRACTION
# ============================================================

def extract_minirocket_features(
        X_train: np.ndarray,
        X_val:   np.ndarray,
        X_test:  np.ndarray,
        num_kernels: int,
        random_state: int,
) -> tuple:
    """
    Fit MiniRocketMultivariate on training data, transform all splits.

    X_train/X_val/X_test are (N, B, T) -- exactly what MiniRocketMultivariate
    expects. Returns (feat_train, feat_val, feat_test) as float32 of shape
    (N, ~num_kernels). MiniRocket is fit on X_train only (no leakage).

    `random_state` controls kernel sampling -- varying it across seeds gives
    different (but still valid) feature representations.
    """
    log(f'  Fitting MiniRocketMultivariate '
        f'(num_kernels={num_kernels}, random_state={random_state}) '
        f'on N_train={len(X_train):,} ...')

    t0  = time.time()
    mrk = MiniRocketMultivariate(num_kernels=num_kernels,
                                 random_state=random_state)
    mrk.fit(X_train)
    log(f'  MiniRocket fit done ({time.time()-t0:.1f}s)')

    t1  = time.time()
    F_train = np.asarray(mrk.transform(X_train)).astype(np.float32)
    F_val   = np.asarray(mrk.transform(X_val)).astype(np.float32)
    F_test  = np.asarray(mrk.transform(X_test)).astype(np.float32)
    log(f'  Transform done ({time.time()-t1:.1f}s) | '
        f'feature dim = {F_train.shape[1]}')

    return F_train, F_val, F_test


# ============================================================
# EVALUATION
# ============================================================

def _scale_no_center(*splits):
    """
    StandardScaler with with_mean=False -- preserves MiniRocket sparsity.
    Fits on the first split, transforms all splits. Matches the working sample.
    """
    sc = StandardScaler(with_mean=False)
    out = [sc.fit_transform(splits[0])]
    for s in splits[1:]:
        out.append(sc.transform(s))
    return tuple(out)


def evaluate_with_lr(tr_f, tr_y, va_f, va_y, te_f, te_y, seed: int):
    """
    Tune C on val from C_GRID, refit on train+val, eval on test.
    Matches the SSL pipeline's evaluate_with_lr protocol but uses
    StandardScaler(with_mean=False) -- appropriate for MiniRocket's PPV features.
    """
    tr_s, va_s = _scale_no_center(tr_f, va_f)

    best_C, best_f1 = None, -1.0
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=5000,
                                 random_state=seed, n_jobs=-1)
        clf.fit(tr_s, tr_y)
        f1 = f1_score(va_y, clf.predict(va_s), average='macro')
        if f1 > best_f1:
            best_f1, best_C = f1, C

    # Refit on train+val with best C, evaluate on test
    tv_f = np.concatenate([tr_f, va_f], axis=0)
    tv_y = np.concatenate([tr_y, va_y], axis=0)
    tv_s, te_s = _scale_no_center(tv_f, te_f)
    clf2 = LogisticRegression(C=best_C, max_iter=5000,
                              random_state=seed, n_jobs=-1)
    clf2.fit(tv_s, tv_y)
    pred = clf2.predict(te_s)
    return {
        'acc':    accuracy_score(te_y, pred),
        'f1_mac': f1_score(te_y, pred, average='macro'),
        'f1_wt':  f1_score(te_y, pred, average='weighted'),
        'best_C': best_C,
    }


def evaluate_with_knn(tv_f, tv_y, te_f, te_y):
    """KNN with cosine metric on train+val vs test."""
    tv_s, te_s = _scale_no_center(tv_f, te_f)
    knn = KNeighborsClassifier(n_neighbors=KNN_K, metric='cosine', n_jobs=-1)
    knn.fit(tv_s, tv_y)
    pred = knn.predict(te_s)
    return {
        'acc':    accuracy_score(te_y, pred),
        'f1_mac': f1_score(te_y, pred, average='macro'),
    }


def evaluate_with_ridge(tv_f, tv_y, te_f, te_y):
    """
    RidgeClassifierCV -- the canonical MiniRocket head from the original paper.
    Reported alongside LR + KNN so the MiniRocket numbers can be cross-checked
    against published baselines.
    """
    tv_s, te_s = _scale_no_center(tv_f, te_f)
    clf = RidgeClassifierCV(alphas=RIDGE_ALPHAS)
    clf.fit(tv_s, tv_y)
    pred = clf.predict(te_s)
    return {
        'acc':    accuracy_score(te_y, pred),
        'f1_mac': f1_score(te_y, pred, average='macro'),
        'f1_wt':  f1_score(te_y, pred, average='weighted'),
    }


def nearest_neighbor_mismatch(tv_f, tv_y, te_f, te_y):
    """Geometry diagnostic: 1-NN label-mismatch rate and mean NN cosine distance."""
    tv_s, te_s = _scale_no_center(tv_f, te_f)
    nn = NearestNeighbors(n_neighbors=1, metric='cosine', n_jobs=-1)
    nn.fit(tv_s)
    dist, idx   = nn.kneighbors(te_s)
    nn_labels   = tv_y[idx[:, 0]]
    return float(np.mean(nn_labels != te_y)), float(np.mean(dist[:, 0]))


def safe_silhouette(te_f, te_y, seed: int, max_points: int = 5000):
    """Silhouette score on a (subsampled) test set; returns NaN if it fails."""
    try:
        if len(te_f) > max_points:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(te_f), size=max_points, replace=False)
            f, y = te_f[idx], te_y[idx]
        else:
            f, y = te_f, te_y
        sc = StandardScaler(with_mean=False)
        f  = sc.fit_transform(f)
        return float(silhouette_score(f, y, metric='cosine'))
    except Exception:
        return float('nan')


def label_efficiency_eval(tr_f, tr_y, va_f, va_y, te_f, te_y, seed: int):
    """H2: LR at each label fraction, with LABEL_REPEATS sampling repeats."""
    rows = []
    rng_master = np.random.default_rng(seed)
    for frac in LABEL_FRACS:
        accs, f1s = [], []
        for rep in range(LABEL_REPEATS):
            rng_rep  = np.random.default_rng(
                int(rng_master.integers(0, 10_000_000)) + rep)
            selected = []
            for cls in np.unique(tr_y):
                cls_idx = np.where(tr_y == cls)[0]
                n_cls   = max(1, int(round(len(cls_idx) * frac)))
                selected.extend(
                    rng_rep.choice(cls_idx, size=n_cls, replace=False).tolist())
            selected = np.array(selected)
            res      = evaluate_with_lr(
                tr_f[selected], tr_y[selected], va_f, va_y, te_f, te_y, seed)
            accs.append(res['acc'])
            f1s.append(res['f1_mac'])
        rows.append({
            'label_fraction': frac,
            'label_percent':  frac * 100,
            'repeats':        LABEL_REPEATS,
            'acc_mean':       float(np.mean(accs)),
            'acc_std':        float(np.std(accs)),
            'f1_macro_mean':  float(np.mean(f1s)),
            'f1_macro_std':   float(np.std(f1s)),
        })
        log(f'  H2 labels={frac:.2f}: '
            f'F1={rows[-1]["f1_macro_mean"]:.4f}±{rows[-1]["f1_macro_std"]:.4f}')
    return rows


# ============================================================
# I/O HELPERS
# ============================================================

def write_csv(path: str, rows: list, header: list) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    log(f'  Saved: {path}')


def append_summary_row(summary_path: str, row: dict) -> None:
    write_hdr = not os.path.exists(summary_path)
    with open(summary_path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=_RESULTS_HEADER)
        if write_hdr:
            w.writeheader()
        w.writerow(row)


# ============================================================
# MAIN PER-DATASET PIPELINE
# ============================================================

def run_dataset(dataset_name: str, output_base: str,
                train_seed: int, skip_features: bool = False) -> dict:
    """Run full MiniRocket pipeline for one (dataset, train_seed) pair."""
    cfg      = DATASET_CONFIGS[dataset_name.lower()]
    modality = cfg.get('modality', 'unknown')
    seed_tag = f'seed_{train_seed}'
    ds_dir   = os.path.join(output_base, dataset_name, seed_tag)
    ensure_dir(ds_dir)

    t_total = time.time()

    # -- Load data (same protocol as SSL pipeline) -----------------------------
    (X_train, Y_train,
     X_val,   Y_val,
     X_test,  Y_test, T, B) = load_dataset(dataset_name)

    feat_paths = {
        'train': os.path.join(ds_dir, 'features_train.npy'),
        'val':   os.path.join(ds_dir, 'features_val.npy'),
        'test':  os.path.join(ds_dir, 'features_test.npy'),
    }

    # -- Feature extraction (or load cache) ------------------------------------
    t_feat = time.time()
    if skip_features and all(os.path.exists(p) for p in feat_paths.values()):
        log('  Loading cached MiniRocket features ...')
        F_train = np.load(feat_paths['train'])
        F_val   = np.load(feat_paths['val'])
        F_test  = np.load(feat_paths['test'])
        log(f'  Feature dim = {F_train.shape[1]}')
    else:
        F_train, F_val, F_test = extract_minirocket_features(
            X_train, X_val, X_test,
            num_kernels=NUM_KERNELS, random_state=train_seed)
        np.save(feat_paths['train'], F_train)
        np.save(feat_paths['val'],   F_val)
        np.save(feat_paths['test'],  F_test)
        np.save(os.path.join(ds_dir, 'labels_train.npy'), Y_train)
        np.save(os.path.join(ds_dir, 'labels_val.npy'),   Y_val)
        np.save(os.path.join(ds_dir, 'labels_test.npy'),  Y_test)
        log(f'  Features saved to {ds_dir}')
    feat_min = (time.time() - t_feat) / 60

    # -- Downstream evaluation -------------------------------------------------
    t_eval = time.time()
    log(f'\n  Running LR evaluation ...')
    lr_res = evaluate_with_lr(F_train, Y_train, F_val, Y_val,
                              F_test, Y_test, seed=train_seed)

    log(f'  Running KNN evaluation ...')
    F_tv = np.concatenate([F_train, F_val], axis=0)
    Y_tv = np.concatenate([Y_train, Y_val], axis=0)
    knn_res = evaluate_with_knn(F_tv, Y_tv, F_test, Y_test)

    log(f'  Running RidgeClassifierCV (canonical MiniRocket head) ...')
    ridge_res = evaluate_with_ridge(F_tv, Y_tv, F_test, Y_test)

    log(f'  Running geometry metrics ...')
    mismatch, nn_dist = nearest_neighbor_mismatch(F_tv, Y_tv, F_test, Y_test)
    sil = safe_silhouette(F_test, Y_test, seed=train_seed)

    log(f'\n  LR    -> acc={lr_res["acc"]:.4f}  F1-mac={lr_res["f1_mac"]:.4f}'
        f'  F1-wt={lr_res["f1_wt"]:.4f}  C={lr_res["best_C"]}')
    log(f'  KNN   -> acc={knn_res["acc"]:.4f}  F1-mac={knn_res["f1_mac"]:.4f}')
    log(f'  Ridge -> acc={ridge_res["acc"]:.4f}  F1-mac={ridge_res["f1_mac"]:.4f}'
        f'  F1-wt={ridge_res["f1_wt"]:.4f}')
    log(f'  NN mismatch={mismatch:.4f}  '
        f'mean_nn_dist={nn_dist:.4f}  silhouette={sil:.4f}')

    # -- H2: label efficiency --------------------------------------------------
    log(f'\n  Running H2 label efficiency ...')
    ll_rows = label_efficiency_eval(
        F_train, Y_train, F_val, Y_val, F_test, Y_test, seed=train_seed)
    eval_min = (time.time() - t_eval) / 60

    # -- Save per-(dataset,seed) results ---------------------------------------
    result_row = {
        'dataset':                  dataset_name,
        'modality':                 modality,
        'train_seed':               train_seed,
        'lr_acc':                   f'{lr_res["acc"]:.6f}',
        'lr_f1_mac':                f'{lr_res["f1_mac"]:.6f}',
        'lr_f1_wt':                 f'{lr_res["f1_wt"]:.6f}',
        'lr_best_C':                lr_res["best_C"],
        'knn_acc':                  f'{knn_res["acc"]:.6f}',
        'knn_f1_mac':               f'{knn_res["f1_mac"]:.6f}',
        'ridge_acc':                f'{ridge_res["acc"]:.6f}',
        'ridge_f1_mac':             f'{ridge_res["f1_mac"]:.6f}',
        'ridge_f1_wt':              f'{ridge_res["f1_wt"]:.6f}',
        'nn_label_mismatch_rate':   f'{mismatch:.6f}',
        'mean_nn_cosine_distance':  f'{nn_dist:.6f}',
        'test_silhouette_cosine':   f'{sil:.6f}',
        'feature_dim':              F_train.shape[1],
        'n_train':                  len(Y_train),
        'n_val':                    len(Y_val),
        'n_test':                   len(Y_test),
        'n_classes':                len(np.unique(Y_train)),
        'feature_extract_min':      f'{feat_min:.2f}',
        'eval_min':                 f'{eval_min:.2f}',
    }
    write_csv(os.path.join(ds_dir, 'results.csv'),
              [result_row], _RESULTS_HEADER)

    ll_full = [{'dataset':    dataset_name,
                'modality':   modality,
                'train_seed': train_seed,
                **r} for r in ll_rows]
    write_csv(os.path.join(ds_dir, 'label_efficiency.csv'),
              ll_full, _LABEL_EFF_HEADER)

    total_min = (time.time() - t_total) / 60
    timing_path = os.path.join(ds_dir, 'timing.txt')
    with open(timing_path, 'w') as fh:
        fh.write(f'dataset             : {dataset_name}\n')
        fh.write(f'train_seed          : {train_seed}\n')
        fh.write(f'feature_extract_min : {feat_min:.2f}\n')
        fh.write(f'eval_min            : {eval_min:.2f}\n')
        fh.write(f'total_min           : {total_min:.2f}\n')
    log(f'\n  Total time: {total_min:.2f} min')

    return result_row


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='MiniRocket baseline -- all 6 thesis datasets, CPU-only.')
    parser.add_argument(
        '--datasets', nargs='+',
        default=list(DATASET_CONFIGS.keys()),
        choices=list(DATASET_CONFIGS.keys()),
        help='Datasets to run (default: all 6 thesis datasets).')
    parser.add_argument(
        '--output_base', default='minirocket',
        help='Top-level output directory (default: minirocket).')
    parser.add_argument(
        '--train_seed', type=int, default=0,
        help='Seed for MiniRocket kernels and classifier randomness '
             '(default: 0). Data split seed is FIXED at 42 -- identical '
             'to eeg_train_thesis.py.')
    parser.add_argument(
        '--skip_features', action='store_true',
        help='Load cached .npy features instead of re-extracting. '
             'Useful for re-running evaluation after a crash.')
    parser.add_argument(
        '--num_kernels', type=int, default=NUM_KERNELS,
        help=f'MiniRocket kernel count (default: {NUM_KERNELS}). '
             'Do not change for thesis runs.')
    args = parser.parse_args()

    # Seed the global RNGs that matter for reproducibility.
    np.random.seed(args.train_seed)
    random.seed(args.train_seed)

    ensure_dir(args.output_base)
    summary_path = os.path.join(args.output_base, 'summary_all_datasets.csv')

    log('=' * 72)
    log('  MiniRocket baseline -- thesis cross-modality evaluation')
    log(f'  Datasets    : {args.datasets}')
    log(f'  Output base : {args.output_base}')
    log(f'  Train seed  : {args.train_seed}    (split seed fixed = {SPLIT_SEED})')
    log(f'  Num kernels : {args.num_kernels}')
    log(f'  Backend     : {MINIROCKET_BACKEND}  (MiniRocketMultivariate)')
    log('=' * 72)

    all_rows = []
    t_global = time.time()

    for ds in args.datasets:
        try:
            row = run_dataset(
                dataset_name=ds,
                output_base=args.output_base,
                train_seed=args.train_seed,
                skip_features=args.skip_features,
            )
            all_rows.append(row)
            append_summary_row(summary_path, row)
            log(f'\n  [ok] {ds} (seed={args.train_seed}) complete.')
        except Exception as e:
            log(f'\n  [x] {ds} (seed={args.train_seed}) FAILED: {e}')
            import traceback
            traceback.print_exc()
            log('  Continuing to next dataset ...')

    # -- Final summary table ---------------------------------------------------
    total_hr = (time.time() - t_global) / 3600
    log('\n' + '=' * 72)
    log(f'  ALL DATASETS COMPLETE (seed={args.train_seed})  '
        f'({total_hr:.2f} h total)')
    log('=' * 72)
    hdr = (f'{"Dataset":<16} {"Mod":<10} '
           f'{"LR-F1mac":>9} {"KNN-F1mac":>10} {"Ridge-F1mac":>12} '
           f'{"Sil":>7} {"Mismatch":>9}')
    log(hdr)
    log('-' * 78)
    for r in all_rows:
        log(f'{r["dataset"]:<16} {r["modality"]:<10} '
            f'{float(r["lr_f1_mac"]):>9.4f} '
            f'{float(r["knn_f1_mac"]):>10.4f} '
            f'{float(r["ridge_f1_mac"]):>12.4f} '
            f'{float(r["test_silhouette_cosine"]):>7.4f} '
            f'{float(r["nn_label_mismatch_rate"]):>9.4f}')
    log('=' * 72)
    log(f'\nSummary CSV: {summary_path}')
    log(f'Per-dataset: {args.output_base}/{{dataset}}/seed_{args.train_seed}/results.csv')
    log(f'Label eff:   {args.output_base}/{{dataset}}/seed_{args.train_seed}/label_efficiency.csv')
    log(f'Features:    {args.output_base}/{{dataset}}/seed_{args.train_seed}/features_*.npy')


if __name__ == '__main__':
    main()
