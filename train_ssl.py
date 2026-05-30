#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_ssl.py

Trains the four custom SSL encoders plus the TS2Vec baseline for one dataset,
then evaluates each with logistic regression and KNN probes.

Models trained, in order:
  1. SpectralOnlyCNN             band-masking contrastive,        batch BATCH_SPEC
  2. TemporalOnlyContrastiveCNN  timestep-masking contrastive,    batch BATCH_SEQ
  3. SpecTemp-5A                 staged spectral-then-temporal,   batch BATCH_PRE
  4. JointCNN                    2-D time-band contrastive,       batch BATCH_JOINT
  5. TS2Vec                      official TS2Vec baseline,        batch BATCH_SIZE

Usage
-----
  python -u train_ssl.py --dataset crowdsourced
  python -u train_ssl.py --dataset stew --output_base Master_thesis --train_seed 0

Output layout
  Master_thesis/{dataset}/seed_{seed}/
      spec_stage1_4L.pt          shared frozen encoder (used by SpecTemp-5A)
      summary_results.csv        all models' LR + KNN metrics in one file
      spectral_only/   model.pt, results.csv
      temporal_only/   model.pt, results.csv
      spectemp_5a/     model.pt, results.csv
      joint/           model.pt, results.csv
      ts2vec/          model.pt, config.pt, embeddings.npy, results.csv
"""

import os
import sys
import copy
import time
import math
import gc
import csv
import random
import argparse
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings('ignore', message='enable_nested_tensor')



from models import (
    SpectralOnlyCNN,
    TemporalOnlyContrastiveCNN,
    TemporalCNNStage2,
    JointCNN,
    make_dilations,
    rf,
)


# ============================================================
# LOGGING  - always unbuffered
# ============================================================

def log(msg: str) -> None:
    print(msg, flush=True)


# ============================================================
# DATASET CONFIGURATION
# ============================================================

DATASET_CONFIGS = {
    # -- EEG -------------------------------------------------------------------
    'crowdsourced': {
        'repo_id': 'monster-monash/CrowdSourced',
        'X_file':  'CrowdSourced_X.npy',
        'y_file':  'CrowdSourced_y.npy',
        'modality': 'eeg',
    },
    'stew': {
        'repo_id': 'monster-monash/STEW',
        'X_file':  'STEW_X.npy',
        'y_file':  'STEW_y.npy',
        'modality': 'eeg',
    },
    'dreamera': {
        'repo_id': 'monster-monash/DREAMERA',
        'X_file':  'DREAMERA_X.npy',
        'y_file':  'DREAMERA_y.npy',
        'modality': 'eeg',
    },
    'dreamerv': {
        'repo_id': 'monster-monash/DREAMERV',
        'X_file':  'DREAMERV_X.npy',
        'y_file':  'DREAMERV_y.npy',
        'modality': 'eeg',
    },
    # -- Human Activity Recognition --------------------------------------------
    'opportunity': {
        'repo_id': 'monster-monash/Opportunity',
        'X_file':  'Opportunity_X.npy',
        'y_file':  'Opportunity_y.npy',
        'modality': 'har',
    },
    'pamap2': {
        'repo_id': 'monster-monash/PAMAP2',
        'X_file':  'PAMAP2_X.npy',
        'y_file':  'PAMAP2_y.npy',
        'modality': 'har',
    },
    # -- Satellite remote sensing ----------------------------------------------
    'tiselac': {
        'repo_id': 'monster-monash/Tiselac',
        'X_file':  'Tiselac_X.npy',
        'y_file':  'Tiselac_y.npy',
        'modality': 'satellite',
    },
    'timesen2crop': {
        'repo_id': 'monster-monash/TimeSen2Crop',
        'X_file':  'TimeSen2Crop_X.npy',
        'y_file':  'TimeSen2Crop_y.npy',
        'modality': 'satellite',
        # Stratified subsample to 150k to keep compute comparable to other datasets.
        'subsample_n': 150_000,
    },
}


# ============================================================
# PER-DATASET BATCH OVERRIDES
# Long-T 2D models (JointCNN) on TimeSen2Crop (T=365) need smaller batches.
# These override the global BATCH_* defaults defined below.
# ============================================================

DATASET_BATCH_OVERRIDES = {
    # TimeSen2Crop: T=365 -> JointCNN's 2D activations are ~3.6x larger than EEG.
    # Cut joint batch to keep memory footprint comparable.
    'timesen2crop': {
        'BATCH_JOINT': 32,
        'BATCH_SEQ':   256,
        'BATCH_PRE':   256,
    },
    # Opportunity: B=113 channels -> SpectralOnly per-timestamp items are wider.
    # JointCNN with B=113 also OOMs on default joint batch -- drop to 32.
    'opportunity': {
        'BATCH_SPEC':  4096,
        'BATCH_JOINT': 32,
    },
    # PAMAP2: B=52 channels -> mild reduction to be safe.
    'pamap2': {
        'BATCH_SPEC':  4096,
    },
}


# ============================================================
# HYPER-PARAMETERS  (identical to eeg_train.py -- do not change for thesis runs)
# ============================================================

# -- Architecture --------------------------------------------------------------
D_MODEL            = 128
D_FF               = 4 * D_MODEL
PROJ_DIM           = 128
DROPOUT            = 0.1
NUM_LAYERS         = 8      # SpectralOnly, TemporalOnly, Joint
NUM_LAYERS_2S_SPEC = 4      # SpecTemp spectral stage-1 (frozen)
NUM_LAYERS_2S_TEMP = 4      # SpecTemp temporal stage-2
JOINT_LAYERS       = 8

# -- Learning rate -------------------------------------------------------------
LR = 1e-4

# -- Batch sizes ---------------------------------------------------------------
BATCH_SPEC  = 6144   # SpectralOnly -- per-timestamp items (B,)
BATCH_SEQ   = 512    # TemporalOnly, SpecTemp stage-2 -- sequence (T,B)
BATCH_PRE   = 512    # SpecTemp -- precomputed sequences (T,D)
BATCH_JOINT = 128    # JointCNN -- sequence (T,B)
BATCH_TS2VEC = 128   # TS2Vec official

# -- Masking -------------------------------------------------------------------
MASK_PROB  = 0.5
MASK_RATIO = 0.5
# JointCNN applies BOTH band-mask and time-mask via OR (m1 = bm1 | tm1).
# To keep the *effective* mask rate comparable to the other methods (which only
# mask along one axis at 0.5), we use 0.30 on each axis here:
#   1 − (1 − 0.30)² = 0.51   ≈ 0.50 effective mask rate.
JOINT_MASK_RATE = 0.30

# -- Contrastive ---------------------------------------------------------------
TEMPERATURE = 0.1

# -- Training schedule ---------------------------------------------------------
WARMUP_EPOCHS = 10
NUM_EPOCHS    = 100
PATIENCE      = 20
WEIGHT_DECAY  = 1e-4

# -- Evaluation ----------------------------------------------------------------
KNN_K      = 5
SPLIT_SEED = 42        # FIXED across all runs (data split reproducibility)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DEVICE.type == 'cuda':
    torch.backends.cudnn.benchmark        = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True


# ============================================================
# SEEDING  - per-run train seed for multi-seed thesis reporting
# ============================================================

def set_train_seed(seed: int) -> None:
    """Seed all sources of training randomness (model init, masking, loaders)."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    log(f'Train seed set: {seed}')


def apply_batch_overrides(dataset_name: str) -> None:
    """
    Apply per-dataset batch-size overrides (mutating module-level globals).
    Defined in DATASET_BATCH_OVERRIDES at the top of the file.

    This is the only place batch sizes diverge per dataset; all training
    code below continues to read the module-level BATCH_* constants.
    """
    overrides = DATASET_BATCH_OVERRIDES.get(dataset_name.lower(), {})
    if not overrides:
        log(f'No batch-size overrides for {dataset_name} -- using defaults.')
        return
    log(f'Applying batch-size overrides for {dataset_name}:')
    g = globals()
    for key, val in overrides.items():
        old = g.get(key, None)
        g[key] = val
        log(f'  {key}: {old} -> {val}')


# ============================================================
# PYTORCH DATASETS
# ============================================================

class SeqDS(Dataset):
    """Sequence-level dataset: each item is (T, B). Y optional."""

    def __init__(self, X, Y=None):
        self.X = torch.from_numpy(X).float()
        self.Y = None if Y is None else torch.from_numpy(Y).long()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return (self.X[i], self.Y[i]) if self.Y is not None else self.X[i]


class SpectralTimestampDataset(Dataset):
    """Per-timestamp dataset for SpectralOnly: each item is (B,)."""

    def __init__(self, X):
        self.X             = torch.from_numpy(X)
        self.N, self.T, self.B = self.X.shape

    def __len__(self):
        return self.N * self.T

    def __getitem__(self, i):
        return self.X[i // self.T, i % self.T]


class PrecomputedDataset(Dataset):
    """Precomputed spectral sequences (T, D) + labels."""

    def __init__(self, S, Y):
        self.S = S
        self.Y = Y

    def __len__(self):
        return len(self.S)

    def __getitem__(self, i):
        return self.S[i], self.Y[i]


# ============================================================
# DATA LOADING  (multi-class -- all classes kept; optional stratified subsample)
# ============================================================

def stratified_subsample(X: np.ndarray, Y: np.ndarray, n_target: int,
                         seed: int) -> tuple:
    """
    Stratified random sampling preserving class ratios.

    Each class contributes round(class_count * n_target / total) samples,
    with at least one sample per class. The result is shuffled.
    """
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(Y, return_counts=True)
    total = len(Y)

    if n_target >= total:
        log(f'  Subsample request n_target={n_target:,} >= dataset size '
            f'{total:,}; using full dataset.')
        return X, Y

    selected = []
    for cls, cls_n in zip(classes, counts):
        cls_idx     = np.where(Y == cls)[0]
        n_per_class = max(1, int(round(cls_n * n_target / total)))
        n_per_class = min(n_per_class, len(cls_idx))
        chosen      = rng.choice(cls_idx, size=n_per_class, replace=False)
        selected.append(chosen)
    selected = np.concatenate(selected)
    rng.shuffle(selected)

    log(f'  Stratified subsample: {len(selected):,} of {total:,} '
        f'(target {n_target:,}, {len(classes)} classes preserved).')
    return X[selected], Y[selected]


def load_dataset(dataset_name: str):
    """
    Download from HuggingFace Hub and return train/val/test splits.

    Uses ALL classes (no binary filter). Class labels are remapped to
    contiguous integers [0..K-1]. For datasets with a 'subsample_n'
    config entry, a stratified random subsample is applied first.
    """
    cfg = DATASET_CONFIGS[dataset_name.lower()]
    log(f'Loading {dataset_name} from {cfg["repo_id"]} '
        f'(modality={cfg.get("modality", "n/a")}) ...')

    path_x = hf_hub_download(
        repo_id=cfg['repo_id'], filename=cfg['X_file'], repo_type='dataset')
    path_y = hf_hub_download(
        repo_id=cfg['repo_id'], filename=cfg['y_file'], repo_type='dataset')

    X_raw = np.load(path_x, mmap_mode='r')
    Y_raw = np.load(path_y, mmap_mode='r')

    # Materialize y, keep all classes (no binary filter).
    Y_all_raw = np.asarray(Y_raw)
    # MONSTER convention: raw shape is (N, B, T) -> transpose to (N, T, B).
    X_all = np.asarray(X_raw).transpose(0, 2, 1).astype(np.float32)
    Y_all = Y_all_raw

    N_full, T, B = X_all.shape
    classes_raw  = np.unique(Y_all)
    log(f'Full dataset: N={N_full:,}  T={T} timesteps  B={B} channels  '
        f'classes={len(classes_raw)}')
    log(f'Class distribution (raw): '
        f'{dict(zip(*np.unique(Y_all, return_counts=True)))}')

    # -- Optional stratified subsample (e.g., TimeSen2Crop -> 150k) -------------
    sub_n = cfg.get('subsample_n', None)
    if sub_n is not None:
        X_all, Y_all = stratified_subsample(
            X_all, Y_all, n_target=sub_n, seed=SPLIT_SEED)

    # -- Remap labels to contiguous integers [0..K-1] --------------------------
    classes_kept   = np.unique(Y_all)
    label_map      = {c: i for i, c in enumerate(classes_kept)}
    Y_all          = np.vectorize(label_map.get)(Y_all).astype(np.int64)
    log(f'Label remap: {label_map}')

    # -- Shuffle + 80/10/10 split (fixed SPLIT_SEED) --------------------------
    rng = np.random.default_rng(SPLIT_SEED)
    idx = rng.permutation(len(X_all))
    X, Y = X_all[idx], Y_all[idx]

    N = len(X)
    n_train = int(0.80 * N)
    n_val   = int(0.10 * N)
    X_train, Y_train = X[:n_train],              Y[:n_train]
    X_val,   Y_val   = X[n_train:n_train+n_val], Y[n_train:n_train+n_val]
    X_test,  Y_test  = X[n_train+n_val:],        Y[n_train+n_val:]

    # Per-channel normalization using TRAIN stats only.
    mean = X_train.mean(axis=0, keepdims=True).astype(np.float32)
    std  = X_train.std( axis=0, keepdims=True).astype(np.float32) + 1e-6
    X_train = (X_train - mean) / std
    X_val   = (X_val   - mean) / std
    X_test  = (X_test  - mean) / std

    log(f'Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}')
    log(f'Final class count: {len(np.unique(Y_train))}')
    return X_train, Y_train, X_val, Y_val, X_test, Y_test, T, B


def build_loaders(X_train, Y_train, X_val, Y_val):
    """Build all DataLoaders for the four custom methods."""
    _kw = dict(num_workers=0, pin_memory=True)

    train_seq_ld  = DataLoader(SeqDS(X_train, Y_train), batch_size=BATCH_SEQ,
                               shuffle=True,  drop_last=True,  **_kw)
    val_seq_ld    = DataLoader(SeqDS(X_val,   Y_val),   batch_size=BATCH_SEQ,
                               shuffle=False, **_kw)

    train_spec_ld = DataLoader(SpectralTimestampDataset(X_train),
                               batch_size=BATCH_SPEC,
                               shuffle=True,  drop_last=True,  **_kw)
    val_spec_ld   = DataLoader(SpectralTimestampDataset(X_val),
                               batch_size=BATCH_SPEC,
                               shuffle=False, **_kw)

    train_joint_ld = DataLoader(SeqDS(X_train, Y_train), batch_size=BATCH_JOINT,
                                shuffle=True,  drop_last=True,  **_kw)
    val_joint_ld   = DataLoader(SeqDS(X_val,   Y_val),   batch_size=BATCH_JOINT,
                                shuffle=False, **_kw)

    return (train_seq_ld, val_seq_ld,
            train_spec_ld, val_spec_ld,
            train_joint_ld, val_joint_ld)


# ============================================================
# MASKING FUNCTIONS  (identical to eeg_train.py)
# ============================================================

def create_two_band_masks(batch_size, num_bands, mask_prob=MASK_PROB,
                          device=DEVICE):
    num_mask = max(1, int(num_bands * mask_prob))
    m1 = torch.zeros(batch_size, num_bands, dtype=torch.bool, device=device)
    m2 = torch.zeros(batch_size, num_bands, dtype=torch.bool, device=device)
    m1.scatter_(1, torch.rand(batch_size, num_bands, device=device)
                .topk(num_mask, dim=1, largest=False).indices, True)
    m2.scatter_(1, torch.rand(batch_size, num_bands, device=device)
                .topk(num_mask, dim=1, largest=False).indices, True)
    return m1, m2


def create_band_mask(batch, T_steps, B_bands, mask_prob=MASK_PROB,
                     device=DEVICE):
    num_mask = max(1, int(B_bands * mask_prob))
    noise    = torch.rand(batch, B_bands, device=device)
    band_m   = torch.zeros(batch, B_bands, dtype=torch.bool, device=device)
    band_m.scatter_(1, noise.topk(num_mask, dim=1, largest=False).indices, True)
    return band_m.unsqueeze(1).expand(batch, T_steps, B_bands)


def create_time_mask(batch, T_steps, B_bands, mask_ratio=MASK_RATIO,
                     device=DEVICE):
    num_mask = max(1, int(T_steps * mask_ratio))
    noise    = torch.rand(batch, T_steps, device=device)
    time_m   = torch.zeros(batch, T_steps, dtype=torch.bool, device=device)
    time_m.scatter_(1, noise.topk(num_mask, dim=1, largest=False).indices, True)
    return time_m.unsqueeze(2).expand(batch, T_steps, B_bands)


def mask_timestamps(batch, T_steps, mask_ratio=MASK_RATIO, device=DEVICE):
    num_mask = max(1, int(T_steps * mask_ratio))
    m1 = torch.zeros(batch, T_steps, dtype=torch.bool, device=device)
    m2 = torch.zeros(batch, T_steps, dtype=torch.bool, device=device)
    m1.scatter_(1, torch.rand(batch, T_steps, device=device)
                .topk(num_mask, dim=1, largest=False).indices, True)
    m2.scatter_(1, torch.rand(batch, T_steps, device=device)
                .topk(num_mask, dim=1, largest=False).indices, True)
    return m1, m2


# ============================================================
# LOSS FUNCTIONS  (only NT-Xent -- global structural loss removed with 5B)
# ============================================================

def nt_xent_loss(z1, z2, temperature=TEMPERATURE):
    """NT-Xent contrastive loss. z1,z2: (batch, proj_dim) L2-normalised."""
    bs  = z1.size(0)
    z   = torch.cat([z1, z2], dim=0)
    sim = torch.matmul(z, z.T) / temperature
    sim.masked_fill_(
        torch.eye(2 * bs, device=z.device, dtype=torch.bool), -1e9)
    pos = torch.cat([torch.diag(sim, bs), torch.diag(sim, -bs)])
    return (-pos + torch.logsumexp(sim, dim=1)).mean()


# ============================================================
# UTILITIES
# ============================================================

def count_params(m) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def lr_lambda_cosine(epoch, wu=WARMUP_EPOCHS, tot=NUM_EPOCHS):
    if epoch < wu:
        return (epoch + 1) / wu
    return 0.5 * (1 + math.cos(math.pi * (epoch - wu) / max(1, tot - wu)))


def _make_opt_sch(model):
    opt = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: lr_lambda_cosine(e, WARMUP_EPOCHS, NUM_EPOCHS))
    return opt, sch


def _strip_compile_prefix(sd: dict) -> dict:
    """Remove the '_orig_mod.' prefix that torch.compile adds to state_dict keys."""
    return {k.replace('_orig_mod.', ''): v for k, v in sd.items()}


# ============================================================
# EVALUATION  (LR + KNN)  -- identical to eeg_train.py
# ============================================================

def evaluate_with_lr(tr_f, tr_y, va_f, va_y, te_f, te_y, seed=42):
    sc   = StandardScaler()
    tr_s = sc.fit_transform(tr_f)
    va_s = sc.transform(va_f)

    best_C, best_f1 = None, 0.0
    for C in [0.01, 0.1, 1.0, 10.0]:
        clf = LogisticRegression(C=C, max_iter=5000, random_state=seed)
        clf.fit(tr_s, tr_y)
        f = f1_score(va_y, clf.predict(va_s), average='macro')
        if f > best_f1:
            best_f1, best_C = f, C

    tv_f = np.concatenate([tr_f, va_f])
    tv_y = np.concatenate([tr_y, va_y])
    sc2  = StandardScaler()
    tv_s = sc2.fit_transform(tv_f)
    te_s = sc2.transform(te_f)
    clf2 = LogisticRegression(C=best_C, max_iter=5000, random_state=seed)
    clf2.fit(tv_s, tv_y)
    p = clf2.predict(te_s)
    return (accuracy_score(te_y, p),
            f1_score(te_y, p, average='macro'),
            f1_score(te_y, p, average='weighted'),
            best_C)


def evaluate_with_knn(tr_f, tr_y, te_f, te_y, k=KNN_K):
    sc   = StandardScaler()
    tr_s = sc.fit_transform(tr_f)
    te_s = sc.transform(te_f)
    knn  = KNeighborsClassifier(n_neighbors=k, metric='cosine')
    knn.fit(tr_s, tr_y)
    p = knn.predict(te_s)
    return accuracy_score(te_y, p), f1_score(te_y, p, average='macro')


# ============================================================
# RESULTS I/O
# ============================================================

_CSV_HEADER = ['model', 'lr_acc', 'lr_f1_mac', 'lr_f1_wt',
               'lr_best_C', 'knn_acc', 'knn_f1_mac']


def _csv_row(model_name, lr_acc, lr_f1m, lr_f1w, best_C, knn_acc, knn_f1m):
    return [model_name,
            f'{lr_acc:.6f}', f'{lr_f1m:.6f}', f'{lr_f1w:.6f}', str(best_C),
            f'{knn_acc:.6f}', f'{knn_f1m:.6f}']


def save_model_results(out_dir, model_name,
                       lr_acc, lr_f1m, lr_f1w, best_C, knn_acc, knn_f1m):
    path = os.path.join(out_dir, 'results.csv')
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(_CSV_HEADER)
        w.writerow(_csv_row(model_name, lr_acc, lr_f1m, lr_f1w,
                            best_C, knn_acc, knn_f1m))
    log(f'  -> results saved: {path}')


def append_summary(dataset_dir, model_name,
                   lr_acc, lr_f1m, lr_f1w, best_C, knn_acc, knn_f1m):
    path        = os.path.join(dataset_dir, 'summary_results.csv')
    write_hdr   = not os.path.exists(path)
    with open(path, 'a', newline='') as fh:
        w = csv.writer(fh)
        if write_hdr:
            w.writerow(_CSV_HEADER)
        w.writerow(_csv_row(model_name, lr_acc, lr_f1m, lr_f1w,
                            best_C, knn_acc, knn_f1m))


def run_evaluation(model_name, tr_e, va_e, te_e,
                   Y_train, Y_val, Y_test,
                   out_dir, dataset_dir):
    """Full LR + KNN evaluation pipeline."""
    log(f'\n{"-"*65}')
    log(f'  Evaluation: {model_name}')
    log(f'{"-"*65}')

    lr_acc, lr_f1m, lr_f1w, best_C = evaluate_with_lr(
        tr_e, Y_train, va_e, Y_val, te_e, Y_test)

    tv_e  = np.concatenate([tr_e, va_e])
    tv_y  = np.concatenate([Y_train, Y_val])
    knn_acc, knn_f1m = evaluate_with_knn(tv_e, tv_y, te_e, Y_test)

    log(f'  LR   -> acc={lr_acc:.4f}  F1-mac={lr_f1m:.4f}'
        f'  F1-wt={lr_f1w:.4f}  C={best_C}')
    log(f'  KNN  -> acc={knn_acc:.4f}  F1-mac={knn_f1m:.4f}')

    save_model_results(out_dir, model_name,
                       lr_acc, lr_f1m, lr_f1w, best_C, knn_acc, knn_f1m)
    append_summary(dataset_dir, model_name,
                   lr_acc, lr_f1m, lr_f1w, best_C, knn_acc, knn_f1m)

    return dict(lr_acc=lr_acc, lr_f1m=lr_f1m, lr_f1w=lr_f1w,
                best_C=best_C, knn_acc=knn_acc, knn_f1m=knn_f1m)


# ============================================================
# EMBEDDING EXTRACTORS  (identical to eeg_train.py)
# ============================================================

@torch.no_grad()
def extract_spectral_emb(mdl, X, bs=256, device=DEVICE):
    mdl.eval()
    all_e = []
    for i in range(0, len(X), bs):
        xb       = torch.tensor(X[i:i+bs]).to(device)
        bt, T_in, Bd = xb.shape
        out      = mdl(xb.reshape(bt * T_in, Bd))
        emb      = out['mean_pool'].reshape(bt, T_in, -1).mean(dim=1)
        all_e.append(emb.cpu().numpy())
    return np.concatenate(all_e)


@torch.no_grad()
def extract_temporal_emb(mdl, X, bs=256, device=DEVICE):
    mdl.eval()
    all_e = []
    for i in range(0, len(X), bs):
        xb  = torch.tensor(X[i:i+bs]).to(device)
        out = mdl(xb, timestamp_mask=None)
        all_e.append(out['mean_pool'].cpu().numpy())
    return np.concatenate(all_e)


@torch.no_grad()
def encode_sequence_spectral(spectral_mdl, x_seq, device=DEVICE):
    batch, T_steps, n_bands = x_seq.shape
    flat = x_seq.reshape(batch * T_steps, n_bands)
    out  = spectral_mdl(flat, band_mask=None)
    emb  = out['mean_pool'].reshape(batch, T_steps, -1)
    return F.normalize(emb, dim=-1)


@torch.no_grad()
def extract_st_emb(t_mdl, spec_mdl, X, bs=256, device=DEVICE):
    t_mdl.eval(); spec_mdl.eval()
    all_e = []
    for i in range(0, len(X), bs):
        xb  = torch.tensor(X[i:i+bs]).to(device)
        S   = encode_sequence_spectral(spec_mdl, xb, device)
        out = t_mdl(S, timestamp_mask=None)
        all_e.append(out['mean_pool'].cpu().numpy())
    return np.concatenate(all_e)


@torch.no_grad()
def extract_joint_emb(mdl, X, bs=256, device=DEVICE):
    mdl.eval()
    all_e = []
    for i in range(0, len(X), bs):
        xb = torch.tensor(X[i:i+bs]).to(device)
        all_e.append(mdl.extract(xb).cpu().numpy())
    return np.concatenate(all_e)


# ============================================================
# SPECTRAL PRE-COMPUTATION  (shared by SpecTemp-5A only now)
# ============================================================

def precompute_embeddings(loader, spec_frozen, device=DEVICE):
    all_S, all_y = [], []
    with torch.no_grad():
        for batch in loader:
            x_seq, y = batch
            x_seq    = x_seq.to(device)
            S        = encode_sequence_spectral(spec_frozen, x_seq, device)
            all_S.append(S.cpu())
            all_y.append(y)
    return torch.cat(all_S), torch.cat(all_y)


def build_pre_loaders(X_train, Y_train, X_val, Y_val, spec_frozen, device=DEVICE):
    log('Precomputing spectral token sequences (frozen 4L encoder) ...')

    raw_train_ld = DataLoader(
        SeqDS(X_train, Y_train), batch_size=BATCH_SEQ,
        shuffle=False, num_workers=0, pin_memory=True)
    raw_val_ld   = DataLoader(
        SeqDS(X_val, Y_val), batch_size=BATCH_SEQ,
        shuffle=False, num_workers=0, pin_memory=True)

    S_train, Y_train_t = precompute_embeddings(raw_train_ld, spec_frozen, device)
    S_val,   Y_val_t   = precompute_embeddings(raw_val_ld,   spec_frozen, device)
    log(f'  Train S: {S_train.shape}  Val S: {S_val.shape}')

    train_pre_ld = DataLoader(
        PrecomputedDataset(S_train, Y_train_t),
        batch_size=BATCH_PRE, shuffle=True, drop_last=True,
        num_workers=0, pin_memory=False)
    val_pre_ld   = DataLoader(
        PrecomputedDataset(S_val, Y_val_t),
        batch_size=BATCH_PRE, shuffle=False,
        num_workers=0, pin_memory=False)

    log(f'  Pre-loaders (BATCH_PRE={BATCH_PRE}): '
        f'train={len(train_pre_ld)}  val={len(val_pre_ld)}')
    return train_pre_ld, val_pre_ld


# ============================================================
# MODEL 1 - SpectralOnlyCNN
# ============================================================

def train_spectral_only(out_dir, dataset_dir, T, B,
                        train_spec_ld, val_spec_ld,
                        X_train, Y_train, X_val, Y_val, X_test, Y_test,
                        device=DEVICE):
    log(f'\n{"="*65}')
    log(f'MODEL 1 / 4 -- SpectralOnlyCNN ({NUM_LAYERS}L)')
    log(f'  Loss: NT-Xent (band masking)  Batch: {BATCH_SPEC}')
    log(f'{"="*65}')

    dilations = make_dilations(B, NUM_LAYERS)
    log(f'  Dilations={dilations}  RF={rf(dilations)}/{B}')

    model = SpectralOnlyCNN(
        num_bands=B, num_layers=NUM_LAYERS, dilations=dilations).to(device)
    model = torch.compile(model)
    log(f'  Params: {count_params(model):,}')

    opt, sch = _make_opt_sch(model)
    best_val, best_state, pat = float('inf'), None, 0
    t0 = time.time()

    for ep in range(1, NUM_EPOCHS + 1):
        model.train(); ep_l = 0.
        for xb in train_spec_ld:
            xb = xb.to(device)
            m1, m2 = create_two_band_masks(xb.size(0), xb.size(1),
                                           MASK_PROB, device)
            opt.zero_grad(set_to_none=True)
            with autocast('cuda', dtype=torch.bfloat16,
                          enabled=(device.type == 'cuda')):
                o1 = model(xb, band_mask=m1)
                o2 = model(xb, band_mask=m2)
                loss = nt_xent_loss(o1['z'], o2['z'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step(); ep_l += loss.item()

        model.eval(); vl = 0.
        with torch.no_grad():
            for xb in val_spec_ld:
                xb = xb.to(device)
                m1, m2 = create_two_band_masks(xb.size(0), xb.size(1),
                                               MASK_PROB, device)
                with autocast('cuda', dtype=torch.bfloat16,
                              enabled=(device.type == 'cuda')):
                    o1 = model(xb, band_mask=m1)
                    o2 = model(xb, band_mask=m2)
                    vl += nt_xent_loss(o1['z'], o2['z']).item()

        avg_t = ep_l / len(train_spec_ld)
        avg_v = vl   / len(val_spec_ld)
        sch.step()
        tag = ''
        if avg_v < best_val:
            best_val  = avg_v
            best_state = copy.deepcopy(model.state_dict())
            pat = 0; tag = '  *'
        else:
            pat += 1
        log(f'Ep {ep:3d}/{NUM_EPOCHS}  tr={avg_t:.4f}  va={avg_v:.4f}'
            f'  lr={sch.get_last_lr()[0]:.2e}{tag}')
        if pat >= PATIENCE:
            log(f'Early stop at epoch {ep}'); break

    log(f'Done -- {(time.time()-t0)/60:.1f} min')
    model.load_state_dict(best_state)
    ckpt = os.path.join(out_dir, 'model.pt')
    torch.save({'model_state_dict': best_state,
                'config': dict(num_bands=B, d_model=D_MODEL,
                               num_layers=NUM_LAYERS, dilations=dilations)},
               ckpt)
    log(f'Saved: {ckpt}')

    log('Extracting embeddings ...')
    tr_e = extract_spectral_emb(model, X_train, device=device)
    va_e = extract_spectral_emb(model, X_val,   device=device)
    te_e = extract_spectral_emb(model, X_test,  device=device)
    result = run_evaluation('SpectralOnly', tr_e, va_e, te_e,
                            Y_train, Y_val, Y_test, out_dir, dataset_dir)

    model.cpu(); del model; gc.collect(); torch.cuda.empty_cache()
    return result


# ============================================================
# MODEL 2 - TemporalOnlyContrastiveCNN
# ============================================================

def train_temporal_only(out_dir, dataset_dir, T, B,
                        train_seq_ld, val_seq_ld,
                        X_train, Y_train, X_val, Y_val, X_test, Y_test,
                        device=DEVICE):
    log(f'\n{"="*65}')
    log(f'MODEL 2 / 4 -- TemporalOnlyContrastiveCNN ({NUM_LAYERS}L)')
    log(f'  Loss: NT-Xent (timestamp masking)  Batch: {BATCH_SEQ}')
    log(f'{"="*65}')

    dilations = make_dilations(T, NUM_LAYERS)
    log(f'  Dilations={dilations}  RF={rf(dilations)}/{T}')

    model = TemporalOnlyContrastiveCNN(
        num_bands=B, timestamp=T, dilations=dilations).to(device)
    model = torch.compile(model)
    log(f'  Params: {count_params(model):,}')

    opt, sch = _make_opt_sch(model)
    best_val, best_state, pat = float('inf'), None, 0
    t0 = time.time()

    for ep in range(1, NUM_EPOCHS + 1):
        model.train(); ep_l = 0.
        for batch in train_seq_ld:
            x, _ = batch; x = x.to(device); bs = x.size(0)
            m1, m2 = mask_timestamps(bs, x.size(1), MASK_RATIO, device)
            opt.zero_grad(set_to_none=True)
            with autocast('cuda', dtype=torch.bfloat16,
                          enabled=(device.type == 'cuda')):
                o1 = model(x, timestamp_mask=m1)
                o2 = model(x, timestamp_mask=m2)
                loss = nt_xent_loss(o1['z'], o2['z'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step(); ep_l += loss.item()

        model.eval(); vl = 0.
        with torch.no_grad():
            for batch in val_seq_ld:
                x, _ = batch; x = x.to(device); bs = x.size(0)
                m1, m2 = mask_timestamps(bs, x.size(1), MASK_RATIO, device)
                with autocast('cuda', dtype=torch.bfloat16,
                              enabled=(device.type == 'cuda')):
                    o1 = model(x, timestamp_mask=m1)
                    o2 = model(x, timestamp_mask=m2)
                    vl += nt_xent_loss(o1['z'], o2['z']).item()

        avg_t = ep_l / len(train_seq_ld)
        avg_v = vl   / len(val_seq_ld)
        sch.step()
        tag = ''
        if avg_v < best_val:
            best_val  = avg_v
            best_state = copy.deepcopy(model.state_dict())
            pat = 0; tag = '  *'
        else:
            pat += 1
        log(f'Ep {ep:3d}/{NUM_EPOCHS}  tr={avg_t:.4f}  va={avg_v:.4f}'
            f'  lr={sch.get_last_lr()[0]:.2e}{tag}')
        if pat >= PATIENCE:
            log(f'Early stop at epoch {ep}'); break

    log(f'Done -- {(time.time()-t0)/60:.1f} min')
    model.load_state_dict(best_state)
    ckpt = os.path.join(out_dir, 'model.pt')
    torch.save({'model_state_dict': best_state,
                'config': dict(num_bands=B, timestamp=T, dilations=dilations)},
               ckpt)
    log(f'Saved: {ckpt}')

    log('Extracting embeddings ...')
    tr_e = extract_temporal_emb(model, X_train, device=device)
    va_e = extract_temporal_emb(model, X_val,   device=device)
    te_e = extract_temporal_emb(model, X_test,  device=device)
    result = run_evaluation('TemporalOnly', tr_e, va_e, te_e,
                            Y_train, Y_val, Y_test, out_dir, dataset_dir)

    model.cpu(); del model; gc.collect(); torch.cuda.empty_cache()
    return result


# ============================================================
# SPECTRAL STAGE-1 (4L)  -- shared frozen encoder for SpecTemp-5A
# ============================================================

def _load_frozen_stage1(dataset_dir, T, B, device=DEVICE):
    dilations = make_dilations(B, NUM_LAYERS_2S_SPEC)
    ckpt      = os.path.join(dataset_dir, 'spec_stage1_4L.pt')

    if not os.path.exists(ckpt):
        raise RuntimeError(
            'Stage-1 checkpoint not found. '
            'Call train_spectral_stage1() before this function.')

    blob = torch.load(ckpt, map_location=device)
    # Backward compatible: support both new {'model_state_dict': ..., 'config': ...}
    # format and the legacy raw state_dict format.
    if isinstance(blob, dict) and 'model_state_dict' in blob:
        sd = blob['model_state_dict']
    else:
        sd = blob
    sd = _strip_compile_prefix(sd)
    spec_frozen = SpectralOnlyCNN(
        num_bands=B, num_layers=NUM_LAYERS_2S_SPEC,
        dilations=dilations).to(device)
    spec_frozen.load_state_dict(sd)
    spec_frozen.eval()
    for p in spec_frozen.parameters():
        p.requires_grad = False
    log('4L SpectralOnlyCNN frozen and ready.')
    return spec_frozen


def train_spectral_stage1(dataset_dir, T, B,
                          train_spec_ld, val_spec_ld,
                          device=DEVICE):
    """Train 4L spectral encoder used by SpecTemp-5A."""
    dilations = make_dilations(B, NUM_LAYERS_2S_SPEC)
    ckpt      = os.path.join(dataset_dir, 'spec_stage1_4L.pt')

    if os.path.exists(ckpt):
        log(f'\nStage-1 checkpoint already exists -- skipping training: {ckpt}')
    else:
        log(f'\n{"="*65}')
        log(f'PREREQUISITE -- SpectralOnlyCNN 4L (Stage-1 for SpecTemp-5A)')
        log(f'  Dilations={dilations}  RF={rf(dilations)}/{B}  Batch={BATCH_SPEC}')
        log(f'{"="*65}')

        model = SpectralOnlyCNN(
            num_bands=B, num_layers=NUM_LAYERS_2S_SPEC,
            dilations=dilations).to(device)
        model = torch.compile(model)
        log(f'  Params: {count_params(model):,}')
        opt, sch = _make_opt_sch(model)

        best_val, best_state, pat = float('inf'), None, 0
        t0 = time.time()

        for ep in range(1, NUM_EPOCHS + 1):
            model.train(); ep_l = 0.
            for xb in train_spec_ld:
                xb = xb.to(device)
                m1, m2 = create_two_band_masks(xb.size(0), xb.size(1),
                                               MASK_PROB, device)
                opt.zero_grad(set_to_none=True)
                with autocast('cuda', dtype=torch.bfloat16,
                              enabled=(device.type == 'cuda')):
                    o1 = model(xb, band_mask=m1)
                    o2 = model(xb, band_mask=m2)
                    loss = nt_xent_loss(o1['z'], o2['z'])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step(); ep_l += loss.item()

            model.eval(); vl = 0.
            with torch.no_grad():
                for xb in val_spec_ld:
                    xb = xb.to(device)
                    m1, m2 = create_two_band_masks(xb.size(0), xb.size(1),
                                                   MASK_PROB, device)
                    with autocast('cuda', dtype=torch.bfloat16,
                                  enabled=(device.type == 'cuda')):
                        o1 = model(xb, band_mask=m1)
                        o2 = model(xb, band_mask=m2)
                        vl += nt_xent_loss(o1['z'], o2['z']).item()

            avg_t = ep_l / len(train_spec_ld)
            avg_v = vl   / len(val_spec_ld)
            sch.step()
            tag = ''
            if avg_v < best_val:
                best_val  = avg_v
                best_state = copy.deepcopy(model.state_dict())
                pat = 0; tag = '  *'
            else:
                pat += 1
            log(f'Ep {ep:3d}/{NUM_EPOCHS}  tr={avg_t:.4f}  va={avg_v:.4f}'
                f'  lr={sch.get_last_lr()[0]:.2e}{tag}')
            if pat >= PATIENCE:
                log(f'Early stop at epoch {ep}'); break

        log(f'Stage-1 done -- {(time.time()-t0)/60:.1f} min')
        model.load_state_dict(best_state)
        torch.save({'model_state_dict': best_state,
                    'config': dict(num_bands=B,
                                   num_layers=NUM_LAYERS_2S_SPEC,
                                   dilations=dilations)},
                   ckpt)
        log(f'Saved: {ckpt}')
        model.cpu(); del model; gc.collect(); torch.cuda.empty_cache()

    return _load_frozen_stage1(dataset_dir, T, B, device)


# ============================================================
# MODEL 3 - SpecTemp-5A  (contrastive only)
# ============================================================

def train_spectemp_5a(out_dir, dataset_dir, T, B,
                      spec_frozen, train_pre_ld, val_pre_ld,
                      X_train, Y_train, X_val, Y_val, X_test, Y_test,
                      device=DEVICE):
    log(f'\n{"="*65}')
    log(f'MODEL 3 / 4 -- SpecTemp-5A (Contrastive only)')
    log(f'  Loss: Lcon = NT-Xent  Batch: {BATCH_PRE}')
    log(f'{"="*65}')

    dilations = make_dilations(T, NUM_LAYERS_2S_TEMP)
    model = TemporalCNNStage2(
        d_model=D_MODEL, timestamp=T, dilations=dilations).to(device)
    model = torch.compile(model)
    log(f'  Params: {count_params(model):,}  Dilations={dilations}')

    opt, sch = _make_opt_sch(model)
    best_val, best_state, pat = float('inf'), None, 0
    t0 = time.time()

    for ep in range(1, NUM_EPOCHS + 1):
        model.train(); ep_l = 0.
        for S_batch, _ in train_pre_ld:
            S_batch = S_batch.to(device)
            bs      = S_batch.size(0)
            m1, m2  = mask_timestamps(bs, S_batch.size(1), MASK_RATIO, device)
            opt.zero_grad(set_to_none=True)
            with autocast('cuda', dtype=torch.bfloat16,
                          enabled=(device.type == 'cuda')):
                o1 = model(S_batch, timestamp_mask=m1)
                o2 = model(S_batch, timestamp_mask=m2)
                loss = nt_xent_loss(o1['z'], o2['z'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step(); ep_l += loss.item()

        model.eval(); vl = 0.
        with torch.no_grad():
            for S_batch, _ in val_pre_ld:
                S_batch = S_batch.to(device)
                bs      = S_batch.size(0)
                m1, m2  = mask_timestamps(bs, S_batch.size(1), MASK_RATIO, device)
                with autocast('cuda', dtype=torch.bfloat16,
                              enabled=(device.type == 'cuda')):
                    o1 = model(S_batch, timestamp_mask=m1)
                    o2 = model(S_batch, timestamp_mask=m2)
                    vl += nt_xent_loss(o1['z'], o2['z']).item()

        avg_t = ep_l / len(train_pre_ld)
        avg_v = vl   / len(val_pre_ld)
        sch.step()
        tag = ''
        if avg_v < best_val:
            best_val  = avg_v
            best_state = copy.deepcopy(model.state_dict())
            pat = 0; tag = '  *'
        else:
            pat += 1
        log(f'Ep {ep:3d}/{NUM_EPOCHS}  tr={avg_t:.4f}  va={avg_v:.4f}'
            f'  lr={sch.get_last_lr()[0]:.2e}{tag}')
        if pat >= PATIENCE:
            log(f'Early stop at epoch {ep}'); break

    log(f'Done -- {(time.time()-t0)/60:.1f} min')
    model.load_state_dict(best_state)
    ckpt = os.path.join(out_dir, 'model.pt')
    torch.save({'model_state_dict': best_state,
                'config': dict(d_model=D_MODEL, timestamp=T,
                               dilations=dilations)},
               ckpt)
    log(f'Saved: {ckpt}')

    log('Extracting embeddings ...')
    tr_e = extract_st_emb(model, spec_frozen, X_train, device=device)
    va_e = extract_st_emb(model, spec_frozen, X_val,   device=device)
    te_e = extract_st_emb(model, spec_frozen, X_test,  device=device)
    result = run_evaluation('SpecTemp-5A', tr_e, va_e, te_e,
                            Y_train, Y_val, Y_test, out_dir, dataset_dir)

    model.cpu(); del model; gc.collect(); torch.cuda.empty_cache()
    return result


# ============================================================
# MODEL 4 - JointCNN
# ============================================================

def train_joint(out_dir, dataset_dir, T, B,
                train_joint_ld, val_joint_ld,
                X_train, Y_train, X_val, Y_val, X_test, Y_test,
                device=DEVICE):
    log(f'\n{"="*65}')
    log(f'MODEL 4 / 4 -- JointCNN ({JOINT_LAYERS}L, 2-D)')
    log(f'  Loss: NT-Xent (band∪time masking @ rate={JOINT_MASK_RATE})'
        f'  Batch: {BATCH_JOINT}')
    log(f'{"="*65}')

    dilations   = make_dilations(T, JOINT_LAYERS)   # time-axis dilations
    dilations_b = make_dilations(B, JOINT_LAYERS)   # band-axis dilations
    log(f'  Dilations(T)={dilations}    RF={rf(dilations)}/{T}')
    log(f'  Dilations(B)={dilations_b}  RF={rf(dilations_b)}/{B}')

    model = JointCNN(
        T_dim=T, B_dim=B, num_layers=JOINT_LAYERS,
        dilations_t=dilations,
        dilations_b=dilations_b).to(device)
    model = torch.compile(model)
    log(f'  Params: {count_params(model):,}')

    opt, sch = _make_opt_sch(model)
    best_val, best_state, pat = float('inf'), None, 0
    t0 = time.time()

    for ep in range(1, NUM_EPOCHS + 1):
        model.train(); ep_l = 0.
        for batch in train_joint_ld:
            x, _ = batch if isinstance(batch, (list, tuple)) else (batch, None)
            x    = x.to(device); bs = x.size(0)
            bm1  = create_band_mask(bs, x.size(1), x.size(2), JOINT_MASK_RATE, device)
            bm2  = create_band_mask(bs, x.size(1), x.size(2), JOINT_MASK_RATE, device)
            tm1  = create_time_mask(bs, x.size(1), x.size(2), JOINT_MASK_RATE, device)
            tm2  = create_time_mask(bs, x.size(1), x.size(2), JOINT_MASK_RATE, device)
            m1   = bm1 | tm1; m2 = bm2 | tm2
            opt.zero_grad(set_to_none=True)
            with autocast('cuda', dtype=torch.bfloat16,
                          enabled=(device.type == 'cuda')):
                o1 = model(x, mask=m1)
                o2 = model(x, mask=m2)
                loss = nt_xent_loss(o1['z'], o2['z'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step(); ep_l += loss.item()

        model.eval(); vl = 0.
        with torch.no_grad():
            for batch in val_joint_ld:
                x, _ = batch if isinstance(batch, (list, tuple)) else (batch, None)
                x    = x.to(device); bs = x.size(0)
                bm1  = create_band_mask(bs, x.size(1), x.size(2), JOINT_MASK_RATE, device)
                bm2  = create_band_mask(bs, x.size(1), x.size(2), JOINT_MASK_RATE, device)
                tm1  = create_time_mask(bs, x.size(1), x.size(2), JOINT_MASK_RATE, device)
                tm2  = create_time_mask(bs, x.size(1), x.size(2), JOINT_MASK_RATE, device)
                m1   = bm1 | tm1; m2 = bm2 | tm2
                with autocast('cuda', dtype=torch.bfloat16,
                              enabled=(device.type == 'cuda')):
                    o1 = model(x, mask=m1)
                    o2 = model(x, mask=m2)
                    vl += nt_xent_loss(o1['z'], o2['z']).item()

        avg_t = ep_l / len(train_joint_ld)
        avg_v = vl   / len(val_joint_ld)
        sch.step()
        tag = ''
        if avg_v < best_val:
            best_val  = avg_v
            best_state = copy.deepcopy(model.state_dict())
            pat = 0; tag = '  *'
        else:
            pat += 1
        log(f'Ep {ep:3d}/{NUM_EPOCHS}  tr={avg_t:.4f}  va={avg_v:.4f}'
            f'  lr={sch.get_last_lr()[0]:.2e}{tag}')
        if pat >= PATIENCE:
            log(f'Early stop at epoch {ep}'); break

    log(f'Done -- {(time.time()-t0)/60:.1f} min')
    model.load_state_dict(best_state)
    ckpt = os.path.join(out_dir, 'model.pt')
    torch.save({'model_state_dict': best_state,
                'config': dict(T_dim=T, B_dim=B, num_layers=JOINT_LAYERS,
                               dilations_t=dilations,
                               dilations_b=dilations_b,
                               joint_mask_rate=JOINT_MASK_RATE)},
               ckpt)
    log(f'Saved: {ckpt}')

    log('Extracting embeddings ...')
    tr_e = extract_joint_emb(model, X_train, device=device)
    va_e = extract_joint_emb(model, X_val,   device=device)
    te_e = extract_joint_emb(model, X_test,  device=device)
    result = run_evaluation('JointCNN', tr_e, va_e, te_e,
                            Y_train, Y_val, Y_test, out_dir, dataset_dir)

    model.cpu(); del model; gc.collect(); torch.cuda.empty_cache()
    return result


# ============================================================
# MODEL 5 - TS2Vec  (official TS2Vec, integrated as part of the pipeline)
# ============================================================

def _ensure_ts2vec_importable():
    """Make local TS2Vec repo discoverable if it sits beside this script."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for p in [os.path.join(os.getcwd(), 'ts2vec'),
              os.path.join(script_dir, 'ts2vec')]:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def train_ts2vec(out_dir, dataset_dir, T, B, dataset_name,
                 X_train, Y_train, X_val, Y_val, X_test, Y_test,
                 device=DEVICE):
    log(f'\n{"="*65}')
    log(f'MODEL 5 / 4+1 -- TS2Vec (official baseline, depth={NUM_LAYERS})')
    log(f'  D_MODEL={D_MODEL}  HIDDEN={D_MODEL}  Batch={BATCH_TS2VEC}')
    log(f'{"="*65}')

    _ensure_ts2vec_importable()
    try:
        import ts2vec  # noqa: F401
        from ts2vec import TS2Vec
    except Exception as e:
        log(f'  WARNING: TS2Vec not importable -- skipping. ({e})')
        return None

    ts2vec_device = 'cuda' if device.type == 'cuda' else 'cpu'
    model = TS2Vec(
        input_dims=B,
        output_dims=D_MODEL,
        hidden_dims=D_MODEL,
        depth=NUM_LAYERS,
        device=ts2vec_device,
        lr=LR,
        batch_size=BATCH_TS2VEC,
    )

    t0 = time.time()
    log('Starting TS2Vec training ...')
    model.fit(X_train, n_epochs=NUM_EPOCHS, verbose=True)
    log(f'TS2Vec training done -- {(time.time()-t0)/60:.1f} min')

    # -- Save model + config ---------------------------------------------------
    model_path = os.path.join(out_dir, 'model.pt')
    if hasattr(model, 'save'):
        model.save(model_path)
    else:
        torch.save(model.net.state_dict(), model_path)
    torch.save({
        'dataset': dataset_name,
        'input_dims': B, 'output_dims': D_MODEL,
        'hidden_dims': D_MODEL, 'depth': NUM_LAYERS,
        'lr': LR, 'batch_size': BATCH_TS2VEC,
        'epochs': NUM_EPOCHS, 'T': T, 'B': B,
        'split_seed': SPLIT_SEED,
    }, os.path.join(out_dir, 'config.pt'))
    log(f'Model saved : {model_path}')

    # -- Encode + evaluate -----------------------------------------------------
    log('Extracting TS2Vec embeddings (encoding_window="full_series") ...')
    tr_e = model.encode(X_train, encoding_window='full_series')
    va_e = model.encode(X_val,   encoding_window='full_series')
    te_e = model.encode(X_test,  encoding_window='full_series')

    if tr_e.ndim == 3:
        log(f'Encode returned 3D embeddings {tr_e.shape}; mean-pooling over time.')
        tr_e = tr_e.mean(axis=1)
        va_e = va_e.mean(axis=1)
        te_e = te_e.mean(axis=1)
    tr_e = tr_e.astype(np.float32)
    va_e = va_e.astype(np.float32)
    te_e = te_e.astype(np.float32)
    log(f'Embedding shapes: train={tr_e.shape}  val={va_e.shape}  test={te_e.shape}')

    np.save(os.path.join(out_dir, 'train_embeddings.npy'), tr_e)
    np.save(os.path.join(out_dir, 'val_embeddings.npy'),   va_e)
    np.save(os.path.join(out_dir, 'test_embeddings.npy'),  te_e)
    np.save(os.path.join(out_dir, 'labels_train.npy'),     Y_train)
    np.save(os.path.join(out_dir, 'labels_val.npy'),       Y_val)
    np.save(os.path.join(out_dir, 'labels_test.npy'),      Y_test)

    result = run_evaluation('TS2Vec', tr_e, va_e, te_e,
                            Y_train, Y_val, Y_test, out_dir, dataset_dir)
    return result


# ============================================================
# FINAL SUMMARY PRINTER
# ============================================================

def print_summary(all_results: dict, dataset_name: str) -> None:
    hdr = (f'{"Model":<22} {"LR-Acc":>8} {"LR-F1mac":>9}'
           f' {"LR-F1wt":>8} {"KNN-Acc":>8} {"KNN-F1mac":>10} {"C":>6}')
    log(f'\n{"="*95}')
    log(f'FINAL SUMMARY -- {dataset_name.upper()}')
    log(f'{"="*95}')
    log(hdr)
    log('-' * 95)
    for mname, r in all_results.items():
        if r is None:
            log(f'{mname:<22}  (skipped)')
            continue
        log(f'{mname:<22} {r["lr_acc"]:>8.4f} {r["lr_f1m"]:>9.4f}'
            f' {r["lr_f1w"]:>8.4f} {r["knn_acc"]:>8.4f}'
            f' {r["knn_f1m"]:>10.4f} {r["best_C"]:>6}')
    log('=' * 95)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='Thesis SSL training -- SpectralOnly, TemporalOnly, '
                    'SpecTemp-5A, JointCNN, and TS2Vec for one dataset.')
    parser.add_argument('--dataset', required=True,
                        choices=list(DATASET_CONFIGS.keys()),
                        help='Dataset name (dreamera | dreamerv | crowdsourced | stew)')
    parser.add_argument('--output_base', default='Master_thesis',
                        help='Base output directory (default: Master_thesis)')
    parser.add_argument('--train_seed', type=int, default=0,
                        help='Seed for model init / data ordering / masking '
                             '(default: 0). Data split seed is FIXED at 42.')
    parser.add_argument('--skip_ts2vec', action='store_true',
                        help='Skip TS2Vec training (e.g., if env lacks the repo).')
    args = parser.parse_args()

    set_train_seed(args.train_seed)

    dataset_name = args.dataset.lower()
    apply_batch_overrides(dataset_name)
    seed_tag     = f'seed_{args.train_seed}'
    dataset_dir  = os.path.join(args.output_base, dataset_name, seed_tag)
    os.makedirs(dataset_dir, exist_ok=True)

    # -- Header ----------------------------------------------------------------
    log(f'{"="*72}')
    log(f'  Thesis SSL training (4 custom + TS2Vec)')
    log(f'  Dataset     : {dataset_name}')
    log(f'  Train seed  : {args.train_seed}    (split seed fixed = {SPLIT_SEED})')
    log(f'  Output base : {dataset_dir}')
    log(f'  Device      : {DEVICE}')
    if DEVICE.type == 'cuda':
        log(f'  GPU         : {torch.cuda.get_device_name(0)}')
    log(f'  Batch sizes : SPEC={BATCH_SPEC}  SEQ={BATCH_SEQ}'
        f'  PRE={BATCH_PRE}  JOINT={BATCH_JOINT}  TS2VEC={BATCH_TS2VEC}')
    log(f'  LR={LR}  Epochs={NUM_EPOCHS}  Patience={PATIENCE}')
    log(f'{"="*72}')

    # -- Data ------------------------------------------------------------------
    (X_train, Y_train, X_val, Y_val, X_test, Y_test, T, B) = \
        load_dataset(dataset_name)

    (train_seq_ld, val_seq_ld,
     train_spec_ld, val_spec_ld,
     train_joint_ld, val_joint_ld) = build_loaders(X_train, Y_train, X_val, Y_val)

    log(f'\nLoader summary:')
    log(f'  train_spec_ld  (BATCH_SPEC={BATCH_SPEC})  -> {len(train_spec_ld):,} batches')
    log(f'  train_seq_ld   (BATCH_SEQ={BATCH_SEQ})    -> {len(train_seq_ld):,} batches')
    log(f'  train_joint_ld (BATCH_JOINT={BATCH_JOINT})  -> {len(train_joint_ld):,} batches')

    all_results = {}

    # -- Model 1: SpectralOnly -------------------------------------------------
    m1_dir = os.path.join(dataset_dir, 'spectral_only')
    os.makedirs(m1_dir, exist_ok=True)
    all_results['SpectralOnly'] = train_spectral_only(
        m1_dir, dataset_dir, T, B,
        train_spec_ld, val_spec_ld,
        X_train, Y_train, X_val, Y_val, X_test, Y_test)

    # -- Model 2: TemporalOnly -------------------------------------------------
    m2_dir = os.path.join(dataset_dir, 'temporal_only')
    os.makedirs(m2_dir, exist_ok=True)
    all_results['TemporalOnly'] = train_temporal_only(
        m2_dir, dataset_dir, T, B,
        train_seq_ld, val_seq_ld,
        X_train, Y_train, X_val, Y_val, X_test, Y_test)

    # -- Shared stage-1 + precompute (Model 3 only) ----------------------------
    spec_frozen = train_spectral_stage1(
        dataset_dir, T, B, train_spec_ld, val_spec_ld)

    train_pre_ld, val_pre_ld = build_pre_loaders(
        X_train, Y_train, X_val, Y_val, spec_frozen)

    # -- Model 3: SpecTemp-5A --------------------------------------------------
    m3_dir = os.path.join(dataset_dir, 'spectemp_5a')
    os.makedirs(m3_dir, exist_ok=True)
    all_results['SpecTemp-5A'] = train_spectemp_5a(
        m3_dir, dataset_dir, T, B,
        spec_frozen, train_pre_ld, val_pre_ld,
        X_train, Y_train, X_val, Y_val, X_test, Y_test)

    # free frozen encoder + precomputed tensors before JointCNN (memory-heavy)
    spec_frozen.cpu(); del spec_frozen
    del train_pre_ld, val_pre_ld
    gc.collect(); torch.cuda.empty_cache()

    # -- Model 4: JointCNN -----------------------------------------------------
    m4_dir = os.path.join(dataset_dir, 'joint')
    os.makedirs(m4_dir, exist_ok=True)
    all_results['JointCNN'] = train_joint(
        m4_dir, dataset_dir, T, B,
        train_joint_ld, val_joint_ld,
        X_train, Y_train, X_val, Y_val, X_test, Y_test)

    # -- Model 5: TS2Vec -------------------------------------------------------
    if not args.skip_ts2vec:
        m5_dir = os.path.join(dataset_dir, 'ts2vec')
        os.makedirs(m5_dir, exist_ok=True)
        all_results['TS2Vec'] = train_ts2vec(
            m5_dir, dataset_dir, T, B, dataset_name,
            X_train, Y_train, X_val, Y_val, X_test, Y_test)
    else:
        log('\nSkipping TS2Vec (--skip_ts2vec set).')
        all_results['TS2Vec'] = None

    # -- Summary ---------------------------------------------------------------
    print_summary(all_results, dataset_name)
    log(f'\nAll models complete. Results in: {dataset_dir}')
    log(f'Summary CSV : {os.path.join(dataset_dir, "summary_results.csv")}')


if __name__ == '__main__':
    main()
