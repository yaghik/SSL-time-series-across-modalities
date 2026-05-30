#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
thesis_utils.py

Shared infrastructure for the hypothesis and ablation scripts (h1.py ... h5.py,
ablations/a1.py ... a4.py).

Provides:
    - DATASET_CONFIGS, METHOD_COLORS, sweep grids
    - load_dataset()                  -- MONSTER multi-class loader
    - load_all_models_for_seed()      -- load all 5 models for one (dataset, seed)
    - make_embed_fn()                 -- unified (X, dropped_bands, dropped_steps) interface
    - eval_lr() / eval_knn() / nn_mismatch() / safe_silhouette() / linear_cka()
    - sample_band_drop() / sample_time_drop()
    - EmbeddingCache for per-(model, seed, split) caching
    - plot_method_agreement_heatmap()  shared plot helper
    - prepare_dataset_and_models()     -- single entry point per (dataset, seeds, device)

Mask-token convention (per H1 / H4):
    - SpectralOnly:   trained band mask_token   for band drops
    - TemporalOnly:   trained timestep mask_token for time drops;
                      for BAND drops, ALL timesteps replaced by mask_token
                      (all timesteps replaced by the mask token; see thesis discussion)
    - SpecTemp-5A:    band mask_token in stage 1; timestep mask_token in stage 2
    - JointCNN:       2D mask_token covers both axes
    - TS2Vec:         zero-fill (no mask token)
"""

import os
import sys
import gc
import csv
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable
import time 

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, silhouette_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({
    'figure.dpi':       100,
    'savefig.dpi':      300,
    'savefig.bbox':     'tight',
    'font.size':        10,
    'axes.titlesize':   11,
    'axes.labelsize':   10,
    'legend.fontsize':  9,
    'xtick.labelsize':  9,
    'ytick.labelsize':  9,
    'pdf.fonttype':     42,
    'ps.fonttype':      42,
})

warnings.filterwarnings('ignore')

# -- Make local TS2Vec repo discoverable ---------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for p in [os.path.join(os.getcwd(), 'ts2vec'), os.path.join(SCRIPT_DIR, 'ts2vec')]:
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from models import (
    SpectralOnlyCNN,
    TemporalOnlyContrastiveCNN,
    TemporalCNNStage2,
    JointCNN,
    make_dilations,
)


# ============================================================
# CONFIG  (must match training-time values in eeg_train_thesis.py)
# ============================================================

DATASET_CONFIGS = {
    'crowdsourced': {'repo_id': 'monster-monash/CrowdSourced',
                     'X_file': 'CrowdSourced_X.npy',
                     'y_file': 'CrowdSourced_y.npy',
                     'modality': 'eeg'},
    'stew':         {'repo_id': 'monster-monash/STEW',
                     'X_file': 'STEW_X.npy',
                     'y_file': 'STEW_y.npy',
                     'modality': 'eeg'},
    'opportunity':  {'repo_id': 'monster-monash/Opportunity',
                     'X_file': 'Opportunity_X.npy',
                     'y_file': 'Opportunity_y.npy',
                     'modality': 'har'},
    'pamap2':       {'repo_id': 'monster-monash/PAMAP2',
                     'X_file': 'PAMAP2_X.npy',
                     'y_file': 'PAMAP2_y.npy',
                     'modality': 'har'},
    'tiselac':      {'repo_id': 'monster-monash/Tiselac',
                     'X_file': 'Tiselac_X.npy',
                     'y_file': 'Tiselac_y.npy',
                     'modality': 'satellite'},
    'timesen2crop': {'repo_id': 'monster-monash/TimeSen2Crop',
                     'X_file': 'TimeSen2Crop_X.npy',
                     'y_file': 'TimeSen2Crop_y.npy',
                     'modality': 'satellite',
                     'subsample_n': 150_000},
}

# Architecture (must match training)
D_MODEL              = 128
D_FF                 = 4 * D_MODEL
PROJ_DIM             = 128
DROPOUT              = 0.1
NUM_LAYERS           = 8
NUM_LAYERS_2S_SPEC   = 4
NUM_LAYERS_2S_TEMP   = 4
JOINT_LAYERS         = 8

# Eval
SPLIT_SEED           = 42
KNN_K                = 5
C_GRID               = [0.01, 0.1, 1.0, 10.0]
BATCH_EMB            = 256

# Sweep grids (overridable from CLI in each hypothesis script)
BAND_DROP_RATES      = [0.0, 0.1, 0.2, 0.3, 0.5]
TIME_DROP_RATES      = [0.0, 0.1, 0.2, 0.3, 0.5]
LABEL_FRACS          = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
LABEL_REPEATS        = 3
N_CORRUPTION_SEEDS   = 5

# Method registry
# - TRAINED_MODELS: methods that have a model.pt and a torch embed_fn (can run
#   corruption sweeps in H1/H4)
# - FEATURE_ONLY_MODELS: methods that only have precomputed features on disk
#   (MiniRocket). These appear in clean_embs and participate in H2/H3/H5,
#   but are correctly skipped from corruption sweeps in H1/H4 because they
#   have no learnable mask-token mechanism to evaluate against.
TRAINED_MODELS       = ['SpectralOnly', 'TemporalOnly', 'SpecTemp-5A', 'JointCNN', 'TS2Vec']
FEATURE_ONLY_MODELS  = ['MiniRocket']
ALL_METHODS          = TRAINED_MODELS + FEATURE_ONLY_MODELS
MODEL_FOLDERS  = {
    'SpectralOnly':  'spectral_only',
    'TemporalOnly':  'temporal_only',
    'SpecTemp-5A':   'spectemp_5a',
    'JointCNN':      'joint',
    'TS2Vec':        'ts2vec',
    # MiniRocket is special: lives under a separate root with features_*.npy
    # -- see load_minirocket_features() and DEFAULT_MINIROCKET_ROOT.
    'MiniRocket':    None,
}
DEFAULT_MINIROCKET_ROOT = 'minirocket'
METHOD_COLORS = {
    'SpectralOnly':  '#1f77b4',
    'TemporalOnly':  '#ff7f0e',
    'SpecTemp-5A':   '#2ca02c',
    'JointCNN':      '#d62728',
    'TS2Vec':        '#9467bd',
    'MiniRocket':    '#8c564b',
}
MODALITY_ORDER = ['eeg', 'har', 'satellite']


# ============================================================
# UTILITIES
# ============================================================

def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def write_csv(path: str, rows: List[dict], header: Optional[List[str]] = None) -> None:
    if not rows:
        return
    ensure_dir(os.path.dirname(path))
    if header is None:
        header = list(rows[0].keys())
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=header, extrasaction='ignore')
        w.writeheader()
        for row in rows:
            w.writerow(row)
    log(f'    saved {path}')


def stratified_subsample(X: np.ndarray, Y: np.ndarray, n_target: int, seed: int):
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(Y, return_counts=True)
    if n_target >= len(Y):
        return X, Y
    selected = []
    for cls, cls_n in zip(classes, counts):
        cls_idx = np.where(Y == cls)[0]
        n_per   = max(1, int(round(cls_n * n_target / len(Y))))
        n_per   = min(n_per, len(cls_idx))
        selected.append(rng.choice(cls_idx, size=n_per, replace=False))
    selected = np.concatenate(selected)
    rng.shuffle(selected)
    return X[selected], Y[selected]


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset(dataset_name: str):
    """Returns (X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B, n_classes)."""
    cfg = DATASET_CONFIGS[dataset_name.lower()]
    log(f'Loading {dataset_name} from {cfg["repo_id"]} ...')

    path_x = hf_hub_download(repo_id=cfg['repo_id'], filename=cfg['X_file'],
                             repo_type='dataset')
    path_y = hf_hub_download(repo_id=cfg['repo_id'], filename=cfg['y_file'],
                             repo_type='dataset')

    X_all = np.asarray(np.load(path_x, mmap_mode='r')).transpose(0, 2, 1).astype(np.float32)
    Y_all = np.asarray(np.load(path_y, mmap_mode='r'))

    sub_n = cfg.get('subsample_n')
    if sub_n is not None:
        X_all, Y_all = stratified_subsample(X_all, Y_all, sub_n, SPLIT_SEED)

    classes_kept = np.unique(Y_all)
    label_map    = {c: i for i, c in enumerate(classes_kept)}
    Y_all        = np.vectorize(label_map.get)(Y_all).astype(np.int64)

    rng = np.random.default_rng(SPLIT_SEED)
    idx = rng.permutation(len(X_all))
    X, Y = X_all[idx], Y_all[idx]
    n_train = int(0.80 * len(X))
    n_val   = int(0.10 * len(X))
    X_tr, Y_tr = X[:n_train],              Y[:n_train]
    X_va, Y_va = X[n_train:n_train+n_val], Y[n_train:n_train+n_val]
    X_te, Y_te = X[n_train+n_val:],        Y[n_train+n_val:]

    mean = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    std  = X_tr.std( axis=0, keepdims=True).astype(np.float32) + 1e-6
    X_tr = (X_tr - mean) / std
    X_va = (X_va - mean) / std
    X_te = (X_te - mean) / std

    T, B = X_tr.shape[1], X_tr.shape[2]
    n_classes = len(np.unique(Y_tr))
    log(f'  train={X_tr.shape}  val={X_va.shape}  test={X_te.shape}  '
        f'classes={n_classes}  modality={cfg["modality"]}')
    return X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B, n_classes


# ============================================================
# MODEL LOADING
# ============================================================

def clean_state_dict(sd):
    if isinstance(sd, dict):
        if 'model_state_dict' in sd:
            sd = sd['model_state_dict']
        elif 'state_dict' in sd:
            sd = sd['state_dict']
    return {k.replace('_orig_mod.', ''): v for k, v in sd.items()}


def load_torch_state(model, path, device):
    raw = torch.load(path, map_location=device)
    sd  = clean_state_dict(raw)
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model


def build_model(model_name: str, T: int, B: int, device, num_layers_override=None):
    if model_name == 'SpectralOnly':
        nl = num_layers_override or NUM_LAYERS
        return SpectralOnlyCNN(num_bands=B, d_model=D_MODEL, num_layers=nl,
                               d_ff=D_FF, dropout=DROPOUT, proj_dim=PROJ_DIM,
                               dilations=make_dilations(B, nl)).to(device)
    elif model_name == 'TemporalOnly':
        return TemporalOnlyContrastiveCNN(num_bands=B, d_model=D_MODEL,
                                          num_layers=NUM_LAYERS,
                                          d_ff=D_FF, dropout=DROPOUT,
                                          proj_dim=PROJ_DIM, timestamp=T,
                                          dilations=make_dilations(T, NUM_LAYERS)).to(device)
    elif model_name == 'SpecTemp-5A':
        return TemporalCNNStage2(d_model=D_MODEL, num_layers=NUM_LAYERS_2S_TEMP,
                                 d_ff=D_FF, dropout=DROPOUT, proj_dim=PROJ_DIM,
                                 timestamp=T,
                                 dilations=make_dilations(T, NUM_LAYERS_2S_TEMP)).to(device)
    elif model_name == 'JointCNN':
        return JointCNN(T_dim=T, B_dim=B, d_model=D_MODEL, num_layers=JOINT_LAYERS,
                        d_ff=D_FF, dropout=DROPOUT, proj_dim=PROJ_DIM,
                        dilations_t=make_dilations(T, JOINT_LAYERS)).to(device)
    else:
        raise ValueError(f'Unknown model_name {model_name}')


def load_ts2vec(path: str, B: int, device):
    try:
        from ts2vec import TS2Vec
    except ImportError as e:
        raise ImportError('TS2Vec not importable. Clone official repo into ./ts2vec/') from e
    # IMPORTANT: hidden_dims=D_MODEL (not D_MODEL*4) to match the fairness-fixed
    # training in eeg_train_thesis.py. The original TS2Vec default was 4×D_MODEL,
    # which gave it a 4× parameter advantage over the custom SSL methods. The
    # training script was updated to use D_MODEL; this loader must match, or
    # the saved weights will not align with the architecture and inference will
    # silently produce garbage.
    model = TS2Vec(input_dims=B, output_dims=D_MODEL, hidden_dims=D_MODEL,
                   depth=NUM_LAYERS, device='cuda' if device.type=='cuda' else 'cpu',
                   lr=1e-4, batch_size=128)
    try:
        model.load(path)
    except Exception:
        raw = torch.load(path, map_location=device)
        model.net.load_state_dict(clean_state_dict(raw), strict=False)
    return model


def load_all_models_for_seed(dataset: str, seed: int, T: int, B: int,
                             results_root: str, device) -> Dict[str, object]:
    seed_dir = os.path.join(results_root, dataset, f'seed_{seed}')
    models   = {}

    for name in ['SpectralOnly', 'TemporalOnly', 'JointCNN']:
        ckpt = os.path.join(seed_dir, MODEL_FOLDERS[name], 'model.pt')
        if os.path.exists(ckpt):
            m = build_model(name, T, B, device)
            models[name] = load_torch_state(m, ckpt, device)
        else:
            log(f'  [skip] {name} seed_{seed}: {ckpt} missing')

    stage1_ckpt = os.path.join(seed_dir, 'spec_stage1_4L.pt')
    stage2_ckpt = os.path.join(seed_dir, MODEL_FOLDERS['SpecTemp-5A'], 'model.pt')
    if os.path.exists(stage1_ckpt) and os.path.exists(stage2_ckpt):
        spec1 = build_model('SpectralOnly', T, B, device,
                            num_layers_override=NUM_LAYERS_2S_SPEC)
        spec1 = load_torch_state(spec1, stage1_ckpt, device)
        for p in spec1.parameters():
            p.requires_grad = False
        stage2 = build_model('SpecTemp-5A', T, B, device)
        stage2 = load_torch_state(stage2, stage2_ckpt, device)
        models['SpecTemp-5A'] = (stage2, spec1)
    else:
        log(f'  [skip] SpecTemp-5A seed_{seed}: missing stage1 or stage2 checkpoint')

    ts2vec_ckpt = os.path.join(seed_dir, MODEL_FOLDERS['TS2Vec'], 'model.pt')
    if os.path.exists(ts2vec_ckpt):
        try:
            models['TS2Vec'] = load_ts2vec(ts2vec_ckpt, B, device)
        except Exception as e:
            log(f'  [skip] TS2Vec seed_{seed}: {e}')

    return models


def load_minirocket_features(dataset: str, seed: int, minirocket_root: str
                             ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Load precomputed MiniRocket features for a given (dataset, seed).

    Looks at:
        {minirocket_root}/{dataset}/seed_{seed}/features_{train,val,test}.npy

    Returns (F_train, F_val, F_test) as float32, or None if the directory or
    any file is missing. Caller decides whether absence is fatal or just a skip.

    These features are deterministic given (train_seed, kernel_count) -- the
    upstream MiniRocket extraction script saved them so they can be reused
    across hypothesis scripts without recomputing.
    """
    seed_dir = os.path.join(minirocket_root, dataset, f'seed_{seed}')
    paths = {
        split: os.path.join(seed_dir, f'features_{split}.npy')
        for split in ('train', 'val', 'test')
    }
    if not all(os.path.exists(p) for p in paths.values()):
        return None
    try:
        return (np.load(paths['train']).astype(np.float32),
                np.load(paths['val']).astype(np.float32),
                np.load(paths['test']).astype(np.float32))
    except Exception as e:
        log(f'  [warn] MiniRocket features at {seed_dir} unreadable: {e}')
        return None


# ============================================================
# EMBEDDING EXTRACTION
# ============================================================
# Mask-token convention summary (matches user instruction):
#   SpectralOnly  : trained band mask_token for band drops
#   TemporalOnly  : trained timestep mask_token. For BAND drops, mask_token is
#                   applied at ALL timesteps (since model lacks band-level masking).
#                   All timesteps replaced by the mask token (fully masked input).
#   SpecTemp-5A   : band mask_token (stage 1) + timestep mask_token (stage 2)
#   JointCNN      : 2D mask_token covers both axes
#   TS2Vec        : zero-fill (no mask token)
# ------------------------------------------------------------

@torch.no_grad()
def embed_spectral(model, X, device, dropped_bands=None, dropped_steps=None,
                   batch_size=BATCH_EMB):
    """SpectralOnly -- band mask_token; time drops via zero-fill (no time token)."""
    model.eval(); outs = []
    Xc = X
    if dropped_steps:
        Xc = Xc.copy() if Xc is X else Xc
        Xc[:, dropped_steps, :] = 0.0
    for i in range(0, len(Xc), batch_size):
        xb = torch.from_numpy(Xc[i:i+batch_size]).float().to(device)
        n, T, B = xb.shape
        flat = xb.reshape(n * T, B)
        if dropped_bands:
            band_mask = torch.zeros(n * T, B, dtype=torch.bool, device=device)
            band_mask[:, dropped_bands] = True
            out = model(flat, band_mask=band_mask)
        else:
            out = model(flat, band_mask=None)
        e = out['mean_pool'].reshape(n, T, -1).mean(dim=1)
        outs.append(e.cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


@torch.no_grad()
def embed_temporal(model, X, device, dropped_bands=None, dropped_steps=None,
                   batch_size=BATCH_EMB):
    """TemporalOnly -- timestep mask_token. For BAND drops, mask all timesteps."""
    model.eval(); outs = []
    Xc = X
    if dropped_bands and not dropped_steps:
        Xc = Xc.copy() if Xc is X else Xc
        Xc[:, :, dropped_bands] = 0.0   # zero out at input (mask_token applied below)
    for i in range(0, len(Xc), batch_size):
        xb = torch.from_numpy(Xc[i:i+batch_size]).float().to(device)
        n, T, _ = xb.shape
        if dropped_bands and not dropped_steps:
            # Option B: replace ALL timesteps with mask_token because every
            # timestep has corrupted bands. Documented in H1 discussion.
            ts_mask = torch.ones(n, T, dtype=torch.bool, device=device)
            out = model(xb, timestamp_mask=ts_mask)
        elif dropped_steps:
            ts_mask = torch.zeros(n, T, dtype=torch.bool, device=device)
            ts_mask[:, dropped_steps] = True
            out = model(xb, timestamp_mask=ts_mask)
        else:
            out = model(xb, timestamp_mask=None)
        outs.append(out['mean_pool'].cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


@torch.no_grad()
def embed_spectemp(stage2, spec_frozen, X, device,
                   dropped_bands=None, dropped_steps=None, batch_size=BATCH_EMB):
    """SpecTemp-5A -- band mask_token in stage 1; timestep mask_token in stage 2."""
    stage2.eval(); spec_frozen.eval(); outs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i+batch_size]).float().to(device)
        n, T, B_in = xb.shape
        flat = xb.reshape(n * T, B_in)
        if dropped_bands:
            band_mask = torch.zeros(n * T, B_in, dtype=torch.bool, device=device)
            band_mask[:, dropped_bands] = True
            S = spec_frozen(flat, band_mask=band_mask)['mean_pool'].reshape(n, T, -1)
        else:
            S = spec_frozen(flat, band_mask=None)['mean_pool'].reshape(n, T, -1)
        S = F.normalize(S, dim=-1)
        if dropped_steps:
            ts_mask = torch.zeros(n, T, dtype=torch.bool, device=device)
            ts_mask[:, dropped_steps] = True
            out = stage2(S, timestamp_mask=ts_mask)
        else:
            out = stage2(S, timestamp_mask=None)
        outs.append(out['mean_pool'].cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


@torch.no_grad()
def embed_joint(model, X, device, dropped_bands=None, dropped_steps=None,
                batch_size=BATCH_EMB):
    """JointCNN -- 2D mask_token over T×B grid."""
    model.eval(); outs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i+batch_size]).float().to(device)
        n, T, B = xb.shape
        if dropped_bands or dropped_steps:
            mask = torch.zeros(n, T, B, dtype=torch.bool, device=device)
            if dropped_bands:
                mask[:, :, dropped_bands] = True
            if dropped_steps:
                mask[:, dropped_steps, :] = True
            out = model(xb, mask=mask)
        else:
            out = model(xb, mask=None)
        outs.append(out['mean_pool'].cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def embed_ts2vec(model, X, dropped_bands=None, dropped_steps=None):
    """TS2Vec -- zero-fill (no mask token)."""
    Xc = X
    if dropped_bands or dropped_steps:
        Xc = X.copy()
        if dropped_bands:
            Xc[:, :, dropped_bands] = 0.0
        if dropped_steps:
            Xc[:, dropped_steps, :] = 0.0
    e = model.encode(Xc.astype(np.float32), encoding_window='full_series')
    if e.ndim == 3:
        e = e.mean(axis=1)
    return e.astype(np.float32)


def make_minirocket_embed_fn(X_tr_clean: np.ndarray, train_seed: int) -> Callable:
    """
    Build an embed_fn for MiniRocket that supports H1/H4 corruption sweeps.

    Why this exists. Per the thesis Section 3.4, MiniRocket is included in the
    H4 prediction ("expected to remain robust because its kernels distribute
    information across the sequence"), and Table 2 of Section 5.1 includes
    MiniRocket in the H1 band-drop comparison. To produce those rows we must
    re-extract MiniRocket features from corrupted inputs, not just load the
    saved clean features.

    What it does. Fits MiniRocketMultivariate on clean X_tr once (fast -- ~30s),
    caches the fitted transformer in the closure, and reuses it for every
    subsequent call. Corruption is implemented via zero-fill on the dropped
    axis (same convention as TS2Vec, which also has no mask token).

    Determinism. MiniRocket is deterministic given (X_tr, random_state), so
    fitting here with random_state=train_seed yields the same kernels that
    minirocket_thesis.py used when it produced the saved features_*.npy.

    Args:
        X_tr_clean: (N, T, B) standardized training data (same as SSL methods).
        train_seed: passed as random_state, matches the seed used by
                    minirocket_thesis.py.
    Returns:
        embed_fn(X, dropped_bands=None, dropped_steps=None) -> (N, ~9996) float32.
    """
    try:
        from sktime.transformations.panel.rocket import MiniRocketMultivariate
    except ImportError as e:
        raise ImportError(
            'sktime is required for MiniRocket embed_fn. Install with: '
            'pip install sktime'
        ) from e

    log(f'    fitting MiniRocketMultivariate(num_kernels=10000, '
        f'random_state={train_seed}) ...')
    t0 = time.time()
    # X_tr is (N, T, B); sktime MiniRocketMultivariate expects (N, B, T)
    X_tr_BT = np.ascontiguousarray(X_tr_clean.transpose(0, 2, 1).astype(np.float32))
    mrkt = MiniRocketMultivariate(num_kernels=10000, random_state=train_seed)
    mrkt.fit(X_tr_BT)
    log(f'    fitted in {time.time()-t0:.1f}s')

    def embed_fn(X, dropped_bands=None, dropped_steps=None):
        # Zero-fill corrupted positions before transform -- same convention as
        # TS2Vec, since neither method has a learned mask token.
        Xc = X
        if dropped_bands or dropped_steps:
            Xc = X.copy()
            if dropped_bands:
                Xc[:, :, list(dropped_bands)] = 0.0
            if dropped_steps:
                Xc[:, list(dropped_steps), :] = 0.0
        Xc_BT = np.ascontiguousarray(Xc.transpose(0, 2, 1).astype(np.float32))
        F = mrkt.transform(Xc_BT)
        # sktime's transform returns ndarray in current versions; older
        # versions returned a pandas DataFrame. Handle both.
        if hasattr(F, 'values'):
            F = F.values
        return np.ascontiguousarray(F).astype(np.float32)

    return embed_fn


def make_embed_fn(model_name: str, model_obj, device) -> Callable:
    if model_name == 'SpectralOnly':
        return lambda X, dropped_bands=None, dropped_steps=None: \
            embed_spectral(model_obj, X, device, dropped_bands, dropped_steps)
    elif model_name == 'TemporalOnly':
        return lambda X, dropped_bands=None, dropped_steps=None: \
            embed_temporal(model_obj, X, device, dropped_bands, dropped_steps)
    elif model_name == 'SpecTemp-5A':
        stage2, spec1 = model_obj
        return lambda X, dropped_bands=None, dropped_steps=None: \
            embed_spectemp(stage2, spec1, X, device, dropped_bands, dropped_steps)
    elif model_name == 'JointCNN':
        return lambda X, dropped_bands=None, dropped_steps=None: \
            embed_joint(model_obj, X, device, dropped_bands, dropped_steps)
    elif model_name == 'TS2Vec':
        return lambda X, dropped_bands=None, dropped_steps=None: \
            embed_ts2vec(model_obj, X, dropped_bands, dropped_steps)
    else:
        raise ValueError(model_name)


# ============================================================
# DOWNSTREAM EVALUATORS
# ============================================================

def eval_lr(tr_e, tr_y, va_e, va_y, te_e, te_y, verbose=False) -> dict:
    """
    LR fit with C-grid sweep on (tr, va), final fit on tr+va, predict on te.

    Speed and stability notes:
      - n_jobs=1: avoids LBFGS deadlock that hangs indefinitely on high-dim
        feature sets (e.g. MiniRocket 9996-d). Was n_jobs=-1.
      - max_iter=1000 (was 5000): LBFGS converges well below 500 iters in
        practice; lower max prevents pathological non-convergence stalls.
      - tol=1e-3 (was sklearn default 1e-4): looser convergence; F1 unchanged
        to 4 decimal places empirically.
      - solver='lbfgs' explicit (was implicit default).

    Set verbose=True to print per-C timing.
    """
    sc   = StandardScaler()
    tr_s = sc.fit_transform(tr_e)
    va_s = sc.transform(va_e)

    n_train, n_feat = tr_s.shape
    if verbose:
        log(f'      eval_lr: tr={n_train}x{n_feat}  classes={len(np.unique(tr_y))}')

    best_C, best_f1 = None, -1.0
    t_grid = time.time()
    for C in C_GRID:
        t0 = time.time()
        clf = LogisticRegression(
            C=C, solver='lbfgs', max_iter=1000, tol=1e-3,
            random_state=SPLIT_SEED, n_jobs=1,
        )
        clf.fit(tr_s, tr_y)
        f1 = f1_score(va_y, clf.predict(va_s), average='macro')
        if verbose:
            log(f'        C={C:<5}  fit_time={time.time()-t0:5.1f}s  va_f1={f1:.4f}')
        if f1 > best_f1:
            best_f1, best_C = f1, C

    tv_e = np.concatenate([tr_e, va_e], axis=0)
    tv_y = np.concatenate([tr_y, va_y], axis=0)
    sc2  = StandardScaler()
    tv_s = sc2.fit_transform(tv_e)

    t0 = time.time()
    clf2 = LogisticRegression(
        C=best_C, solver='lbfgs', max_iter=1000, tol=1e-3,
        random_state=SPLIT_SEED, n_jobs=1,
    )
    clf2.fit(tv_s, tv_y)
    pred = clf2.predict(sc2.transform(te_e))
    if verbose:
        log(f'        final fit  C={best_C}  fit_time={time.time()-t0:5.1f}s  '
            f'total={time.time()-t_grid:5.1f}s')

    return {'acc':       accuracy_score(te_y, pred),
            'f1_macro':  f1_score(te_y, pred, average='macro'),
            'f1_weight': f1_score(te_y, pred, average='weighted'),
            'best_C':    best_C}


def eval_knn(tv_e, tv_y, te_e, te_y) -> dict:
    sc   = StandardScaler()
    tv_s = sc.fit_transform(tv_e)
    te_s = sc.transform(te_e)
    knn  = KNeighborsClassifier(n_neighbors=KNN_K, metric='cosine', n_jobs=1)
    knn.fit(tv_s, tv_y)
    pred = knn.predict(te_s)
    return {'acc': accuracy_score(te_y, pred),
            'f1_macro': f1_score(te_y, pred, average='macro')}


def nn_mismatch(tv_e, tv_y, te_e, te_y) -> Tuple[float, float]:
    sc   = StandardScaler()
    tv_s = sc.fit_transform(tv_e)
    te_s = sc.transform(te_e)
    nn   = NearestNeighbors(n_neighbors=1, metric='cosine', n_jobs=1)
    nn.fit(tv_s)
    dist, idx = nn.kneighbors(te_s)
    nn_labels = tv_y[idx[:, 0]]
    return float(np.mean(nn_labels != te_y)), float(np.mean(dist[:, 0]))


def safe_silhouette(te_e, te_y, max_points=5000) -> float:
    try:
        if len(te_e) > max_points:
            rng = np.random.default_rng(SPLIT_SEED)
            idx = rng.choice(len(te_e), size=max_points, replace=False)
            e, y = te_e[idx], te_y[idx]
        else:
            e, y = te_e, te_y
        sc = StandardScaler()
        e  = sc.fit_transform(e)
        return float(silhouette_score(e, y, metric='cosine'))
    except Exception:
        return float('nan')


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA between two embedding sets X, Y of shape (N, d)."""
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    num = np.linalg.norm(Yc.T @ Xc, ord='fro') ** 2
    den = (np.linalg.norm(Xc.T @ Xc, ord='fro') *
           np.linalg.norm(Yc.T @ Yc, ord='fro'))
    return float(num / (den + 1e-12))


# ============================================================
# CORRUPTION HELPERS
# ============================================================

def sample_band_drop(B: int, rate: float, seed: int, mode='random') -> List[int]:
    if rate <= 0:
        return []
    rng = np.random.default_rng(seed)
    k = min(max(1, int(round(B * rate))), B)
    if mode == 'contiguous':
        start = int(rng.integers(0, B - k + 1))
        return list(range(start, start + k))
    return [int(b) for b in rng.choice(B, size=k, replace=False)]


def sample_time_drop(T: int, rate: float, seed: int, mode='random') -> List[int]:
    if rate <= 0:
        return []
    rng = np.random.default_rng(seed)
    k = min(max(1, int(round(T * rate))), T)
    if mode == 'contiguous':
        start = int(rng.integers(0, T - k + 1))
        return list(range(start, start + k))
    return [int(s) for s in rng.choice(T, size=k, replace=False)]


# ============================================================
# EMBEDDING CACHE
# ============================================================

class EmbeddingCache:
    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        ensure_dir(cache_dir)

    def path(self, model_name: str, seed: int, split: str) -> str:
        return os.path.join(self.cache_dir, f'{model_name}_seed{seed}_{split}.npy')

    def get_or_compute(self, model_name, seed, embed_fn, X_tr, X_va, X_te):
        paths = {s: self.path(model_name, seed, s) for s in ['train', 'val', 'test']}
        if all(os.path.exists(p) for p in paths.values()):
            log(f'    cached embeddings: {model_name} seed_{seed}')
            return (np.load(paths['train']), np.load(paths['val']), np.load(paths['test']))
        log(f'    extracting embeddings: {model_name} seed_{seed}')
        e_tr = embed_fn(X_tr); e_va = embed_fn(X_va); e_te = embed_fn(X_te)
        np.save(paths['train'], e_tr); np.save(paths['val'], e_va); np.save(paths['test'], e_te)
        return e_tr, e_va, e_te


# ============================================================
# SHARED PLOT HELPER (used by H1, H3)
# ============================================================

def plot_method_agreement_heatmap(methods, mat, out_path, dataset, title):
    fig, ax = plt.subplots(figsize=(0.7 * len(methods) + 2, 0.7 * len(methods) + 2))
    im = ax.imshow(mat, cmap='RdBu_r', vmin=-1, vmax=1)
    for i in range(len(methods)):
        for j in range(len(methods)):
            ax.text(j, i, f'{mat[i,j]:.2f}', ha='center', va='center', fontsize=8,
                    color='black' if abs(mat[i,j]) < 0.5 else 'white')
    ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.set_yticks(range(len(methods))); ax.set_yticklabels(methods)
    ax.set_title(f'{title}\n({dataset})')
    plt.colorbar(im, ax=ax)
    fig.savefig(out_path); plt.close(fig)
    log(f'    saved {out_path}')


# ============================================================
# SINGLE ENTRY POINT -- call from each h*.py
# ============================================================

def prepare_dataset_and_models(dataset: str, results_root: str, output_root: str,
                               seeds: List[int], device,
                               minirocket_root: str = DEFAULT_MINIROCKET_ROOT):
    """
    One-stop helper for hypothesis scripts.

    Loads:
      - SSL trained models (SpectralOnly, TemporalOnly, SpecTemp-5A,
        JointCNN, TS2Vec) from {results_root}/{dataset}/seed_{N}/{folder}/model.pt
      - MiniRocket precomputed features from
        {minirocket_root}/{dataset}/seed_{N}/features_*.npy

    For SSL methods, both clean embeddings AND embed_fns are returned, so the
    corruption hypotheses (H1, H4) can re-extract under masked inputs.

    For MiniRocket, ONLY clean embeddings are returned (it has no learnable
    mask-token mechanism, so corruption-aware extraction would be conceptually
    incoherent). MiniRocket therefore appears in H2/H3/H5 but is automatically
    skipped from corruption sweeps in H1/H4 -- this is the intended behaviour.

    Returns:
        out_dir, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B, n_classes,
        models_per_seed, embed_fns_per_seed, clean_embs
    """
    out_dir   = os.path.join(output_root, dataset)
    cache_dir = os.path.join(out_dir, 'clean_embeddings')
    cache     = EmbeddingCache(cache_dir)

    X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B, n_classes = load_dataset(dataset)

    log(f'\nLoading models for {len(seeds)} seed(s) ...')
    models_per_seed    = {seed: {} for seed in seeds}
    embed_fns_per_seed = {m: {} for m in ALL_METHODS}   # includes MiniRocket
    clean_embs         = {m: {} for m in ALL_METHODS}

    # -- SSL methods (trained models) -----------------------------------------
    for seed in seeds:
        log(f'  seed_{seed}:')
        loaded = load_all_models_for_seed(dataset, seed, T, B, results_root, device)
        models_per_seed[seed] = loaded
        for model_name, model_obj in loaded.items():
            fn = make_embed_fn(model_name, model_obj, device)
            embed_fns_per_seed[model_name][seed] = fn
            tr_e, va_e, te_e = cache.get_or_compute(model_name, seed, fn,
                                                    X_tr, X_va, X_te)
            clean_embs[model_name][seed] = (tr_e, va_e, te_e)

    # -- MiniRocket (baseline) - feature loading + on-the-fly embed_fn --------
    # The thesis (§3.4 prediction, Table 2 in §5.1) includes MiniRocket in H1
    # and H4 corruption sweeps. We therefore build an embed_fn by re-fitting
    # MiniRocketMultivariate on clean X_tr (deterministic given train_seed)
    # and use it for the corruption sweeps via zero-fill convention. Clean
    # features come from cache.get_or_compute, which writes them to
    # thesis_results/{dataset}/clean_embeddings/ for fast reruns. The user's
    # original features in {minirocket_root}/{dataset}/seed_N/ are left as-is
    # and serve as a separate cross-check artefact.
    for seed in seeds:
        try:
            mr_fn = make_minirocket_embed_fn(X_tr, train_seed=seed)
        except ImportError as e:
            log(f'  [warn] MiniRocket embed_fn unavailable: {e}')
            log(f'         Falling back to disk features (clean baseline only, '
                f'no H1/H4 corruption for MiniRocket).')
            feats = load_minirocket_features(dataset, seed, minirocket_root)
            if feats is not None:
                clean_embs['MiniRocket'][seed] = feats
            continue

        embed_fns_per_seed['MiniRocket'][seed] = mr_fn
        # Compute clean features through the same transformer instance --
        # guarantees clean and corrupted features come from identical kernels,
        # so degradation metrics are exact.
        tr_e, va_e, te_e = cache.get_or_compute('MiniRocket', seed, mr_fn,
                                                X_tr, X_va, X_te)
        clean_embs['MiniRocket'][seed] = (tr_e, va_e, te_e)
        log(f'  MiniRocket seed_{seed}: features ready '
            f'(dim={tr_e.shape[1]}, train={tr_e.shape[0]:,})')

        # Sanity check: if the user has minirocket_thesis.py output saved for
        # this (dataset, seed), warn loudly if our fresh features disagree
        # significantly. They should be bit-identical.
        saved = load_minirocket_features(dataset, seed, minirocket_root)
        if saved is not None:
            saved_te = saved[2]
            if saved_te.shape == te_e.shape:
                max_diff = float(np.abs(saved_te - te_e).max())
                rel_diff = max_diff / (float(np.abs(saved_te).max()) + 1e-12)
                if rel_diff > 1e-3:
                    log(f'  [warn] MiniRocket fresh-vs-saved features differ '
                        f'(max abs={max_diff:.3e}, rel={rel_diff:.3e}). '
                        f'Likely sktime version drift; H1/H4 numbers will use '
                        f'the fresh features for internal consistency.')
            else:
                log(f'  [warn] MiniRocket saved feature dim ({saved_te.shape}) '
                    f'differs from fresh ({te_e.shape}). Using fresh.')

    embed_fns_per_seed = {m: d for m, d in embed_fns_per_seed.items() if d}
    clean_embs         = {m: d for m, d in clean_embs.items() if d}

    if not clean_embs:
        raise RuntimeError(f'No models or MiniRocket features found for {dataset}. '
                           f'Checked SSL: {results_root}/{dataset}/seed_*/  '
                           f'and MiniRocket: {minirocket_root}/{dataset}/seed_*/')
    log(f'  models found: {list(clean_embs.keys())}')
    log(f'  embed_fns available: {list(embed_fns_per_seed.keys())}')

    return (out_dir, X_tr, Y_tr, X_va, Y_va, X_te, Y_te, T, B, n_classes,
            models_per_seed, embed_fns_per_seed, clean_embs)


def free_models(models_per_seed):
    """Move all loaded models back to CPU and clear GPU cache."""
    for seed in models_per_seed:
        for m in models_per_seed[seed]:
            obj = models_per_seed[seed][m]
            if isinstance(obj, tuple):
                for o in obj:
                    if hasattr(o, 'cpu'):
                        o.cpu()
            elif hasattr(obj, 'cpu'):
                obj.cpu()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_device(device_arg: str) -> torch.device:
    device = torch.device('cuda' if (device_arg == 'cuda' and torch.cuda.is_available()) else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark        = True
        torch.backends.cuda.matmul.allow_tf32 = True
    return device


def common_argparser(description: str):
    """Argparse builder shared by h1.py..h5.py."""
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--datasets', nargs='+',
                        default=list(DATASET_CONFIGS.keys()),
                        choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--results_root', default='Master_thesis',
                        help='Root for SSL trained models. Default "Master_thesis"; '
                             'override e.g. "Master_thesis/results" if you ran '
                             'eeg_train_thesis.py with --output_base set there.')
    parser.add_argument('--minirocket_root', default=DEFAULT_MINIROCKET_ROOT,
                        help='Root for MiniRocket precomputed features. '
                             f'Default "{DEFAULT_MINIROCKET_ROOT}"; override e.g. '
                             '"Master_thesis/minirocket" to match a unified layout.')
    parser.add_argument('--output_root',  default='thesis_results')
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    return parser


# ============================================================
# DEEPER-ANALYSIS HELPERS  (additive -- used by h1..h5 to add Level-2 metrics)
# ============================================================

def per_class_accuracy(tv_e, tv_y, te_e, te_y) -> Dict[int, float]:
    """
    Per-class test accuracy via LR fit on train+val.
    Uses the same speed-stable hyperparameters as eval_lr.
    """
    sc   = StandardScaler()
    tv_s = sc.fit_transform(tv_e)
    te_s = sc.transform(te_e)
    clf  = LogisticRegression(
        C=1.0, solver='lbfgs', max_iter=1000, tol=1e-3,
        random_state=SPLIT_SEED, n_jobs=1,
    )
    clf.fit(tv_s, tv_y)
    pred = clf.predict(te_s)
    classes = np.unique(te_y)
    out = {}
    for c in classes:
        m = te_y == c
        out[int(c)] = float(np.mean(pred[m] == te_y[m])) if m.any() else float('nan')
    return out


def labels_to_reach_ceiling(rows_for_method: List[dict], ceiling_frac: float = 0.90
                            ) -> float:
    """
    H2 helper. Given rows for ONE method (sorted by label_fraction), return the
    smallest label_fraction that reaches `ceiling_frac` of the F1 at 100%
    labels. Returns NaN if the curve never reaches the threshold.

    Practitioner question: "How few labels do I actually need?" -- this gives a
    single number per method.
    """
    sub = sorted(rows_for_method, key=lambda r: r['label_fraction'])
    f1_full = next((r['f1_macro_mean'] for r in sub
                    if abs(r['label_fraction'] - 1.0) < 1e-9), None)
    if f1_full is None or f1_full <= 0:
        return float('nan')
    target = ceiling_frac * f1_full
    for r in sub:
        if r['f1_macro_mean'] >= target:
            return float(r['label_fraction'])
    return float('nan')


def degradation_asymmetry(rows_for_method: List[dict], rate: float = 0.5) -> float:
    """
    H1/H4 helper. Returns (random_F1 - contiguous_F1) at the given drop rate
    for one method. Positive = method handles random drops better; negative =
    method handles contiguous drops better. Reveals whether a method's
    robustness comes from local averaging or from learned spread-out features.
    """
    rand = next((r['f1_mean'] for r in rows_for_method
                 if r['mode'] == 'random'     and abs(r['drop_rate'] - rate) < 1e-9),
                np.nan)
    cont = next((r['f1_mean'] for r in rows_for_method
                 if r['mode'] == 'contiguous' and abs(r['drop_rate'] - rate) < 1e-9),
                np.nan)
    return float(rand - cont) if not (np.isnan(rand) or np.isnan(cont)) else float('nan')
