"""
models.py

CNN building blocks and the four custom SSL encoder architectures.

  SpectralOnlyCNN             NT-Xent band masking,        8 layers
  TemporalOnlyContrastiveCNN  NT-Xent timestep masking,    8 layers
  TemporalCNNStage2           stage-2 encoder for SpecTemp, 4 layers
  JointCNN                    2-D CNN over the T x B grid,  8 layers

JointCNN's CNNBlock2D applies dilations on the band axis as well as the time
axis, so the band-axis receptive field scales with the channel count B. For
B <= 17 the band dilations resolve to all-ones; for B > 17 (Opportunity
B=113, PAMAP2 B=52) the band axis covers the full input.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# -- Default hyper-params (overridden at construction time) --------------------
D_MODEL  = 128
D_FF     = 4 * D_MODEL
DROPOUT  = 0.1
PROJ_DIM = 128


# ------------------------------------------------------------
# Dilation utilities
# ------------------------------------------------------------

def make_dilations(seq_len: int, num_layers: int, kernel_size: int = 3) -> list:
    """Compute geometrically-spaced dilations so the receptive field covers seq_len."""
    k = kernel_size
    n = num_layers
    needed_sum = (seq_len - 1) / (k - 1)

    if n == 1:
        return [max(1, math.ceil(needed_sum))]

    def geo_sum(b):
        return n if abs(b - 1.0) < 1e-9 else (b ** n - 1) / (b - 1)

    if geo_sum(1.0) >= needed_sum:
        base = 1.0
    else:
        lo, hi = 1.0, float(seq_len)
        for _ in range(300):
            mid = (lo + hi) * 0.5
            if geo_sum(mid) >= needed_sum:
                hi = mid
            else:
                lo = mid
        base = hi

    weights   = [base ** i for i in range(n)]
    scale     = needed_sum / sum(weights)
    dilations = [max(1, round(w * scale)) for w in weights]

    cur_rf = 1 + (k - 1) * sum(dilations)
    if cur_rf < seq_len:
        dilations[-1] += math.ceil((seq_len - cur_rf) / (k - 1))

    return dilations


def rf(dilations, k=3) -> int:
    """Effective receptive field."""
    return 1 + (k - 1) * sum(dilations)


def dilation_ratios(d) -> list:
    return [round(d[i + 1] / d[i], 2) for i in range(len(d) - 1)]


# ------------------------------------------------------------
# CNN Building Blocks
# ------------------------------------------------------------

class CNNBlock(nn.Module):
    """Pre-norm Conv1d + FFN.  (batch, L, d_model) -> (batch, L, d_model)."""

    def __init__(self, d_model, kernel_size=3, dilation=1,
                 d_ff=D_FF, dropout=DROPOUT):
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.norm1 = nn.LayerNorm(d_model)
        self.conv  = nn.Conv1d(d_model, d_model, kernel_size,
                               dilation=dilation, padding=pad, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x):
        r = x
        x = self.norm1(x)
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        x = r + x
        r = x
        x = r + self.ff(self.norm2(x))
        return x


class CNNBlock2D(nn.Module):
    """
    Pre-norm Conv2d + FFN.  (batch, T, B, D) -> (batch, T, B, D).

    Dilations on BOTH temporal and band axes so the 2-D receptive field can
    scale with both dimensions independently. For dilation_b=1 (the default)
    the band axis behaves exactly as the previous version of this block.
    """

    def __init__(self, d_model, dilation_t=1, dilation_b=1,
                 d_ff=D_FF, dropout=DROPOUT):
        super().__init__()
        pad_t = dilation_t * (3 - 1) // 2
        pad_b = dilation_b * (3 - 1) // 2
        self.norm1 = nn.LayerNorm(d_model)
        self.conv  = nn.Conv2d(d_model, d_model, kernel_size=(3, 3),
                               dilation=(dilation_t, dilation_b),
                               padding=(pad_t, pad_b), bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x):
        r  = x
        xn = self.norm1(x)
        xc = self.conv(xn.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x  = r + xc
        r  = x
        x  = r + self.ff(self.norm2(x))
        return x


# ------------------------------------------------------------
# Model 1 - SpectralOnlyCNN  (8 layers)
# ------------------------------------------------------------

class SpectralOnlyCNN(nn.Module):
    """
    Input  : (batch, B)
    Loss   : NT-Xent on mean_pool projection from two band-masked views
    Returns: {'z', 'mean_pool', 'tokens'}

    mean_pool : mean over B band positions
    z         : F.normalize(proj_head(mean_pool))
    band_emb  : nn.Parameter(1, B, D) -- learnable band identity
    """

    def __init__(self, num_bands=14, d_model=D_MODEL, num_layers=8,
                 d_ff=D_FF, dropout=DROPOUT, proj_dim=PROJ_DIM,
                 dilations=None):
        super().__init__()
        if dilations is None:
            dilations = make_dilations(num_bands, num_layers)
        self.num_bands = num_bands
        self.d_model   = d_model
        self.value_proj = nn.Linear(1, d_model)
        self.band_emb   = nn.Parameter(torch.randn(1, num_bands, d_model) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.encoder    = nn.Sequential(*[
            CNNBlock(d_model, kernel_size=3, dilation=d,
                     d_ff=d_ff, dropout=dropout)
            for d in dilations
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.proj_head  = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, proj_dim),
        )

    def forward(self, x, band_mask=None):
        # x: (batch, B)
        batch, Bd = x.shape
        h = self.value_proj(x.unsqueeze(-1))            # (batch, B, D)
        if band_mask is not None:
            tok = self.mask_token.expand(batch, Bd, self.d_model)
            h   = torch.where(band_mask.unsqueeze(-1), tok, h)
        h         = h + self.band_emb
        tokens    = self.final_norm(self.encoder(h))    # (batch, B, D)
        mean_pool = tokens.mean(dim=1)                  # (batch, D)
        z = F.normalize(self.proj_head(mean_pool), dim=-1)
        return {'z': z, 'mean_pool': mean_pool, 'tokens': tokens}


# ------------------------------------------------------------
# Model 2 - TemporalOnlyContrastiveCNN  (8 layers)
# ------------------------------------------------------------

class TemporalOnlyContrastiveCNN(nn.Module):
    """
    Input  : (batch, T, B)
    Loss   : NT-Xent on mean_pool projection from two timestamp-masked views
    Returns: {'z', 'mean_pool', 'tokens'}

    timestamp_emb : nn.Parameter(1, T, D) -- learnable timestamp identity
    mean_pool     : mean over T positions
    z             : F.normalize(proj_head(mean_pool))
    """

    def __init__(self, num_bands=14, d_model=D_MODEL, num_layers=8,
                 d_ff=D_FF, dropout=DROPOUT, proj_dim=PROJ_DIM,
                 timestamp=256, dilations=None):
        super().__init__()
        if dilations is None:
            dilations = make_dilations(timestamp, num_layers)
        self.d_model = d_model
        self.input_proj    = nn.Linear(num_bands, d_model)
        self.timestamp_emb = nn.Parameter(
            torch.randn(1, timestamp, d_model) * 0.02)
        self.mask_token    = nn.Parameter(
            torch.randn(1, 1, d_model) * 0.02)
        self.encoder = nn.Sequential(*[
            CNNBlock(d_model, kernel_size=3, dilation=d,
                     d_ff=d_ff, dropout=dropout)
            for d in dilations
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.proj_head  = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, proj_dim),
        )

    def forward(self, x, timestamp_mask=None):
        # x: (batch, T, B)
        batch, T_in, _ = x.shape
        h = self.input_proj(x) + self.timestamp_emb[:, :T_in, :].to(x.device)
        if timestamp_mask is not None:
            tok = self.mask_token.expand(batch, T_in, self.d_model)
            h   = torch.where(timestamp_mask.unsqueeze(-1), tok, h)
        tokens    = self.final_norm(self.encoder(h))    # (batch, T, D)
        mean_pool = tokens.mean(dim=1)                  # (batch, D)
        z = F.normalize(self.proj_head(mean_pool), dim=-1)
        return {'z': z, 'mean_pool': mean_pool, 'tokens': tokens}


# ------------------------------------------------------------
# Model 3 & 4 backbone - TemporalCNNStage2  (4 layers)
# Shared backbone for SpecTemp-5A (contrastive only) and 5B (+global)
# ------------------------------------------------------------

class TemporalCNNStage2(nn.Module):
    """
    Stage-2 temporal encoder for SpectralTemporalCNN.
    Input  : (batch, T, D) -- pre-computed frozen spectral token sequence
    Returns: {'z', 'mean_pool', 'tokens'}

    timestamp_emb : nn.Parameter(1, T, D) -- learnable timestamp identity
    mean_pool     : mean over T positions
    z             : F.normalize(proj_head(mean_pool))
    """

    def __init__(self, d_model=D_MODEL, num_layers=4,
                 d_ff=D_FF, dropout=DROPOUT, proj_dim=PROJ_DIM,
                 timestamp=256, dilations=None):
        super().__init__()
        if dilations is None:
            dilations = make_dilations(timestamp, num_layers)
        self.d_model = d_model
        self.timestamp_emb = nn.Parameter(
            torch.randn(1, timestamp, d_model) * 0.02)
        self.mask_token    = nn.Parameter(
            torch.randn(1, 1, d_model) * 0.02)
        self.encoder = nn.Sequential(*[
            CNNBlock(d_model, kernel_size=3, dilation=d,
                     d_ff=d_ff, dropout=dropout)
            for d in dilations
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.proj_head  = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, proj_dim),
        )

    def forward(self, x, timestamp_mask=None):
        # x: (batch, T, D)
        batch, T_in, d = x.shape
        h = x + self.timestamp_emb[:, :T_in, :].to(x.device)
        if timestamp_mask is not None:
            tok = self.mask_token.expand(batch, T_in, d)
            h   = torch.where(timestamp_mask.unsqueeze(-1), tok, h)
        tokens    = self.final_norm(self.encoder(h))    # (batch, T, D)
        mean_pool = tokens.mean(dim=1)                  # (batch, D)
        z = F.normalize(self.proj_head(mean_pool), dim=-1)
        return {'z': z, 'mean_pool': mean_pool, 'tokens': tokens}


# ------------------------------------------------------------
# Model 5 - JointCNN  (8 layers, 2-D)
# ------------------------------------------------------------

class JointCNN(nn.Module):
    """
    2-D dilated CNN over T×B EEG grid.
    Input  : (batch, T, B)
    Loss   : NT-Xent on mean_pool projection from two combined masked views
    Returns: {'tokens', 'mean_pool', 'z'}

    timestamp_emb : nn.Parameter(1, T, 1, D) -- temporal position identity
    band_emb      : nn.Parameter(1, 1, B, D) -- spectral band identity
    mean_pool     : mean over T×B positions
    z             : F.normalize(proj_head(mean_pool))

    Dilations on both axes so the 2-D receptive field can cover the full T×B
    grid. If dilations_t / dilations_b are not supplied, they are computed via
    make_dilations(T_dim, num_layers) and make_dilations(B_dim, num_layers).
    """

    def __init__(self, T_dim=256, B_dim=14, d_model=D_MODEL,
                 num_layers=8, d_ff=D_FF, dropout=DROPOUT,
                 proj_dim=PROJ_DIM, dilations_t=None, dilations_b=None):
        super().__init__()
        if dilations_t is None:
            dilations_t = make_dilations(T_dim, num_layers)[:num_layers]
        if dilations_b is None:
            dilations_b = make_dilations(B_dim, num_layers)[:num_layers]
        assert len(dilations_t) == len(dilations_b) == num_layers, (
            f'dilations_t and dilations_b must each have len == num_layers '
            f'({num_layers}); got {len(dilations_t)} and {len(dilations_b)}.')
        self.T_dim   = T_dim
        self.B_dim   = B_dim
        self.d_model = d_model
        self.value_proj    = nn.Linear(1, d_model)
        self.timestamp_emb = nn.Parameter(
            torch.randn(1, T_dim, 1, d_model) * 0.02)
        self.band_emb      = nn.Parameter(
            torch.randn(1, 1, B_dim, d_model) * 0.02)
        self.mask_token    = nn.Parameter(
            torch.randn(1, 1, 1, d_model) * 0.02)
        self.encoder = nn.Sequential(*[
            CNNBlock2D(d_model, dilation_t=dt, dilation_b=db,
                       d_ff=d_ff, dropout=dropout)
            for dt, db in zip(dilations_t, dilations_b)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.proj_head  = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, proj_dim),
        )

    def forward(self, x, mask=None):
        # x: (batch, T, B)
        batch, T_in, B_in = x.shape
        tok = self.value_proj(x.unsqueeze(-1))              # (batch,T,B,D)
        pos = (self.timestamp_emb[:, :T_in, :, :]
               + self.band_emb[:, :, :B_in, :])
        tok = tok + pos
        if mask is not None:
            mt  = self.mask_token.expand(batch, T_in, B_in, self.d_model)
            tok = torch.where(mask.unsqueeze(-1), mt, tok)
        tok       = self.final_norm(self.encoder(tok))      # (batch,T,B,D)
        flat      = tok.reshape(batch, T_in * B_in, self.d_model)
        mean_pool = flat.mean(dim=1)                        # (batch, D)
        z = F.normalize(self.proj_head(mean_pool), dim=-1)
        return {'tokens': flat, 'mean_pool': mean_pool, 'z': z}

    @torch.no_grad()
    def extract(self, x):
        return self.forward(x, mask=None)['mean_pool']
