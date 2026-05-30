# Self-Supervised Time-Series Representations Across Modalities

A controlled empirical study of how self-supervised learning (SSL) strategies for
multivariate time series behave across three modalities: EEG, human activity
recognition (HAR), and satellite remote sensing.

The central question is whether there is a single best SSL design for multivariate
time series, or whether the right inductive bias depends on the modality. To answer
it, the study compares four SSL encoders that differ in exactly one design choice
each, against two baselines, on six datasets from the
[MONSTER benchmark](https://huggingface.co/monster-monash), under five pre-registered
hypotheses and four ablations.

## What is compared

Four custom SSL encoders, identical except for which axis they pretrain on:

| Method        | Pretext task                                              |
|---------------|-----------------------------------------------------------|
| SpectralOnly  | contrastive learning over band-masked views (band axis)   |
| TemporalOnly  | contrastive learning over timestep-masked views (time axis) |
| SpecTemp-5A   | staged: spectral encoder first, then temporal on top      |
| JointCNN      | 2-D contrastive learning over the time x band grid        |

Two baselines:

| Baseline   | Type    | Notes                                              |
|------------|---------|----------------------------------------------------|
| TS2Vec     | SSL     | hierarchical temporal contrastive learning         |
| MiniRocket | non-SSL | ~9,996 random convolutional features + linear head |

All four custom methods share the same backbone family, projection head, training
objective (NT-Xent), and 128-dimensional embedding. The only systematic variable is
which axis is used for the pretext task, which is what makes the comparison clean.

## Datasets

Two datasets per modality, drawn from the MONSTER benchmark:

| Modality   | Datasets                    |
|------------|-----------------------------|
| EEG        | CrowdSourced, STEW          |
| HAR        | Opportunity, PAMAP2         |
| Satellite  | Tiselac, TimeSen2Crop       |

TimeSen2Crop is stratified-subsampled to 150,000 samples to keep compute comparable
across datasets. The 80/10/10 train/validation/test split is fixed by `SPLIT_SEED=42`
for reproducibility.

## Hypotheses and ablations

The five hypotheses and four ablations are described in detail in
[`PREREGISTRATION.md`](PREREGISTRATION.md). In short:

- **H1** missing-band robustness, **H2** low-label efficiency, **H3** embedding
  geometry, **H4** temporal-corruption robustness, **H5** modality-dependent behaviour.
- **A1** band-mask exposure, **A2** band-axis depth, **A3** projection-head removal,
  **A4** MiniRocket capacity control.

## Repository structure

```
.
├── models.py                 # CNN building blocks and the four SSL encoder classes
├── train_ssl.py              # trains the four SSL encoders + TS2Vec for one dataset
├── train_minirocket.py       # MiniRocket baseline feature extraction + probing
├── thesis_utils.py           # shared helpers: data loading, probes, plotting, configs
├── h1.py                     # H1  missing-band robustness
├── h2.py                     # H2  low-label efficiency
├── h3.py                     # H3  embedding geometry
├── h4.py                     # H4  temporal-corruption robustness
├── h5.py                     # H5  modality-dependent behaviour (cross-modality)
├── consolidate.py            # merges per-dataset h*.csv into master tables
├── collect_results.py        # zips the result CSVs/markdown for hand-off
├── ablations/
│   ├── a1.py                 # A1  band-mask training for TemporalOnly
│   ├── a2.py                 # A2  shallow (2-layer) SpectralOnly
│   ├── a3.py                 # A3  pre- vs post-projection embeddings
│   └── a4.py                 # A4  MiniRocket dimensionality control
├── slurm/
│   ├── train_ssl.slurm       # array job: train SSL encoders, 6 datasets
│   ├── train_minirocket.slurm# array job: MiniRocket, 6 datasets x 3 seeds
│   ├── run_h1.slurm ... run_h5.slurm
├── thesis_results/           # pre-computed results (CSVs, plots, discussion markdown)
│   ├── crowdsourced/         #   H1-H4 results for CrowdSourced (EEG)
│   ├── stew/                 #   H1-H4 results for STEW (EEG)
│   ├── opportunity/          #   H1-H4 results for Opportunity (HAR)
│   ├── pamap2/               #   H1-H4 results for PAMAP2 (HAR)
│   ├── tiselac/              #   H1-H4 results for Tiselac (Satellite)
│   ├── timesen2crop/         #   H1-H4 results for TimeSen2Crop (Satellite)
│   ├── cross_modality/       #   H5 cross-modality aggregation
│   └── consolidated/         #   master tables merged across all datasets
├── requirements.txt
├── PREREGISTRATION.md
└── README.md
```

> **Note on `thesis_utils.py`.** This module holds the shared helpers imported by
> almost every script (`eval_lr`, `eval_knn`, `prepare_dataset_and_models`, the
> dataset/colour configs, and the corruption samplers). It lives in the repository
> root and is imported by every hypothesis and ablation script.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### TS2Vec baseline

TS2Vec is not on PyPI. Clone the official implementation and put it on the path:

```bash
git clone https://github.com/zhihanyue/ts2vec external/ts2vec
export PYTHONPATH="$PWD/external/ts2vec:$PYTHONPATH"
```

### Data

Datasets are pulled from the MONSTER benchmark on the Hugging Face Hub the first time
a dataset is loaded (repo IDs such as `monster-monash/CrowdSourced`). On a cluster,
point the Hugging Face cache at scratch space so the larger datasets (TimeSen2Crop is
~15 GB) do not fill your home directory:

```bash
export HF_HOME=/path/to/scratch/hf_cache
```

## How to run

The pipeline has three stages. On a SLURM cluster, submit the scripts in `slurm/`
from the repository root; locally, run the Python entry points directly.

**1. Train the encoders and baseline (produces frozen embeddings).**

```bash
# all six datasets, seed 0 (re-launch with TRAIN_SEED=1,2 for the other seeds)
sbatch slurm/train_ssl.slurm
sbatch --export=ALL,TRAIN_SEED=1 slurm/train_ssl.slurm
sbatch --export=ALL,TRAIN_SEED=2 slurm/train_ssl.slurm

# MiniRocket baseline (3 seeds x 6 datasets)
sbatch slurm/train_minirocket.slurm

# local equivalent for a single dataset
python -u train_ssl.py --dataset crowdsourced --train_seed 0
python -u train_minirocket.py --datasets crowdsourced --train_seed 0
```

**2. Run the hypotheses (reads frozen embeddings, writes per-dataset CSVs).**

```bash
sbatch slurm/run_h1.slurm        # GPU
sbatch slurm/run_h2.slurm        # CPU
sbatch slurm/run_h3.slurm        # GPU
sbatch slurm/run_h4.slurm        # GPU
sbatch slurm/run_h5.slurm        # CPU, run after H3 has finished for all datasets

# local equivalent
python -u h1.py --datasets crowdsourced --seeds 0 1 2
python -u h3.py --datasets crowdsourced --seeds 0 1 2
python -u h5.py
```

**3. Ablations and aggregation.**

```bash
python -u ablations/a1.py --dataset pamap2 --seed 0
python -u ablations/a2.py --dataset pamap2 --seed 0
python -u ablations/a3.py --dataset crowdsourced --seeds 0 1 2
python -u ablations/a4.py --dataset crowdsourced --seeds 0 1 2

python -u consolidate.py          # merge per-dataset results into master tables
python -u collect_results.py      # zip CSVs/markdown for hand-off
```

H5 depends on H3 output, so run H1-H4 (and at least H3 for every dataset) before H5.

## Results

Pre-computed experiment results are included in `thesis_results/`. Each per-dataset
folder is organised by hypothesis:

| Subfolder | Contents |
|-----------|----------|
| `h1/` | band-drop degradation curves, per-band importance scores |
| `h2/` | label-efficiency curves, low-label ratio and slope analysis |
| `h3/` | geometry metrics: KNN-LR gap, silhouette, linear CKA, t-SNE plots |
| `h4/` | time-drop degradation curves, time-segment importance |
| `cross_modality/` | H5 Spearman rank correlation matrix, radar plots, practitioner table |
| `consolidated/` | master CSV tables merged across all six datasets |

Trained model checkpoints (`*.pt`) and raw embedding arrays (`*.npy`) are not
included in the repository. To regenerate them, follow the "How to run" steps above.

## Attribution

The four custom SSL methods, the training and evaluation pipeline, and the hypothesis
and ablation scripts were implemented for this project. TS2Vec
([Yue et al., 2022](https://github.com/zhihanyue/ts2vec)) and MiniRocket
([Dempster et al., 2021](https://github.com/angus924/minirocket)) are used as baselines
without modification. The datasets are from the MONSTER benchmark
([Dempster et al., 2024](https://huggingface.co/monster-monash)).
