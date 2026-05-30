#!/bin/bash
#SBATCH --job-name=ssl_train
#SBATCH --output=Master_thesis/%x_%A_%a.out
#SBATCH --error=Master_thesis/%x_%A_%a.err
#SBATCH --time=22:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:H200:1
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --account=nc23
#SBATCH --array=1-6%4

# SSL training array: six datasets across three modalities, run in parallel.
# Defaults to seed 0. Re-launch for additional seeds with:
#   sbatch --export=ALL,TRAIN_SEED=1 train_ssl.slurm
#   sbatch --export=ALL,TRAIN_SEED=2 train_ssl.slurm

declare -A DATASET_MAP
DATASET_MAP[1]="crowdsourced"     # EEG       small
DATASET_MAP[2]="stew"             # EEG       medium
DATASET_MAP[3]="opportunity"      # HAR       high channel count (B=113)
DATASET_MAP[4]="pamap2"           # HAR       multi-class (12)
DATASET_MAP[5]="tiselac"          # Satellite short sequences (T=23)
DATASET_MAP[6]="timesen2crop"     # Satellite long sequences (T=365), subsampled to 150k

DATASET="${DATASET_MAP[$SLURM_ARRAY_TASK_ID]}"

if [[ -z "$DATASET" ]]; then
    echo "ERROR: unknown array task id ${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
fi

# Train seed (override via --export=ALL,TRAIN_SEED=N when re-launching).
TRAIN_SEED="${TRAIN_SEED:-0}"

mkdir -p Master_thesis
mkdir -p "Master_thesis/${DATASET}/seed_${TRAIN_SEED}/spectral_only"
mkdir -p "Master_thesis/${DATASET}/seed_${TRAIN_SEED}/temporal_only"
mkdir -p "Master_thesis/${DATASET}/seed_${TRAIN_SEED}/spectemp_5a"
mkdir -p "Master_thesis/${DATASET}/seed_${TRAIN_SEED}/joint"
mkdir -p "Master_thesis/${DATASET}/seed_${TRAIN_SEED}/ts2vec"

echo "Dataset    : $DATASET"
echo "Train seed : $TRAIN_SEED"
echo "Node       : $SLURM_NODELIST"
echo "Start time : $(date)"

source activate thesis-env

echo "--- nvidia-smi ---"
nvidia-smi
echo "------------------"

JOB_START=$(date +%s)

python -u train_ssl.py \
    --dataset     "${DATASET}" \
    --output_base Master_thesis \
    --train_seed  "${TRAIN_SEED}"

EXIT_CODE=$?

JOB_END=$(date +%s)
ELAPSED=$(( JOB_END - JOB_START ))
HR=$(( ELAPSED / 3600 ))
MIN=$(( (ELAPSED % 3600) / 60 ))
SEC=$(( ELAPSED % 60 ))

echo "dataset=${DATASET} seed=${TRAIN_SEED} complete (exit=${EXIT_CODE}) time=${HR}h${MIN}m${SEC}s finished=$(date)"
echo "dataset=${DATASET} seed=${TRAIN_SEED} task=${SLURM_ARRAY_TASK_ID} time=${HR}h${MIN}m${SEC}s exit=${EXIT_CODE} finished=$(date)" \
    >> Master_thesis/timing.txt

exit $EXIT_CODE
