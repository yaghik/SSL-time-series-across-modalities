#!/bin/bash
#SBATCH --job-name=minirocket_train
#SBATCH --output=minirocket/%x_%A_%a.out
#SBATCH --error=minirocket/%x_%A_%a.err
#SBATCH --partition=comp
#SBATCH --qos=normal
#SBATCH --account=nc23
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=1-18

# 18 tasks = 3 seeds x 6 datasets, all CPU-only.
#   tasks  1-6  -> seed 0, datasets 1-6
#   tasks  7-12 -> seed 1, datasets 1-6
#   tasks 13-18 -> seed 2, datasets 1-6

DATASETS_PER_SEED=6
SEED_IDX=$(( (SLURM_ARRAY_TASK_ID - 1) / DATASETS_PER_SEED ))
DATASET_IDX=$(( (SLURM_ARRAY_TASK_ID - 1) % DATASETS_PER_SEED + 1 ))

declare -A DATASET_MAP
DATASET_MAP[1]="crowdsourced"    # EEG
DATASET_MAP[2]="stew"            # EEG
DATASET_MAP[3]="opportunity"     # HAR
DATASET_MAP[4]="pamap2"          # HAR
DATASET_MAP[5]="tiselac"         # Satellite
DATASET_MAP[6]="timesen2crop"    # Satellite (subsampled to 150k)

DATASET="${DATASET_MAP[$DATASET_IDX]}"
SEED="$SEED_IDX"

if [[ -z "$DATASET" ]]; then
    echo "ERROR: unknown dataset idx ${DATASET_IDX} (array task ${SLURM_ARRAY_TASK_ID})" >&2
    exit 1
fi

mkdir -p minirocket
mkdir -p "minirocket/${DATASET}/seed_${SEED}"

# Optional: set SKIP_FEATURES=1 to load cached features and skip re-extraction.
SKIP_FLAG=""
if [[ "${SKIP_FEATURES:-0}" == "1" ]]; then
    echo "SKIP_FEATURES=1: loading cached features, skipping re-extraction."
    SKIP_FLAG="--skip_features"
fi

echo "Dataset    : $DATASET (idx=$DATASET_IDX)"
echo "Train seed : $SEED"
echo "Start time : $(date)"

source activate minirocket-thesis

JOB_START=$(date +%s)

python -u train_minirocket.py \
    --output_base minirocket \
    --datasets    "${DATASET}" \
    --train_seed  "${SEED}" \
    ${SKIP_FLAG}

EXIT_CODE=$?

JOB_END=$(date +%s)
ELAPSED=$(( JOB_END - JOB_START ))
HR=$(( ELAPSED / 3600 ))
MIN=$(( (ELAPSED % 3600) / 60 ))
SEC=$(( ELAPSED % 60 ))

echo "dataset=${DATASET} seed=${SEED} complete (exit=${EXIT_CODE}) time=${HR}h${MIN}m${SEC}s finished=$(date)"
echo "dataset=${DATASET} seed=${SEED} task=${SLURM_ARRAY_TASK_ID} time=${HR}h${MIN}m${SEC}s exit=${EXIT_CODE} finished=$(date)" \
    >> minirocket/timing.txt

exit $EXIT_CODE
