#!/bin/bash
#SBATCH --job-name=run_h2
#SBATCH --output=thesis_results/%x_%A_%a.out
#SBATCH --error=thesis_results/%x_%A_%a.err
#SBATCH --partition=comp
#SBATCH --qos=normal
#SBATCH --account=nc23
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=1-6%2

# H2 (label efficiency) for all six datasets. CPU-only: clean embeddings are
# cached, so H2 only resamples labels and fits logistic regression (sklearn).

DATASETS=(crowdsourced stew opportunity pamap2 tiselac timesen2crop)

SEEDS_ARGS="${SEEDS:-0 1 2}"
RESULTS_ROOT="${RESULTS_ROOT:-Master_thesis}"
MINIROCKET_ROOT="${MINIROCKET_ROOT:-minirocket}"

mkdir -p thesis_results
DATASET="${DATASETS[$((SLURM_ARRAY_TASK_ID - 1))]}"
if [[ -z "$DATASET" ]]; then
    echo "ERROR: bad array task id ${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
fi
mkdir -p "thesis_results/${DATASET}"

echo "Dataset : $DATASET | H2 (CPU) | Seeds: $SEEDS_ARGS | Start: $(date)"

source activate thesis-env
JOB_START=$(date +%s)

python -u h2.py \
    --datasets        "${DATASET}" \
    --seeds           ${SEEDS_ARGS} \
    --results_root    "${RESULTS_ROOT}" \
    --minirocket_root "${MINIROCKET_ROOT}" \
    --output_root     thesis_results \
    --device          cpu

EXIT_CODE=$?
ELAPSED=$(( $(date +%s) - JOB_START ))
echo "H2 ${DATASET} done (exit=${EXIT_CODE}) in $((ELAPSED/60))m $((ELAPSED%60))s"
echo "h2 dataset=${DATASET} time=$((ELAPSED/60))m exit=${EXIT_CODE} finished=$(date)" >> thesis_results/timing.txt
exit $EXIT_CODE
