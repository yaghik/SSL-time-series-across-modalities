#!/bin/bash
#SBATCH --job-name=run_h4
#SBATCH --output=thesis_results/%x_%A_%a.out
#SBATCH --error=thesis_results/%x_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:H200:1
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --account=nc23
#SBATCH --array=1-6%4

# H4 (temporal corruption robustness) for all six datasets.
# One array task per dataset. Needs a GPU for encoder forward passes during
# the corruption sweep.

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

echo "Dataset : $DATASET | H4 | Seeds: $SEEDS_ARGS | Start: $(date)"

source activate thesis-env
echo "--- nvidia-smi ---"; nvidia-smi; echo "------------------"

JOB_START=$(date +%s)

python -u h4.py \
    --datasets        "${DATASET}" \
    --seeds           ${SEEDS_ARGS} \
    --results_root    "${RESULTS_ROOT}" \
    --minirocket_root "${MINIROCKET_ROOT}" \
    --output_root     thesis_results

EXIT_CODE=$?
ELAPSED=$(( $(date +%s) - JOB_START ))
echo "H4 ${DATASET} done (exit=${EXIT_CODE}) in $((ELAPSED/3600))h $(((ELAPSED%3600)/60))m"
echo "h4 dataset=${DATASET} time=$((ELAPSED/60))m exit=${EXIT_CODE} finished=$(date)" >> thesis_results/timing.txt
exit $EXIT_CODE
