#!/bin/bash
#SBATCH --job-name=run_h5
#SBATCH --output=thesis_results/%x_%j.out
#SBATCH --error=thesis_results/%x_%j.err
#SBATCH --time=18:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=comp
#SBATCH --qos=normal
#SBATCH --account=nc23

# H5 cross-modality aggregation. CPU-only. Reads h3_geometry.csv from every
# dataset folder, so it depends on the H3 runs having finished.

source activate thesis-env
JOB_START=$(date +%s)

python -u h5.py --output_root thesis_results
EXIT_CODE=$?

ELAPSED=$(( $(date +%s) - JOB_START ))
echo "H5 complete (exit=${EXIT_CODE}) in $((ELAPSED/60))m $((ELAPSED%60))s"
echo "h5_aggregate time=$((ELAPSED/60))m exit=${EXIT_CODE} finished=$(date)" >> thesis_results/timing.txt
exit $EXIT_CODE
