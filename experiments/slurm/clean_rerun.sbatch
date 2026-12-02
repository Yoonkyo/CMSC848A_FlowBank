#!/usr/bin/env bash
# Clean re-run check: a fresh clone of the committed repo regenerates every results/ file with
# empty caches (bash experiments/run_all.sh --clean); results_committed/ keeps the committed copy
# for experiments/p6_compare_rerun.py. Usage: sbatch experiments/slurm/clean_rerun.sbatch <clone_dir>
#SBATCH --job-name=flowbank_clean
#SBATCH --partition=cml-dpart
#SBATCH --account=cml
#SBATCH --qos=cml-medium
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
CLONE="$1"
cd "$CLONE"
# conda: the installation on PATH when you submit (override with CONDA_BASE=/path/to/conda sbatch ...)
source "${CONDA_BASE:-$(conda info --base)}/etc/profile.d/conda.sh"
conda activate flowbank
echo "clean rerun in $CLONE on $(hostname) start $(date)"
mv results results_committed
mkdir -p results/p4/exec
# hand-written documents and records of (failed) API attempts cannot be regenerated offline
cp results_committed/NOTES.md results_committed/BLOCKERS.md results_committed/PROGRESS.md results_committed/api_spend.csv results/
cp results_committed/p4/exec/* results/p4/exec/
P3_PARALLEL=8 P4_PARALLEL=8 bash experiments/run_all.sh --clean
echo "end $(date)"
