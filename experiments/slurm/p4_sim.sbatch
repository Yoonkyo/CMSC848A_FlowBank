#!/usr/bin/env bash
# CPU-only: P4 simulated edits under the secondary val protocol (the primary final-epoch protocol
# runs as the last step of cpu_batch.sbatch). Usage, from the repository root:
# sbatch experiments/slurm/p4_sim.sbatch
#SBATCH --job-name=flowbank_p4sim
#SBATCH --partition=cml-dpart
#SBATCH --account=cml
#SBATCH --qos=cml-medium
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=experiments/_cache/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the repository root (the --output path above is relative to it)
[[ -f experiments/run_all.sh ]] || { echo "submit this job from the repository root" >&2; exit 1; }
# conda: the installation on PATH when you submit (override with CONDA_BASE=/path/to/conda sbatch ...)
source "${CONDA_BASE:-$(conda info --base)}/etc/profile.d/conda.sh"
conda activate flowbank
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "start P4 sim (val) $(date)"
PROTOCOL=val P4_PARALLEL=8 python -W ignore experiments/p4_sim_edits.py > experiments/_cache/slurm/p4_sim_val.log 2>&1
echo "end $(date)"
