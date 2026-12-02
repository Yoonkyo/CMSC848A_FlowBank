#!/usr/bin/env bash
# CPU-only batch for the compute-heavy, API-free phases (P3 retraining, P4 Stage-2 noise Monte
# Carlo, P4 simulated edits). Everything also runs on a laptop CPU; SLURM is only used to keep
# heavy work off the shared submission node. No GPU requested.
# Usage, from the repository root: sbatch experiments/slurm/cpu_batch.sbatch
#SBATCH --job-name=flowbank_cpu
#SBATCH --partition=cml-dpart
#SBATCH --account=cml
#SBATCH --qos=cml-medium
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/_cache/slurm/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the repository root (the --output path above is relative to it)
[[ -f experiments/run_all.sh ]] || { echo "submit this job from the repository root" >&2; exit 1; }
# conda: the installation on PATH when you submit (override with CONDA_BASE=/path/to/conda sbatch ...)
source "${CONDA_BASE:-$(conda info --base)}/etc/profile.d/conda.sh"
conda activate flowbank
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "host $(hostname) cpus $(nproc) start $(date)"
# Stage-2 execution-noise Monte Carlo on 1 core, concurrently with P3 on 7 workers
P4_MC_DRAWS=200 python -W ignore experiments/p4_exec_noise_stage2.py > experiments/_cache/slurm/p4_mc.log 2>&1 &
MC=$!
P3_PARALLEL=7 python -W ignore experiments/p3_noise_floor.py > experiments/_cache/slurm/p3.log 2>&1
echo "P3 done $(date)"
wait $MC
echo "MC done $(date)"
P4_PARALLEL=8 python -W ignore experiments/p4_sim_edits.py > experiments/_cache/slurm/p4_sim.log 2>&1 || echo "P4 sim exited $?"
echo "end $(date)"
