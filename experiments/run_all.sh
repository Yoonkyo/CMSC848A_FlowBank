#!/usr/bin/env bash
# Re-run every API-free phase from clean, in order. (P4 real re-execution needs API credit:
# experiments/p4_run_all.sh.)  Usage: bash experiments/run_all.sh [--clean]
#   --clean  delete cached training runs / selector-data copies first (results are regenerated).
# Parallelism: P3_PARALLEL / P4_PARALLEL (default 4). ~2 h on 8 CPU cores.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export P3_PARALLEL=${P3_PARALLEL:-4} P4_PARALLEL=${P4_PARALLEL:-4}
if [[ "${1:-}" == "--clean" ]]; then rm -rf experiments/_cache/runs experiments/_cache/data; fi
mkdir -p experiments/_cache
py() { echo ">>> $* ($(date +%H:%M:%S))"; python -W ignore "$@"; }
py experiments/p0_recon.py
py experiments/p1_reproduce.py
py experiments/p2_stage2_robustness.py
py experiments/p2_verify_against_curaflow.py
# the Stage-2 execution-noise Monte Carlo is single-threaded: run it next to P3
python -W ignore experiments/p4_exec_noise_stage2.py > experiments/_cache/p4_mc.log 2>&1 &
MC=$!
py experiments/p3_noise_floor.py
wait $MC; echo ">>> p4_exec_noise_stage2.py done"
PROTOCOL=final py experiments/p4_sim_edits.py
PROTOCOL=val py experiments/p4_sim_edits.py
py experiments/p5_interpret.py
py experiments/p6_numbers.py
py experiments/p6_make_readme.py
py experiments/p6_make_slides.py
py experiments/p6_check.py
