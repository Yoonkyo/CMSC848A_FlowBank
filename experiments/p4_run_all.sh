#!/usr/bin/env bash
# P4 with REAL re-execution (needs OpenAI credit; blocked as of 2026-12-01, see results/BLOCKERS.md B6).
# Estimated cost: 5 runs x 605 queries x ~$0.0035 = ~$10.6 (+ <$0.01 embeddings). The runner prints the
# estimate and refuses to exceed the $30 cap recorded in results/api_spend.csv.
# The key is read from $OPENAI_API_KEY only; it is never written to disk.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
for spec in "w2_base r1" "w2_base r2" "w2_no_programmer r1" "w2_ensemble1 r1" "w2_prompt_swap r1"; do
  set -- $spec
  python -W ignore experiments/p4_run_workflow.py --variant "$1" --run "$2" --split all --concurrency 16
done
python experiments/p4_descriptions.py
python -W ignore experiments/p4_real.py
