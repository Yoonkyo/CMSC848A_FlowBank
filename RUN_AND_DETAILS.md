# Run instructions and details

Companion to `README.md`. Every number in the README and the slides comes from a file in `results/`, written by a script in `experiments/`. `experiments/p6_numbers.py` collects them into `results/p6_numbers.json`, and `experiments/p6_check.py` verifies them.

## Environment

```bash
conda create -n flowbank python=3.10 -y && conda activate flowbank
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu   # or a CUDA wheel
pip install "numpy<2" torch-geometric==2.7.0 scikit-learn "pandas<2.3" PyYAML matplotlib scipy \
            python-pptx openai==1.82.0 aiofiles tenacity tree-sitter==0.23.2 sympy regex pyaml pydantic tqdm
```

- Tested with python 3.10.19, torch 2.1.0+cpu, torch_geometric 2.7.0, numpy 1.26.4, pandas 2.2.3 and openai 1.82.0.
- No GPU is needed. The authors' selector code already picks CUDA when it is available (`multi_task_graph_selector.py:11`), and nothing in `experiments/` hard-codes a device.
- Optional: `experiments/slurm/cpu_batch.sbatch` runs the heavy CPU phases on a cluster node. It is CPU-only, 8 cores. Submit it from the repository root; it activates the `flowbank` env of the conda on your `PATH` (or set `CONDA_BASE`). The `#SBATCH` partition, account and QoS lines are specific to our cluster.
- **API key:** read only from `$OPENAI_API_KEY`. It is never written to disk. `.gitignore` excludes `.env*` and `**/config/config.yaml`. Our runner passes `key=None` to DiverseFlow's `LLMConfig`, so the OpenAI SDK reads the environment variable itself.

## One command per phase (all seeded; re-runs reuse cached training runs in `experiments/_cache/`)

| Phase | Command | API? | Time (8 CPU cores) | Main outputs |
|---|---|---|---|---|
| P0 recon | `python experiments/p0_recon.py` | no | seconds | `results/p0/*.csv`, `results/NOTES.md` |
| P1 reproduce | `python experiments/p1_reproduce.py` | no | ~1 min | `results/p1_reproduction.csv`, `results/p1/` |
| P2 Stage-2 robustness | `python experiments/p2_stage2_robustness.py` | no | ~1.5 min | `results/p2/*.csv`, `results/figures/p2_*.png` |
| P2 check vs CuraFlow | `python experiments/p2_verify_against_curaflow.py` | no | ~10 min | `results/p2/verify_against_curaflow.csv` |
| P3 Stage-3 noise floor | `python experiments/p3_noise_floor.py` | no | ~25 min | `results/p3/*`, `results/figures/p3_*.png` |
| P4 execution noise → Stage 2 | `python experiments/p4_exec_noise_stage2.py` | no | ~1 h on 1 core | `results/p4/exec_noise_*.csv`, `results/p4/stage2_reexec_*.csv` |
| P4 simulated edits → Stage 2+3 | `PROTOCOL=final python experiments/p4_sim_edits.py` (+ `PROTOCOL=val`) | no | ~25 min each | `results/p4/sim_*.csv`, `results/figures/p4_*.png` |
| P4 real edits (blocked, B6) | `bash experiments/p4_run_all.sh` | **yes** (≈ 5 runs × 605 queries at the shipped W2 cost, `results/p6_numbers.json` key `p4_real_cost_estimate`) | ~2 h | `results/p4/exec/*.jsonl`, `results/p4/real_*.csv` |
| P5 interpretation | `python experiments/p5_interpret.py` | no | ~1 min (cached runs) | `results/p5/*.csv` |
| P6 numbers / README / slides / check | `python experiments/p6_numbers.py && python experiments/p6_make_readme.py && python experiments/p6_make_slides.py && python experiments/p6_check.py` | no | ~1 min | `README.md`, `slides/`, `results/p6_*.json` |
| P6 final deck | `python experiments/p6_edit_new_deck.py` | no | ~1 min | `slides/FlowBank_Robustness_final.pptx` (+ .pdf) |
| P6 clean re-run comparison | `python experiments/p6_compare_rerun.py <clone>` | no | seconds | `results/rerun_comparison.csv`, `results/CHECKLIST.md` |

`bash experiments/run_all.sh` runs every API-free phase in order, from clean.

**Two decks.** `slides/FlowBank_Robustness_final.pptx` (+ .pdf) is the talk: the team's simpler, hand-made deck with the review fixes applied. `p6_edit_new_deck.py` rebuilds it from the version first committed to git (as `slides/FlowBank_Robustness_new.pptx`), so it needs the repository history or `--src` with that original, and takes every number from `results/p6_numbers.json`. `slides/FlowBank_Robustness.pptx` is an earlier draft generated entirely by `p6_make_slides.py`. That deck uses the Inter font. LibreOffice needs Inter to export a faithful PDF; if Inter is not installed, point `FONTCONFIG_FILE` at a config that includes it.

## Protocol details

- **Determinism.** Every script is deterministic on a given machine. GNN training (P3/P4) is not bit-identical across CPU types: seed-averaged numbers moved by at most a fraction of a point between two full runs (`results/rerun_key_metrics.csv`). The committed `results/` come from one from-clean run of `experiments/run_all.sh` on one node.
- **Seeds.** Python/NumPy/torch seeds are set per run. The authors' trainer calls `set_seed(config.seed)`. We use reporting seeds 0–9, hyper-parameter-selection seeds 100–102, the bootstrap seed 0, Monte-Carlo seeds 0–4, and simulated-edit seeds 1000–3000.
- **Checkpoint rules (P3).** Three rules, 10 seeds each:
  - **On test.** The authors' trainer, with no val rows, selects the checkpoint on **test**. This is how the shipped checkpoints were chosen.
  - **None.** The weights after the 500th epoch are evaluated, via a runtime hook in `qm_train.py`; no file is modified.
  - **On val.** 20% of the 119 train queries are held out, stratified by MATH type with seed 0 (24 val / 95 train), and written into the selector data as `split='val'`. The authors' trainer then selects by `val_result`.
- **P4 simulated edits.** These use the **no-selection** rule with the shipped hyper-parameters and 5 paired seeds; this is the primary protocol. The val rule is reported as a secondary result in `results/p4/sim_val_*.csv`; it is too unstable on 24 queries.
- **Hyper-parameters (P3).** The grid is lr ∈ {3e-4, 1e-3} × embedding dim ∈ {8, 16, 32}, with λ = cost weight 0.1 fixed, 3 seeds each. The winner is chosen on mean best-val result; ties go to the shipped setting. Test is reported once for the chosen config, plus the λ sweep.
- **CuraFlow semantics (P2).** `experiments/coverage.py` re-implements `CuraFlow/k_coverage_selection.py` exactly: lexicographic enumeration, 1e-12 tie tolerance, the lowest-mean-pairwise-correlation tie-break, and the float saturation test. Coverage is computed in exact integer thirds. It is verified 31/31 against the unmodified script on perturbed pools (`results/p2/verify_against_curaflow.csv`).
- **Execution-noise rates (P4).** These come from the shipped 3-run soft labels: P(two runs disagree on a query) = k(3−k)/3 for a cell with k of 3 runs correct (AMC, MBPP, MATH-ScoreFlow).
- **Real workflow re-execution (P4, blocked).**
  - Code: `experiments/workflows/w2_*` (a reconstruction of W2 = Flow_21 plus single-point edits) and `experiments/p4_run_workflow.py`.
  - Scoring uses DiverseFlow's `MATHBenchmark.evaluate_problem` unmodified: gpt-4o-mini at temperature 0, answer extraction, rule check, then an LLM judge.
  - The plumbing was tested end-to-end with `--mock` (canned responses, no network).

## API spend

`results/api_spend.csv` lists every API attempt with tokens and list-price cost. The total is **$0.00**: the only attempted run (a 3-query smoke test) was refused with `insufficient_quota` (results/BLOCKERS.md, B6). The cap is $30. The runner prints its estimate first and refuses any run that would exceed the cap.

## File map

```
experiments/
  common.py                 paths, loaders, colours, progress log
  coverage.py               exact CuraFlow re-implementation (vectorised)
  qm_train.py               Stage-3 harness around the authors' trainer (val split, data variants)
  p0_recon.py  p1_reproduce.py
  p2_stage2_robustness.py   p2_verify_against_curaflow.py
  p3_noise_floor.py
  p4_exec_noise_stage2.py   p4_variants.py  p4_sim_edits.py
  p4_run_workflow.py  p4_descriptions.py  p4_real.py  p4_run_all.sh  api_spend.py   (real-API path)
  workflows/w2_base, w2_no_programmer, w2_ensemble1, w2_prompt_swap   (graph.py + prompt.py)
  p5_interpret.py
  p6_numbers.py  p6_make_readme.py  p6_make_slides.py  p6_check.py  figures.py
  p6_edit_new_deck.py       fixes to the team's simplified deck (rebuilt from its first commit)
  slurm/cpu_batch.sbatch    run_all.sh
results/
  NOTES.md  BLOCKERS.md  PROGRESS.md  CHECKLIST.md  api_spend.csv  p1_reproduction.csv  p6_numbers.json
  p0/ p1/ p2/ p3/ p4/ p5/   per-phase CSV/JSON (every row tagged [original]/[reproduced]/[ours]/[ours, simulated])
  figures/                  PNG, 300 dpi
slides/FlowBank_Robustness_final.pptx (+ .pdf)  final talk deck (team-made, fixed by p6_edit_new_deck.py)
slides/FlowBank_Robustness.pptx (+ .pdf)        earlier generated draft (p6_make_slides.py)
```

No original pipeline file was modified (`git diff 77735e8 -- CuraFlow QueryMatching DiverseFlow data inference.py` is empty).
