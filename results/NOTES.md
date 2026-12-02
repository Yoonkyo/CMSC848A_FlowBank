# P0 recon notes (no API used)

Evidence for every number below is written by `python experiments/p0_recon.py` to `results/p0/`
(and by `p1_reproduce.py` to `results/p1_reproduction.csv`). Provenance tags: `[original]` = shipped by the authors,
`[reproduced]` = we re-ran their code, `[ours]` = new analysis.

## Q1. Which workflows form the shipped MATH k=4 portfolio, and how do they map to pool IDs?

| selector label | pool ID in `CuraFlow/examples/math_single_sources.json` | train acc (119) | test acc (486) | test mean cost/query |
|---|---|---|---|---|
| W1 | Flow_12 | 0.605 | 0.615 | $0.00257 |
| W2 | Flow_21 | 0.580 | 0.646 | $0.00297 |
| W3 | Flow_27 | 0.588 | 0.617 | $0.00111 |
| W4 | Flow_30 | 0.605 | 0.640 | $0.00149 |

Source: `results/p0/portfolio_mapping.csv` `[original]`.
- **Method.** The mapping is computed, not assumed. Each W's 119 train effect values in `data/example/math/selector_data.npz` equal exactly one pool row (119/119 agreement). The next-best pool row agrees on at most 0.8908 (`next_best_agreement`). The shipped train costs also equal `math_single_costs.json` for those four flows.
- **Train query order.** The npz train rows are in the same order as `math_single_queries.json` (= `datasets/math_validate.jsonl`).
- **Portfolios differ.** {Flow_12, Flow_21, Flow_27, Flow_30} is CuraFlow's best **k=4** subset (`results/p1_reproduction.csv`). At **τ=0.96** CuraFlow picks **k\*=5** = {Flow_1, Flow_12, Flow_21, Flow_27, Flow_30}, so the shipped GNN portfolio ≠ the τ=0.96 portfolio. We never conflate the two.
- **Reconciliation.**
  - Paper Sec. 4.1 (HTML v1): "Stage 2 fixes the saturation ratio at τ=0.96 and curates two compact portfolios of sizes k\* and k\*−1". The shipped MATH selector uses the **k\*−1** portfolio.
  - How the authors chose between k\* and k\*−1 is not stated.
  - The data config comment `k=4 rel-α=0.03` points to a stop rule that does not ship. It is consistent with "stop when relative coverage gain < 3 %": k 3→4 gains +4.30 %, k 4→5 gains +2.06 % (`results/p0/curaflow_reference_gains.csv`). This is our hypothesis, not a documented fact.
- **The k=4 subset won a tie.** Two size-4 subsets reach 97/119; the tie-break (lower mean pairwise correlation, 0.515 vs 0.553) picked the shipped one (`results/p2/baseline_ties.csv`).

## Q2. Do per-query TEST scores and costs ship for the portfolio workflows?

**Yes, for the four portfolio workflows only** (`results/p0/shipped_split_summary.csv`):
- 486 test × 4 effect values in {0,1}, plus USD costs (`cost == raw_cost`). There are no NaNs.
- 7 test cells (8 train cells) have cost 0. In DiverseFlow a failed problem is recorded as score 0, cost 0 (`DiverseFlow/benchmarks/math.py:196-198`).
- Oracle test accuracy on the portfolio is 0.8374 `[original]`, = paper Table 2 "Oracle 83.74".

**Test scores do NOT ship for any non-portfolio pool workflow** (e.g. Flow_1, Flow_24, ScoreFlow). `math_single_sources.json` has only the 119 train queries. So a Stage-3 selector over the τ=0.96 k\*=5 portfolio cannot be trained without new API runs.

## Q3. Is the MATH problem type recoverable per query?

**Yes.** Every query text matches `problem` in `datasets/math_validate.jsonl` (all 119 train) or `datasets/math_test.jsonl` (all 486 test). Those rows carry `type` and `level`. All 605 are Level 5.

| split | Prealgebra | Number Theory | Precalculus | Counting & Probability |
|---|---|---|---|---|
| train | 38 | 30 | 27 | 24 |
| test | 155 | 124 | 108 | 99 |

Per-query table: `results/p0/query_types.csv` (`problem_type_counts.csv`).

## Q4. Exact commands

Environment: `conda activate flowbank` (python 3.10, torch 2.1.0+cpu, torch_geometric 2.7.0, numpy 1.26). See `RUN_AND_DETAILS.md`.

```bash
# Inference with the shipped selectors (authors' entry point; CPU works, max |Δ| = 6e-8)
python inference.py --all --assert
# Stage 2 (authors' CuraFlow) on the shipped 31x119 MATH pool. Use a FRESH output dir or
# --force-recompute: the script silently reuses a cached k_coverage.csv in --output-dir.
python CuraFlow/k_coverage_selection.py --dataset-name MATH \
    --sources CuraFlow/examples/math_single_sources.json \
    --output-dir results/p1/curaflow_math --max-k 6 --force-recompute
# Stage 3 (authors' trainer) on the shipped data — NOTE: selects the checkpoint on TEST (see below)
python QueryMatching/query_matching.py --benchmark math --no_wandb \
    --override learning_rate=1e-3 embedding_dim=16 cost_weight=0.1
```

Our wrappers (no original file is modified):

```bash
python experiments/p0_recon.py                 # this note's evidence
python experiments/p1_reproduce.py             # inference x4 + CuraFlow rerun -> results/p1_reproduction.csv
python experiments/p2_stage2_robustness.py     # Stage-2 robustness (primary)
python experiments/p3_noise_floor.py           # Stage-3 retraining with a val split, 10 seeds
```

## Other findings from recon (affect how we run P1–P4)

1. **The shipped checkpoints were selected on the test set.**
   - With no `val` rows in the split, `graph_nn.py:197-200` falls back to `select_metric = test_result`.
   - For all four shipped runs, the stored `result_predict` equals the max over epochs of the logged `test_result`. MATH: 0.6201 at epoch 291; the final epoch is 0.5960 (`results/p0/shipped_checkpoint_selection.csv`, `[original]`).
   - The paper's MATH 69.34 is therefore a test-selected number. P3 retrains with a validation split carved from train; the authors' code supports `split=='val'` natively.
2. **The two shipped metrics differ.**
   - `result_predict` is the cost-weighted combined value 0.9·ẽ − 0.1·c̃, not accuracy.
   - Selector accuracy = mean `predicted_effect_raw` = 0.6934 (MATH), matching paper Table 1.
   - All four benchmarks' accuracies match Table 1 (`results/p1_reproduction.csv`).
3. **Workflow source code for the portfolio is not shipped.**
   - Only `DiverseFlow/workspace/MATH/workflows/round_1` (a single bare Custom call) and `template/` exist. The upstream GitHub tree has the same files.
   - P4 therefore edits a description-faithful *reconstruction*; see `results/BLOCKERS.md`.
   - For the same reason `describe_workflows.py` cannot regenerate the shipped descriptions.
4. **The shipped workflow node features are embeddings of the descriptions in `workflow_descriptions.json`.**
   - They are 4×1536, unit norm, and fp16-quantised. Ordering is positional (row i = W(i+1)).
   - The descriptions (69–133 words) are shorter than `describe_workflows.py`'s 110–180-word target, so they were probably edited by hand.
5. **DiverseFlow scoring is not purely rule-based.** `MATHBenchmark.evaluate_problem` uses a gpt-4o-mini answer-extraction call and, on mismatch, a gpt-4o-mini judge call. `antlr4` is absent, so sympy `parse_latex` is unavailable. P4 records both the protocol score and a rule-only score.
6. **Per-query cost in the shipped data is approximate.** It is a sorted difference of a cumulative tracker shared by up to 50 concurrent queries (`benchmarks/benchmark.py:95-113`). Our runner gives each query its own workflow instance, so per-query cost is exact.
7. **`Programmer` executes LLM-written code with `exec` in a subprocess.** It has a 20 s timeout and only a substring blacklist, with no sandbox. Our runner executes from a scratch cwd.
8. **Min–max normalisation of effect and cost spans all edges, including test** (`multi_task_graph_selector.py:105-117`). Replacing the max-cost workflow rescales every label.
9. **Paper Table 1 (HTML v1) accuracies match the shipped selectors** (`results/p1/paper_table1.csv`, `results/p1_reproduction.csv`).
