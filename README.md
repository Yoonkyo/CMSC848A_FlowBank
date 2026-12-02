# How robust are FlowBank's selection decisions? (MATH)

**Team:** Yoonkyo Jung · Heechan Yoon · Kien Vinh Ngo. Course project on FlowBank ([arXiv 2606.11290](https://arxiv.org/abs/2606.11290), [code](https://github.com/umd-huang-lab/FlowBank); original README: [`README_original_FlowBank.md`](README_original_FlowBank.md)).

**Slides:** the talk is [`slides/FlowBank_Robustness_final.pdf`](slides/FlowBank_Robustness_final.pdf) (editable [`.pptx`](slides/FlowBank_Robustness_final.pptx) with speaker notes).

Every number is written by a script to `results/` (index `results/p6_numbers.json`; commands in [`RUN_AND_DETAILS.md`](RUN_AND_DETAILS.md)).

**Tags:** **[orig]** shipped by the authors · **[repr]** we re-ran their code · **[ours]** new experiment · **[sim]** ours, on *simulated* data. ± = SD over seeds.

## 1. Claim we tested

FlowBank makes two selection decisions:

- **(A)** CuraFlow keeps the smallest workflow set whose oracle coverage reaches τ = 0.96 of the pool. The paper also passes the k\*−1 set on.
- **(B)** A GNN routes each query to one workflow. The shipped MATH router uses the k\*−1 = 4 set.

We tested whether both decisions are **stable under small changes to the workflow bank** and whether changes are **explainable**.

**Hypothesis.** On the released MATH pool (31 workflows × 119 train queries), k\* = 5 clears its cut-off by 0.10 pp, while one query is worth 0.84 pp **[repr]**. So decision A may hinge on one query.

## 2. What we did

- **Reproduced** the shipped routers and CuraFlow on CPU, and retrained the MATH router with its shipped seed **[repr]**.
- **Stage 2 [ours].** An exact, vectorised CuraFlow (verified 31/31 against the original). Perturbations: τ sweep, leave-one-out, query removal, all 3689 single score flips, 1000 bootstraps.
- **Noise floor.** Run-to-run disagreement measured from the authors' 3-run AMC labels, then 300 *simulated* re-executions of the MATH pool per setting, each re-curated **[sim]**.
- **Stage 3.** On the shipped k = 4 portfolio we retrained the authors' GNN, 10 seeds per checkpoint rule:
  - chosen on test, their default **[repr]**;
  - none, i.e. the last epoch **[ours]**;
  - chosen on 24 val queries (95 left for training) **[ours]**.
- **Edits.** Real code edits of workflow W2 are built but could not run (§5). Instead we simulated single-point edits of W2's shipped scores, costs or description embedding, each with a known per-query Δe **[sim]**. Stage 2 is re-curated; Stage 3 is retrained on the fixed k = 4 set (last epoch, 5 paired seeds).

## 3. What happened

| Finding | Value | Tag |
|---|---|---|
| Shipped routers' accuracy = paper Table 1 (MATH/DROP/AMC/MBPP) | 69.34/83.49/67.94/84.26 | repr |
| Shipped checkpoints chosen on the **test** set | 4 of 4 | orig |
| Exactly tied optimal subsets at k = 4 / 5 | 2 / 6 | ours |
| One score flip changes k\* / members | 9.2% / 29.7% | ours |
| One query removed changes k\* / members | 0 / 31 of 119 | ours |
| Bootstrap: k\* = 3 / 4 / 5; same k\* = 5 portfolio | 18.3 / 51.2 / 27.5%; 0.2% | ours |
| Two runs of a fixed workflow disagree on a query (AMC) | 2.3–2.8% | ours |
| Simulated pool re-runs at that rate: k\* / members change | 98.7% / 100.0% | sim |
| Router accuracy: checkpoint on test / none / on val | 68.17±0.43 / 67.30±0.28 / 62.70±1.66 | repr/ours |
| Best single workflow chosen on train (W4) / test oracle | 63.99 / 83.74 | ours/repr |
| W2 loses 10% of solves / gains 50% of Precalc failures: Δacc; re-routed (noise: 0.17) | -2.80 / +5.19 pp; 0.29 / 0.32 | sim |

**Mechanisms.**

- **Single flips [ours].**
  - 82% of k\* changes make a never-solved query solved, which raises the ceiling and the cut-off.
  - 71% of member-only changes swap in another of the 6 tied optima. Their tie-break correlations span just 0.5427–0.5573.
- **Router [repr/ours].**
  - The shipped seed's 69.34 beats all 10 of our test-selected seeds.
  - In 7/10 val-selected seeds one workflow receives ≥ 80% of test queries.
- **Edits [sim].**
  - The Precalc gain raises W2's Precalculus share +58 pp.
  - Losing Number-Theory solves moves NT off W2 (-16 pp). Other types drift toward W2 (+13…+20 pp), close to noise (≤ +15 pp).
  - Unexplained: after the uniform degradation the router sends *more* queries to W2 (24→30%), costing -1.69 pp (noise ≤ 0.41).

## 4. What we conclude

1. **Decision A is not identifiable from one execution of 119 queries.** With a 0.12-query margin and 6 exact ties, simulated re-runs at ≈ 2.6% noise change the τ = 0.96 members in 100.0% of draws **[sim]**. The single-flip changes reflect the rule (ceiling inflation, tie swaps), not the workflows. Only F12, F27 and F30 are fairly robust: they sit in 5 of the 6 tied optima.
2. **Decision B adds value, but less than reported.**
   - The last-epoch router beats the best train-chosen single workflow by +3.3 pp, with the shipped, possibly test-tuned hyper-parameters.
   - Choosing checkpoints on 24 val queries loses to it (-1.30 pp).
   - 69.34 is a test-selected best case (+0.9 pp on average), and seeds agree on only 0.85 of per-query routes.
3. **Edit responses are partly explainable [sim].**
   - Our improvement propagates by problem type.
   - In the degradations only the targeted type moves beyond noise, and uniform degradation makes routing worse.
   - Descriptions act mostly as identifiers: a collision with W4's re-routes 0.41 and costs -0.86 pp, while zero/random/permuted ones stay within noise.

## 5. What did not work, and limitations

- **No real edits.** Our OpenAI key had no credit (`insufficient_quota`, $0.00 spent). The reconstructed W2 (its code is not shipped), three edits and description re-embedding are mock-tested but unexecuted (`experiments/p4_run_all.sh`, ≈ $9). Simulated edits show reactions to a known Δe, not what a code edit does. A cost-only edit also rescales all normalised costs (+21%).
- **Noise model.** The rate comes from AMC, not MATH. A 1% rate (MBPP-like) still changes members in 99.7% of draws. Difficulty-weighted flips change k\* in only 42.0%, sometimes downward.
- **Small data.** One benchmark, 119 train queries, 5 paired seeds per edit.
  - Under val selection even noise re-routes up to 0.75 of queries, and degradation effects flip sign (+0.25 pp).
  - Stage 3 cannot follow a changed portfolio, since only the shipped four workflows have test scores.
- **Reproducibility.** A second full run on another CPU node reproduced Stages 0–2 exactly. Stage-3 training is not bit-identical across CPU types: seed-averaged accuracies moved ≤ 0.49 pp and the val-chosen hyper-parameters flipped (`results/rerun_key_metrics.csv`).
- **Also.** The k = 4 oracle is 81.51% (train) / 83.74% (test) vs the router's 67.30%. MBPP cost: 1.66 vs 1.62 (×10⁻³ $).
