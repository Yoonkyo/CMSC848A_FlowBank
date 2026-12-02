"""P6 — write README.md from results/p6_numbers.json (no number is typed by hand).
Run: python experiments/p6_make_readme.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, RESULTS  # noqa: E402

N = json.load(open(os.path.join(RESULTS, "p6_numbers.json")))


def v(k):
    return N[k]["value"]


def sim(c, f):
    return v(f"sim_{c}_{f}")


def main():
    readme = f"""# How robust are FlowBank's selection decisions? (MATH)

**Team:** Yoonkyo Jung · Heechan Yoon · Kien Vinh Ngo. Course project on FlowBank ([arXiv 2606.11290](https://arxiv.org/abs/2606.11290), [code](https://github.com/umd-huang-lab/FlowBank); original README: [`README_original_FlowBank.md`](README_original_FlowBank.md)).

**Slides:** the talk is [`slides/FlowBank_Robustness_final.pdf`](slides/FlowBank_Robustness_final.pdf) (editable [`.pptx`](slides/FlowBank_Robustness_final.pptx) with speaker notes).

Every number is written by a script to `results/` (index `results/p6_numbers.json`; commands in [`RUN_AND_DETAILS.md`](RUN_AND_DETAILS.md)).

**Tags:** **[orig]** shipped by the authors · **[repr]** we re-ran their code · **[ours]** new experiment · **[sim]** ours, on *simulated* data. ± = SD over seeds.

## 1. Claim we tested

FlowBank makes two selection decisions:

- **(A)** CuraFlow keeps the smallest workflow set whose oracle coverage reaches τ = 0.96 of the pool. The paper also passes the k\\*−1 set on.
- **(B)** A GNN routes each query to one workflow. The shipped MATH router uses the k\\*−1 = 4 set.

We tested whether both decisions are **stable under small changes to the workflow bank** and whether changes are **explainable**.

**Hypothesis.** On the released MATH pool ({v('pool_n_wf')} workflows × {v('pool_n_q')} train queries), k\\* = {v('k_star')} clears its cut-off by {v('margin_pp')} pp, while one query is worth {v('one_query_pp')} pp **[repr]**. So decision A may hinge on one query.

## 2. What we did

- **Reproduced** the shipped routers and CuraFlow on CPU, and retrained the MATH router with its shipped seed **[repr]**.
- **Stage 2 [ours].** An exact, vectorised CuraFlow (verified {v('verify_ok')}/{v('verify_n')} against the original). Perturbations: τ sweep, leave-one-out, query removal, all {v('flip_n')} single score flips, {v('boot_B')} bootstraps.
- **Noise floor.** Run-to-run disagreement measured from the authors' 3-run AMC labels, then {v('mc_homog_n')} *simulated* re-executions of the MATH pool per setting, each re-curated **[sim]**.
- **Stage 3.** On the shipped k = 4 portfolio we retrained the authors' GNN, 10 seeds per checkpoint rule:
  - chosen on test, their default **[repr]**;
  - none, i.e. the last epoch **[ours]**;
  - chosen on {v('p3_n_val')} val queries ({v('p3_n_train')} left for training) **[ours]**.
- **Edits.** Real code edits of workflow W2 are built but could not run (§5). Instead we simulated single-point edits of W2's shipped scores, costs or description embedding, each with a known per-query Δe **[sim]**. Stage 2 is re-curated; Stage 3 is retrained on the fixed k = 4 set (last epoch, 5 paired seeds).

## 3. What happened

| Finding | Value | Tag |
|---|---|---|
| Shipped routers' accuracy = paper Table 1 (MATH/DROP/AMC/MBPP) | {v('repro_acc_math')}/{v('repro_acc_drop')}/{v('repro_acc_amc')}/{v('repro_acc_mbpp')} | repr |
| Shipped checkpoints chosen on the **test** set | {v('ship_n_test_selected')} of 4 | orig |
| Exactly tied optimal subsets at k = 4 / 5 | {v('ties_k4')} / {v('ties_k5')} | ours |
| One score flip changes k\\* / members | {v('flip_kstar_pct')}% / {v('flip_member_pct')}% | ours |
| One query removed changes k\\* / members | {v('rmq_kstar_changed')} / {v('rmq_member_changed')} of {v('pool_n_q')} | ours |
| Bootstrap: k\\* = 3 / 4 / 5; same k\\* = 5 portfolio | {v('boot_k3_pct')} / {v('boot_k4_pct')} / {v('boot_k5_pct')}%; {v('boot_same_portfolio_pct')}% | ours |
| Two runs of a fixed workflow disagree on a query (AMC) | {v('exec_noise_amc_fixed_min_pct')}–{v('exec_noise_amc_fixed_max_pct')}% | ours |
| Simulated pool re-runs at that rate: k\\* / members change | {v('mc_homog_kstar_pct')}% / {v('mc_homog_member_pct')}% | sim |
| Router accuracy: checkpoint on test / none / on val | {v('authors_protocol_acc_mean')}±{v('authors_protocol_acc_std')} / {v('no_selection_acc_mean')}±{v('no_selection_acc_std')} / {v('val_protocol_acc_mean')}±{v('val_protocol_acc_std')} | repr/ours |
| Best single workflow chosen on train (W4) / test oracle | {v('best_single_acc')} / {v('oracle_test_math')} | ours/repr |
| W2 loses 10% of solves / gains 50% of Precalc failures: Δacc; re-routed (noise: {v('sim_noise_moved_mean')}) | {sim('degrade_uniform10', 'dacc')} / {sim('improve_precalc50', 'dacc')} pp; {sim('degrade_uniform10', 'moved')} / {sim('improve_precalc50', 'moved')} | sim |

**Mechanisms.**

- **Single flips [ours].**
  - {v('mech_kstar_on_unsolved_pct')}% of k\\* changes make a never-solved query solved, which raises the ceiling and the cut-off.
  - {v('mech_member_tie_pct')}% of member-only changes swap in another of the {v('ties_k5')} tied optima. Their tie-break correlations span just {v('tie5_corr_best')}–{v('tie5_corr_max')}.
- **Router [repr/ours].**
  - The shipped seed's {v('retrain1881_acc')} beats all 10 of our test-selected seeds.
  - In {v('val_collapse_n')}/{v('val_n_seeds')} val-selected seeds one workflow receives ≥ 80% of test queries.
- **Edits [sim].**
  - The Precalc gain raises W2's Precalculus share {v('type_precalc_w2_shift')} pp.
  - Losing Number-Theory solves moves NT off W2 ({v('type_nt_w2_shift')} pp). Other types drift toward W2 ({v('type_nt_other_min')}…{v('type_nt_other_max')} pp), close to noise (≤ {v('noise_type_shift_max')} pp).
  - Unexplained: after the uniform degradation the router sends *more* queries to W2 ({sim('degrade_uniform10', 'w2share_base')}→{sim('degrade_uniform10', 'w2share')}%), costing {sim('degrade_uniform10', 'routing')} pp (noise ≤ {v('noise_routing_effect_absmax')}).

## 4. What we conclude

1. **Decision A is not identifiable from one execution of {v('pool_n_q')} queries.** With a {v('margin_q')}-query margin and {v('ties_k5')} exact ties, simulated re-runs at ≈ {v('exec_noise_amc_fixed_pct')}% noise change the τ = 0.96 members in {v('mc_homog_member_pct')}% of draws **[sim]**. The single-flip changes reflect the rule (ceiling inflation, tie swaps), not the workflows. Only F12, F27 and F30 are fairly robust: they sit in {v('tie5_core_n')} of the {v('ties_k5')} tied optima.
2. **Decision B adds value, but less than reported.**
   - The last-epoch router beats the best train-chosen single workflow by +{v('nosel_gain')} pp, with the shipped, possibly test-tuned hyper-parameters.
   - Choosing checkpoints on {v('p3_n_val')} val queries loses to it ({v('val_minus_best_single')} pp).
   - {v('paper_acc_math')} is a test-selected best case (+{v('testsel_optimism')} pp on average), and seeds agree on only {v('no_selection_agree')} of per-query routes.
3. **Edit responses are partly explainable [sim].**
   - Our improvement propagates by problem type.
   - In the degradations only the targeted type moves beyond noise, and uniform degradation makes routing worse.
   - Descriptions act mostly as identifiers: a collision with W4's re-routes {sim('desc_swap_w4', 'moved')} and costs {sim('desc_swap_w4', 'dacc')} pp, while zero/random/permuted ones stay within noise.

## 5. What did not work, and limitations

- **No real edits.** Our OpenAI key had no credit (`insufficient_quota`, ${v('api_spend_usd')} spent). The reconstructed W2 (its code is not shipped), three edits and description re-embedding are mock-tested but unexecuted (`experiments/p4_run_all.sh`, ≈ ${v('p4_real_cost_estimate')}). Simulated edits show reactions to a known Δe, not what a code edit does. A cost-only edit also rescales all normalised costs ({v('costnorm_others')}%).
- **Noise model.** The rate comes from AMC, not MATH. A 1% rate (MBPP-like) still changes members in {v('mc_homog001_member_pct')}% of draws. Difficulty-weighted flips change k\\* in only {v('mc_diff_kstar_pct')}%, sometimes downward.
- **Small data.** One benchmark, {v('pool_n_q')} train queries, 5 paired seeds per edit.
  - Under val selection even noise re-routes up to {v('simval_noise_moved_max')} of queries, and degradation effects flip sign ({v('simval_degrade_uniform10_dacc')} pp).
  - Stage 3 cannot follow a changed portfolio, since only the shipped four workflows have test scores.
- **Reproducibility.** A second full run on another CPU node reproduced Stages 0–2 exactly. Stage-3 training is not bit-identical across CPU types: seed-averaged accuracies moved ≤ {v('rerun_max_acc_diff_pp')} pp and the val-chosen hyper-parameters flipped (`results/rerun_key_metrics.csv`).
- **Also.** The k = 4 oracle is {v('cov_k4')}% (train) / {v('oracle_test_math')}% (test) vs the router's {v('no_selection_acc_mean')}%. MBPP cost: {v('repro_cost_mbpp')} vs {v('paper_cost_mbpp')} (×10⁻³ $).
"""
    open(os.path.join(REPO, "README.md"), "w").write(readme)
    print("README.md written")


if __name__ == "__main__":
    main()
