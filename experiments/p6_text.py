"""Result-dependent slide text (verdict table, limitations, conclusions). Numbers via v() only."""
import json
import os

_N = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "p6_numbers.json")))


def v(k):
    return _N[k]["value"]


VERDICT_ROWS = [
    [f"k* (= {v('k_star')} at τ = 0.96)", f"{v('mech_kstar_on_unsolved_pct')}% of single-flip changes: a never-solved query gets solved",
     f"not identifiable (sim. re-run: {v('mc_homog_kstar_pct')}%)"],
    ["portfolio members", f"{v('mech_member_tie_pct')}% of same-k* changes: swaps among {v('ties_k5')} exact ties",
     f"not identifiable (sim. re-run: {v('mc_homog_member_pct')}%)"],
    ["accuracy: checkpoint on test vs none", "best epoch picked with test labels", f"real: +{v('testsel_optimism')} pp"],
    ["per-query routes", "retraining seed alone", f"noise floor: agreement {v('no_selection_agree')}"],
    ["(sim) W2 better on Precalc", f"routed by type: Precalc share {v('type_precalc_w2_shift')} pp",
     f"real: {v('sim_improve_precalc50_dacc')} pp"],
    ["(sim) W2 worse on Number Th.", f"NT off W2 ({v('type_nt_w2_shift')} pp); others ≈ noise",
     f"real: {v('sim_degrade_numtheory50_dacc')} pp"],
    ["(sim) W2 worse uniformly", "MORE queries sent to the degraded W2",
     f"routing loss {v('sim_degrade_uniform10_routing')} pp: unexplained"],
    ["(sim) W2's description", f"W4 collision re-routes {v('sim_desc_swap_w4_moved')}; zero / random ≈ noise",
     f"collision only: {v('sim_desc_swap_w4_dacc')} pp"],
]

VERDICT_NOTES = (
    "[1:00] Putting it together. Decision A, the portfolio, is not identifiable from one execution: k-star changes come "
    f"from new solves on never-solved queries, {v('mech_kstar_on_unsolved_pct')} percent of the time, and membership changes "
    f"are mostly re-orderings of exact ties, {v('mech_member_tie_pct')} percent. Both are explainable mechanisms, but they are "
    "artefacts of the rule, not properties of the workflows, and simulated re-execution noise alone triggers them. Decision B: "
    f"selecting the checkpoint on test adds {v('testsel_optimism')} points on average, which is real. Per-query routes are the "
    "noise floor. For the simulated edits, our improvement is routed by problem type, which is explainable; degradations move "
    "the targeted type correctly, other types only by about the noise level, and a uniform degradation makes the router send "
    "more queries to the degraded workflow, which we cannot explain; among description changes only a collision with another "
    "workflow's description matters.")

LIMITS = [
    f"No real workflow edits: the API key had no credit (${v('api_spend_usd')} spent); the pipeline is built and mock-tested.",
    "Edits are simulated score changes: they show how Stages 2–3 react, not what a code edit does.",
    "Noise rate borrowed from AMC 3-run labels, not MATH; re-runs are simulated.",
    f"One benchmark, {v('pool_n_q')} train and {v('p3_n_val')} validation queries; 5 paired seeds per edit.",
]

CONCLUSIONS = [
    "Decision A is not identifiable from one execution: ties and (simulated) evaluation noise decide the portfolio.",
    f"Decision B adds value but less than reported: +{v('nosel_gain')} pp over the best train-chosen workflow without picking the checkpoint on test.",
    "Edits are only partly explainable: our improvement routes by type; degradations move only the targeted type beyond noise.",
    "Recommendation: repeat executions and break ties with held-out data before trusting a curated portfolio.",
]

CONCLUSION_NOTES = (
    "[0:45] What did not work: our API key had no credit, so the real code edits of W2 are built and mock-tested but not "
    "executed; the edits we report are simulated score changes, and the noise rate is borrowed from AMC. Everything is on "
    "one benchmark with 119 training queries. Conclusion: on MATH, which workflows FlowBank curates is not identifiable from "
    "one execution; the router adds value, but less than reported; and responses to edits are only partly explainable. "
    "Before trusting a curated portfolio, execute each workflow more than once and break ties on held-out data.")
