"""P6 — single source of truth for every number quoted in README.md and the slides.

Each entry: key -> {"value": <formatted string>, "raw": <number>, "source": <results file>, "tag": provenance}.
README/slide generators only use these values, and p6_check.py verifies that every number
appearing in README.md / the slides is one of them.
Run: python experiments/p6_numbers.py   -> results/p6_numbers.json
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, write_json  # noqa: E402

N = {}


def put(key, raw, fmt, source, tag):
    val = fmt.format(raw) if isinstance(fmt, str) else fmt(raw)
    N[key] = dict(value=val, raw=raw if not isinstance(raw, (np.floating, np.integer)) else raw.item(), source=source, tag=tag)


def rcsv(p):
    return list(csv.DictReader(open(os.path.join(RESULTS, p))))


def rjson(p):
    return json.load(open(os.path.join(RESULTS, p)))


def exists(p):
    return os.path.exists(os.path.join(RESULTS, p))


def main():
    # ---------------- P0 / P1
    pm = {r["workflow"]: r for r in rcsv("p0/portfolio_mapping.csv")}
    for w in pm:
        put(f"map_{w}", pm[w]["pool_label"], "{}", "p0/portfolio_mapping.csv", "[original]")
    sc = {r["benchmark"]: r for r in rcsv("p0/shipped_checkpoint_selection.csv")}
    put("ship_math_stored", float(sc["math"]["stored_result_predict"]), "{:.4f}", "p0/shipped_checkpoint_selection.csv", "[original]")
    put("ship_math_argmax_epoch", int(sc["math"]["argmax_epoch"]), "{}", "p0/shipped_checkpoint_selection.csv", "[original]")
    put("ship_math_final", float(sc["math"]["final_epoch_test_result"]), "{:.4f}", "p0/shipped_checkpoint_selection.csv", "[original]")
    put("ship_n_test_selected", sum(r["stored_equals_max_test"] == "True" for r in sc.values()), "{}", "p0/shipped_checkpoint_selection.csv", "[original]")
    rep = rcsv("p1_reproduction.csv")
    acc = {r["benchmark"]: r for r in rep if r["quantity"].startswith("selector test accuracy (%) vs paper")}
    for b, r in acc.items():
        put(f"paper_acc_{b}", float(r["reference"]), "{:.2f}", "p1_reproduction.csv", "[original]")
        put(f"repro_acc_{b}", float(r["ours"]), "{:.2f}", "p1_reproduction.csv", "[reproduced]")
    put("repro_n_match_acc", sum(r["match"] == "True" for r in acc.values()), "{}", "p1_reproduction.csv", "[reproduced]")
    cost = {r["benchmark"]: r for r in rep if r["quantity"].startswith("selector mean cost")}
    put("repro_cost_mbpp", float(cost["mbpp"]["ours"]), "{:.2f}", "p1_reproduction.csv", "[reproduced]")
    put("paper_cost_mbpp", float(cost["mbpp"]["reference"]), "{:.2f}", "p1_reproduction.csv", "[original]")
    cur = [r for r in rep if r["stage"] == "stage2_curaflow"]
    put("repro_curaflow_n_match", sum(r["match"] == "True" for r in cur), "{}", "p1_reproduction.csv", "[reproduced]")
    put("repro_curaflow_n", len(cur), "{}", "p1_reproduction.csv", "[reproduced]")
    orc = [r for r in rep if r["benchmark"] == "math" and r["quantity"] == "oracle test accuracy (raw effect)"][0]
    put("oracle_test_math", 100 * float(orc["ours"]), "{:.2f}", "p1_reproduction.csv", "[reproduced]")

    # ---------------- P2
    s = rjson("p2/summary.json")
    src = "p2/summary.json"
    put("pool_n_wf", s["n_workflows"], "{}", src, "[original]")
    put("pool_n_q", s["n_queries"], "{}", src, "[original]")
    put("ceiling", 100 * s["pool_ceiling"], "{:.2f}", src, "[reproduced]")
    put("cutoff", 100 * s["cutoff"], "{:.2f}", src, "[reproduced]")
    put("k_star", s["k_star"], "{}", src, "[reproduced]")
    put("cov_kstar", 100 * s["coverage_at_kstar"], "{:.2f}", src, "[reproduced]")
    put("margin_pp", s["margin_pp"], "{:.2f}", src, "[ours]")
    put("margin_q", s["margin_in_queries"], "{:.2f}", src, "[ours]")
    put("one_query_pp", s["one_query_pp"], "{:.2f}", src, "[ours]")
    put("ties_k4", s["n_ties_k4"] + 1, "{}", src, "[ours]")      # number of tied subsets incl. chosen
    put("ties_k5", s["n_ties_k5"] + 1, "{}", src, "[ours]")
    put("n_unsolved", s["queries_unsolved_by_all"], "{}", src, "[original]")
    put("n_unique", s["queries_unique_solver"], "{}", src, "[original]")
    put("loo_kstar_changed", s["loo_n_kstar_changed"], "{}", src, "[ours]")
    put("loo_member_changed", s["loo_n_membership_changed"], "{}", src, "[ours]")
    put("rmq_kstar_changed", s["remove_query_n_kstar_changed"], "{}", src, "[ours]")
    put("rmq_member_changed", s["remove_query_n_membership_changed"], "{}", src, "[ours]")
    put("flip_n", s["cell_flips_n"], "{}", src, "[ours]")
    put("flip_kstar_n", s["cell_flips_n_kstar_changed"], "{}", src, "[ours]")
    put("flip_kstar_pct", 100 * s["cell_flips_frac_kstar_changed"], "{:.1f}", src, "[ours]")
    put("flip_member_n", s["cell_flips_n_membership_changed"], "{}", src, "[ours]")
    put("flip_member_pct", 100 * s["cell_flips_frac_membership_changed"], "{:.1f}", src, "[ours]")
    put("flip_k4_pct", 100 * s["cell_flips_frac_k4_changed_vs_shipped"], "{:.1f}", src, "[ours]")
    put("boot_B", s["bootstrap_B"], "{}", src, "[ours]")
    for k, v in s["bootstrap_kstar_counts"].items():
        put(f"boot_k{k}_pct", 100 * v / s["bootstrap_B"], "{:.1f}", src, "[ours]")
    put("boot_same_portfolio_pct", 100 * s["bootstrap_frac_portfolio_equals_baseline"], "{:.1f}", src, "[ours]")
    put("boot_k4_shipped_pct", 100 * s["bootstrap_frac_k4_equals_shipped"], "{:.1f}", src, "[ours]")
    put("spearman_rare_incl", s["spearman_rare_solves_vs_inclusion"], "{:.2f}", src, "[ours]")
    ts = {r["tau"]: r for r in rcsv("p2/tau_sweep.csv")}
    for t in ("0.9", "0.94", "0.95", "0.96", "0.97", "0.98", "0.99"):
        put(f"tau_{t}_k", int(ts[t]["k_star"]), "{}", "p2/tau_sweep.csv", "[ours]")
    bc = {r["k"]: r for r in rcsv("p2/baseline_curve.csv")}
    put("cov_k4", 100 * float(bc["4"]["coverage"]), "{:.2f}", "p2/baseline_curve.csv", "[reproduced]")
    put("cov_k6", 100 * float(bc["6"]["coverage"]), "{:.2f}", "p2/baseline_curve.csv", "[reproduced]")
    ties = [r for r in rcsv("p2/baseline_ties.csv") if r["k"] == "5"]
    corr = sorted(float(r["mean_pair_corr"]) for r in ties)
    put("tie5_corr_best", corr[0], "{:.4f}", "p2/baseline_ties.csv", "[ours]")
    put("tie5_corr_max", corr[-1], "{:.4f}", "p2/baseline_ties.csv", "[ours]")
    members5 = [set(r["combo"].split("; ")) for r in ties]
    put("tie5_core_n", min(sum(m in t for t in members5) for m in ("Flow_12", "Flow_27", "Flow_30")), "{}", "p2/baseline_ties.csv", "[ours]")
    put("tie5_corr_second", corr[1], "{:.4f}", "p2/baseline_ties.csv", "[ours]")
    t4 = sorted(float(r["mean_pair_corr"]) for r in rcsv("p2/baseline_ties.csv") if r["k"] == "4")
    put("tie4_corr_best", t4[0], "{:.3f}", "p2/baseline_ties.csv", "[ours]")
    put("tie4_corr_second", t4[1], "{:.3f}", "p2/baseline_ties.csv", "[ours]")
    loo = rcsv("p2/loo.csv")
    jm = min(float(r["jaccard_vs_baseline"]) for r in loo)
    put("loo_min_jaccard", jm, "{:.2f}", "p2/loo.csv", "[ours]")
    ver = rcsv("p2/verify_against_curaflow.csv")
    put("verify_ok", sum(r["match"] == "True" for r in ver), "{}", "p2/verify_against_curaflow.csv", "[ours]")
    put("verify_n", len(ver), "{}", "p2/verify_against_curaflow.csv", "[ours]")
    if exists("p5/stage2_mechanisms.csv"):
        m = {r["group"]: r for r in rcsv("p5/stage2_mechanisms.csv")}
        put("mech_kstar_on_unsolved_pct", 100 * float(m["k* changes"]["frac_on_unsolved"]), "{:.0f}", "p5/stage2_mechanisms.csv", "[ours]")
        put("mech_member_tie_pct", 100 * float(m["members change, same k*"]["frac_tie_reorder"]), "{:.0f}", "p5/stage2_mechanisms.csv", "[ours]")
        put("mech_member_median_solvers", float(m["members change, same k*"]["median_n_solvers"]), "{:.0f}", "p5/stage2_mechanisms.csv", "[ours]")
        put("mech_member_same_k_n", int(m["members change, same k*"]["n_flips"]), "{}", "p5/stage2_mechanisms.csv", "[ours]")
        put("mech_member_same_k_pct", 100 * float(m["members change, same k*"]["frac_of_all"]), "{:.1f}", "p5/stage2_mechanisms.csv", "[ours]")

    # ---------------- P3
    if exists("p3/summary.json"):
        p3 = rjson("p3/summary.json")
        src = "p3/summary.json"
        for g in ("authors_protocol", "val_protocol"):
            put(f"{g}_acc_mean", 100 * p3[g]["test_acc_mean"], "{:.2f}", src, "[reproduced]" if g.startswith("authors") else "[ours]")
            put(f"{g}_acc_std", 100 * p3[g]["test_acc_std"], "{:.2f}", src, "[reproduced]" if g.startswith("authors") else "[ours]")
            put(f"{g}_acc_min", 100 * p3[g]["test_acc_min"], "{:.2f}", src, "[ours]")
            put(f"{g}_acc_max", 100 * p3[g]["test_acc_max"], "{:.2f}", src, "[ours]")
            put(f"{g}_agree", p3[g]["pairwise_agreement_mean"], "{:.2f}", src, "[ours]")
            put(f"{g}_unanimous_pct", 100 * p3[g]["frac_queries_unanimous"], "{:.0f}", src, "[ours]")
            put(f"{g}_cost", 1000 * p3[g]["test_cost_mean"], "{:.2f}", src, "[ours]")
        ns = p3["no_selection_final_epoch"]
        put("no_selection_acc_mean", 100 * ns["test_acc_mean"], "{:.2f}", src, "[ours]")
        put("no_selection_acc_std", 100 * ns["test_acc_std"], "{:.2f}", src, "[ours]")
        put("no_selection_agree", ns["pairwise_agreement_mean"], "{:.2f}", src, "[ours]")
        put("no_selection_unanimous_pct", 100 * ns["frac_queries_unanimous"], "{:.0f}", src, "[ours]")
        put("no_selection_cost", 1000 * ns["test_cost_mean"], "{:.2f}", src, "[ours]")
        put("nosel_gain", 100 * (ns["test_acc_mean"] - p3["best_single_test_acc"]), "{:.1f}", src, "[ours]")
        put("testsel_optimism", 100 * (p3["authors_protocol"]["test_acc_mean"] - ns["test_acc_mean"]), "{:.1f}", src, "[ours]")
        put("retrain1881_acc", 100 * p3["retrain_shipped_seed"]["test_acc_checkpoint_on_test"], "{:.2f}", src, "[reproduced]")
        put("retrain1881_final", 100 * p3["retrain_shipped_seed"]["test_acc_final_epoch"], "{:.2f}", src, "[ours]")
        runs3 = rcsv("p3/runs.csv")
        vp = [r for r in runs3 if r["group"] == "val_protocol"]
        put("val_all_w3_n", sum(int(r["n_W3"]) == 486 for r in vp), "{}", "p3/runs.csv", "[ours]")
        put("val_n_seeds", len(vp), "{}", "p3/runs.csv", "[ours]")
        put("val_collapse_n", sum(max(int(r[f"n_W{j}"]) for j in range(1, 5)) / 486 >= 0.8 for r in vp), "{}", "p3/runs.csv", "[ours]")
        au = [100 * float(r["test_acc"]) for r in runs3 if r["group"] == "authors_protocol"]
        put("authors_protocol_acc_max", max(au), "{:.2f}", "p3/runs.csv", "[reproduced]")
        hp = rcsv("p3/hparam_selection.csv")
        mv = sorted({float(r["mean_val_over_seeds"]) for r in hp})
        put("hp_val_min", mv[0], "{:.3f}", "p3/hparam_selection.csv", "[ours]")
        put("hp_val_max", mv[-1], "{:.3f}", "p3/hparam_selection.csv", "[ours]")
        put("p3_n_train", p3["n_train"], "{}", src, "[ours]")
        put("p3_n_val", p3["n_val"], "{}", src, "[ours]")
        put("p3_hp", p3["hp_selected_on_val"], "{}", src, "[ours]")
        put("best_single_acc", 100 * p3["best_single_test_acc"], "{:.2f}", src, "[ours]")
        bl = {r["baseline"]: r for r in rcsv("p3/baselines.csv")}
        put("always_w2_acc", 100 * float(bl["always W2"]["test_acc"]), "{:.2f}", "p3/baselines.csv", "[original]")
        put("val_minus_best_single", p3["val_protocol_mean_gain_over_best_single_pp"], "{:+.2f}", src, "[ours]")
        put("best_single", p3["best_single"], "{}", src, "[ours]")
        put("random_acc", 100 * p3["random_routing_test_acc"], "{:.2f}", src, "[ours]")
        put("val_gap_oracle", p3["val_protocol_mean_gap_to_oracle_pp"], "{:.1f}", src, "[ours]")
        put("val_gain_best_single", p3["val_protocol_mean_gain_over_best_single_pp"], "{:.2f}", src, "[ours]")
        put("protocol_diff", 100 * (p3["authors_protocol"]["test_acc_mean"] - p3["val_protocol"]["test_acc_mean"]), "{:.2f}", src, "[ours]")
        for g, v in p3["lambda_groups"].items():
            put(f"{g}_acc_mean", 100 * v["test_acc_mean"], "{:.2f}", src, "[ours]")
            put(f"{g}_cost", 1000 * v["test_cost_mean"], "{:.2f}", src, "[ours]")

    # ---------------- P4
    if exists("p4/exec_noise_rates.csv"):
        rates = rcsv("p4/exec_noise_rates.csv")
        fx = [float(r["pairwise_disagreement"]) for r in rates if r["benchmark"] == "amc" and r["kind"] == "fixed-graph"]
        put("exec_noise_amc_fixed_pct", 100 * float(np.mean(fx)), "{:.1f}", "p4/exec_noise_rates.csv", "[ours]")
        put("exec_noise_amc_fixed_min_pct", 100 * min(fx), "{:.1f}", "p4/exec_noise_rates.csv", "[ours]")
        put("exec_noise_amc_fixed_max_pct", 100 * max(fx), "{:.1f}", "p4/exec_noise_rates.csv", "[ours]")
        sf = [float(r["pairwise_disagreement"]) for r in rates if r["kind"] == "scoreflow"]
        put("exec_noise_sf_min_pct", 100 * min(sf), "{:.0f}", "p4/exec_noise_rates.csv", "[ours]")
        put("exec_noise_sf_max_pct", 100 * max(sf), "{:.0f}", "p4/exec_noise_rates.csv", "[ours]")
    if exists("p4/stage2_reexec_summary.csv"):
        for r in rcsv("p4/stage2_reexec_summary.csv"):
            key = ("mc_homog001" if "p=0.01" in r["setting"] and "homog" in r["setting"] else
                   "mc_homog005" if "p=0.05" in r["setting"] else
                   "mc_w2only" if r["setting"].startswith("only") else
                   "mc_diff" if r["setting"].startswith("difficulty") else "mc_homog")
            put(f"{key}_kstar_pct", 100 * float(r["frac_kstar_changed"]), "{:.1f}", "p4/stage2_reexec_summary.csv", "[ours, simulated]")
            put(f"{key}_member_pct", 100 * float(r["frac_membership_changed"]), "{:.1f}", "p4/stage2_reexec_summary.csv", "[ours, simulated]")
            kc = dict(x.split(":") for x in r["kstar_counts"].split(";"))
            put(f"{key}_kstar_down_n", sum(int(v) for k, v in kc.items() if 0 < int(k) < 5), "{}", "p4/stage2_reexec_summary.csv", "[ours, simulated]")
            put(f"{key}_jaccard", float(r["mean_jaccard_vs_baseline"]), "{:.2f}", "p4/stage2_reexec_summary.csv", "[ours, simulated]")
            put(f"{key}_cells", float(r["mean_cells_changed"]), "{:.0f}", "p4/stage2_reexec_summary.csv", "[ours, simulated]")
            put(f"{key}_n", int(r["n_draws"]), "{}", "p4/stage2_reexec_summary.csv", "[ours, simulated]")
    if exists("p4/sim_summary.csv"):
        for r in rcsv("p4/sim_summary.csv"):
            c = r["condition"]
            put(f"sim_{c}_dacc", float(r["delta_acc_mean_pp"]), "{:+.2f}", "p4/sim_summary.csv", "[ours, simulated]")
            put(f"sim_{c}_dacc_sd", float(r["delta_acc_std_pp"]), "{:.2f}", "p4/sim_summary.csv", "[ours, simulated]")
            put(f"sim_{c}_moved", float(r["frac_moved_mean"]), "{:.2f}", "p4/sim_summary.csv", "[ours, simulated]")
            put(f"sim_{c}_routing", float(r["routing_effect_mean_pp"]), "{:+.2f}", "p4/sim_summary.csv", "[ours, simulated]")
            put(f"sim_{c}_score", float(r["score_effect_mean_pp"]), "{:+.2f}", "p4/sim_summary.csv", "[ours, simulated]")
            put(f"sim_{c}_w2share_base", 100 * float(r["w2_share_base"]), "{:.0f}", "p4/sim_summary.csv", "[ours, simulated]")
            put(f"sim_{c}_w2share", 100 * float(r["w2_share_cond"]), "{:.0f}", "p4/sim_summary.csv", "[ours, simulated]")
            put("sim_seed_disagree", float(r["seed_noise_disagreement_mean"]), "{:.2f}", "p4/sim_summary.csv", "[ours]")
        sr = rcsv("p4/sim_runs.csv")
        nz = [r for r in sr if r["condition"].startswith("noise_")]
        put("sim_noise_dacc_mean", float(np.mean([100 * float(r["delta_acc"]) for r in nz])), "{:+.2f}", "p4/sim_runs.csv", "[ours, simulated]")
        put("sim_noise_dacc_absmax", float(np.max([abs(100 * float(r["delta_acc"])) for r in nz])), "{:.2f}", "p4/sim_runs.csv", "[ours, simulated]")
        put("sim_noise_moved_mean", float(np.mean([float(r["frac_moved"]) for r in nz])), "{:.2f}", "p4/sim_runs.csv", "[ours, simulated]")
        put("sim_noise_moved_min", float(np.min([float(r["frac_moved"]) for r in nz])), "{:.2f}", "p4/sim_runs.csv", "[ours, simulated]")
        put("sim_noise_moved_max", float(np.max([float(r["frac_moved"]) for r in nz])), "{:.2f}", "p4/sim_runs.csv", "[ours, simulated]")
        st2 = {r["condition"]: r for r in rcsv("p4/sim_stage2.csv")}
        put("sim_stage2_n_member_changed", sum(r["membership_changed"] == "True" for r in st2.values()), "{}", "p4/sim_stage2.csv", "[ours, simulated]")
        put("sim_stage2_n", len(st2), "{}", "p4/sim_stage2.csv", "[ours, simulated]")
    if exists("p5/stage3_types.csv"):
        st = rcsv("p5/stage3_types.csv")
        g = {(r["condition"], r["type"]): r for r in st if r["source"] == "P4 sim edit"}
        put("type_precalc_w2_shift", 100 * float(g[("improve_precalc50", "Precalculus")]["delta_w2_share_mean"]), "{:+.0f}",
            "p5/stage3_types.csv", "[ours, simulated]")
        oth = [100 * float(g[("improve_precalc50", t)]["delta_w2_share_mean"]) for t in ("Counting & Probability", "Number Theory", "Prealgebra")]
        put("type_precalc_other_min", min(oth), "{:+.0f}", "p5/stage3_types.csv", "[ours, simulated]")
        put("type_precalc_other_max", max(oth), "{:+.0f}", "p5/stage3_types.csv", "[ours, simulated]")
        put("type_nt_w2_shift", 100 * float(g[("degrade_numtheory50", "Number Theory")]["delta_w2_share_mean"]), "{:+.0f}",
            "p5/stage3_types.csv", "[ours, simulated]")
        oth = [100 * float(g[("degrade_numtheory50", t)]["delta_w2_share_mean"]) for t in ("Counting & Probability", "Precalculus", "Prealgebra")]
        put("type_nt_other_min", min(oth), "{:+.0f}", "p5/stage3_types.csv", "[ours, simulated]")
        put("type_nt_other_max", max(oth), "{:+.0f}", "p5/stage3_types.csv", "[ours, simulated]")
        ex = {r["condition"]: r for r in rcsv("p5/stage3_explain.csv")}
        put("explain_precalc_changed", float(ex["improve_precalc50"]["moved_rate_test_cell_changed"]), "{:.2f}", "p5/stage3_explain.csv", "[ours, simulated]")
        put("explain_precalc_same", float(ex["improve_precalc50"]["moved_rate_test_cell_same"]), "{:.2f}", "p5/stage3_explain.csv", "[ours, simulated]")
        put("explain_unif_changed", float(ex["degrade_uniform10"]["moved_rate_test_cell_changed"]), "{:.2f}", "p5/stage3_explain.csv", "[ours, simulated]")
        put("explain_unif_same", float(ex["degrade_uniform10"]["moved_rate_test_cell_same"]), "{:.2f}", "p5/stage3_explain.csv", "[ours, simulated]")
        cn = {r["workflow"]: r for r in rcsv("p5/cost_normalization_check.csv")}
        put("costnorm_w2", 100 * float(cn["W2"]["rel_change_norm_cost"]), "{:+.0f}", "p5/cost_normalization_check.csv", "[ours, simulated]")
        put("costnorm_others", 100 * float(cn["W1"]["rel_change_norm_cost"]), "{:+.0f}", "p5/cost_normalization_check.csv", "[ours, simulated]")
    if exists("p4/sim_stage2.csv"):
        st2 = {r["condition"]: r for r in rcsv("p4/sim_stage2.csv")}
        put("sim_s2_improve_kstar", int(st2["improve_precalc50"]["k_star"]), "{}", "p4/sim_stage2.csv", "[ours, simulated]")
        put("sim_s2_unif_jaccard", float(st2["degrade_uniform10"]["jaccard_vs_baseline"]), "{:.2f}", "p4/sim_stage2.csv", "[ours, simulated]")
        put("sim_s2_noise_member_changed", sum(st2[c]["membership_changed"] == "True" for c in st2 if c.startswith("noise_")), "{}",
            "p4/sim_stage2.csv", "[ours, simulated]")
    if exists("p3/summary.json"):
        put("n_test", rjson("p3/summary.json")["n_test"], "{}", "p3/summary.json", "[original]")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    w2 = {r["workflow"]: r for r in rcsv("p0/portfolio_mapping.csv")}["W2"]
    w2_cost = (119 * float(w2["train_mean_cost_usd"]) + 486 * float(w2["test_mean_cost_usd"])) / 605
    put("w2_cost_per_query", w2_cost, "{:.4f}", "p0/portfolio_mapping.csv", "[original]")
    put("p4_real_cost_estimate", 5 * 605 * w2_cost, "{:.0f}", "p0/portfolio_mapping.csv (5 runs x 605 queries x shipped W2 cost)", "[ours]")
    if exists("p5/stage3_types.csv"):
        st = rcsv("p5/stage3_types.csv")
        put("noise_type_shift_max", max(100 * float(r["delta_w2_share_mean"]) for r in st
                                        if r["source"] == "P4 sim edit" and r["condition"].startswith("noise_")), "{:+.0f}",
            "p5/stage3_types.csv", "[ours, simulated]")
    if exists("p4/sim_summary.csv"):
        ss = rcsv("p4/sim_summary.csv")
        put("noise_routing_effect_absmax", max(abs(float(r["routing_effect_mean_pp"])) for r in ss if r["condition"].startswith("noise_")),
            "{:.2f}", "p4/sim_summary.csv", "[ours, simulated]")
    if exists("p4/sim_val_summary.csv"):
        sv = rcsv("p4/sim_val_summary.csv")
        svd = {r["condition"]: r for r in sv}
        put("simval_degrade_uniform10_dacc", float(svd["degrade_uniform10"]["delta_acc_mean_pp"]), "{:+.2f}", "p4/sim_val_summary.csv", "[ours, simulated]")
        put("simval_degrade_numtheory50_dacc", float(svd["degrade_numtheory50"]["delta_acc_mean_pp"]), "{:+.2f}", "p4/sim_val_summary.csv", "[ours, simulated]")
        put("simval_noise_moved_max", max(float(r["frac_moved_mean"]) for r in sv if r["condition"].startswith("noise_")), "{:.2f}",
            "p4/sim_val_summary.csv", "[ours, simulated]")
    if exists("rerun_key_metrics.csv") and exists("rerun_comparison.csv"):
        km = rcsv("rerun_key_metrics.csv")
        accs = [100 * float(r["abs_diff"]) for r in km if r["metric"].endswith("test_acc_mean")] + \
               [float(r["abs_diff"]) for r in km if r["metric"].endswith("delta_acc_mean_pp")]
        put("rerun_max_acc_diff_pp", max(accs), "{:.2f}", "rerun_key_metrics.csv", "[ours]")
        rc_ = rcsv("rerun_comparison.csv")
        put("rerun_identical_n", sum(r["status"] == "IDENTICAL" for r in rc_), "{}", "rerun_comparison.csv", "[ours]")
        put("rerun_compared_n", len(rc_), "{}", "rerun_comparison.csv", "[ours]")
    if exists("api_spend.csv"):
        put("api_spend_usd", sum(float(r["cost_usd"]) for r in rcsv("api_spend.csv")), "{:.2f}", "api_spend.csv", "[ours]")

    write_json(os.path.join(RESULTS, "p6_numbers.json"), N)
    print(f"{len(N)} numbers -> results/p6_numbers.json")


if __name__ == "__main__":
    main()
