"""P5 — Interpretation: mechanisms, explanations, problem-type concentration, effect vs noise floor.

Reads only results/ files written by P2/P3/P4 (+ shipped data for embeddings / types).
Outputs (results/p5/):
  stage2_mechanisms.csv   why single score flips change k* / membership (ceiling vs tie-break)
  stage2_types.csv        problem types of the flips that change Stage 2, vs base rate
  stage3_explain.csv      are re-routings explained by per-query test Δe, or by similarity to
                          train queries whose W2 label changed?
  stage3_types.csv        type concentration of routing shifts (sim edits) and seed instability (P3)
  verdicts.csv            every effect vs its noise floor -> real / within noise / unexplained
  summary.json            headline numbers used in README / slides
Criterion (stated before looking at P4 results): an effect on a seed-averaged metric is REAL if the
paired 95% interval (mean ± 1.96·SE over seeds) excludes 0 AND |mean| exceeds the largest |mean|
among the three re-execution-noise conditions; otherwise WITHIN NOISE.
Added after seeing two hair-thin passes (reported as a sensitivity check, not a replacement):
STRICT = the mean also lies outside the range of all 15 per-seed noise deltas. An effect that
passes the pre-stated rule but not STRICT is labelled BORDERLINE. Routing effects (fraction of
test queries re-routed) are judged the same way against the noise draws' per-seed range.
Run: python experiments/p5_interpret.py
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, ensure_dir, load_pool, load_problem_types, load_selector_npz, write_csv, write_json  # noqa: E402

OUT = ensure_dir(os.path.join(RESULTS, "p5"))


def rcsv(p):
    return list(csv.DictReader(open(os.path.join(RESULTS, p))))


def rjson(p):
    return json.load(open(os.path.join(RESULTS, p)))


def stage2_mechanisms():
    labels, S, queries = load_pool()
    types = load_problem_types()
    qtype = np.array([types[q] for q in queries])
    flips = rcsv("p2/single_cell_flips.csv")
    ties5 = {frozenset(r["combo"].split("; ")) for r in rcsv("p2/baseline_ties.csv") if r["k"] == "5"}
    rows = []
    groups = {"k* changes": [f for f in flips if f["kstar_changed"] == "True"],
              "members change, same k*": [f for f in flips if f["kstar_changed"] == "False" and f["membership_changed"] == "True"],
              "no change": [f for f in flips if f["membership_changed"] == "False"]}
    for g, fs in groups.items():
        n = len(fs)
        on_unsolved = sum(int(f["n_solvers"]) == 0 for f in fs)
        tie_reorder = sum(frozenset(f["members"].split("; ")) in ties5 for f in fs) if g.startswith("members") else ""
        rows.append(dict(group=g, n_flips=n, frac_of_all=round(n / len(flips), 4),
                         n_on_queries_no_workflow_solves=on_unsolved,
                         frac_on_unsolved=round(on_unsolved / n, 4) if n else "",
                         n_new_portfolio_is_a_baseline_k5_tie=tie_reorder,
                         frac_tie_reorder=round(tie_reorder / n, 4) if (n and tie_reorder != "") else "",
                         n_up=sum(f["direction"] == "up" for f in fs), n_down=sum(f["direction"] == "down" for f in fs),
                         median_n_solvers=float(np.median([int(f["n_solvers"]) for f in fs])) if n else "",
                         provenance="[ours]"))
    write_csv(os.path.join(OUT, "stage2_mechanisms.csv"), rows)
    # types
    trows = []
    base = {t: float(np.mean(qtype == t)) for t in sorted(set(qtype))}
    for g, fs in groups.items():
        if not fs:
            continue
        for t in sorted(base):
            share = float(np.mean([qtype[int(f["query_idx"])] == t for f in fs]))
            trows.append(dict(group=g, type=t, share_of_flips=round(share, 4), base_rate=round(base[t], 4),
                              ratio=round(share / base[t], 3), provenance="[ours]"))
    write_csv(os.path.join(OUT, "stage2_types.csv"), trows)
    return rows


def stage3_explain():
    """Per test query: moved (condition vs baseline, any seed) vs W2 test Δe and similarity to train
    queries whose W2 label changed."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from p4_sim_edits import conditions
    from p4_variants import SEEDS, stage3
    d, conds, qtype = conditions()
    te = np.nonzero(d["split"] == "test")[0]
    tr = np.nonzero(d["split"] == "train")[0]
    Q = d["query_emb"] / np.linalg.norm(d["query_emb"], axis=1, keepdims=True)
    base = stage3("baseline")
    e0 = d["E"][:, 1]
    rows = []
    for name in ("degrade_uniform10", "degrade_numtheory50", "improve_precalc50", "noise_r1", "noise_r2", "noise_r3"):
        c = conds[name]
        runs = stage3(name, E_w2=c.get("E"), C_w2=c.get("C"), emb=c.get("emb"))
        moved = np.mean([np.array(b["pred"]) != np.array(r["pred"]) for b, r in zip(base, runs)], axis=0)  # per test query
        e = c["E"]
        dtest = (e[te] != e0[te])
        chg_tr = tr[e[tr] != e0[tr]]
        if len(chg_tr):
            sim = (Q[te] @ Q[chg_tr].T).max(1)
        else:
            sim = np.zeros(len(te))
        hi = sim >= np.median(sim)
        from scipy.stats import spearmanr
        rows.append(dict(condition=name, n_train_cells_changed=len(chg_tr), n_test_cells_changed=int(dtest.sum()),
                         moved_rate_all=round(float(moved.mean()), 4),
                         moved_rate_test_cell_changed=round(float(moved[dtest].mean()), 4) if dtest.any() else "",
                         moved_rate_test_cell_same=round(float(moved[~dtest].mean()), 4),
                         moved_rate_high_sim_to_changed_train=round(float(moved[hi].mean()), 4),
                         moved_rate_low_sim_to_changed_train=round(float(moved[~hi].mean()), 4),
                         spearman_moved_vs_sim=round(float(spearmanr(moved, sim).correlation), 4) if len(chg_tr) else "",
                         provenance="[ours, simulated]"))
    write_csv(os.path.join(OUT, "stage3_explain.csv"), rows)
    return rows


def stage3_types():
    rows = []
    pt = rcsv("p4/sim_per_type.csv")
    for c in sorted({r["condition"] for r in pt}):
        for t in sorted({r["type"] for r in pt}):
            rr = [r for r in pt if r["condition"] == c and r["type"] == t]
            dv = [float(r["w2_share_cond"]) - float(r["w2_share_base"]) for r in rr]
            rows.append(dict(source="P4 sim edit", condition=c, type=t, delta_w2_share_mean=round(float(np.mean(dv)), 4),
                             delta_w2_share_sd=round(float(np.std(dv, ddof=1)), 4), moved_mean=round(float(np.mean([float(r["moved"]) for r in rr])), 4),
                             provenance="[ours, simulated]"))
    # P3 seed instability by type
    pr = rcsv("p3/predictions.csv")
    vp = [r for r in pr if r["group"] == "val_protocol"]
    by_q = {}
    for r in vp:
        by_q.setdefault(int(r["test_query"]), []).append(r["pred"])
    d = load_selector_npz()
    types = load_problem_types()
    te = np.nonzero(d["split"] == "test")[0]
    tt = [types[d["query_text"][i]] for i in te]
    for t in sorted(set(tt)):
        qs = [q for q in by_q if tt[q] == t]
        modal = [max(by_q[q].count(w) for w in set(by_q[q])) / len(by_q[q]) for q in qs]
        rows.append(dict(source="P3 seed noise", condition="val_protocol 10 seeds", type=t, delta_w2_share_mean="",
                         delta_w2_share_sd="", moved_mean=round(1 - float(np.mean(modal)), 4), provenance="[ours]"))
    write_csv(os.path.join(OUT, "stage3_types.csv"), rows)
    return rows


def cost_normalization_check():
    """The trainer min-max normalises cost over ALL edges (multi_task_graph_selector.py:105-117).
    If the edited workflow holds the global max cost, a cost-only edit rescales every workflow's label."""
    from p4_sim_edits import conditions
    d, conds, _ = conditions()
    rows = []
    for name in ("cost_down25",):
        C0 = d["RC"].copy()
        C1 = C0.copy()
        C1[:, 1] = conds[name]["C"]
        w0 = np.unravel_index(np.argmax(C0), C0.shape)
        w1 = np.unravel_index(np.argmax(C1), C1.shape)
        for j, w in enumerate(["W1", "W2", "W3", "W4"]):
            n0 = (C0[:, j] / C0.max()).mean()
            n1 = (C1[:, j] / C1.max()).mean()
            rows.append(dict(condition=name, workflow=w, mean_cost_usd_before=round(float(C0[:, j].mean()), 8),
                             mean_cost_usd_after=round(float(C1[:, j].mean()), 8),
                             mean_norm_cost_before=round(float(n0), 5), mean_norm_cost_after=round(float(n1), 5),
                             rel_change_norm_cost=round(float(n1 / n0 - 1), 4),
                             global_max_before=f"{['W1','W2','W3','W4'][w0[1]]} q{w0[0]} ${C0.max():.5f}",
                             global_max_after=f"{['W1','W2','W3','W4'][w1[1]]} q{w1[0]} ${C1.max():.5f}",
                             provenance="[ours, simulated]"))
    write_csv(os.path.join(OUT, "cost_normalization_check.csv"), rows)
    return rows


def verdicts():
    rows = []
    p2 = rjson("p2/summary.json")
    p3 = rjson("p3/summary.json")
    mc = {r["setting"]: r for r in rcsv("p4/stage2_reexec_summary.csv")}
    mc_main = next(v for k, v in mc.items() if k.startswith("homogeneous p=0.0") and "AMC" in k)
    mc_w2 = next(v for k, v in mc.items() if k.startswith("only Flow_21"))
    mc_dw = next(v for k, v in mc.items() if k.startswith("difficulty"))
    rows.append(dict(stage="2", effect=f"k* (= {p2['k_star']} at tau=0.96)",
                     magnitude=f"{p2['cell_flips_n_kstar_changed']}/{p2['cell_flips_n']} single score flips change it; 0/119 query removals; 0/31 candidate removals",
                     noise_floor=f"re-executing the pool changes it in {float(mc_main['frac_kstar_changed']):.2f} (homogeneous) / "
                     f"{float(mc_dw['frac_kstar_changed']):.2f} (difficulty-weighted) of draws",
                     verdict="NOT IDENTIFIABLE: the 0.12-query margin is smaller than one flipped score; mechanism = ceiling inflation",
                     provenance="[ours]"))
    rows.append(dict(stage="2", effect=f"portfolio membership ({p2['n_ties_k5'] + 1} exactly tied optima at k=5)",
                     magnitude=f"{p2['cell_flips_n_membership_changed']}/{p2['cell_flips_n']} single score flips change members",
                     noise_floor=f"re-executing the pool changes members in {float(mc_main['frac_membership_changed']):.2f} of draws; "
                     f"re-executing only W2 in {float(mc_w2['frac_membership_changed']):.2f}",
                     verdict="NOT IDENTIFIABLE: decided among exactly tied optima", provenance="[ours]"))
    rows.append(dict(stage="2", effect="drop one shipped member (F12/F21/F27/F30)", magnitude="Jaccard 0.11 vs baseline, k* unchanged",
                     noise_floor=f"mean Jaccard after pool re-execution {float(mc_main['mean_jaccard_vs_baseline']):.2f}",
                     verdict="REAL but tie-driven: the replacement is another exactly tied optimum", provenance="[ours]"))
    va, au, ns = p3["val_protocol"], p3["authors_protocol"], p3["no_selection_final_epoch"]

    def diff_row(x, y, name):
        d = x["test_acc_mean"] - y["test_acc_mean"]
        se = np.sqrt(x["test_acc_std"] ** 2 / x["n_runs"] + y["test_acc_std"] ** 2 / y["n_runs"])
        return dict(stage="3", effect=name, magnitude=f"{100*d:+.2f} pp test accuracy",
                    noise_floor=f"SE of difference {100*se:.2f} pp (10 seeds each)",
                    verdict="REAL" if abs(d) > 1.96 * se else "WITHIN NOISE", provenance="[ours]/[reproduced]")
    rows.append(diff_row(au, ns, "checkpoint picked on test (authors) vs no selection (last epoch)"))
    rows.append(diff_row(va, ns, "checkpoint picked on 24 val queries vs no selection (last epoch)"))
    rows.append(dict(stage="3", effect="retraining seed (no selection)", magnitude=f"test acc sd {100*ns['test_acc_std']:.2f} pp; "
                     f"per-query agreement {ns['pairwise_agreement_mean']:.2f}", noise_floor="(this IS the selection noise floor)",
                     verdict="noise floor", provenance="[ours]"))
    sim = {r["condition"]: r for r in rcsv("p4/sim_summary.csv")}
    runs = rcsv("p4/sim_runs.csv")
    st2 = {r["condition"]: r for r in rcsv("p4/sim_stage2.csv")}
    noise_max = max(abs(float(sim[c]["delta_acc_mean_pp"])) for c in sim if c.startswith("noise_"))
    nz = [100 * float(x["delta_acc"]) for x in runs if x["condition"].startswith("noise_")]
    nm = [float(x["frac_moved"]) for x in runs if x["condition"].startswith("noise_")]
    for c, r in sim.items():
        if c.startswith("noise_"):
            continue
        da = np.array([100 * float(x["delta_acc"]) for x in runs if x["condition"] == c])
        mv = np.array([float(x["frac_moved"]) for x in runs if x["condition"] == c])
        se = da.std(ddof=1) / np.sqrt(len(da))
        pre = (abs(da.mean()) > 1.96 * se) and (abs(da.mean()) > noise_max)
        strict = pre and not (min(nz) <= da.mean() <= max(nz))
        acc_v = "REAL" if strict else ("BORDERLINE" if pre else "WITHIN NOISE")
        route_v = "REAL" if mv.mean() > max(nm) else "WITHIN NOISE"
        s2 = st2[c]
        rows.append(dict(stage="3 (+2)", effect=f"simulated edit: {c}",
                         magnitude=f"Δacc {da.mean():+.2f} pp (±{1.96*se:.2f}); score effect {float(r['score_effect_mean_pp']):+.2f}, "
                                   f"routing effect {float(r['routing_effect_mean_pp']):+.2f}; re-routed {mv.mean():.2f}; "
                                   f"W2 share {float(r['w2_share_base']):.2f}->{float(r['w2_share_cond']):.2f}; "
                                   f"Stage 2: k* {s2['k_star']}, members changed {s2['membership_changed']}",
                         noise_floor=f"noise means |Δacc| <= {noise_max:.2f}; per-seed noise Δacc {min(nz):+.2f}..{max(nz):+.2f}; "
                                     f"per-seed noise re-routed {min(nm):.2f}..{max(nm):.2f}",
                         verdict=f"accuracy: {acc_v}; routing: {route_v}", provenance="[ours, simulated]"))
    write_csv(os.path.join(OUT, "verdicts.csv"), rows)
    return rows


def main():
    m = stage2_mechanisms()
    e = stage3_explain()
    t = stage3_types()
    c = cost_normalization_check()
    v = verdicts()
    summ = dict(stage2_mechanisms=m, stage3_explain=e, verdicts=v)
    write_json(os.path.join(OUT, "summary.json"), summ)
    for r in m + e + v:
        print(r)


if __name__ == "__main__":
    main()
