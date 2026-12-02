"""P4 (no-API substitute) — simulated single-point edits of W2 (= Flow_21) through Stage 2 + 3.

Real re-execution is blocked (results/BLOCKERS.md B6). We therefore perturb W2's SHIPPED per-query
vectors in controlled ways whose per-query Δe is known exactly, and ask whether CuraFlow and the
retrained selector react, and whether their reaction is explainable. All tagged [ours, simulated].

Conditions (all on train+test cells of W2, fixed RNG seeds, chosen a priori):
  noise_r1..r3          re-execution noise: each W2 cell flips w.p. p = AMC fixed-graph run-to-run
                        disagreement (results/p4/exec_noise_rates.csv)  -> Stage-3 execution noise floor
  cost_down25           cost-only edit (e.g. removing a verification call): W2 cost x 0.75, effects unchanged
  degrade_uniform10     10 % of W2's solved cells -> unsolved, uniformly at random
  degrade_numtheory50   50 % of W2's solved Number-Theory cells -> unsolved
  improve_precalc50     50 % of W2's unsolved Precalculus cells -> solved
  desc_swap_w4          description control: W2's description embedding := W4's
  desc_zero             description control: W2's description embedding := 0
  desc_random           description control: W2's description embedding := random unit vector
  desc_permute          description control: all four embeddings cyclically shifted
Baseline = the unmodified shipped data under the same protocol and seeds (= P3 val-protocol runs).

Stage-3 protocol (env PROTOCOL): final (default, primary) = shipped split, shipped hyper-parameters,
weights after the last epoch, no selection -> results/p4/sim_*.csv ; val = P3 val protocol ->
results/p4/sim_val_*.csv (secondary: most of its baseline seeds route everything to W3).
Outputs: results/p4/sim_conditions.csv, sim_stage2.csv, sim[_val]_runs.csv, sim[_val]_summary.csv,
         sim[_val]_transitions.csv, sim[_val]_per_type.csv ; figures/p4_*.png
Run: python experiments/p4_sim_edits.py ; PROTOCOL=val python experiments/p4_sim_edits.py
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, WORKFLOW_NAMES, ensure_dir, write_csv  # noqa: E402
from p4_variants import PROTOCOL, SEEDS, W2, base_vectors, compare, stage2, stage3, test_types  # noqa: E402

OUT = ensure_dir(os.path.join(RESULTS, "p4"))
PFX = "sim_" if PROTOCOL == "final" else "sim_val_"     # primary protocol = final epoch, no selection
PARALLEL = int(os.environ.get("P4_PARALLEL", "3"))
PROV = "[ours, simulated]"


def amc_rate():
    rows = list(csv.DictReader(open(os.path.join(OUT, "exec_noise_rates.csv"))))
    return float(np.mean([float(r["pairwise_disagreement"]) for r in rows
                          if r["benchmark"] == "amc" and r["kind"] == "fixed-graph"]))


def conditions():
    d, emb = base_vectors()
    from common import load_problem_types
    types = load_problem_types()
    qtype = np.array([types[q] for q in d["query_text"]])
    e0, c0 = d["E"][:, W2].copy(), d["RC"][:, W2].copy()
    p = amc_rate()
    conds = {}
    for r in (1, 2, 3):
        rng = np.random.default_rng(1000 + r)
        e = e0.copy()
        f = rng.random(len(e)) < p
        e[f] = 1 - e[f]
        conds[f"noise_r{r}"] = dict(E=e, desc=f"each W2 cell flipped w.p. {p:.4f} (AMC fixed-graph run-to-run rate), draw {r}")
    conds["cost_down25"] = dict(C=c0 * 0.75, desc="W2 cost x 0.75, effects unchanged")
    rng = np.random.default_rng(2000)
    e = e0.copy()
    solved = np.nonzero(e0 == 1)[0]
    e[rng.choice(solved, int(round(0.10 * len(solved))), replace=False)] = 0
    conds["degrade_uniform10"] = dict(E=e, desc="10% of W2's solved cells set to unsolved (uniform)")
    rng = np.random.default_rng(2001)
    e = e0.copy()
    idx = np.nonzero((e0 == 1) & (qtype == "Number Theory"))[0]
    e[rng.choice(idx, int(round(0.5 * len(idx))), replace=False)] = 0
    conds["degrade_numtheory50"] = dict(E=e, desc="50% of W2's solved Number Theory cells set to unsolved")
    rng = np.random.default_rng(2002)
    e = e0.copy()
    idx = np.nonzero((e0 == 0) & (qtype == "Precalculus"))[0]
    e[rng.choice(idx, int(round(0.5 * len(idx))), replace=False)] = 1
    conds["improve_precalc50"] = dict(E=e, desc="50% of W2's unsolved Precalculus cells set to solved")
    m = emb.copy(); m[W2] = emb[3]
    conds["desc_swap_w4"] = dict(emb=m, desc="W2 description embedding replaced by W4's")
    m = emb.copy(); m[W2] = 0.0
    conds["desc_zero"] = dict(emb=m, desc="W2 description embedding replaced by zeros")
    rng = np.random.default_rng(3000)
    v = rng.standard_normal(emb.shape[1]); v /= np.linalg.norm(v)
    m = emb.copy(); m[W2] = v
    conds["desc_random"] = dict(emb=m, desc="W2 description embedding replaced by a random unit vector")
    conds["desc_permute"] = dict(emb=np.roll(emb, 1, axis=0), desc="all four description embeddings cyclically shifted")
    return d, conds, qtype


def main():
    d, conds, qtype = conditions()
    tr = d["split"] == "train"
    te = d["split"] == "test"
    e0 = d["E"][:, W2]
    # condition table + Stage 2
    cond_rows, s2_rows = [], []
    for name, c in conds.items():
        e = c.get("E", e0)
        cost = c.get("C", d["RC"][:, W2])
        cond_rows.append(dict(condition=name, description=c["desc"],
                              n_train_cells_changed=int((e[tr] != e0[tr]).sum()), n_test_cells_changed=int((e[te] != e0[te]).sum()),
                              w2_train_acc=round(float(e[tr].mean()), 6), w2_test_acc=round(float(e[te].mean()), 6),
                              w2_test_cost=round(float(cost[te].mean()), 8), provenance=PROV))
        s2_rows.append(dict(condition=name, **stage2(e[tr]), provenance=PROV))
    write_csv(os.path.join(OUT, "sim_conditions.csv"), cond_rows)
    write_csv(os.path.join(OUT, "sim_stage2.csv"), s2_rows)
    print("stage 2 done")

    types_t = qtype[te]
    base = stage3("baseline", parallel=PARALLEL)
    results = {}
    for name, c in conds.items():
        results[name] = stage3(name, E_w2=c.get("E"), C_w2=c.get("C"), emb=c.get("emb"), parallel=PARALLEL)
        print("stage 3 done:", name, flush=True)

    # seed-noise reference: baseline seed i vs seed j assignment disagreement
    preds = [np.array(b["pred"]) for b in base]
    seed_dis = [float(np.mean(preds[i] != preds[j])) for i in range(len(preds)) for j in range(i + 1, len(preds))]
    run_rows, sum_rows, tr_rows, pt_rows = [], [], [], []
    for name, runs in results.items():
        cmp = compare(base, runs, types_t)
        for c in cmp:
            run_rows.append(dict(condition=name, **{k: v for k, v in c.items() if k not in ("transitions", "per_type")},
                                 provenance=PROV))
            for t, v in c["per_type"].items():
                pt_rows.append(dict(condition=name, seed=c["seed"], type=t, **v, provenance=PROV))
        T = np.sum([np.array(c["transitions"]) for c in cmp], axis=0)
        for i in range(4):
            for j in range(4):
                tr_rows.append(dict(condition=name, from_wf=WORKFLOW_NAMES[i], to_wf=WORKFLOW_NAMES[j], count=int(T[i, j]),
                                    provenance=PROV))
        da = np.array([c["delta_acc"] for c in cmp])
        sum_rows.append(dict(condition=name, n_seeds=len(cmp),
                             acc_cond_mean=round(float(np.mean([c["acc_cond"] for c in cmp])), 6),
                             delta_acc_mean_pp=round(100 * float(da.mean()), 4), delta_acc_std_pp=round(100 * float(da.std(ddof=1)), 4),
                             score_effect_mean_pp=round(100 * float(np.mean([c["score_effect"] for c in cmp])), 4),
                             routing_effect_mean_pp=round(100 * float(np.mean([c["routing_effect"] for c in cmp])), 4),
                             delta_cost_mean=round(float(np.mean([c["delta_cost"] for c in cmp])), 8),
                             frac_moved_mean=round(float(np.mean([c["frac_moved"] for c in cmp])), 4),
                             w2_share_base=round(float(np.mean([c["w2_share_base"] for c in cmp])), 4),
                             w2_share_cond=round(float(np.mean([c["w2_share_cond"] for c in cmp])), 4),
                             moved_given_w2_cell_changed=round(float(np.nanmean([c["moved_given_w2_test_cell_changed"] for c in cmp])), 4)
                             if any(c["n_w2_test_cells_changed"] for c in cmp) else "",
                             moved_given_w2_cell_same=round(float(np.mean([c["moved_given_w2_test_cell_same"] for c in cmp])), 4),
                             seed_noise_disagreement_mean=round(float(np.mean(seed_dis)), 4),
                             provenance=PROV))
    write_csv(os.path.join(OUT, PFX + "runs.csv"), run_rows)
    write_csv(os.path.join(OUT, PFX + "summary.csv"), sum_rows)
    write_csv(os.path.join(OUT, PFX + "transitions.csv"), tr_rows)
    write_csv(os.path.join(OUT, PFX + "per_type.csv"), pt_rows)
    for r in sum_rows:
        print(r)
    if PROTOCOL == "final":
        import figures
        figures.p4_all()


if __name__ == "__main__":
    main()
