"""P3 — Stage-3 (QueryMatching) selection noise floor on the shipped MATH k=4 portfolio (no API).

Protocols (all train the authors' unmodified GNN code; only the data split differs):
  authors   [reproduced]  shipped split (119 train / 486 test, NO val) -> the code selects the
                          checkpoint on TEST (graph_nn.py fallback). 10 seeds, shipped hyper-params.
  val       [ours]        20 % of train (stratified by type, seed 0) held out as val; checkpoint
                          selected on val by the authors' own val rule. Hyper-params (lr, emb) chosen
                          on val only (grid x 3 seeds); test reported once for the chosen config, 10 seeds.
  no_selection [ours]     shipped split (all 119 train), NO checkpoint selection: the weights after the
                          final (500th) epoch are evaluated (runtime hook, see qm_train.py). 10 seeds.
  retrain_shipped_seed    authors' protocol with the shipped seed 1881 (training reproduction check).
  lambda    [ours]        cost weight λ in {0, 0.1, 0.3, 0.5} x 5 seeds under the val protocol.

Outputs (results/p3/): split.csv, hparam_selection.csv, runs.csv, predictions.csv, agreement.csv,
                       baselines.csv, per_type.csv, summary.json;  figures/p3_*.png
Run: python experiments/p3_noise_floor.py     (~40-60 min on 4 CPU cores; finished runs are cached)
"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, WORKFLOW_NAMES, ensure_dir, load_problem_types, load_selector_npz, write_csv, write_json  # noqa: E402
from qm_train import CACHE, SHIPPED_HP, build_data_dir, run_many, val_split  # noqa: E402

OUT = ensure_dir(os.path.join(RESULTS, "p3"))
SEEDS = list(range(10))
HP_GRID = [dict(learning_rate=lr, embedding_dim=e) for lr in (3e-4, 1e-3) for e in (8, 16, 32)]
HP_SEEDS = [100, 101, 102]           # disjoint from the reporting seeds
LAMBDAS = [0.0, 0.1, 0.3, 0.5]
LAMBDA_SEEDS = list(range(5))
PARALLEL = int(os.environ.get("P3_PARALLEL", "4"))


def hp_name(hp):
    return f"lr{hp['learning_rate']:.0e}_emb{hp['embedding_dim']}_cw{hp.get('cost_weight', 0.1)}"


def agreement(preds):
    """Pairwise per-query agreement of predicted workflows across runs."""
    pairs = [np.mean(np.array(a) == np.array(b)) for a, b in itertools.combinations(preds, 2)]
    return float(np.mean(pairs)), float(np.min(pairs)), float(np.max(pairs))


def modal_stability(preds):
    P = np.array(preds)                    # runs x queries
    modal = [np.bincount(P[:, q], minlength=4).max() / P.shape[0] for q in range(P.shape[1])]
    return float(np.mean(modal)), float(np.mean(np.array(modal) == 1.0))


def main():
    d = load_selector_npz()
    types = load_problem_types()
    test_idx = np.nonzero(d["split"] == "test")[0]
    E_test = d["E"][test_idx]
    split = val_split()
    write_csv(os.path.join(OUT, "split.csv"),
              [dict(query_idx=i, split=s, type=types[q]) for i, (s, q) in enumerate(zip(split, d["query_text"]))])
    n_val = int((split == "val").sum())
    print(f"split: train={int((split == 'train').sum())} val={n_val} test={int((split == 'test').sum())}")

    data_authors = build_data_dir(os.path.join(CACHE, "data", "p3_authors_split"))
    data_val = build_data_dir(os.path.join(CACHE, "data", "p3_val_split"), split=split)
    runs_dir = os.path.join(CACHE, "runs", "p3")

    # ---- hyper-parameter selection on val (test never looked at) ----
    jobs = [(data_val, os.path.join(runs_dir, "hp", hp_name(hp), f"s{s}"), s, dict(hp, cost_weight=0.1))
            for hp in HP_GRID for s in HP_SEEDS]
    res = run_many(jobs, parallel=PARALLEL)
    hp_rows, hp_score = [], {}
    for (dd, rd, s, ov), m in zip(jobs, res):
        hp_rows.append(dict(config=hp_name(ov), seed=s, val_result_at_best=m["val_result_at_best"],
                            best_epoch_by_val=m["best_epoch_by_val"], provenance="[ours]"))
        hp_score.setdefault(hp_name(ov), []).append(m["val_result_at_best"])
    shipped_name = hp_name(dict(SHIPPED_HP))
    best_name = max(sorted(hp_score), key=lambda n: (round(np.mean(hp_score[n]), 6), n == shipped_name))
    best_hp = next(dict(hp, cost_weight=0.1) for hp in HP_GRID if hp_name(dict(hp, cost_weight=0.1)) == best_name)
    for r in hp_rows:
        r["mean_val_over_seeds"] = round(float(np.mean(hp_score[r["config"]])), 6)
        r["selected"] = r["config"] == best_name
    write_csv(os.path.join(OUT, "hparam_selection.csv"), hp_rows)
    print("selected on val:", best_name, {k: round(float(np.mean(v)), 4) for k, v in hp_score.items()})

    # ---- main runs ----
    groups = {
        "authors_protocol": [(data_authors, os.path.join(runs_dir, "authors", f"s{s}"), s, dict(SHIPPED_HP)) for s in SEEDS],
        "val_protocol": [(data_val, os.path.join(runs_dir, "val", best_name, f"s{s}"), s, dict(best_hp)) for s in SEEDS],
    }
    groups["no_selection_final_epoch"] = [(data_authors, os.path.join(runs_dir, "authors_final", f"s{s}"), s,
                                           dict(SHIPPED_HP, final_epoch_eval=True)) for s in SEEDS]
    groups["retrain_shipped_seed"] = [(data_authors, os.path.join(runs_dir, "authors_final", "s1881"), 1881,
                                       dict(SHIPPED_HP, final_epoch_eval=True))]
    if best_name != shipped_name:
        groups["val_protocol_shipped_hp"] = [(data_val, os.path.join(runs_dir, "val", shipped_name, f"s{s}"), s, dict(SHIPPED_HP))
                                             for s in SEEDS]
    for lam in LAMBDAS:
        hp = dict(best_hp, cost_weight=lam)
        groups[f"lambda_{lam}"] = [(data_val, os.path.join(runs_dir, "val", hp_name(hp), f"s{s}"), s, hp) for s in LAMBDA_SEEDS]
    all_jobs = [j for g in groups.values() for j in g]
    all_res = dict(zip([j[1] for j in all_jobs], run_many(all_jobs, parallel=PARALLEL)))

    run_rows, pred_rows, agr_rows = [], [], []
    type_arr = np.array([types[q] for q in d["query_text"][test_idx]])
    per_type_rows = []
    for g, jobs_g in groups.items():
        prov = "[reproduced]" if g in ("authors_protocol", "retrain_shipped_seed") else "[ours]"
        preds = []
        for (_, rd, s, ov) in jobs_g:
            m = dict(all_res[rd])
            if g == "no_selection_final_epoch":
                m.update(test_acc=m["final_test_acc"], test_cost=m["final_test_cost"], pred=m["final_pred"],
                         assign_counts=m["final_assign_counts"])
            preds.append(m["pred"])
            run_rows.append(dict(group=g, seed=s, config=hp_name(ov), test_acc=round(m["test_acc"], 6),
                                 test_cost=round(m["test_cost"], 8), test_combined=round(m["test_combined"], 6),
                                 oracle_acc=round(m["oracle_acc"], 6), gap_to_oracle_pp=round(100 * (m["oracle_acc"] - m["test_acc"]), 4),
                                 **{f"n_{w}": c for w, c in zip(WORKFLOW_NAMES, m["assign_counts"])},
                                 best_epoch=m["best_epoch_by_val"] if g != "authors_protocol" else "",
                                 test_combined_selected=round(m["test_combined"], 6),
                                 test_combined_max_over_epochs=round(m["test_combined_max_over_epochs"], 6),
                                 test_combined_final_epoch=round(m["test_combined_final_epoch"], 6),
                                 provenance=prov))
            for qi, p in enumerate(m["pred"]):
                pred_rows.append(dict(group=g, seed=s, test_query=qi, query_idx=int(test_idx[qi]), pred=WORKFLOW_NAMES[p],
                                      correct=int(E_test[qi, p])))
            acc_by_type = {t: float(np.mean(E_test[type_arr == t, :][np.arange((type_arr == t).sum()), np.array(m["pred"])[type_arr == t]]))
                           for t in sorted(set(type_arr))}
            for t, a in acc_by_type.items():
                per_type_rows.append(dict(group=g, seed=s, type=t, n=int((type_arr == t).sum()), test_acc=round(a, 6),
                                          **{f"n_{w}": int(np.sum(np.array(m["pred"])[type_arr == t] == j)) for j, w in enumerate(WORKFLOW_NAMES)},
                                          provenance=prov))
        if len(preds) < 2:
            continue
        mean_a, min_a, max_a = agreement(preds)
        stab, frac_unan = modal_stability(preds)
        key = "final_test_acc" if g == "no_selection_final_epoch" else "test_acc"
        accs = [all_res[j[1]][key] for j in jobs_g]
        costs = [all_res[j[1]]["final_test_cost" if key.startswith("final") else "test_cost"] for j in jobs_g]
        agr_rows.append(dict(group=g, n_runs=len(jobs_g), test_acc_mean=round(float(np.mean(accs)), 6),
                             test_acc_std=round(float(np.std(accs, ddof=1)), 6), test_acc_min=round(min(accs), 6),
                             test_acc_max=round(max(accs), 6), test_cost_mean=round(float(np.mean(costs)), 8),
                             test_cost_std=round(float(np.std(costs, ddof=1)), 8),
                             pairwise_agreement_mean=round(mean_a, 4), pairwise_agreement_min=round(min_a, 4),
                             pairwise_agreement_max=round(max_a, 4), modal_share_mean=round(stab, 4),
                             frac_queries_unanimous=round(frac_unan, 4), provenance=prov))
    write_csv(os.path.join(OUT, "runs.csv"), run_rows)
    write_csv(os.path.join(OUT, "predictions.csv"), pred_rows)
    write_csv(os.path.join(OUT, "agreement.csv"), agr_rows)
    write_csv(os.path.join(OUT, "per_type.csv"), per_type_rows)

    # ---- baselines on the same portfolio ----
    tr_mask = split != "test"
    tr_acc = d["E"][tr_mask].mean(0)
    tr_cost = d["RC"][tr_mask].mean(0)
    best_single = int(sorted(range(4), key=lambda j: (-tr_acc[j], tr_cost[j]))[0])
    base_rows = [dict(baseline="oracle (per-query best of 4)", test_acc=round(float(E_test.max(1).mean()), 6), provenance="[original]"),
                 dict(baseline=f"best single by train acc ({WORKFLOW_NAMES[best_single]}; ties -> cheaper)",
                      test_acc=round(float(E_test[:, best_single].mean()), 6), provenance="[ours]"),
                 dict(baseline="uniform random routing (expected)", test_acc=round(float(E_test.mean()), 6), provenance="[ours]")]
    for j, w in enumerate(WORKFLOW_NAMES):
        base_rows.append(dict(baseline=f"always {w}", test_acc=round(float(E_test[:, j].mean()), 6),
                              test_cost=round(float(d['RC'][test_idx, j].mean()), 8), provenance="[original]"))
    base_rows.append(dict(baseline="shipped selector (paper Table 1)", test_acc=0.693416, provenance="[original]"))
    write_csv(os.path.join(OUT, "baselines.csv"), base_rows)

    A = {r["group"]: r for r in agr_rows}
    au = [r for r in run_rows if r["group"] == "authors_protocol"]
    va = [r for r in run_rows if r["group"] == "val_protocol"]
    summary = dict(
        n_train=int((split == "train").sum()), n_val=n_val, n_test=len(test_idx),
        hp_selected_on_val=best_name, hp_shipped=shipped_name,
        authors_protocol=A["authors_protocol"], val_protocol=A["val_protocol"],
        oracle_test_acc=float(E_test.max(1).mean()),
        best_single_test_acc=float(E_test[:, best_single].mean()), best_single=WORKFLOW_NAMES[best_single],
        random_routing_test_acc=float(E_test.mean()),
        shipped_selector_test_acc=0.693416,
        authors_protocol_test_selection_optimism_combined=float(np.mean([r["test_combined_max_over_epochs"] - r["test_combined_final_epoch"] for r in au])),
        val_protocol_mean_gap_to_oracle_pp=float(np.mean([r["gap_to_oracle_pp"] for r in va])),
        val_protocol_mean_gain_over_best_single_pp=100 * (A["val_protocol"]["test_acc_mean"] - float(E_test[:, best_single].mean())),
        lambda_groups={g: A[g] for g in A if g.startswith("lambda_")},
        no_selection_final_epoch=A["no_selection_final_epoch"],
        retrain_shipped_seed=dict(seed=1881, test_acc_checkpoint_on_test=all_res[groups["retrain_shipped_seed"][0][1]]["test_acc"],
                                  test_acc_final_epoch=all_res[groups["retrain_shipped_seed"][0][1]]["final_test_acc"]),
        authors_vs_noselection_same_training_check=float(np.max(np.abs(
            np.array([all_res[j[1]]["test_acc"] for j in groups["authors_protocol"]]) -
            np.array([all_res[j[1]]["test_acc"] for j in groups["no_selection_final_epoch"]])))),
        selection_decomposition_combined=dict(
            authors_selected_on_test=float(np.mean([r["test_combined_selected"] for r in au])),
            authors_final_epoch=float(np.mean([r["test_combined_final_epoch"] for r in au])),
            val_selected_on_val=float(np.mean([r["test_combined_selected"] for r in va])),
            val_if_selected_on_test=float(np.mean([r["test_combined_max_over_epochs"] for r in va])),
            val_final_epoch=float(np.mean([r["test_combined_final_epoch"] for r in va]))),
    )
    write_json(os.path.join(OUT, "summary.json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "lambda_groups"}, indent=1))
    import figures
    figures.p3_all()


if __name__ == "__main__":
    main()
