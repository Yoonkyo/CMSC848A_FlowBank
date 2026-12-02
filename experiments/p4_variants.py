"""Shared machinery: push a modified W2 (= Flow_21) through Stage 2 and Stage 3.

A *variant* is (E_w2, C_w2, emb) — per-query effect and USD cost of W2 on all 605 MATH queries
(119 train in math_validate order, then 486 test in math_test order) and, optionally, a
replacement (4, 1536) workflow-embedding matrix. Everything else is the shipped data.

Stage 2: Flow_21's 119-query train row in the 31-workflow pool is replaced and exact CuraFlow
         selection is re-run (k*, members at tau=0.96; members at fixed k=4).
Stage 3: the selector is retrained with the authors' code, several seeds, and compared with the
         unmodified baseline trained with the same seeds (paired). Two leakage-free protocols:
           PROTOCOL=final (primary): shipped split (all 119 train queries), shipped hyper-parameters,
             500 epochs, weights after the LAST epoch evaluated — no checkpoint/HP selection at all;
           PROTOCOL=val: P3 split (24 val queries), P3 val-selected hyper-parameters, val-selected
             checkpoint. (Under it most seeds route every test query to W3; see results/p3.)
"""
import csv
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MATH_DATA_DIR, RESULTS, TAU_PAPER, WORKFLOW_NAMES, load_pool, load_problem_types, load_selector_npz  # noqa: E402
from coverage import Selection, all_coverages, jaccard, to_units  # noqa: E402
from qm_train import CACHE, build_data_dir, run_many  # noqa: E402

W2 = 1                      # column of W2 in the selector data
FLOW = "Flow_21"
SEEDS = [0, 1, 2, 3, 4]
PROTOCOL = os.environ.get("PROTOCOL", "final")


def selected_hp():
    """Hyper-parameters chosen on val in P3 (never on test)."""
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "p3", "hparam_selection.csv"))))
    name = next(r["config"] for r in rows if r["selected"] == "True")
    lr = float(name.split("_")[0][2:])
    emb = int(name.split("_")[1][3:])
    return name, dict(learning_rate=lr, embedding_dim=emb, cost_weight=0.1)


def p3_split():
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "p3", "split.csv"))))
    return np.array([r["split"] for r in rows])


def base_vectors():
    d = load_selector_npz()
    emb = pickle.load(open(os.path.join(MATH_DATA_DIR, "workflow_embeddings.pkl"), "rb"))
    return d, np.asarray(emb, dtype=np.float64)


def _select(S, labels):
    U = to_units(S)
    covs = {k: all_coverages(U, k) for k in range(1, 6)}
    sel = Selection(S, labels, range(1, 6), covs=covs)
    k = 5
    while sel.k_star(TAU_PAPER) is None and k < 9:
        k += 1
        covs[k] = all_coverages(U, k)
        sel = Selection(S, labels, range(1, k + 1), covs=covs)
    return sel


def stage2(e_train):
    labels, S, _ = load_pool()
    base = _select(S, labels)
    k0 = base.k_star(TAU_PAPER)
    S2 = S.copy()
    S2[labels.index(FLOW)] = np.asarray(e_train, dtype=float)
    sel = _select(S2, labels)
    kk = sel.k_star(TAU_PAPER)
    mem = sel.per_k[kk]["members"]
    return dict(k_star=kk, delta_k_star=kk - k0, members="; ".join(mem),
                jaccard_vs_baseline=round(jaccard(mem, base.per_k[k0]["members"]), 4),
                membership_changed=set(mem) != set(base.per_k[k0]["members"]),
                flow21_in_portfolio=FLOW in mem, k4_members="; ".join(sel.per_k[4]["members"]),
                k4_changed=set(sel.per_k[4]["members"]) != set(base.per_k[4]["members"]),
                coverage=round(sel.per_k[kk]["coverage"], 6), ceiling=round(sel.ceiling, 6),
                margin_pp=round(100 * (sel.per_k[kk]["coverage"] - TAU_PAPER * sel.ceiling), 4),
                flow21_train_acc=round(float(np.mean(e_train)), 6))


def stage3(name, E_w2=None, C_w2=None, emb=None, seeds=SEEDS, parallel=3, protocol=None):
    """Train the selector on the variant; returns list of metric dicts (one per seed)."""
    protocol = protocol or PROTOCOL
    d, emb0 = base_vectors()
    E, RC = d["E"].copy(), d["RC"].copy()
    if E_w2 is not None:
        E[:, W2] = E_w2
    if C_w2 is not None:
        RC[:, W2] = C_w2
    unmodified = E_w2 is None and C_w2 is None and emb is None
    if protocol == "val":
        hp_name, hp = selected_hp()
        split = p3_split()
        base_data, base_root = os.path.join(CACHE, "data", "p3_val_split"), os.path.join(CACHE, "runs", "p3", "val", hp_name)
        tag = ""                                     # cache layout data/p4/<name>, runs/p4/<name>/<hp>
    else:
        from qm_train import SHIPPED_HP
        hp_name, hp = "shipped_hp_final_epoch", dict(SHIPPED_HP, final_epoch_eval=True)
        split = None
        base_data, base_root = os.path.join(CACHE, "data", "p3_authors_split"), os.path.join(CACHE, "runs", "p3", "authors_final")
        tag = "final"
    if unmodified:                                   # the unmodified baseline = the P3 runs
        data_dir, run_root = base_data, base_root
    else:
        sub = "p4" + (f"_{tag}" if tag else "")
        data_dir = build_data_dir(os.path.join(CACHE, "data", sub, name), E=E, RC=RC, split=split,
                                  embeddings=emb if emb is not None else emb0)
        run_root = os.path.join(CACHE, "runs", sub, name, hp_name)
    jobs = [(data_dir, os.path.join(run_root, f"s{s}"), s, dict(hp)) for s in seeds]
    res = run_many(jobs, parallel=parallel)
    out = []
    for s, m in zip(seeds, res):
        m = dict(m)
        if protocol != "val":
            m.update(test_acc=m["final_test_acc"], test_cost=m["final_test_cost"], pred=m["final_pred"],
                     assign_counts=m["final_assign_counts"])
        m["seed"], m["E"], m["RC"] = s, E, RC
        out.append(m)
    return out


def compare(base_runs, cond_runs, types_test):
    """Paired comparison of a condition with the baseline (same seeds). Test queries only."""
    d = load_selector_npz()
    te = np.nonzero(d["split"] == "test")[0]
    out = []
    for b, c in zip(base_runs, cond_runs):
        assert b["seed"] == c["seed"]
        pb, pc = np.array(b["pred"]), np.array(c["pred"])
        Eb, Ec = b["E"][te], c["E"][te]
        rows = np.arange(len(te))
        acc_bb = Eb[rows, pb].mean()                 # baseline routing, baseline scores
        acc_bc = Ec[rows, pb].mean()                 # baseline routing, new scores
        acc_cc = Ec[rows, pc].mean()                 # new routing, new scores
        w2_changed = Ec[:, W2] != Eb[:, W2]
        moved = pb != pc
        trans = np.zeros((4, 4), int)
        for i, j in zip(pb, pc):
            trans[i, j] += 1
        per_type = {}
        for t in sorted(set(types_test)):
            m = types_test == t
            per_type[t] = dict(w2_share_base=float(np.mean(pb[m] == W2)), w2_share_cond=float(np.mean(pc[m] == W2)),
                               moved=float(np.mean(moved[m])))
        out.append(dict(seed=b["seed"], acc_base=float(acc_bb), acc_cond=float(acc_cc), delta_acc=float(acc_cc - acc_bb),
                        score_effect=float(acc_bc - acc_bb), routing_effect=float(acc_cc - acc_bc),
                        cost_base=float(b["test_cost"]), cost_cond=float(c["test_cost"]),
                        delta_cost=float(c["test_cost"] - b["test_cost"]),
                        frac_moved=float(moved.mean()), w2_share_base=float(np.mean(pb == W2)),
                        w2_share_cond=float(np.mean(pc == W2)),
                        moved_given_w2_test_cell_changed=float(moved[w2_changed].mean()) if w2_changed.any() else float("nan"),
                        moved_given_w2_test_cell_same=float(moved[~w2_changed].mean()),
                        n_w2_test_cells_changed=int(w2_changed.sum()),
                        transitions=trans.tolist(), per_type=per_type))
    return out


def test_types():
    d = load_selector_npz()
    types = load_problem_types()
    te = np.nonzero(d["split"] == "test")[0]
    return np.array([types[q] for q in d["query_text"][te]])
