"""P2 — Stage-2 (CuraFlow) robustness on the shipped 31x119 MATH pool (no API). PRIMARY.

Analyses (all [ours], built on the exact CuraFlow semantics in coverage.py):
  1. baseline curve k=1..9 (+ all tied combos)                 -> p2/baseline_curve.csv, p2/baseline_ties.csv
  2. tau sweep 0.90..0.99                                      -> p2/tau_sweep.csv
  3. leave-one-out over the 31 candidates                      -> p2/loo.csv
  4. single-query perturbations: remove query q; flip the
     unique solver of q; and every single score-cell flip      -> p2/single_query.csv, p2/single_cell_flips.csv
  5. bootstrap over queries (B=1000, seed 0)                   -> p2/bootstrap_draws.csv, p2/bootstrap_inclusion.csv
  6. uniqueness profile                                         -> p2/uniqueness.csv
  summary of headline numbers                                   -> p2/summary.json
Figures -> results/figures/p2_*.png

Run: python experiments/p2_stage2_robustness.py   (~5-10 min on 4 CPU cores)
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, TAU_PAPER, ensure_dir, load_pool, portfolio_mapping, write_csv, write_json  # noqa: E402
from coverage import (Selection, all_coverages, combos_array, corr_matrix, float_coverage,  # noqa: E402
                      jaccard, maxvecs, pool_ceiling, tie_break, to_units)

OUT = ensure_dir(os.path.join(RESULTS, "p2"))
TAUS = [round(x, 2) for x in np.arange(0.90, 0.995, 0.01)]
K_MAX_BASE = 9          # baseline curve up to the full pool ceiling
K_PERT = 7              # perturbation analyses: k* <= 7 is guaranteed for one flip (see notes)
B_BOOT = 1000
SEED = 0
PROV = "[ours]"


def fmt(members):
    return "; ".join(members)


def select_from_candidates(S_new, U_new, k, cand_idx, cand_cov_new, corr_new, labels):
    """Best size-k combo given new coverages on a candidate superset that provably contains
    every combo tied for the new optimum. Returns dict like Selection.per_k[k]."""
    combos = combos_array(S_new.shape[0], k)
    best = cand_cov_new.max()
    tied = cand_idx[cand_cov_new == best]           # cand_idx is sorted -> lexicographic
    ci, bc = tie_break(combos[tied], corr_new)
    combo = tuple(int(x) for x in combos[tied[ci]])
    return dict(k=k, units=int(best), coverage=float_coverage(S_new, combo), combo=combo,
                members=[labels[i] for i in combo], n_ties=len(tied) - 1)


def k_star_from(per_k, ceiling, tau):
    target = tau * ceiling
    for k in sorted(per_k):
        if per_k[k]["coverage"] >= target:
            return k
    return None


def main():
    t0 = time.time()
    labels, S, queries = load_pool()
    n_wf, n_q = S.shape
    U = to_units(S)
    mapping = portfolio_mapping()
    shipped = sorted(mapping.values(), key=labels.index)          # k=4 shipped GNN portfolio

    # ---------------- 1. baseline ----------------
    covs = {k: all_coverages(U, k) for k in range(1, K_MAX_BASE + 1)}
    base = Selection(S, labels, range(1, K_MAX_BASE + 1), covs=covs)
    k0 = base.k_star(TAU_PAPER)
    P0 = base.per_k[k0]["members"]
    one_query_pp = 100.0 / n_q
    margin_pp = 100 * (base.per_k[k0]["coverage"] - TAU_PAPER * base.ceiling)
    rows, tie_rows = [], []
    for k, v in base.per_k.items():
        rows.append(dict(k=k, coverage=round(v["coverage"], 6), coverage_queries=round(v["units"] / 3, 4),
                         pct_of_ceiling=round(100 * v["coverage"] / base.ceiling, 4),
                         margin_vs_tau096_pp=round(100 * (v["coverage"] - TAU_PAPER * base.ceiling), 4),
                         n_ties=v["n_ties"], tie_break_corr=round(v["tie_corr"], 6), members=fmt(v["members"]),
                         is_shipped_k4=(v["members"] == shipped), provenance=PROV))
        for c in v["tied_combos"]:
            from coverage import mean_pair_corr
            tie_rows.append(dict(k=k, combo=fmt([labels[i] for i in c]), coverage_queries=round(v["units"] / 3, 4),
                                 mean_pair_corr=round(mean_pair_corr(base.corr, c), 6),
                                 chosen=(c == v["combo"]), provenance=PROV))
    write_csv(os.path.join(OUT, "baseline_curve.csv"), rows)
    write_csv(os.path.join(OUT, "baseline_ties.csv"), tie_rows)
    print(f"[baseline] k*={k0} members={P0} margin={margin_pp:.4f}pp one_query={one_query_pp:.4f}pp ({time.time()-t0:.0f}s)")

    # ---------------- 2. tau sweep ----------------
    rows = []
    for tau in TAUS:
        k = base.k_star(tau)
        v = base.per_k[k]
        rows.append(dict(tau=tau, cutoff=round(tau * base.ceiling, 6), k_star=k, coverage=round(v["coverage"], 6),
                         margin_pp=round(100 * (v["coverage"] - tau * base.ceiling), 4),
                         margin_in_queries=round((v["coverage"] - tau * base.ceiling) * n_q, 4),
                         n_ties_at_kstar=v["n_ties"], members=fmt(v["members"]),
                         jaccard_vs_tau096=round(jaccard(v["members"], P0), 4),
                         equals_shipped_k4=(v["members"] == shipped), provenance=PROV))
    write_csv(os.path.join(OUT, "tau_sweep.csv"), rows)

    # ---------------- uniqueness primitives ----------------
    solved = S > 0
    n_solvers = solved.sum(0)
    uniq = np.array([int(((solved[i]) & (n_solvers == 1)).sum()) for i in range(n_wf)])

    # ---------------- 3. leave-one-out ----------------
    loo_rows = []
    for w in range(n_wf):
        sel = Selection(S, labels, range(1, K_MAX_BASE + 1), covs=covs, exclude=(w,), corr=base.corr)
        S_keep = S[sel.keep]
        ceil_w = pool_ceiling(S_keep)
        kw = k_star_from(sel.per_k, ceil_w, TAU_PAPER)
        Pw = sel.per_k[kw]["members"]
        loo_rows.append(dict(
            dropped=labels[w], in_baseline_portfolio=labels[w] in P0, in_shipped_k4=labels[w] in shipped,
            unique_solves=int(uniq[w]),
            ceiling=round(ceil_w, 6), delta_ceiling_pp=round(100 * (ceil_w - base.ceiling), 4),
            k_star=kw, delta_k_star=kw - k0,
            coverage_at_kstar=round(sel.per_k[kw]["coverage"], 6),
            delta_coverage_at_kstar_pp=round(100 * (sel.per_k[kw]["coverage"] - base.per_k[k0]["coverage"]), 4),
            delta_coverage_fixed_k5_pp=round(100 * (sel.per_k[5]["coverage"] - base.per_k[5]["coverage"]), 4),
            margin_pp=round(100 * (sel.per_k[kw]["coverage"] - TAU_PAPER * ceil_w), 4),
            members=fmt(Pw), jaccard_vs_baseline=round(jaccard(Pw, P0), 4),
            membership_changed=set(Pw) != set(P0),
            members_k4=fmt(sel.per_k[4]["members"]),
            jaccard_k4_vs_shipped=round(jaccard(sel.per_k[4]["members"], shipped), 4),
            provenance=PROV))
    write_csv(os.path.join(OUT, "loo.csv"), loo_rows)
    print(f"[loo] done ({time.time()-t0:.0f}s)")

    # ---------------- 4. single-query / single-cell perturbations ----------------
    ks = list(range(1, K_PERT + 1))
    combos_k = {k: combos_array(n_wf, k) for k in ks}
    best_k = {k: covs[k].max() for k in ks}
    cand3 = {k: np.nonzero(covs[k] >= best_k[k] - 3)[0] for k in ks}   # for monotone-down perturbations
    cand6 = {k: np.nonzero(covs[k] >= best_k[k] - 6)[0] for k in ks}   # for +-1 query perturbations
    print("[cand] sizes(-6):", {k: len(v) for k, v in cand6.items()})

    def perturbed_selection(S_new, cand, q_changed, drop_query=False):
        """Recompute per-k best for S_new; only query column q_changed differs from S
        (or, if drop_query, that column is removed)."""
        U_new = to_units(S_new)
        corr_new = corr_matrix(S_new)
        per_k = {}
        for k in ks:
            idx = cand[k]
            c = combos_k[k][idx]
            old = U[c, q_changed].max(1).astype(np.int32)
            new = 0 if drop_query else U_new[c, q_changed].max(1).astype(np.int32)
            per_k[k] = select_from_candidates(S_new, U_new, k, idx, covs[k][idx] - old + new, corr_new, labels)
        return per_k, pool_ceiling(S_new)

    def summarize(per_k, ceil_new):
        kk = k_star_from(per_k, ceil_new, TAU_PAPER)
        Pn = per_k[kk]["members"] if kk else []
        return dict(k_star=kk, kstar_changed=kk != k0, members=fmt(Pn),
                    membership_changed=set(Pn) != set(P0), jaccard_vs_baseline=round(jaccard(Pn, P0), 4),
                    k5_changed=set(per_k[5]["members"]) != set(base.per_k[5]["members"]),
                    k4_changed_vs_shipped=set(per_k[4]["members"]) != set(shipped),
                    margin_pp=round(100 * (per_k[kk]["coverage"] - TAU_PAPER * ceil_new), 4) if kk else "")

    sq_rows = []
    for q in range(n_q):
        solvers = [labels[i] for i in np.nonzero(solved[:, q])[0]]
        base_row = dict(query_idx=q, n_solvers=int(n_solvers[q]),
                        covered_by_baseline_portfolio=bool(S[[labels.index(m) for m in P0], q].max() > 0),
                        solvers=fmt(solvers) if len(solvers) <= 3 else f"{len(solvers)} workflows")
        # (a) remove query q
        S_new = np.delete(S, q, axis=1)
        # column removal: reuse the machinery by zeroing contributions of column q
        per_k = {}
        U_new = to_units(S_new)
        corr_new = corr_matrix(S_new)
        for k in ks:
            idx = cand3[k]
            c = combos_k[k][idx]
            old = U[c, q].max(1).astype(np.int32)
            per_k[k] = select_from_candidates(S_new, U_new, k, idx, covs[k][idx] - old, corr_new, labels)
        sq_rows.append(dict(base_row, perturbation="remove_query", **summarize(per_k, pool_ceiling(S_new)), provenance=PROV))
        # (b) flip the unique solver solved->unsolved
        if n_solvers[q] == 1:
            w = int(np.nonzero(solved[:, q])[0][0])
            S_new = S.copy()
            S_new[w, q] = 0.0
            per_k, ceil_new = perturbed_selection(S_new, cand3, q)
            sq_rows.append(dict(base_row, perturbation=f"flip_unique_solver:{labels[w]}", **summarize(per_k, ceil_new), provenance=PROV))
    write_csv(os.path.join(OUT, "single_query.csv"), sq_rows)
    print(f"[single-query] done ({time.time()-t0:.0f}s)")

    cell_rows = []
    for w in range(n_wf):
        for q in range(n_q):
            S_new = S.copy()
            S_new[w, q] = 1.0 - S[w, q]
            per_k, ceil_new = perturbed_selection(S_new, cand6, q)
            cell_rows.append(dict(workflow=labels[w], query_idx=q, old=round(S[w, q], 4), new=round(S_new[w, q], 4),
                                  direction="up" if S_new[w, q] > S[w, q] else "down", n_solvers=int(n_solvers[q]),
                                  **summarize(per_k, ceil_new), provenance=PROV))
    write_csv(os.path.join(OUT, "single_cell_flips.csv"), cell_rows)
    print(f"[single-cell] done ({time.time()-t0:.0f}s)")

    # ---------------- 5. bootstrap over queries ----------------
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, n_q, size=(B_BOOT, n_q))
    M = np.zeros((n_q, B_BOOT), dtype=np.float32)          # multiplicities
    for b in range(B_BOOT):
        M[:, b] = np.bincount(draws[b], minlength=n_q)
    S_b = [S[:, draws[b]] for b in range(B_BOOT)]
    ceil_b = np.array([pool_ceiling(x) for x in S_b])
    corr_b = [corr_matrix(x) for x in S_b]
    boot_best = {}     # k -> list of (combo, coverage) per b

    def boot_k(k, which):
        combos = combos_array(n_wf, k)
        best = np.full(B_BOOT, -1.0)
        tied = [[] for _ in range(B_BOOT)]
        chunk = 40_000
        for s in range(0, len(combos), chunk):
            R = maxvecs(U, combos, s, s + chunk).astype(np.float32) @ M[:, which]   # (chunk, nb)
            cm = R.max(0)
            for j, b in enumerate(which):
                if cm[j] > best[b]:
                    best[b] = cm[j]
                    tied[b] = list(s + np.nonzero(R[:, j] == cm[j])[0])
                elif cm[j] == best[b]:
                    tied[b].extend(s + np.nonzero(R[:, j] == cm[j])[0])
        out = {}
        for b in which:
            ci, _ = tie_break(combos[tied[b]], corr_b[b])
            combo = tuple(int(x) for x in combos[tied[b][ci]])
            out[b] = dict(combo=combo, coverage=float_coverage(S_b[b], combo), n_ties=len(tied[b]) - 1)
        return out

    kstar_b = np.full(B_BOOT, -1)
    pending = list(range(B_BOOT))
    per_b = {b: {} for b in range(B_BOOT)}
    for k in range(1, K_MAX_BASE + 1):
        need = [b for b in range(B_BOOT) if kstar_b[b] < 0 or k in (4, 5)]
        if not need:
            break
        res = boot_k(k, np.array(need))
        for b, r in res.items():
            per_b[b][k] = r
            if kstar_b[b] < 0 and r["coverage"] >= TAU_PAPER * ceil_b[b]:
                kstar_b[b] = k
        print(f"[bootstrap] k={k} done; unresolved={int((kstar_b < 0).sum())} ({time.time()-t0:.0f}s)")
    boot_rows = []
    incl = {l: {"kstar": 0, "k4": 0, "k5": 0} for l in labels}
    for b in range(B_BOOT):
        kb = int(kstar_b[b])
        mem = [labels[i] for i in per_b[b][kb]["combo"]] if kb > 0 else []
        m4 = [labels[i] for i in per_b[b][4]["combo"]]
        m5 = [labels[i] for i in per_b[b][5]["combo"]]
        for l in mem:
            incl[l]["kstar"] += 1
        for l in m4:
            incl[l]["k4"] += 1
        for l in m5:
            incl[l]["k5"] += 1
        boot_rows.append(dict(draw=b, ceiling=round(ceil_b[b], 6), k_star=kb, members=fmt(mem),
                              equals_baseline_portfolio=set(mem) == set(P0), jaccard_vs_baseline=round(jaccard(mem, P0), 4),
                              k4_members=fmt(m4), k4_equals_shipped=set(m4) == set(shipped),
                              k5_members=fmt(m5), k5_equals_baseline_k5=set(m5) == set(base.per_k[5]["members"]),
                              n_ties_at_kstar=per_b[b][kb]["n_ties"] if kb > 0 else "", provenance=PROV))
    write_csv(os.path.join(OUT, "bootstrap_draws.csv"), boot_rows)
    inc_rows = [dict(workflow=l, incl_freq_kstar=incl[l]["kstar"] / B_BOOT, incl_freq_k4=incl[l]["k4"] / B_BOOT,
                     incl_freq_k5=incl[l]["k5"] / B_BOOT, in_baseline_portfolio=l in P0, in_shipped_k4=l in shipped,
                     provenance=PROV) for l in labels]
    write_csv(os.path.join(OUT, "bootstrap_inclusion.csv"), inc_rows)

    # ---------------- 6. uniqueness profile ----------------
    loo_by = {r["dropped"]: r for r in loo_rows}
    inc_by = {r["workflow"]: r for r in inc_rows}
    flips = {}
    for r in cell_rows:
        f = flips.setdefault(r["workflow"], [0, 0, 0])
        f[0] += 1
        f[1] += r["kstar_changed"]
        f[2] += r["membership_changed"]
    uq_rows = []
    for i, l in enumerate(labels):
        rare = int(((solved[i]) & (n_solvers <= 3)).sum())
        uq_rows.append(dict(workflow=l, train_acc=round(S[i].mean(), 6), solves=int(solved[i].sum()),
                            unique_solves=int(uniq[i]), rare_solves_le3=rare,
                            in_baseline_portfolio=l in P0, in_shipped_k4=l in shipped,
                            bootstrap_incl_kstar=inc_by[l]["incl_freq_kstar"],
                            loo_delta_k_star=loo_by[l]["delta_k_star"], loo_jaccard=loo_by[l]["jaccard_vs_baseline"],
                            loo_delta_ceiling_pp=loo_by[l]["delta_ceiling_pp"],
                            cell_flips_changing_kstar=flips[l][1], cell_flips_changing_members=flips[l][2],
                            provenance=PROV))
    write_csv(os.path.join(OUT, "uniqueness.csv"), uq_rows)

    # ---------------- summary ----------------
    from scipy.stats import spearmanr
    rare_arr = np.array([r["rare_solves_le3"] for r in uq_rows])
    inc_arr = np.array([r["bootstrap_incl_kstar"] for r in uq_rows])
    ks_counts = {int(k): int((kstar_b == k).sum()) for k in np.unique(kstar_b)}
    sq_remove = [r for r in sq_rows if r["perturbation"] == "remove_query"]
    sq_flipu = [r for r in sq_rows if r["perturbation"].startswith("flip_unique")]
    summary = dict(
        provenance=PROV, n_workflows=n_wf, n_queries=n_q, pool_ceiling=base.ceiling,
        tau=TAU_PAPER, k_star=k0, portfolio=P0, coverage_at_kstar=base.per_k[k0]["coverage"],
        cutoff=TAU_PAPER * base.ceiling, margin_pp=margin_pp, one_query_pp=one_query_pp,
        margin_in_queries=margin_pp / one_query_pp,
        shipped_k4=shipped, shipped_k4_is_curaflow_k4=base.per_k[4]["members"] == shipped,
        n_ties_k4=base.per_k[4]["n_ties"], n_ties_k5=base.per_k[5]["n_ties"],
        queries_unsolved_by_all=int((n_solvers == 0).sum()), queries_unique_solver=int((n_solvers == 1).sum()),
        tau_sweep_kstar={str(r["tau"]): r["k_star"] for r in rows},
        loo_n_kstar_changed=sum(r["delta_k_star"] != 0 for r in loo_rows),
        loo_n_membership_changed=sum(r["membership_changed"] for r in loo_rows),
        loo_n_membership_changed_when_dropping_nonmember=sum(r["membership_changed"] and not r["in_baseline_portfolio"] for r in loo_rows),
        loo_members_dropped_n=sum(r["in_baseline_portfolio"] for r in loo_rows),
        remove_query_n=len(sq_remove),
        remove_query_n_kstar_changed=sum(r["kstar_changed"] for r in sq_remove),
        remove_query_n_membership_changed=sum(r["membership_changed"] for r in sq_remove),
        flip_unique_n=len(sq_flipu),
        flip_unique_n_kstar_changed=sum(r["kstar_changed"] for r in sq_flipu),
        flip_unique_n_membership_changed=sum(r["membership_changed"] for r in sq_flipu),
        cell_flips_n=len(cell_rows),
        cell_flips_n_kstar_changed=sum(r["kstar_changed"] for r in cell_rows),
        cell_flips_n_membership_changed=sum(r["membership_changed"] for r in cell_rows),
        cell_flips_frac_kstar_changed=float(np.mean([r["kstar_changed"] for r in cell_rows])),
        cell_flips_frac_membership_changed=float(np.mean([r["membership_changed"] for r in cell_rows])),
        cell_flips_up_n=sum(r["direction"] == "up" for r in cell_rows),
        cell_flips_up_kstar_changed=sum(r["kstar_changed"] for r in cell_rows if r["direction"] == "up"),
        cell_flips_down_kstar_changed=sum(r["kstar_changed"] for r in cell_rows if r["direction"] == "down"),
        cell_flips_k4_changed_vs_shipped=sum(r["k4_changed_vs_shipped"] for r in cell_rows),
        cell_flips_frac_k4_changed_vs_shipped=float(np.mean([r["k4_changed_vs_shipped"] for r in cell_rows])),
        bootstrap_B=B_BOOT, bootstrap_seed=SEED, bootstrap_kstar_counts=ks_counts,
        bootstrap_frac_portfolio_equals_baseline=float(np.mean([r["equals_baseline_portfolio"] for r in boot_rows])),
        bootstrap_frac_k4_equals_shipped=float(np.mean([r["k4_equals_shipped"] for r in boot_rows])),
        bootstrap_frac_kstar_eq_baseline=float(np.mean(kstar_b == k0)),
        spearman_rare_solves_vs_inclusion=float(spearmanr(rare_arr, inc_arr).correlation),
        runtime_s=round(time.time() - t0, 1),
    )
    write_json(os.path.join(OUT, "summary.json"), summary)
    for k, v in summary.items():
        if not isinstance(v, (list, dict)):
            print(f"  {k}: {v}")
    print("  bootstrap k*:", ks_counts)

    # figures
    import figures
    figures.p2_all()


if __name__ == "__main__":
    main()
