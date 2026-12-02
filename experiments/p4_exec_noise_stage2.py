"""P4 (no-API substitute) — execution noise floor for Stage 2.

The OpenAI key has no credit (results/BLOCKERS.md B6), so we cannot re-execute workflows.
Instead we measure re-execution noise from SHIPPED data and propagate it through CuraFlow:

1. Rates [original data, ours analysis]. The shipped AMC and MBPP selector labels (and MATH
   ScoreFlow) are averages of 3 executions (gpt-4o-mini, temperature 0); a cell = k/3.
   The unbiased probability that two executions of the same workflow disagree on a query
   is k(3-k)/3. Average per workflow -> results/p4/exec_noise_rates.csv. We also estimate
   how that probability depends on query difficulty (solve rate across the benchmark's
   fixed-graph workflows) -> results/p4/exec_noise_by_difficulty.csv.
2. Monte Carlo [ours, simulated]. "Re-execute" the 31x119 MATH pool: each binary Flow_* cell
   flips with probability p (homogeneous, p in {0.01, AMC-mean, 0.05}) or with the
   difficulty-calibrated AMC rate; ScoreFlow cells are re-drawn as the mean of 3 Bernoulli
   runs. Re-run exact CuraFlow selection per draw -> k*, membership.
   Also: re-execute ONLY Flow_21 (= shipped W2) at the AMC rate.
Outputs: results/p4/stage2_reexec_draws.csv, results/p4/stage2_reexec_summary.csv
Run: python experiments/p4_exec_noise_stage2.py   (~20-30 min single core)
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MATH_DATA_DIR, REPO, RESULTS, TAU_PAPER, ensure_dir, load_pool, write_csv  # noqa: E402
from coverage import Selection, all_coverages, jaccard, to_units  # noqa: E402

OUT = ensure_dir(os.path.join(RESULTS, "p4"))
N_DRAWS = int(os.environ.get("P4_MC_DRAWS", "300"))
SEED = 0

# fixed-graph (AFlow/DiverseFlow-style) workflows vs ScoreFlow query-level generators, from the
# shipped workflow_descriptions.json texts (ScoreFlow ones say so explicitly)
def load_soft(bench):
    import json
    z = np.load(os.path.join(REPO, "data", "example", bench, "selector_data.npz"), allow_pickle=True)
    nq, L = int(z["num_query"]), int(z["num_llms"])
    E = z["effect"].reshape(nq, L).astype(float)
    desc = json.load(open(os.path.join(REPO, "data", "example", bench, "workflow_descriptions.json")))
    names = list(desc)
    kinds = ["scoreflow" if "scoreflow" in desc[w]["feature"].lower() else "fixed-graph" for w in names]
    return E, names, kinds


def pair_disagree(E):
    k = np.round(E * 3)
    return k * (3 - k) / 3.0


def rates():
    rows, fixed_cells = [], []
    for b in ("amc", "mbpp"):
        E, names, kinds = load_soft(b)
        if not np.allclose(E * 3, np.round(E * 3)):
            continue
        D = pair_disagree(E)
        for j, (w, kd) in enumerate(zip(names, kinds)):
            rows.append(dict(benchmark=b, workflow=w, kind=kd, n_queries=E.shape[0], frac_cells=round(float(((E[:, j] > 0) & (E[:, j] < 1)).mean()), 4),
                             pairwise_disagreement=round(float(D[:, j].mean()), 5), provenance="[original] data, [ours] analysis"))
        if b == "amc":
            fx = [j for j, kd in enumerate(kinds) if kd == "fixed-graph"]
            # leave-one-workflow-out difficulty: solve rate of the OTHER fixed-graph workflows
            # (using a workflow's own labels would make the profile circular)
            for j in fx:
                others = [o for o in fx if o != j]
                fixed_cells.append((E[:, others].mean(1), D[:, j]))
    labels, S, _ = load_pool()
    sf = labels.index("ScoreFlow")
    rows.append(dict(benchmark="math", workflow="ScoreFlow (pool)", kind="scoreflow", n_queries=S.shape[1],
                     frac_cells=round(float(((S[sf] > 0) & (S[sf] < 1)).mean()), 4),
                     pairwise_disagreement=round(float(pair_disagree(S[sf]).mean()), 5),
                     provenance="[original] data, [ours] analysis"))
    write_csv(os.path.join(OUT, "exec_noise_rates.csv"), rows)
    amc_fixed = float(np.mean([r["pairwise_disagreement"] for r in rows if r["benchmark"] == "amc" and r["kind"] == "fixed-graph"]))
    # difficulty profile (AMC fixed-graph, leave-one-out difficulty)
    solve = np.concatenate([c[0] for c in fixed_cells])
    D = np.concatenate([c[1] for c in fixed_cells])
    bins = [-0.01, 0.0001, 0.25, 0.5, 0.75, 0.9999, 1.01]
    names_b = ["0 (others never solve)", "(0,0.25]", "(0.25,0.5]", "(0.5,0.75]", "(0.75,1)", "1 (others always solve)"]
    prof = []
    for lo, hi, nm in zip(bins[:-1], bins[1:], names_b):
        m = (solve > lo) & (solve <= hi)
        prof.append(dict(solve_rate_bin=nm, lo=lo, hi=hi, n_cells=int(m.sum()),
                         pairwise_disagreement=round(float(D[m].mean()), 5) if m.any() else 0.0,
                         provenance="[original] AMC data, [ours] analysis"))
    write_csv(os.path.join(OUT, "exec_noise_by_difficulty.csv"), prof)
    return amc_fixed, prof


def reexecute(S, rng, labels, p=None, prof=None, only=None):
    """One simulated re-execution of the pool."""
    S2 = S.copy()
    sf = labels.index("ScoreFlow")
    flow_rows = [i for i in range(S.shape[0]) if i != sf]
    if only is not None:
        flow_rows = [labels.index(only)]
    if prof is not None:
        # leave-one-out solve rate of each query among the other Flow_* workflows, mapped to the AMC
        # profile shape, then rescaled so the mean flip probability equals p (mean-matched)
        F = S[[i for i in range(S.shape[0]) if i != sf]]
        tot = F.sum(0)
        pq_by_row = {}
        for i in range(S.shape[0]):
            if i == sf:
                continue
            solve_q = (tot - S[i]) / (F.shape[0] - 1)
            w = np.zeros(S.shape[1])
            for b in prof:
                m = (solve_q > b["lo"]) & (solve_q <= b["hi"])
                w[m] = b["pairwise_disagreement"]
            pq_by_row[i] = w
        scale = p / np.mean([v.mean() for v in pq_by_row.values()])
        pq_by_row = {i: np.clip(v * scale, 0, 1) for i, v in pq_by_row.items()}
    for i in flow_rows:
        pr = pq_by_row[i] if prof is not None else np.full(S.shape[1], p)
        flip = rng.random(S.shape[1]) < pr
        S2[i, flip] = 1.0 - S2[i, flip]
    if only is None:
        S2[sf] = (rng.random((3, S.shape[1])) < S[sf][None, :]).mean(0)
    return S2


def select(S2, labels):
    U = to_units(S2)
    ks = list(range(1, 6))
    covs = {k: all_coverages(U, k) for k in ks}
    sel = Selection(S2, labels, ks, covs=covs)
    k = 5
    while sel.k_star(TAU_PAPER) is None and k < 9:
        k += 1
        covs[k] = all_coverages(U, k)
        sel = Selection(S2, labels, range(1, k + 1), covs=covs)
    return sel


def main():
    t0 = time.time()
    amc_fixed, prof = rates()
    print(f"AMC fixed-graph pairwise disagreement = {amc_fixed:.4f}")
    labels, S, _ = load_pool()
    base = select(S, labels)
    k0 = base.k_star(TAU_PAPER)
    P0, P4 = set(base.per_k[k0]["members"]), set(base.per_k[4]["members"])
    settings = [("homogeneous p=0.01", dict(p=0.01)), (f"homogeneous p={amc_fixed:.4f} (AMC fixed-graph mean)", dict(p=amc_fixed)),
                ("homogeneous p=0.05", dict(p=0.05)), (f"difficulty-weighted, mean p={amc_fixed:.4f} (AMC profile shape)", dict(p=amc_fixed, prof=prof)),
                (f"only Flow_21 (=W2) re-executed, p={amc_fixed:.4f}", dict(p=amc_fixed, only="Flow_21"))]
    draws, summ = [], []
    for si, (name, kw) in enumerate(settings):
        rng = np.random.default_rng(SEED + si)
        ks, chg, jac, k4chg, nflip = [], [], [], [], []
        for d in range(N_DRAWS):
            S2 = reexecute(S, rng, labels, **kw)
            sel = select(S2, labels)
            kk = sel.k_star(TAU_PAPER)
            mem = set(sel.per_k[kk]["members"]) if kk else set()
            ks.append(kk if kk else -1)
            chg.append(mem != P0)
            jac.append(jaccard(mem, P0))
            k4chg.append(set(sel.per_k[4]["members"]) != P4)
            nflip.append(int((np.abs(S2 - S) > 1e-9).sum()))
            draws.append(dict(setting=name, draw=d, k_star=ks[-1], members="; ".join(sorted(mem, key=labels.index)),
                              membership_changed=chg[-1], jaccard_vs_baseline=round(jac[-1], 4), k4_changed=k4chg[-1],
                              n_cells_changed=nflip[-1], provenance="[ours, simulated]"))
        kc = {int(k): int(np.sum(np.array(ks) == k)) for k in sorted(set(ks))}
        summ.append(dict(setting=name, n_draws=N_DRAWS, mean_cells_changed=round(float(np.mean(nflip)), 2),
                         frac_kstar_changed=round(float(np.mean(np.array(ks) != k0)), 4),
                         frac_membership_changed=round(float(np.mean(chg)), 4),
                         mean_jaccard_vs_baseline=round(float(np.mean(jac)), 4),
                         frac_k4_membership_changed=round(float(np.mean(k4chg)), 4),
                         kstar_counts=";".join(f"{k}:{v}" for k, v in kc.items()), provenance="[ours, simulated]"))
        print(summ[-1], f"({time.time()-t0:.0f}s)", flush=True)
    write_csv(os.path.join(OUT, "stage2_reexec_draws.csv"), draws)
    write_csv(os.path.join(OUT, "stage2_reexec_summary.csv"), summ)


if __name__ == "__main__":
    main()
