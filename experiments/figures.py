"""All project figures (PNG, 300 dpi, slide-sized, minimal text, one shared style).

Every figure reads its numbers from results/ files written by the phase scripts —
never from hard-coded values.  Run a phase script to regenerate its figures, or
`python experiments/figures.py` to regenerate all figures whose inputs exist.
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import COLORS, RESULTS, ensure_dir  # noqa: E402

FIG = ensure_dir(os.path.join(RESULTS, "figures"))
DPI = 300

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
    "axes.edgecolor": COLORS["muted"], "axes.linewidth": 0.8, "axes.labelcolor": COLORS["base"],
    "xtick.color": COLORS["secondary"], "ytick.color": COLORS["secondary"],
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": COLORS["grid"], "grid.linewidth": 0.8, "grid.linestyle": "-",
    "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.15,
})


def _csv(path):
    with open(os.path.join(RESULTS, path)) as f:
        return list(csv.DictReader(f))


def _json(path):
    with open(os.path.join(RESULTS, path)) as f:
        return json.load(f)


def _save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    print("figure ->", os.path.relpath(p, os.path.dirname(RESULTS)))


def _tag(ax, text="[ours]"):
    ax.text(1.0, 1.02, text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=11, color=COLORS["secondary"])


def _short(label):
    return label.replace("Flow_", "F").replace("ScoreFlow", "SF")


# ----------------------------------------------------------------------------- P2
def p2_coverage_curve():
    rows = _csv("p2/baseline_curve.csv")
    summ = _json("p2/summary.json")
    ks = [int(r["k"]) for r in rows]
    cov = [100 * float(r["coverage"]) for r in rows]
    ceil, cut, kstar = 100 * summ["pool_ceiling"], 100 * summ["cutoff"], summ["k_star"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})
    a.plot(ks, cov, "-o", color=COLORS["highlight"], lw=2, ms=8, zorder=3)
    a.axhline(ceil, color=COLORS["base"], lw=1)
    a.text(1.0, ceil + 0.8, f"full 31-workflow pool {ceil:.2f}%", va="bottom", fontsize=13, color=COLORS["base"])
    a.axhline(cut, color=COLORS["accent"], lw=1.5)
    a.text(ks[-1], cut - 0.8, f"τ = 0.96 cut-off {cut:.2f}%", va="top", ha="right", fontsize=13, color=COLORS["accent"])
    a.plot([kstar], [cov[ks.index(kstar)]], "o", ms=14, mfc="none", mec=COLORS["accent"], mew=2)
    a.set_xlabel("portfolio size k")
    a.set_ylabel("oracle coverage on 119 train queries (%)")
    a.set_xticks(ks)
    a.set_xlim(0.6, ks[-1] + 0.4)
    a.set_ylim(55, 92)
    a.set_title("Coverage saturates; k* = 5 at τ = 0.96", loc="left")
    # zoom panel
    zk = [4, 5, 6]
    zc = [cov[ks.index(k)] for k in zk]
    b.plot(zk, zc, "-o", color=COLORS["highlight"], lw=2, ms=9, zorder=3)
    b.axhline(cut, color=COLORS["accent"], lw=1.5)
    k5 = cov[ks.index(5)]
    b.annotate("", xy=(5.18, k5), xytext=(5.18, cut), arrowprops=dict(arrowstyle="<->", color=COLORS["base"], lw=1.4))
    b.text(5.25, (k5 + cut) / 2, f"margin {summ['margin_pp']:.2f} pp", va="center", fontsize=13)
    oq = summ["one_query_pp"]
    b.annotate("", xy=(4.25, cut - 0.3), xytext=(4.25, cut - 0.3 - oq), arrowprops=dict(arrowstyle="<->", color=COLORS["secondary"], lw=1.4))
    b.text(4.32, cut - 0.3 - oq / 2, f"1 query = {oq:.2f} pp", va="center", fontsize=13, color=COLORS["secondary"])
    for k, c in zip(zk, zc):
        b.text(k, c + 0.25, f"{c:.2f}", ha="center", fontsize=12)
    b.set_xticks(zk)
    b.set_xlim(3.8, 6.3)
    b.set_ylim(cut - 2.6, max(zc) + 0.9)
    b.set_xlabel("portfolio size k")
    b.set_title("Zoom near the cut-off", loc="left")
    fig.tight_layout()
    fig.text(0.995, 0.005, "curve [reproduced], annotation [ours]", ha="right", va="bottom", fontsize=11, color=COLORS["secondary"])
    _save(fig, "p2_coverage_curve.png")


def p2_loo():
    rows = _csv("p2/loo.csv")
    def _num(l):
        return int(l.split("_")[1]) if l.startswith("Flow_") else 99
    rows.sort(key=lambda r: (-(1 - float(r["jaccard_vs_baseline"])), _num(r["dropped"])))
    x = np.arange(len(rows))
    dist = [1 - float(r["jaccard_vs_baseline"]) for r in rows]
    member = [r["in_baseline_portfolio"] == "True" for r in rows]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x, dist, width=0.78, color=[COLORS["highlight"] if m else COLORS["muted"] for m in member],
           edgecolor="white", linewidth=1.5)
    for i, r in enumerate(rows):
        dk = int(r["delta_k_star"])
        if dk != 0:
            ax.text(i, dist[i] + 0.02, f"k*{dk:+d}", ha="center", fontsize=11, color=COLORS["base"])
    groups = {}
    for i, r in enumerate(rows):
        if r["membership_changed"] == "True":
            groups.setdefault(r["members"], []).append(i)
    for mem, idx in groups.items():
        if len(idx) >= 2:
            ax.text(max(idx) + 0.8, dist[idx[0]] - 0.02,
                    "drop any of " + ", ".join(_short(rows[i]["dropped"]) for i in idx) +
                    "\n→ new portfolio {" + ", ".join(_short(m) for m in mem.split("; ")) + "}",
                    va="top", fontsize=13, color=COLORS["base"])
    ax.set_xticks(x)
    ax.set_xticklabels([_short(r["dropped"]) for r in rows], rotation=90, fontsize=11)
    ax.set_ylabel("portfolio change\n(1 − Jaccard vs baseline)")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("candidate workflow removed from the 31-workflow pool")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COLORS["highlight"], label="member of baseline k*=5 portfolio"),
                       Patch(color=COLORS["muted"], label="non-member")], loc="upper right")
    _tag(ax)
    fig.tight_layout()
    _save(fig, "p2_loo.png")


def p2_bootstrap():
    inc = _csv("p2/bootstrap_inclusion.csv")
    summ = _json("p2/summary.json")
    inc = [r for r in inc if float(r["incl_freq_kstar"]) > 0]
    inc.sort(key=lambda r: -float(r["incl_freq_kstar"]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [2.4, 1]})
    x = np.arange(len(inc))
    member = [r["in_baseline_portfolio"] == "True" for r in inc]
    a.bar(x, [float(r["incl_freq_kstar"]) for r in inc], width=0.78,
          color=[COLORS["highlight"] if m else COLORS["muted"] for m in member], edgecolor="white", linewidth=1.5)
    a.set_xticks(x)
    a.set_xticklabels([_short(r["workflow"]) for r in inc], rotation=90, fontsize=11)
    a.set_ylabel("inclusion frequency in k* portfolio")
    a.set_ylim(0, 1.05)
    a.set_title(f"Bootstrap over queries (B={summ['bootstrap_B']})", loc="left")
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color=COLORS["highlight"], label="baseline member"),
                      Patch(color=COLORS["muted"], label="non-member")], loc="upper right")
    kc = {int(k): v for k, v in summ["bootstrap_kstar_counts"].items()}
    kk = sorted(kc)
    b.bar([str(k) for k in kk], [kc[k] / summ["bootstrap_B"] for k in kk], width=0.6,
          color=[COLORS["accent"] if k == summ["k_star"] else COLORS["muted"] for k in kk], edgecolor="white", linewidth=1.5)
    for k in kk:
        fr = kc[k] / summ["bootstrap_B"]
        b.text(str(k), fr + 0.02, "<0.01" if fr < 0.005 else f"{fr:.2f}", ha="center", fontsize=12)
    b.set_xlabel("k* (τ = 0.96)")
    b.set_ylabel("fraction of resamples")
    b.set_ylim(0, 1.05)
    _tag(b)
    fig.tight_layout()
    _save(fig, "p2_bootstrap_inclusion.png")


def p2_cell_flips():
    rows = _csv("p2/single_cell_flips.csv")
    labels = []
    for r in rows:
        if r["workflow"] not in labels:
            labels.append(r["workflow"])
    nq = max(int(r["query_idx"]) for r in rows) + 1
    grid = np.zeros((len(labels), nq))
    nsol = np.zeros(nq)
    for r in rows:
        i, q = labels.index(r["workflow"]), int(r["query_idx"])
        nsol[q] = int(r["n_solvers"])
        grid[i, q] = 2 if r["kstar_changed"] == "True" else (1 if r["membership_changed"] == "True" else 0)
    order = np.argsort(nsol, kind="stable")
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#f3f3f3", COLORS["accent"], COLORS["highlight"]])
    fig, ax = plt.subplots(figsize=(13, 5.4))
    ax.imshow(grid[:, order], aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    show = [i for i, l in enumerate(labels) if i % 3 == 0 or l == "ScoreFlow"]
    ax.set_yticks(show)
    ax.set_yticklabels([_short(labels[i]) for i in show], fontsize=11)
    ax.set_xlabel("train query, sorted by how many of the 31 workflows solve it")
    ax.set_ylabel("flipped workflow")
    ax.grid(False)
    thr = (0, 1, 5, 15, 25)
    ticks = [int(np.searchsorted(nsol[order], v)) for v in thr]
    ax.set_xticks([t - 0.5 for t in ticks])
    ax.set_xticklabels(["0 solvers"] + [f"≥{v}" for v in thr[1:]], fontsize=12)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COLORS["highlight"], label="k* changes"),
                       Patch(color=COLORS["accent"], label="members change (same k*)"),
                       Patch(color="#f3f3f3", label="no change")],
              loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    _tag(ax)
    fig.tight_layout()
    _save(fig, "p2_cell_flips.png")


def p2_all():
    p2_coverage_curve()
    p2_loo()
    p2_bootstrap()
    p2_cell_flips()


# ----------------------------------------------------------------------------- P3
def p3_noise_floor():
    runs = _csv("p3/runs.csv")
    summ = _json("p3/summary.json")
    groups = [("authors_protocol", "checkpoint\npicked on TEST", COLORS["muted"]),
              ("no_selection_final_epoch", "no selection\n(last epoch)", COLORS["highlight"]),
              ("val_protocol", "checkpoint picked\non 24 val queries", COLORS["accent"])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})
    rng = np.random.default_rng(0)
    for gi, (g, lab, col) in enumerate(groups):
        acc = [100 * float(r["test_acc"]) for r in runs if r["group"] == g]
        xs = gi + rng.uniform(-0.12, 0.12, len(acc))
        a.scatter(xs, acc, s=70, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        a.plot([gi - 0.25, gi + 0.25], [np.mean(acc)] * 2, color=COLORS["base"], lw=2, zorder=4)
        a.text(gi, min(acc) - 0.7, f"{np.mean(acc):.1f} ± {np.std(acc, ddof=1):.1f}", ha="center", va="top", fontsize=13)
    rs = summ.get("retrain_shipped_seed")
    if rs:
        y = 100 * rs["test_acc_checkpoint_on_test"]
        a.scatter([0.33], [y], marker="*", s=260, color=COLORS["accent"], edgecolor="white", linewidth=1, zorder=5)
        a.text(0.45, y, f"shipped seed {y:.2f}", va="center", ha="left", fontsize=11, color=COLORS["base"])
    refs = [(100 * summ["oracle_test_acc"], "oracle (best of 4 per query) {:.1f}"),
            (100 * summ["shipped_selector_test_acc"], "shipped selector {:.2f}"),
            (100 * summ["best_single_test_acc"], "best single workflow (" + summ["best_single"] + ") {:.1f}")]
    for i, (y, t) in enumerate(refs):
        a.axhline(y, color=COLORS["secondary"], lw=1, zorder=1)
        if i == 2:                                         # best-single label: left edge, clear of dots and group labels
            a.text(-0.45, y - 0.25, t.format(y), fontsize=11, color=COLORS["secondary"], va="top", ha="left")
        else:
            a.text(2.45, y + 0.25, t.format(y), fontsize=11, color=COLORS["secondary"], va="bottom", ha="right")
    a.set_xticks(range(len(groups)))
    a.set_xticklabels([g[1] for g in groups], fontsize=12)
    a.set_xlim(-0.5, 2.5)
    a.set_ylim(58, 86)
    a.set_ylabel("MATH test accuracy (%)")
    a.set_title("Router accuracy, 10 seeds per protocol", loc="left")
    vr = [r for r in runs if r["group"] == "no_selection_final_epoch"]
    left = np.zeros(len(vr))
    from common import WORKFLOW_NAMES
    for w in WORKFLOW_NAMES:
        val = np.array([int(r[f"n_{w}"]) for r in vr])
        b.barh(range(len(vr)), val, left=left, color=COLORS[w], edgecolor="white", linewidth=1.5, label=w, height=0.75)
        left += val
    b.set_yticks(range(len(vr)))
    b.set_yticklabels([f"seed {r['seed']}" for r in vr], fontsize=11)
    b.invert_yaxis()
    b.set_xlabel("test queries routed to each workflow (n = 486)")
    b.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    b.set_title("Routing mix per seed (no selection)", loc="left")
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.text(0.995, 0.005, "test-selected [reproduced]; no selection, val-selected [ours]", ha="right", va="bottom",
             fontsize=11, color=COLORS["secondary"])
    _save(fig, "p3_noise_floor.png")


def p3_all():
    p3_noise_floor()


# ----------------------------------------------------------------------------- P4
SIM_ORDER = [("noise_r1", "re-execution noise #1"), ("noise_r2", "re-execution noise #2"), ("noise_r3", "re-execution noise #3"),
             ("cost_down25", "cost −25% (effects same)"), ("degrade_uniform10", "lose 10% of solves (random)"),
             ("degrade_numtheory50", "lose 50% of Number-Theory solves"), ("improve_precalc50", "gain 50% of Precalc failures"),
             ("desc_swap_w4", "description := W4's"), ("desc_zero", "description := zeros"),
             ("desc_random", "description := random"), ("desc_permute", "all descriptions permuted")]


def p4_exec_noise():
    rates = _csv("p4/exec_noise_rates.csv")
    summ = _csv("p4/stage2_reexec_summary.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1, 1.15]})
    labs = [f"{r['benchmark'].upper()} {r['workflow']}" for r in rates]
    vals = [100 * float(r["pairwise_disagreement"]) for r in rates]
    cols = [COLORS["highlight"] if r["kind"] == "fixed-graph" else COLORS["muted"] for r in rates]
    y = np.arange(len(rates))
    a.barh(y, vals, color=cols, edgecolor="white", linewidth=1.5, height=0.7)
    for yi, v in zip(y, vals):
        a.text(v + 0.3, yi, f"{v:.1f}%", va="center", fontsize=12)
    a.set_yticks(y)
    a.set_yticklabels(labs, fontsize=12)
    a.invert_yaxis()
    a.set_xlabel("P(two executions disagree on a query)  (%)")
    a.set_title("Run-to-run noise in shipped 3-run labels", loc="left")
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color=COLORS["highlight"], label="fixed-graph workflow"),
                      Patch(color=COLORS["muted"], label="ScoreFlow generator")], loc="upper center",
             bbox_to_anchor=(0.45, -0.2), ncol=2)
    a.set_xlim(0, max(vals) * 1.25)

    def _short_setting(t):
        if t.startswith("only"):
            return "only W2 re-run, 2.6%"
        if t.startswith("difficulty"):
            return "all, 2.6%, difficulty-weighted"
        p = float(t.split("p=")[1].split()[0])
        return f"all, {100*p:.1f}% per cell"
    names = [_short_setting(r["setting"]) for r in summ]
    k = [float(r["frac_kstar_changed"]) for r in summ]
    m = [float(r["frac_membership_changed"]) for r in summ]
    y = np.arange(len(summ))
    b.barh(y - 0.18, k, height=0.34, color=COLORS["accent"], edgecolor="white", linewidth=1.5, label="k* changes")
    b.barh(y + 0.18, m, height=0.34, color=COLORS["highlight"], edgecolor="white", linewidth=1.5, label="portfolio members change")
    for yi, kv, mv in zip(y, k, m):
        b.text(kv + 0.01, yi - 0.18, f"{kv:.2f}", va="center", fontsize=11)
        b.text(mv + 0.01, yi + 0.18, f"{mv:.2f}", va="center", fontsize=11)
    b.set_yticks(y)
    b.set_yticklabels(names, fontsize=11)
    b.invert_yaxis()
    b.set_xlim(0, 1.15)
    b.set_xlabel("fraction of simulated re-executions")
    b.set_title("Stage 2 after re-executing the pool", loc="left")
    b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
    fig.tight_layout()
    fig.text(0.995, 0.005, "rates [original data, ours analysis]; re-execution [ours, simulated]", ha="right", va="bottom",
             fontsize=11, color=COLORS["secondary"])
    _save(fig, "p4_exec_noise.png")


def p4_sim_edits():
    summ = {r["condition"]: r for r in _csv("p4/sim_summary.csv")}
    runs = _csv("p4/sim_runs.csv")
    order = [(c, l) for c, l in SIM_ORDER if c in summ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 6), sharey=True)
    y = np.arange(len(order))
    noise = [c for c, _ in order if c.startswith("noise_")]
    nvals = [100 * float(r["delta_acc"]) for r in runs if r["condition"] in noise]
    if nvals:
        a.axvspan(min(nvals), max(nvals), color=COLORS["grid"], zorder=0)
    a.axvline(0, color=COLORS["secondary"], lw=1)
    for yi, (c, l) in enumerate(order):
        pts = [100 * float(r["delta_acc"]) for r in runs if r["condition"] == c]
        col = COLORS["muted"] if c.startswith("noise_") else (COLORS["W3"] if c.startswith("desc_") else COLORS["highlight"])
        a.scatter(pts, [yi] * len(pts), s=45, color=col, edgecolor="white", linewidth=1, zorder=3)
        a.plot([np.mean(pts)] * 2, [yi - 0.3, yi + 0.3], color=COLORS["base"], lw=2, zorder=4)
    a.set_yticks(y)
    a.set_yticklabels([l for _, l in order], fontsize=12)
    a.invert_yaxis()
    a.set_xlabel("Δ selector test accuracy vs unmodified (pp)\n(dots = seeds; grey band = re-execution noise range)")
    a.set_title("Effect on routed accuracy", loc="left")
    seedn = float(next(iter(summ.values()))["seed_noise_disagreement_mean"])
    for yi, (c, l) in enumerate(order):
        pts = [float(r["frac_moved"]) for r in runs if r["condition"] == c]
        col = COLORS["muted"] if c.startswith("noise_") else (COLORS["W3"] if c.startswith("desc_") else COLORS["highlight"])
        b.scatter(pts, [yi] * len(pts), s=45, color=col, edgecolor="white", linewidth=1, zorder=3)
        b.plot([np.mean(pts)] * 2, [yi - 0.3, yi + 0.3], color=COLORS["base"], lw=2, zorder=4)
    b.axvline(seedn, color=COLORS["accent"], lw=1.5)
    b.set_ylim(len(order) - 0.5, -1.4)
    a.set_ylim(len(order) - 0.5, -1.4)
    b.text(seedn + 0.008, -1.25, f"seed-to-seed disagreement {seedn:.2f}", color=COLORS["accent"], fontsize=11, va="top")
    b.set_xlabel("fraction of test queries re-routed\n(same seed, vs unmodified)")
    b.set_xlim(0, max(0.6, seedn * 1.3))
    b.set_title("Effect on routing", loc="left")
    fig.tight_layout()
    fig.text(0.995, 0.005, "[ours, simulated]", ha="right", va="bottom", fontsize=11, color=COLORS["secondary"])
    _save(fig, "p4_sim_edits.png")


def p4_type_shift():
    pt = _csv("p4/sim_per_type.csv")
    conds = [("degrade_numtheory50", "lose 50% of W2's Number-Theory solves"), ("improve_precalc50", "gain 50% of W2's Precalc failures"),
             ("degrade_uniform10", "lose 10% of W2's solves (random)")]
    types = sorted({r["type"] for r in pt})
    fig, axes = plt.subplots(1, len(conds), figsize=(14, 4.8), sharey=True)
    for ax, (c, title) in zip(axes, conds):
        rows = [r for r in pt if r["condition"] == c]
        if not rows:
            continue
        d = [np.mean([float(r["w2_share_cond"]) - float(r["w2_share_base"]) for r in rows if r["type"] == t]) for t in types]
        sd = [np.std([float(r["w2_share_cond"]) - float(r["w2_share_base"]) for r in rows if r["type"] == t], ddof=1) for t in types]
        x = np.arange(len(types))
        ax.bar(x, [100 * v for v in d], yerr=[100 * s for s in sd], color=COLORS["W2"], edgecolor="white", linewidth=1.5,
               width=0.65, capsize=4, error_kw=dict(ecolor=COLORS["secondary"], lw=1))
        ax.axhline(0, color=COLORS["secondary"], lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([t.replace(" & ", " &\n").replace("Number ", "Number\n") for t in types], fontsize=11)
        ax.set_title(title, loc="left", fontsize=13)
    axes[0].set_ylabel("Δ share of test queries\nrouted to W2 (pp)")
    fig.tight_layout()
    fig.text(0.995, 0.005, "[ours, simulated]; bars = mean over 5 seeds ± sd", ha="right", va="bottom", fontsize=11,
             color=COLORS["secondary"])
    _save(fig, "p4_type_shift.png")


def p4_all():
    for fn in (p4_exec_noise, p4_sim_edits, p4_type_shift):
        try:
            fn()
        except FileNotFoundError as e:
            print("skip", fn.__name__, e)


ALL = {"p2": p2_all, "p3": p3_all, "p4": p4_all}

if __name__ == "__main__":
    for name, fn in ALL.items():
        try:
            fn()
        except FileNotFoundError as e:
            print(f"skip {name}: {e}")
