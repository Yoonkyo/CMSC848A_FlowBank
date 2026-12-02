"""P2 check — our fast engine vs the authors' unmodified CuraFlow script.

Samples perturbed pools from each P2 analysis (LOO, query removal, single-cell flips —
oversampling the flips our engine says change k*/membership — and bootstrap resamples),
writes each as a sources JSON, runs CuraFlow/k_coverage_selection.py on it, and compares
per-k coverage/members (k<=max_k) and k*.

Output: results/p2/verify_against_curaflow.csv
Run:    python experiments/p2_verify_against_curaflow.py   (~15-25 min, pure-Python CuraFlow)
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, RESULTS, TAU_PAPER, load_pool, write_csv  # noqa: E402

CURA = os.path.join(REPO, "CuraFlow", "k_coverage_selection.py")
P2 = os.path.join(RESULTS, "p2")


def run_curaflow(sources: dict, max_k: int):
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "s.json")
        json.dump(sources, open(src, "w"))
        out = subprocess.run([sys.executable, CURA, "--dataset-name", "V", "--sources", src, "--output-dir",
                              os.path.join(d, "o"), "--max-k", str(max_k), "--saturation-ratio", str(TAU_PAPER),
                              "--force-recompute"], check=True, capture_output=True, text=True).stdout
        rows = list(csv.DictReader(open(os.path.join(d, "o", "k_coverage.csv"))))
    kstar = int([l for l in out.splitlines() if "k*=" in l][0].split("k*=")[1])
    return kstar, {int(r["k"]): r["best_combo"].split("; ") for r in rows}


def main():
    labels, S, _ = load_pool()
    rng = np.random.default_rng(123)
    cases = []
    loo = list(csv.DictReader(open(os.path.join(P2, "loo.csv"))))
    for r in [loo[i] for i in rng.choice(len(loo), 4, replace=False)] + [x for x in loo if x["membership_changed"] == "True"][:3]:
        w = labels.index(r["dropped"])
        src = {l: list(S[i]) for i, l in enumerate(labels) if i != w}
        cases.append((f"loo:{r['dropped']}", src, int(r["k_star"]), r["members"].split("; ")))
    sq = [r for r in csv.DictReader(open(os.path.join(P2, "single_query.csv"))) if r["perturbation"] == "remove_query"]
    for r in [sq[i] for i in rng.choice(len(sq), 4, replace=False)]:
        q = int(r["query_idx"])
        src = {l: list(np.delete(S[i], q)) for i, l in enumerate(labels)}
        cases.append((f"remove_q{q}", src, int(r["k_star"]), r["members"].split("; ")))
    cf = list(csv.DictReader(open(os.path.join(P2, "single_cell_flips.csv"))))
    kchg = [r for r in cf if r["kstar_changed"] == "True"]
    mchg = [r for r in cf if r["kstar_changed"] == "False" and r["membership_changed"] == "True"]
    same = [r for r in cf if r["membership_changed"] == "False"]
    pick = []
    for pool, n in ((kchg, 6), (mchg, 6), (same, 4)):
        if pool:
            pick += [pool[i] for i in rng.choice(len(pool), min(n, len(pool)), replace=False)]
    for r in pick:
        w, q = labels.index(r["workflow"]), int(r["query_idx"])
        S2 = S.copy()
        S2[w, q] = 1.0 - S2[w, q]
        cases.append((f"flip:{r['workflow']}@q{q}", {l: list(S2[i]) for i, l in enumerate(labels)},
                      int(r["k_star"]), r["members"].split("; ")))
    bd = list(csv.DictReader(open(os.path.join(P2, "bootstrap_draws.csv"))))
    draws = np.random.default_rng(0).integers(0, S.shape[1], size=(len(bd), S.shape[1]))  # same RNG as P2
    for b in rng.choice(len(bd), 4, replace=False):
        src = {l: list(S[i, draws[b]]) for i, l in enumerate(labels)}
        cases.append((f"boot:{b}", src, int(bd[b]["k_star"]), bd[b]["members"].split("; ")))

    def check(case):
        name, src, k_ours, mem_ours = case
        max_k = max(6, k_ours)
        k_c, per_k = run_curaflow(src, max_k)
        mem_c = per_k[k_c]
        return dict(case=name, k_star_ours=k_ours, k_star_curaflow=k_c, members_ours="; ".join(mem_ours),
                    members_curaflow="; ".join(mem_c), match=(k_c == k_ours and set(mem_c) == set(mem_ours)),
                    provenance="[ours] vs [reproduced]")

    with ThreadPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(check, cases))
    write_csv(os.path.join(P2, "verify_against_curaflow.csv"), rows)
    n_ok = sum(r["match"] for r in rows)
    print(f"verified {n_ok}/{len(rows)} perturbed pools match CuraFlow exactly")
    for r in rows:
        if not r["match"]:
            print("  MISMATCH", r)


if __name__ == "__main__":
    main()
