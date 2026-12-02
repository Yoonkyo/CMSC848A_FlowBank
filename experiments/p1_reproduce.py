"""P1 — Reproduce (no API).

(a) Re-run the shipped selectors (inference path of inference.py) for all four
    benchmarks on CPU and compare with the stored test_predictions.json and with
    paper Table 1 (MATH 69.34). Per-query predictions are written to
    results/p1/inference/<b>/test_predictions.json (the shipped file is never touched).
(b) Re-run CuraFlow (CuraFlow/k_coverage_selection.py, unmodified) on the shipped
    31x119 MATH example into a fresh dir and compare with the reference CSV.

Output: results/p1_reproduction.csv (one row per compared quantity).
Run:    python experiments/p1_reproduce.py
"""
import csv
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CURAFLOW_REF_DIR, POOL_SOURCES, REPO, RESULTS, TAU_PAPER,  # noqa: E402
                    add_qm_to_path, ensure_dir, write_csv)

add_qm_to_path()
sys.path.insert(0, REPO)
import inference  # noqa: E402  (the authors' module; imported, not modified)
from model.multi_task_graph_selector import graph_selector_prediction  # noqa: E402

OUT = ensure_dir(os.path.join(RESULTS, "p1"))
# Paper Table 1, FlowBank row (arXiv 2606.11290 HTML v1): (accuracy %, cost in 1e-3 $ per query as
# reported). MATH 69.34 is also given in the project brief. Saved to results/p1/paper_table1.csv.
PAPER_TABLE1 = {"math": (69.34, 1.78), "amc": (67.94, 2.49), "mbpp": (84.26, 1.62), "drop": (83.49, 1.06)}
PAPER_SOURCE = "paper Table 1 (arXiv 2606.11290 HTML v1)"


class _NoWandb:
    def log(self, *a, **k):
        pass


def rerun_inference(bench):
    run_dir = inference._run_dir_for(bench)
    with open(os.path.join(run_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg = inference._localize_config(cfg, run_dir)
    out_dir = ensure_dir(os.path.join(OUT, "inference", bench))
    cfg["test_predictions_path"] = os.path.join(out_dir, "test_predictions.json")
    sel = graph_selector_prediction(
        selector_data_path=cfg["saved_selector_data_path"], llm_path=cfg["llm_description_path"],
        llm_embedding_path=cfg["llm_embedding_path"], config=cfg, wandb=_NoWandb(),
        eval_only=True, save_predictions=True)
    ours = json.load(open(cfg["test_predictions_path"]))
    shipped = json.load(open(os.path.join(run_dir, "test_predictions.json")))
    return sel, ours, shipped


def main():
    rows = []
    for b in ["math", "drop", "amc", "mbpp"]:
        sel, ours, shipped = rerun_inference(b)
        pq_o, pq_s = ours["per_query"], shipped["per_query"]
        acc_o = float(np.mean([q["predicted_effect_raw"] for q in pq_o]))
        acc_s = float(np.mean([q["predicted_effect_raw"] for q in pq_s]))
        agree = float(np.mean([a["predicted_workflow"] == c["predicted_workflow"] for a, c in zip(pq_o, pq_s)]))
        orc = float(np.mean([max(q["all_effects_raw"]) for q in pq_o]))
        cost_o = float(np.mean([q["predicted_raw_cost"] for q in pq_o]))
        rows += [
            dict(stage="stage3_inference", benchmark=b, quantity="result_predict (cost-weighted combined)",
                 ours=round(sel.result_predict, 6), reference=round(shipped["summary"]["result_predict"], 6),
                 reference_source="shipped test_predictions.json", abs_diff=abs(sel.result_predict - shipped["summary"]["result_predict"]),
                 match=abs(sel.result_predict - shipped["summary"]["result_predict"]) <= 1e-4, provenance="[reproduced]"),
            dict(stage="stage3_inference", benchmark=b, quantity="selector test accuracy (raw effect)",
                 ours=round(acc_o, 6), reference=round(acc_s, 6), reference_source="shipped test_predictions.json",
                 abs_diff=abs(acc_o - acc_s), match=abs(acc_o - acc_s) <= 1e-9, provenance="[reproduced]"),
            dict(stage="stage3_inference", benchmark=b, quantity="per-query predicted-workflow agreement",
                 ours=round(agree, 6), reference=1.0, reference_source="shipped test_predictions.json",
                 abs_diff=1.0 - agree, match=agree == 1.0, provenance="[reproduced]"),
            dict(stage="stage3_inference", benchmark=b, quantity="oracle test accuracy (raw effect)",
                 ours=round(orc, 6), reference="", reference_source="", abs_diff="", match="", provenance="[reproduced]"),
            dict(stage="stage3_inference", benchmark=b, quantity="selector mean raw cost per query (USD)",
                 ours=round(cost_o, 8), reference="", reference_source="", abs_diff="", match="", provenance="[reproduced]"),
        ]
        p_acc, p_cost = PAPER_TABLE1[b]
        rows.append(dict(stage="stage3_inference", benchmark=b, quantity="selector test accuracy (%) vs paper Table 1",
                         ours=round(100 * acc_o, 2), reference=p_acc, reference_source=PAPER_SOURCE,
                         abs_diff=round(abs(round(100 * acc_o, 2) - p_acc), 4),
                         match=abs(round(100 * acc_o, 2) - p_acc) < 1e-9, provenance="[reproduced]"))
        rows.append(dict(stage="stage3_inference", benchmark=b, quantity="selector mean cost (1e-3 $/query) vs paper Table 1",
                         ours=round(1000 * cost_o, 2), reference=p_cost, reference_source=PAPER_SOURCE,
                         abs_diff=round(abs(round(1000 * cost_o, 2) - p_cost), 4),
                         match=abs(round(1000 * cost_o, 2) - p_cost) < 1e-9, provenance="[reproduced]"))

    # (b) CuraFlow on the shipped example — fresh dir + --force-recompute (the script
    # otherwise silently reuses a cached k_coverage.csv in its output dir).
    cdir = os.path.join(OUT, "curaflow_math")
    if os.path.isdir(cdir):
        shutil.rmtree(cdir)
    cmd = [sys.executable, os.path.join(REPO, "CuraFlow", "k_coverage_selection.py"), "--dataset-name", "MATH",
           "--sources", POOL_SOURCES, "--output-dir", cdir, "--max-k", "6", "--force-recompute",
           "--saturation-ratio", str(TAU_PAPER)]
    log = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    log = log.replace(REPO + os.sep, "")       # repo-relative paths: no machine-specific prefix in results/
    open(os.path.join(cdir, "stdout.txt"), "w").write(log)
    ref = list(csv.DictReader(open(os.path.join(CURAFLOW_REF_DIR, "k_coverage.csv"))))
    new = list(csv.DictReader(open(os.path.join(cdir, "k_coverage.csv"))))
    for r_ref, r_new in zip(ref, new):
        for col in ["oracle_per_query", "avg_pair_corr_tiebreaker", "n_oracle_ties", "best_combo"]:
            rows.append(dict(stage="stage2_curaflow", benchmark="math", quantity=f"k={r_ref['k']} {col}",
                             ours=r_new[col], reference=r_ref[col], reference_source="CuraFlow/examples/math_single_output/k_coverage.csv",
                             abs_diff=(abs(float(r_new[col]) - float(r_ref[col])) if col != "best_combo" else ""),
                             match=r_new[col] == r_ref[col], provenance="[reproduced]"))
    meta_ref = json.load(open(os.path.join(CURAFLOW_REF_DIR, "k_coverage_meta.json")))
    meta_new = json.load(open(os.path.join(cdir, "k_coverage_meta.json")))
    rows.append(dict(stage="stage2_curaflow", benchmark="math", quantity="pool_ceiling",
                     ours=meta_new["pool_ceiling"], reference=meta_ref["pool_ceiling"],
                     reference_source="k_coverage_meta.json", abs_diff=abs(meta_new["pool_ceiling"] - meta_ref["pool_ceiling"]),
                     match=abs(meta_new["pool_ceiling"] - meta_ref["pool_ceiling"]) < 1e-12, provenance="[reproduced]"))
    ksat = [l for l in log.splitlines() if "k*=" in l][0].split("k*=")[1].strip()
    rows.append(dict(stage="stage2_curaflow", benchmark="math", quantity="saturation k* @ tau=0.96",
                     ours=int(ksat), reference=5, reference_source="reference CSV + Eq.5 (0.8319 >= 0.96*0.8655)",
                     abs_diff=abs(int(ksat) - 5), match=int(ksat) == 5, provenance="[reproduced]"))
    from common import portfolio_mapping
    shipped = sorted(portfolio_mapping().values(), key=lambda l: int(l.split("_")[1]) if "_" in l else 99)
    k4 = [r for r in new if r["k"] == "4"][0]["best_combo"].split("; ")
    rows.append(dict(stage="stage2_vs_stage3", benchmark="math", quantity="shipped GNN portfolio size vs CuraFlow k* @ tau=0.96",
                     ours=4, reference=int(ksat), reference_source="data/example/math/config.yaml llm_num vs CuraFlow",
                     abs_diff=abs(4 - int(ksat)), match=False, provenance="[original]"))
    rows.append(dict(stage="stage2_vs_stage3", benchmark="math",
                     quantity="shipped GNN portfolio == CuraFlow best k*-1 subset (paper Sec 4.1: Stage 2 passes k* and k*-1)",
                     ours="; ".join(shipped), reference="; ".join(k4), reference_source="our CuraFlow rerun, k=4 row",
                     abs_diff="", match=set(shipped) == set(k4) and int(ksat) - 1 == 4, provenance="[reproduced]"))

    write_csv(os.path.join(OUT, "paper_table1.csv"),
              [dict(benchmark=b, flowbank_acc_pct=a, flowbank_cost_1e3usd=c, source=PAPER_SOURCE, provenance="[original]")
               for b, (a, c) in PAPER_TABLE1.items()] +
              [dict(benchmark="math", flowbank_acc_pct=83.74, flowbank_cost_1e3usd="", source="paper Table 2 oracle (MATH)",
                    provenance="[original]")])
    write_csv(os.path.join(RESULTS, "p1_reproduction.csv"), rows)
    n_bad = sum(1 for r in rows if r["match"] is False)
    print(f"wrote results/p1_reproduction.csv: {len(rows)} rows, {n_bad} mismatches (match==False)")
    for r in rows:
        if r["match"] is False:
            print("  MISMATCH:", r["stage"], r["benchmark"], r["quantity"], r["ours"], "vs", r["reference"])


if __name__ == "__main__":
    main()
