"""P0 — Recon (no API). Produces the evidence behind results/NOTES.md.

Outputs (results/p0/):
  portfolio_mapping.csv          W1..W4 -> CuraFlow pool label, train/test accuracy + cost   [original]
  shipped_split_summary.csv      which per-query scores/costs ship, per split                [original]
  query_types.csv                per-query MATH problem type for all 605 queries             [original]
  problem_type_counts.csv        counts per split x type                                     [original]
  shipped_checkpoint_selection.csv  stored result vs per-epoch test_result in training_log   [original]
  curaflow_reference_gains.csv   reference k-coverage curve with abs/rel marginal gains     [original]

Run:  python experiments/p0_recon.py
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CURAFLOW_REF_DIR, MATH_DATA_DIR, REPO, RESULTS, TAU_PAPER,  # noqa: E402
                    ensure_dir, load_pool, load_problem_types, load_selector_npz,
                    portfolio_mapping, write_csv)

OUT = ensure_dir(os.path.join(RESULTS, "p0"))

SHIPPED_RUNS = {
    "drop": "lr3e-04_emb32_cw0.0",
    "math": "lr1e-03_emb16_cw0.1",
    "amc": "lr1e-03_emb8_cw0.3",
    "mbpp": "lr3e-04_emb64_cw0.1",
}


def main():
    d = load_selector_npz()
    mapping = portfolio_mapping()
    with open(os.path.join(MATH_DATA_DIR, "workflow_descriptions.json")) as f:
        desc = json.load(f)
    tr, te = d["split"] == "train", d["split"] == "test"

    # 1. portfolio mapping
    labels, S, queries = load_pool()
    idx = [queries.index(q) for q in d["query_text"][tr]]
    rows = []
    for j, w in enumerate(d["llm"]):
        agree = sorted(((float(np.mean(S[i, idx] == d["E"][tr, j])), labels[i]) for i in range(len(labels))), reverse=True)
        rows.append({
            "workflow": w, "pool_label": mapping[w], "train_score_agreement": agree[0][0],
            "next_best_pool_label": agree[1][1], "next_best_agreement": round(agree[1][0], 4),
            "train_acc": round(d["E"][tr, j].mean(), 6), "test_acc": round(d["E"][te, j].mean(), 6),
            "train_mean_cost_usd": round(d["RC"][tr, j].mean(), 7),
            "test_mean_cost_usd": round(d["RC"][te, j].mean(), 7),
            "description_first_sentence": desc[w]["feature"].split(". ")[0],
            "provenance": "[original]",
        })
    write_csv(os.path.join(OUT, "portfolio_mapping.csv"), rows)

    # 2. what ships per split
    rows = []
    for name, m in (("train", tr), ("test", te)):
        rows.append({
            "split": name, "n_queries": int(m.sum()), "n_workflows": d["L"],
            "effect_values": ";".join(str(v) for v in np.unique(d["E"][m])),
            "effect_nan": int(np.isnan(d["E"][m]).sum()),
            "cost_nan": int(np.isnan(d["RC"][m]).sum()),
            "cost_zero": int((d["RC"][m] == 0).sum()),
            "cost_equals_raw_cost": bool(np.allclose(d["C"][m], d["RC"][m])),
            "oracle_acc": round(d["E"][m].max(1).mean(), 6),
            "provenance": "[original]",
        })
    write_csv(os.path.join(OUT, "shipped_split_summary.csv"), rows)

    # 3. problem types
    types = load_problem_types()
    rows, counts = [], {}
    for i, (q, s) in enumerate(zip(d["query_text"], d["split"])):
        t = types.get(q, "UNMATCHED")
        rows.append({"query_idx": i, "split": s, "type": t})
        counts[(s, t)] = counts.get((s, t), 0) + 1
    write_csv(os.path.join(OUT, "query_types.csv"), rows)
    write_csv(os.path.join(OUT, "problem_type_counts.csv"),
              [{"split": s, "type": t, "n": n, "provenance": "[original]"}
               for (s, t), n in sorted(counts.items())])

    # 4. shipped checkpoint selection: stored result vs per-epoch test_result
    rows = []
    for b, r in SHIPPED_RUNS.items():
        rd = os.path.join(REPO, "experiments", "example", b, r)
        stored = json.load(open(os.path.join(rd, "test_predictions.json")))
        pq = stored["per_query"]
        log = list(csv.DictReader(open(os.path.join(rd, "training_log.csv"))))
        tres = np.array([float(x["test_result"]) for x in log])
        has_val = any(float(x.get("val_result", 0) or 0) != 0 or float(x.get("val_accuracy", 0) or 0) != 0
                      for x in log)
        rows.append({
            "benchmark": b, "run": r, "epochs": len(log),
            "stored_result_predict": round(stored["summary"]["result_predict"], 4),
            "max_epoch_test_result": round(tres.max(), 4), "argmax_epoch": int(tres.argmax()),
            "final_epoch_test_result": round(tres[-1], 4),
            "mean_last50_test_result": round(tres[-50:].mean(), 4),
            "stored_equals_max_test": bool(abs(stored["summary"]["result_predict"] - tres.max()) < 5e-5),
            "val_split_present": has_val,
            "selector_test_acc_raw": round(float(np.mean([q["predicted_effect_raw"] for q in pq])), 6),
            "oracle_test_acc_raw": round(float(np.mean([max(q["all_effects_raw"]) for q in pq])), 6),
            "provenance": "[original]",
        })
    write_csv(os.path.join(OUT, "shipped_checkpoint_selection.csv"), rows)

    # 5. reference CuraFlow curve with marginal gains (abs and relative)
    ref = list(csv.DictReader(open(os.path.join(CURAFLOW_REF_DIR, "k_coverage.csv"))))
    meta = json.load(open(os.path.join(CURAFLOW_REF_DIR, "k_coverage_meta.json")))
    ceil = meta["pool_ceiling"]
    rows, prev = [], None
    for r in ref:
        c = float(r["oracle_per_query"])
        rows.append({
            "k": int(r["k"]), "coverage": c, "coverage_pct_of_ceiling": round(100 * c / ceil, 3),
            "abs_gain": "" if prev is None else round(c - prev, 6),
            "rel_gain_vs_prev": "" if prev is None else round((c - prev) / prev, 6),
            "meets_tau_0.96": c >= TAU_PAPER * ceil,
            "margin_vs_tau_0.96_pp": round(100 * (c - TAU_PAPER * ceil), 4),
            "best_combo": r["best_combo"], "pool_ceiling": ceil,
            "one_query_pp": round(100 / meta["n_queries"], 4),
            "provenance": "[original]",
        })
        prev = c
    write_csv(os.path.join(OUT, "curaflow_reference_gains.csv"), rows)

    labels, S, _ = load_pool()
    print("mapping:", mapping)
    print("pool:", S.shape, "ceiling", S.max(0).mean())
    print("wrote", OUT)


if __name__ == "__main__":
    main()
