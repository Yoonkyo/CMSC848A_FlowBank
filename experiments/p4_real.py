"""P4 analysis of REAL re-executions (needs results/p4/exec/*.jsonl from p4_run_workflow.py, i.e. API
credit; see results/BLOCKERS.md B6). Runs nothing on the API itself.

Variants (W2 = Flow_21 reconstruction, experiments/workflows/):
  w2_base r1 (R0), w2_base r2 (R0', execution noise floor), w2_no_programmer r1 (a),
  w2_ensemble1 r1 (b), w2_prompt_swap r1 (c)
Measures: reconstruction gap (R0 vs shipped W2), execution noise (R0 vs R0'), per-query Δe of each
edit vs R0, Stage 2 with Flow_21 replaced, Stage 3 retrained (5 seeds, P3 protocol), paired vs R0;
description control (code edited + description unchanged vs edited; description-only edit)
if results/p4/desc_embeddings.npz exists.
Outputs: results/p4/real_*.csv
Run: python experiments/p4_real.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, write_csv  # noqa: E402
from p4_variants import W2, base_vectors, compare, stage2, stage3, test_types  # noqa: E402

EXEC = os.path.join(RESULTS, "p4", "exec")
OUT = os.path.join(RESULTS, "p4")
RUNS = [("R0", "w2_base", "r1"), ("R0prime", "w2_base", "r2"), ("a_no_programmer", "w2_no_programmer", "r1"),
        ("b_ensemble1", "w2_ensemble1", "r1"), ("c_prompt_swap", "w2_prompt_swap", "r1")]
PROV = "[ours]"


def load_exec(variant, run):
    path = os.path.join(EXEC, f"{variant}__{run}.jsonl")
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path)]
    by = {r["query_idx"]: r for r in rows}
    if len(by) != 605:
        print(f"{path}: {len(by)}/605 queries — incomplete, skipping")
        return None
    e = np.array([by[i]["score"] for i in range(605)], dtype=float)
    c = np.array([by[i]["wf_cost"] for i in range(605)], dtype=float)
    rule = np.array([by[i]["rule_score"] for i in range(605)], dtype=float)
    err = np.array([by[i]["error"] for i in range(605)], dtype=bool)
    return dict(E=e, C=c, rule=rule, err=err)


def main():
    d, emb0 = base_vectors()
    tr, te = d["split"] == "train", d["split"] == "test"
    ex = {k: load_exec(v, r) for k, v, r in RUNS}
    if ex["R0"] is None:
        raise SystemExit("no complete R0 execution found — run experiments/p4_run_all.sh first (needs API credit)")
    shipped = d["E"][:, W2]
    vec_rows, s2_rows = [], []
    for k, x in ex.items():
        if x is None:
            continue
        vec_rows.append(dict(variant=k, train_acc=x["E"][tr].mean(), test_acc=x["E"][te].mean(),
                             test_acc_rule_only=x["rule"][te].mean(), mean_cost=x["C"].mean(), error_rate=x["err"].mean(),
                             agree_with_shipped_W2=float(np.mean(x["E"] == shipped)),
                             agree_with_R0=float(np.mean(x["E"] == ex["R0"]["E"])),
                             n_up_vs_R0=int(((x["E"] - ex["R0"]["E"]) > 0).sum()), n_down_vs_R0=int(((x["E"] - ex["R0"]["E"]) < 0).sum()),
                             provenance=PROV))
        s2_rows.append(dict(variant=k, **stage2(x["E"][tr]), provenance=PROV))
    write_csv(os.path.join(OUT, "real_vectors.csv"), vec_rows)
    write_csv(os.path.join(OUT, "real_stage2.csv"), s2_rows)

    tt = test_types()
    runs = {k: stage3(f"real_{k}", E_w2=x["E"], C_w2=x["C"]) for k, x in ex.items() if x is not None}
    desc_path = os.path.join(OUT, "desc_embeddings.npz")
    if os.path.exists(desc_path):
        z = np.load(desc_path)
        names = list(z["names"])
        for k, v in (("a_no_programmer", "w2_no_programmer"), ("b_ensemble1", "w2_ensemble1"), ("c_prompt_swap", "w2_prompt_swap")):
            if ex.get(k) is None:
                continue
            emb = emb0.copy()
            emb[W2] = z["vecs"][names.index(v)]
            runs[f"{k}+desc"] = stage3(f"real_{k}_desc", E_w2=ex[k]["E"], C_w2=ex[k]["C"], emb=emb)
            runs[f"R0+desc_{k}_only"] = stage3(f"real_R0_desc_{k}", E_w2=ex["R0"]["E"], C_w2=ex["R0"]["C"], emb=emb)
    rows = []
    for k, r in runs.items():
        if k == "R0":
            continue
        for c in compare(runs["R0"], r, tt):
            rows.append(dict(condition=k, vs="R0", **{kk: vv for kk, vv in c.items() if kk not in ("transitions", "per_type")},
                             transitions=json.dumps(c["transitions"]), provenance=PROV))
    write_csv(os.path.join(OUT, "real_stage3_vs_R0.csv"), rows)
    print("wrote results/p4/real_*.csv")


if __name__ == "__main__":
    main()
