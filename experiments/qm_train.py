"""Stage-3 (QueryMatching) training harness — reuses the authors' training code unmodified.

What we change is only the *data* handed to it:
  * a validation split carved from the 119 train queries (20 %, stratified by MATH type,
    fixed seed) so that the authors' own `val_result`-based checkpoint selection is used
    instead of their no-val fallback, which selects the checkpoint on TEST
    (graph_nn.py: `select_metric = test_result` when no val split exists);
  * optionally, one workflow's per-query effect/cost vectors and/or its description
    embedding (P4).

Heavy artefacts (npz, checkpoints, full test_predictions.json, plots) go to
experiments/_cache/ (git-ignored); compact per-run metrics go to results/.

CLI (one training run; used by the phase scripts to run seeds in parallel):
  python experiments/qm_train.py --data-dir D --run-dir R --seed S [--override k=v ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EXP, MATH_DATA_DIR, MATH_RUN_DIR, load_problem_types, load_selector_npz  # noqa: E402

CACHE = os.path.join(EXP, "_cache")
VAL_FRAC = 0.2
VAL_SEED = 0

# Hyper-parameters of the shipped MATH selector (experiments/example/math/.../config.yaml).
SHIPPED_HP = dict(learning_rate=0.001, embedding_dim=16, cost_weight=0.1)


def val_split(seed: int = VAL_SEED, frac: float = VAL_FRAC) -> np.ndarray:
    """Per-query split labels with ~20 % of train moved to 'val' (stratified by MATH type)."""
    d = load_selector_npz()
    types = load_problem_types()
    split = d["split"].copy().astype("<U5")
    rng = np.random.default_rng(seed)
    tr = np.nonzero(split == "train")[0]
    by_type = {}
    for i in tr:
        by_type.setdefault(types[d["query_text"][i]], []).append(i)
    for t in sorted(by_type):
        idx = np.array(by_type[t])
        n_val = int(round(frac * len(idx)))
        split[rng.choice(idx, n_val, replace=False)] = "val"
    return split


def build_data_dir(out_dir, E=None, RC=None, split=None, descriptions=None, embeddings=None):
    """Write a selector-data dir in the shipped .npz layout (see scripts/make_slim_data.py).

    E, RC: (num_query, num_llms) effect / raw cost; defaults = shipped.
    split: per-query labels; descriptions: dict like workflow_descriptions.json;
    embeddings: (num_llms, dim) array like workflow_embeddings.pkl.
    """
    os.makedirs(out_dir, exist_ok=True)
    z = dict(np.load(os.path.join(MATH_DATA_DIR, "selector_data.npz"), allow_pickle=True))
    nq, L = int(z["num_query"]), int(z["num_llms"])
    if E is not None:
        z["effect"] = np.asarray(E, dtype=np.float64).reshape(-1)
    if RC is not None:
        z["raw_cost"] = np.asarray(RC, dtype=np.float64).reshape(-1)
        z["cost"] = z["raw_cost"].copy()          # shipped data has cost == raw_cost
    if split is not None:
        z["split"] = np.repeat(np.asarray(split), L)
    assert z["effect"].shape == (nq * L,) and z["split"].shape == (nq * L,)
    np.savez(os.path.join(out_dir, "selector_data.npz"), **z)
    if descriptions is None:
        descriptions = json.load(open(os.path.join(MATH_DATA_DIR, "workflow_descriptions.json")))
    json.dump(descriptions, open(os.path.join(out_dir, "workflow_descriptions.json"), "w"), indent=2)
    if embeddings is None:
        embeddings = pickle.load(open(os.path.join(MATH_DATA_DIR, "workflow_embeddings.pkl"), "rb"))
    pickle.dump(np.asarray(embeddings), open(os.path.join(out_dir, "workflow_embeddings.pkl"), "wb"))
    return out_dir


def _config(data_dir, run_dir, seed, overrides):
    cfg = yaml.safe_load(open(os.path.join(MATH_RUN_DIR, "config.yaml")))
    cfg.update(SHIPPED_HP)
    cfg.update(overrides or {})
    cfg.update(seed=int(seed), gnn_type="default", benchmark="math_ours",
               saved_selector_data_path=os.path.join(data_dir, "selector_data.npz"),
               llm_description_path=os.path.join(data_dir, "workflow_descriptions.json"),
               llm_embedding_path=os.path.join(data_dir, "workflow_embeddings.pkl"),
               model_path=os.path.join(run_dir, "best_model.pth"),
               train_log_path=os.path.join(run_dir, "training_log.csv"),
               test_predictions_path=os.path.join(run_dir, "test_predictions.json"))
    return cfg


def train_one(data_dir, run_dir, seed, overrides=None):
    """Train with the authors' code in this process and return the metrics dict.

    overrides["final_epoch_eval"]=True additionally keeps the weights after the LAST epoch
    (no checkpoint selection at all) and evaluates them on test. This is done with runtime
    hooks only — the per-epoch logging callback the trainer already calls (`wandb.log`) saves
    the model after the final epoch — so training itself and the authors' files are untouched.
    """
    from common import add_qm_to_path
    add_qm_to_path()
    import torch
    import graph_nn
    from model.multi_task_graph_selector import graph_selector_prediction

    overrides = dict(overrides or {})
    final_eval = bool(overrides.pop("final_epoch_eval", False))
    os.makedirs(run_dir, exist_ok=True)
    cfg = _config(data_dir, run_dir, seed, overrides)
    yaml.safe_dump(cfg, open(os.path.join(run_dir, "config.yaml"), "w"))
    holder = {}
    last_path = os.path.join(run_dir, "last_epoch_model.pth")

    class _NoWandb:
        n = 0

        def log(self, *a, **k):
            self.n += 1
            if final_eval and self.n == int(cfg["train_epoch"]):
                torch.save(holder["gp"].model.state_dict(), last_path)

    orig_init = graph_nn.GNN_prediction.__init__
    if final_eval:
        def _init(self, *a, **k):
            orig_init(self, *a, **k)
            holder["gp"] = self
        graph_nn.GNN_prediction.__init__ = _init
    try:
        sel = graph_selector_prediction(cfg["saved_selector_data_path"], cfg["llm_description_path"],
                                        cfg["llm_embedding_path"], cfg, _NoWandb())
    finally:
        graph_nn.GNN_prediction.__init__ = orig_init
    if final_eval:
        gp = sel.GNN_predict
        gp.model.load_state_dict(torch.load(last_path))
        gp.model.eval()
        keep = gp.config["test_predictions_path"]
        gp.config["test_predictions_path"] = os.path.join(run_dir, "test_predictions_final_epoch.json")
        gp.test(sel.data_for_test, last_path, save_predictions=True)
        gp.config["test_predictions_path"] = keep
    m = collect(run_dir)
    json.dump(m, open(os.path.join(run_dir, "metrics.json"), "w"), indent=2)
    return m


def collect(run_dir):
    """Metrics for one finished run (val-selected checkpoint)."""
    tp = json.load(open(os.path.join(run_dir, "test_predictions.json")))
    pq = tp["per_query"]
    log = list(csv.DictReader(open(os.path.join(run_dir, "training_log.csv"))))
    val = np.array([float(r["val_result"]) for r in log])
    tst = np.array([float(r["test_result"]) for r in log])
    best_ep = int(np.argmax(val))          # first max, = the authors' strict '>' rule
    pred = [int(q["predicted_workflow"]) for q in pq]
    L = len(pq[0]["all_effects_raw"])
    extra = {}
    fpath = os.path.join(run_dir, "test_predictions_final_epoch.json")
    if os.path.exists(fpath):
        fq = json.load(open(fpath))["per_query"]
        fpred = [int(q["predicted_workflow"]) for q in fq]
        extra = dict(final_test_acc=float(np.mean([q["predicted_effect_raw"] for q in fq])),
                     final_test_cost=float(np.mean([q["predicted_raw_cost"] for q in fq])),
                     final_assign_counts=[int(sum(p == j for p in fpred)) for j in range(L)], final_pred=fpred)
    return dict(**extra,
        test_acc=float(np.mean([q["predicted_effect_raw"] for q in pq])),
        test_cost=float(np.mean([q["predicted_raw_cost"] for q in pq])),
        test_combined=float(tp["summary"]["result_predict"]),
        oracle_acc=float(np.mean([max(q["all_effects_raw"]) for q in pq])),
        best_epoch_by_val=best_ep, val_result_at_best=float(val[best_ep]),
        test_combined_at_val_best_epoch=float(tst[best_ep]),
        test_combined_max_over_epochs=float(tst.max()), test_combined_final_epoch=float(tst[-1]),
        assign_counts=[int(sum(p == j for p in pred)) for j in range(L)],
        pred=pred,
    )


def run_many(jobs, parallel=3, threads=1):
    """jobs: list of (data_dir, run_dir, seed, overrides). Runs in subprocesses; skips finished runs."""
    def _one(job):
        data_dir, run_dir, seed, overrides = job
        mpath = os.path.join(run_dir, "metrics.json")
        if os.path.exists(mpath):
            return json.load(open(mpath))
        os.makedirs(run_dir, exist_ok=True)
        lock = os.path.join(run_dir, ".lock")
        try:                                   # another process is training this exact run -> wait for it
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            import time
            t0 = time.time()
            while not os.path.exists(mpath):
                if not os.path.exists(lock) and not os.path.exists(mpath):
                    return _one(job)          # holder failed/finished without metrics -> retry ourselves
                if time.time() - t0 > 7200:
                    raise RuntimeError(f"waited >2h on lock {lock}")
                time.sleep(15)
            return json.load(open(mpath))
        cmd = [sys.executable, os.path.abspath(__file__), "--data-dir", data_dir, "--run-dir", run_dir,
               "--seed", str(seed)]
        if overrides:
            cmd += ["--override"] + [f"{k}={v}" for k, v in overrides.items()]
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
        os.makedirs(run_dir, exist_ok=True)
        try:
            with open(os.path.join(run_dir, "stdout.txt"), "w") as f:
                subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT, env=env)
        finally:
            os.remove(lock)
        return json.load(open(mpath))

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        return list(ex.map(_one, jobs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--override", nargs="*", default=[])
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    ov = {}
    for kv in a.override:
        k, v = kv.split("=", 1)
        ov[k] = yaml.safe_load(v)
        if isinstance(ov[k], str):
            try:
                ov[k] = float(ov[k])
            except ValueError:
                pass
    train_one(a.data_dir, a.run_dir, a.seed, ov)


if __name__ == "__main__":
    main()
