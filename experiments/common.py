"""Shared helpers for the FlowBank robustness course project.

All project code lives under experiments/; all outputs go under results/.
Nothing here modifies the original pipeline files.

Provenance tags used in every results file:
    [original]    shipped by the FlowBank authors (read straight from the repo)
    [reproduced]  we re-ran the authors' code / protocol unchanged
    [ours]        a new experiment we designed
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys
from typing import Dict, List

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, "results")
EXP = os.path.join(REPO, "experiments")

# Shipped artifacts (read-only inputs)
POOL_SOURCES = os.path.join(REPO, "CuraFlow", "examples", "math_single_sources.json")
POOL_QUERIES = os.path.join(REPO, "CuraFlow", "examples", "math_single_queries.json")
POOL_COSTS = os.path.join(REPO, "CuraFlow", "examples", "math_single_costs.json")
CURAFLOW_REF_DIR = os.path.join(REPO, "CuraFlow", "examples", "math_single_output")
MATH_DATA_DIR = os.path.join(REPO, "data", "example", "math")
MATH_RUN_DIR = os.path.join(REPO, "experiments", "example", "math", "lr1e-03_emb16_cw0.1")
MATH_TEST_JSONL = os.path.join(REPO, "datasets", "math_test.jsonl")
MATH_VAL_JSONL = os.path.join(REPO, "datasets", "math_validate.jsonl")

TAU_PAPER = 0.96
WORKFLOW_NAMES = ["W1", "W2", "W3", "W4"]

# Consistent colours for every figure: dataviz reference palette, categorical slots 1-4
# in fixed order (validated: CVD adjacent dE >= 11.8; contrast WARN -> figures use direct labels).
COLORS = {
    "W1": "#257de0", "W2": "#f47230", "W3": "#00b894", "W4": "#f2a600",
    "base": "#191919", "secondary": "#666666", "muted": "#c2c2c2", "grid": "#e7e7e7",
    "highlight": "#257de0", "accent": "#f47230", "noise": "#c2c2c2",
}


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def write_csv(path: str, rows: List[dict], fieldnames: List[str] | None = None) -> None:
    ensure_dir(os.path.dirname(path))
    if not rows:
        raise ValueError(f"refusing to write empty CSV {path}")
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
        for r in rows[1:]:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_json(path: str, obj) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def load_pool():
    """31 x 119 MATH candidate pool (CuraFlow example). Returns (labels, S, queries)."""
    with open(POOL_SOURCES) as f:
        src = json.load(f)
    with open(POOL_QUERIES) as f:
        queries = json.load(f)
    labels = list(src.keys())
    S = np.array([src[l] for l in labels], dtype=np.float64)
    return labels, S, queries


def load_selector_npz(path: str = os.path.join(MATH_DATA_DIR, "selector_data.npz")):
    """Return a dict with per-query matrices (num_query x num_llms) + metadata."""
    z = np.load(path, allow_pickle=True)
    nq, L = int(z["num_query"]), int(z["num_llms"])
    out = {
        "nq": nq, "L": L,
        "E": z["effect"].reshape(nq, L).astype(float),
        "C": z["cost"].reshape(nq, L).astype(float),
        "RC": z["raw_cost"].reshape(nq, L).astype(float),
        "split": z["split"].reshape(nq, L)[:, 0].astype(str),
        "llm": z["llm"].reshape(nq, L)[0].astype(str),
        "query_text": z["query_text"].reshape(nq, L)[:, 0].astype(str),
        "query_emb": z["query_emb"], "task_emb": z["task_emb"],
    }
    return out


def load_problem_types():
    """problem text -> MATH 'type' for train (validate.jsonl) and test (test.jsonl)."""
    m = {}
    for p in (MATH_VAL_JSONL, MATH_TEST_JSONL):
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                m[r["problem"]] = r["type"]
    return m


def portfolio_mapping() -> Dict[str, str]:
    """W1..W4 -> pool label, derived by exact matching of the 119 train score vectors.

    Computed (not hard-coded) so the mapping itself is reproducible evidence.
    """
    labels, S, queries = load_pool()
    d = load_selector_npz()
    tr = d["split"] == "train"
    trq = list(d["query_text"][tr])
    idx = [queries.index(q) for q in trq]
    mapping = {}
    for j, w in enumerate(d["llm"]):
        v = d["E"][tr, j]
        exact = [labels[i] for i in range(len(labels)) if np.array_equal(S[i, idx], v)]
        if len(exact) != 1:
            raise RuntimeError(f"{w}: expected exactly one exact match, got {exact}")
        mapping[w] = exact[0]
    return mapping


def append_progress(phase: str, lines: List[str]) -> None:
    p = os.path.join(RESULTS, "PROGRESS.md")
    ensure_dir(RESULTS)
    new = not os.path.exists(p)
    with open(p, "a") as f:
        if new:
            f.write("# Progress log\n\n")
        f.write(f"## {phase}\n")
        for l in lines:
            f.write(f"- {l}\n")
        f.write("\n")


def add_qm_to_path():
    qm = os.path.join(REPO, "QueryMatching")
    for p in (os.path.join(qm, "model"), qm):
        if p not in sys.path:
            sys.path.insert(0, p)
