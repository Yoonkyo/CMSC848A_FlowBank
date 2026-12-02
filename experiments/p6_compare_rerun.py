"""P6 final check — compare a from-clean re-run (fresh clone, empty caches) with the committed results.

Usage: python experiments/p6_compare_rerun.py <clone_dir>
Compares every CSV / JSON / PNG under results/ (+ README.md and slide text/notes) between the main
repo and <clone_dir>. Hand-written documents and API-attempt records are skipped (they are copied,
not regenerated). Writes results/rerun_comparison.csv and prints a summary.
"""
import csv
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, RESULTS, write_csv  # noqa: E402

SKIP = {"NOTES.md", "BLOCKERS.md", "PROGRESS.md", "CHECKLIST.md", "api_spend.csv", "rerun_comparison.csv",
        "p6_check.json"}
SKIP_DIRS = {os.path.join("p4", "exec")}


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def cmp_csv(a, b):
    ra, rb = list(csv.reader(open(a))), list(csv.reader(open(b)))
    if len(ra) != len(rb) or (ra and ra[0] != rb[0]):
        return "DIFFERENT", f"shape/header differ ({len(ra)} vs {len(rb)} rows)", None
    n_diff, maxd = 0, 0.0
    for x, y in zip(ra, rb):
        for u, w in zip(x, y):
            if u != w:
                fu, fw = _num(u), _num(w)
                if fu is not None and fw is not None:
                    maxd = max(maxd, abs(fu - fw))
                n_diff += 1
    if n_diff == 0:
        return "IDENTICAL", "", 0.0
    return "DIFFERENT", f"{n_diff} cells differ", maxd


def _flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _flat(v, f"{p}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _flat(v, f"{p}[{i}]")
    else:
        yield p, o


def cmp_json(a, b):
    fa, fb = dict(_flat(json.load(open(a)))), dict(_flat(json.load(open(b))))
    if fa.keys() != fb.keys():
        return "DIFFERENT", "keys differ", None
    diffs = [k for k in fa if fa[k] != fb[k]]
    if not diffs:
        return "IDENTICAL", "", 0.0
    nums = [abs(fa[k] - fb[k]) for k in diffs if isinstance(fa[k], (int, float)) and isinstance(fb[k], (int, float))]
    return "DIFFERENT", f"{len(diffs)} values differ (e.g. {diffs[0]})", max(nums) if nums else None


def cmp_png(a, b):
    if hashlib.sha256(open(a, "rb").read()).digest() == hashlib.sha256(open(b, "rb").read()).digest():
        return "IDENTICAL", "", 0.0
    from PIL import Image
    ia, ib = np.asarray(Image.open(a).convert("RGB")), np.asarray(Image.open(b).convert("RGB"))
    if ia.shape != ib.shape:
        return "DIFFERENT", f"size {ia.shape} vs {ib.shape}", None
    frac = float((np.abs(ia.astype(int) - ib.astype(int)).sum(2) > 0).mean())
    return ("PIXEL-IDENTICAL" if frac == 0 else "DIFFERENT"), f"{100*frac:.3f}% pixels differ", frac


def slide_text(path):
    from pptx import Presentation
    out = []
    for s in Presentation(path).slides:
        for sh in s.shapes:
            if sh.has_text_frame:
                out.append(sh.text_frame.text)
            if getattr(sh, "has_table", False) and sh.has_table:
                out += [c.text for r in sh.table.rows for c in r.cells]
        out.append(s.notes_slide.notes_text_frame.text if s.has_notes_slide else "")
    return out


KEY_JSON = [("p2/summary.json", "k_star"), ("p2/summary.json", "margin_pp"),
            ("p2/summary.json", "cell_flips_frac_kstar_changed"), ("p2/summary.json", "cell_flips_frac_membership_changed"),
            ("p3/summary.json", "authors_protocol.test_acc_mean"), ("p3/summary.json", "authors_protocol.test_acc_std"),
            ("p3/summary.json", "no_selection_final_epoch.test_acc_mean"), ("p3/summary.json", "no_selection_final_epoch.test_acc_std"),
            ("p3/summary.json", "no_selection_final_epoch.pairwise_agreement_mean"),
            ("p3/summary.json", "val_protocol.test_acc_mean"), ("p3/summary.json", "val_protocol.test_acc_std"),
            ("p3/summary.json", "retrain_shipped_seed.test_acc_checkpoint_on_test"), ("p3/summary.json", "hp_selected_on_val")]
KEY_CSV = [("p4/sim_summary.csv", "condition", c, col) for c in
           ("noise_r1", "noise_r2", "noise_r3", "cost_down25", "degrade_uniform10", "degrade_numtheory50", "improve_precalc50",
            "desc_swap_w4", "desc_zero", "desc_random", "desc_permute")
           for col in ("delta_acc_mean_pp", "frac_moved_mean", "w2_share_cond")] + \
          [("p4/stage2_reexec_summary.csv", "setting", None, col) for col in ("frac_kstar_changed", "frac_membership_changed")]


def key_metrics(clone):
    """Headline metrics: committed run vs clean re-run (written before results are replaced)."""
    out = []

    def jget(path, dotted):
        o = json.load(open(path))
        for k in dotted.split("."):
            o = o[k]
        return o
    for f, k in KEY_JSON:
        a, b = jget(os.path.join(RESULTS, f), k), jget(os.path.join(clone, "results", f), k)
        d = abs(a - b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else ("" if a == b else "changed")
        out.append(dict(file=f, metric=k, committed_run=a, clean_rerun=b, abs_diff=d))
    for f, keycol, keyval, col in KEY_CSV:
        ra = list(csv.DictReader(open(os.path.join(RESULTS, f))))
        rb = {r[keycol]: r for r in csv.DictReader(open(os.path.join(clone, "results", f)))}
        for r in ra:
            if keyval is not None and r[keycol] != keyval:
                continue
            a, b = float(r[col]), float(rb[r[keycol]][col])
            out.append(dict(file=f, metric=f"{r[keycol]}:{col}", committed_run=a, clean_rerun=b, abs_diff=abs(a - b)))
    return out


def main():
    clone = os.path.abspath(sys.argv[1])
    write_csv(os.path.join(RESULTS, "rerun_key_metrics.csv"), key_metrics(clone))
    rows = []
    for root, _, files in os.walk(RESULTS):
        rel_dir = os.path.relpath(root, RESULTS)
        if any(rel_dir == d or rel_dir.startswith(d + os.sep) for d in SKIP_DIRS):
            continue
        for f in sorted(files):
            rel = os.path.normpath(os.path.join(rel_dir, f))
            if f in SKIP or not f.endswith((".csv", ".json", ".png")):
                continue
            a, b = os.path.join(RESULTS, rel), os.path.join(clone, "results", rel)
            if not os.path.exists(b):
                rows.append(dict(file=rel, status="MISSING IN RERUN", detail="", max_abs_diff=""))
                continue
            st, det, md = (cmp_csv if f.endswith(".csv") else cmp_json if f.endswith(".json") else cmp_png)(a, b)
            rows.append(dict(file=rel, status=st, detail=det, max_abs_diff="" if md is None else md))
    ra, rb = open(os.path.join(REPO, "README.md")).read(), open(os.path.join(clone, "README.md")).read()
    rows.append(dict(file="README.md", status="IDENTICAL" if ra == rb else "DIFFERENT", detail="", max_abs_diff=""))
    sa = slide_text(os.path.join(REPO, "slides", "FlowBank_Robustness.pptx"))
    sb = slide_text(os.path.join(clone, "slides", "FlowBank_Robustness.pptx"))
    rows.append(dict(file="slides text + notes", status="IDENTICAL" if sa == sb else "DIFFERENT",
                     detail="" if sa == sb else f"{sum(x != y for x, y in zip(sa, sb))} text frames differ", max_abs_diff=""))
    write_csv(os.path.join(RESULTS, "rerun_comparison.csv"), rows)
    from collections import Counter
    print(Counter(r["status"] for r in rows))
    for r in rows:
        if r["status"] not in ("IDENTICAL", "PIXEL-IDENTICAL"):
            print(" ", r)


if __name__ == "__main__":
    main()
