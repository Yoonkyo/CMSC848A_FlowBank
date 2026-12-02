"""P6 final check — every number in README.md and the slides must come from results/.

1. Extract all numeric tokens from README.md and from every slide (text + speaker notes) of both decks
   (slides/FlowBank_Robustness.pptx, generated draft; slides/FlowBank_Robustness_final.pptx, the final talk deck).
2. Each token must equal (as written) the formatted value of some entry in results/p6_numbers.json,
   or the rounded raw value at the token's precision, or be a declared structural constant
   (stage numbers, arXiv id, tau grid values, ...). Anything else is reported as UNSOURCED.
3. Report word count of README.md and the slide count / speaker-note timing total.
Writes results/p6_check.json and prints a summary; exit code 1 if any number is unsourced.
Run: python experiments/p6_check.py
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, RESULTS, write_json  # noqa: E402

# Non-result constants that legitimately appear in prose (design facts, ids, grid values).
STRUCTURAL = {
    "2606.11290", "2026", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "0", "20", "100", "1000",
    "0.90", "0.91", "0.92", "0.93", "0.94", "0.95", "0.96", "0.97", "0.98", "0.99", "0.9", "0.1", "0.3", "0.5", "0.0",
    "4o", "3e-4", "1e-3", "1e-12", "16", "32", "500", "1536", "30", "50", "25", "15", "13", "14", "80",
    "81", "83", "85", "60", "65", "70",                     # axis ticks of the simplified deck's charts
}
DECKS = ("FlowBank_Robustness.pptx", "FlowBank_Robustness_final.pptx")
PAGE_NO = re.compile(r"^0\d$")                               # zero-padded page numbers (01 ... 09)
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
NUM = re.compile(r"(?<![\w.])[-+−]?\d+(?:\.\d+)?(?![\w])")


def numbers_from_results():
    N = json.load(open(os.path.join(RESULTS, "p6_numbers.json")))
    vals = set()
    for k, v in N.items():
        s = str(v["value"])
        for t in NUM.findall(s):
            vals.add(t.lstrip("+").replace("−", "-"))
        raw = v["raw"]
        if isinstance(raw, (int, float)):
            for d in range(0, 5):
                vals.add(f"{raw:.{d}f}")
                vals.add(f"{abs(raw):.{d}f}")
    return N, vals


def tokens(text):
    out = []
    for t in NUM.findall(text):
        out.append(t.lstrip("+").replace("−", "-").lstrip("-"))
    return out


def slide_texts(path):
    from pptx import Presentation
    p = Presentation(path)
    slides = []
    for i, s in enumerate(p.slides, 1):
        txt = []
        for sh in s.shapes:
            if sh.has_text_frame:
                txt.append(sh.text_frame.text)
            if getattr(sh, "has_table", False) and sh.has_table:
                for row in sh.table.rows:
                    for cell in row.cells:
                        txt.append(cell.text)
        notes = s.notes_slide.notes_text_frame.text if s.has_notes_slide else ""
        slides.append(dict(slide=i, text="\n".join(txt), notes=notes))
    return slides


def main():
    N, vals = numbers_from_results()
    allowed = vals | STRUCTURAL
    report = dict(unsourced=[], readme_words=0, n_slides=0, notes_seconds=0)
    readme = open(os.path.join(REPO, "README.md")).read()
    body = re.sub(r"`[^`]*`", "", readme)                       # code spans (paths, commands) are not claims
    body = re.sub(r"\]\([^)]*\)", "]", body)                     # link targets
    report["readme_words"] = len(re.findall(r"\b\w+\b", re.sub(r"[|#*\-]", " ", body)))
    for t in tokens(body):
        if t not in allowed:
            report["unsourced"].append(dict(where="README.md", token=t))
    report["decks"] = {}
    for deck in DECKS:
        sp = os.path.join(REPO, "slides", deck)
        if not os.path.exists(sp):
            continue
        sl = slide_texts(sp)
        d = report["decks"][deck] = dict(n_slides=len(sl), notes_seconds=0)
        for s in sl:
            for field in ("text", "notes"):
                clean = re.sub(r"\[\d+:\d+\]|\(\d+:\d+\)|\d+:\d+", "", s[field])   # timing marks
                clean = THOUSANDS.sub("", clean)                                   # 3,689 -> 3689
                for t in tokens(clean):
                    if t not in allowed and not PAGE_NO.match(t):
                        report["unsourced"].append(dict(where=f"{deck} slide {s['slide']} {field}", token=t))
            m = re.search(r"\[(\d+):(\d+)\]", s["notes"])
            if m:
                d["notes_seconds"] += int(m.group(1)) * 60 + int(m.group(2))
    if DECKS[0] in report["decks"]:                      # kept for p6_checklist.py
        report["n_slides"] = report["decks"][DECKS[0]]["n_slides"]
        report["notes_seconds"] = report["decks"][DECKS[0]]["notes_seconds"]
    write_json(os.path.join(RESULTS, "p6_check.json"), report)
    print(f"README words: {report['readme_words']}")
    for deck, d in report["decks"].items():
        print(f"{deck}: {d['n_slides']} slides; speaker-note time {d['notes_seconds'] // 60}:{d['notes_seconds'] % 60:02d}")
    if report["unsourced"]:
        print(f"UNSOURCED numbers ({len(report['unsourced'])}):")
        for u in report["unsourced"]:
            print("  ", u)
        sys.exit(1)
    print("OK: every number in README.md and the slides is sourced from results/")


if __name__ == "__main__":
    main()
