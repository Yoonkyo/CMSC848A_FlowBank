"""P6 — build slides/FlowBank_Robustness.pptx with python-pptx (+ PDF via LibreOffice if available).

Every number on a slide is pulled from results/p6_numbers.json (built by p6_numbers.py) through
`v(key)`; figures come from results/figures/. Speaker notes start with a [m:ss] timing mark.
Run: python experiments/p6_make_slides.py
"""
import json
import os
import shutil
import subprocess
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, RESULTS  # noqa: E402

N = json.load(open(os.path.join(RESULTS, "p6_numbers.json")))
FIG = os.path.join(RESULTS, "figures")
OUT_DIR = os.path.join(REPO, "slides")
OUT = os.path.join(OUT_DIR, "FlowBank_Robustness.pptx")

NAVY = RGBColor(0x14, 0x21, 0x3D)
INK = RGBColor(0x19, 0x19, 0x19)
MUTED = RGBColor(0x66, 0x66, 0x66)
BLUE = RGBColor(0x25, 0x7D, 0xE0)
ORANGE = RGBColor(0xF4, 0x72, 0x30)
TINT = RGBColor(0xF1, 0xF4, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5


def v(key):
    if key not in N:
        raise KeyError(f"number '{key}' missing from results/p6_numbers.json")
    return N[key]["value"]


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
SLIDE_NO = [0]


def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None):
    """runs: str or list of paragraphs; a paragraph is str or list of (text, {opts})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        segs = para if isinstance(para, list) else [(para, {})]
        for seg, opt in segs:
            r = p.add_run()
            r.text = seg
            f = r.font
            f.name = opt.get("font", font)
            f.size = Pt(opt.get("size", size))
            f.bold = opt.get("bold", bold)
            f.italic = opt.get("italic", False)
            f.color.rgb = opt.get("color", color)
        if isinstance(para, list) and para and para[0][1].get("space_after"):
            p.space_after = Pt(para[0][1]["space_after"])
    return tb


def box(slide, x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.5)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    if name:
        s.name = name
    return s


def arrow(slide, x1, y1, x2, y2, color=MUTED):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(2)
    ln = c.line._get_or_add_ln()
    from pptx.oxml.ns import qn
    from lxml import etree
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    return c


def picture(slide, path, x, y, w=None, h=None):
    from PIL import Image
    im = Image.open(path)
    ar = im.width / im.height
    if w and h:
        if w / h > ar:
            w2, h2 = h * ar, h
        else:
            w2, h2 = w, w / ar
        x += (w - w2) / 2
        w, h = w2, h2
    elif w:
        h = w / ar
    else:
        w = h * ar
    return slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))


def new_slide(title=None, tag=None, notes="", dark=False):
    s = prs.slides.add_slide(BLANK)
    SLIDE_NO[0] += 1
    if dark:
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = NAVY
    if title:
        text(s, 0.6, 0.35, 12.1, 1.25, title, size=32, font=HEAD, bold=True, color=WHITE if dark else INK,
             anchor=MSO_ANCHOR.MIDDLE, name="Title")
    if tag:
        text(s, 0.6, 7.0, 10.5, 0.35, tag, size=11, color=MUTED, name="Provenance")
    if not dark:
        text(s, 12.1, 7.0, 0.8, 0.35, str(SLIDE_NO[0]), size=11, color=MUTED, align=PP_ALIGN.RIGHT, name="SlideNumber")
    s.notes_slide.notes_text_frame.text = notes
    return s


def stat(slide, x, y, w, big, label, color=BLUE, big_size=40):
    text(slide, x, y, w, 0.85, big, size=big_size, font=HEAD, bold=True, color=color)
    text(slide, x, y + 0.85, w, 0.9, label, size=15, color=INK)


# ----------------------------------------------------------------------------------------- 1
def s1():
    s = new_slide(dark=True, notes=(
        "[0:30] Title. FlowBank precomputes a bank of agentic workflows, curates a small portfolio, and "
        "learns to route each query to one of them. We asked how stable those two selection decisions "
        "are when the bank changes a little. Short answer: on MATH, ties and evaluation noise decide which "
        "workflows are kept, and the router helps, but less than reported."))
    text(s, 0.8, 1.6, 11.7, 1.9, "Small changes, different bank: how robust are FlowBank's selection decisions?",
         size=40, font=HEAD, bold=True, color=WHITE)
    text(s, 0.8, 3.75, 11.7, 1.3,
         [[("On MATH, which workflows FlowBank keeps is not identifiable from one execution — ties and evaluation "
            "noise decide; its router helps, but less than reported.", {"color": ORANGE})]], size=22)
    text(s, 0.8, 5.6, 11.7, 0.5, "Yoonkyo Jung · Heechan Yoon · Kien Vinh Ngo", size=18, color=WHITE)
    text(s, 0.8, 6.1, 11.7, 0.5, "Course project · re-examining FlowBank (arXiv 2606.11290)", size=14,
         color=RGBColor(0xC8, 0xD0, 0xDC))


# ----------------------------------------------------------------------------------------- 2
def s2():
    s = new_slide("FlowBank builds a bank offline, then makes two selection decisions", tag="Pipeline as in the paper and the released code",
                  notes=("[1:15] FlowBank has three stages. DiverseFlow searches for many candidate workflows; on MATH "
                         f"the released pool has {v('pool_n_wf')} candidates scored on {v('pool_n_q')} training queries. "
                         "CuraFlow then makes decision A: it enumerates all subsets and keeps the smallest size k whose "
                         "oracle coverage reaches tau times the full pool's coverage, breaking ties by low pairwise "
                         "correlation. QueryMatching makes decision B: a two-layer graph neural network over a "
                         "query-workflow graph scores every edge and routes each query to the argmax workflow. Note the "
                         "workflow node feature is an embedding of a written description, not the code. Our project "
                         "stress-tests decisions A and B."))
    ys, hb = 2.2, 1.55
    xs = [0.6, 4.75, 8.9]
    names = ["DiverseFlow", "CuraFlow", "QueryMatching"]
    subs = [f"search → {v('pool_n_wf')} candidate workflows,\nscored on {v('pool_n_q')} train queries",
            "keep smallest k with coverage\n≥ τ · full-pool coverage (τ = 0.96)",
            "2-layer GNN on query–workflow graph\n→ one workflow per query"]
    for i, (x, nm, sb) in enumerate(zip(xs, names, subs)):
        b = box(s, x, ys, 3.85, hb, fill=TINT, name=f"Stage{i+1}")
        text(s, x + 0.2, ys + 0.12, 3.5, 0.5, f"Stage {i+1} · {nm}", size=20, font=HEAD, bold=True)
        text(s, x + 0.2, ys + 0.62, 3.5, 0.9, sb, size=15, color=INK)
        if i < 2:
            arrow(s, x + 3.85, ys + hb / 2, xs[i + 1], ys + hb / 2)
    for x, lab, q in ((4.75, "Decision A", "Which workflows go into the portfolio?\n(size k* and members)"),
                      (8.9, "Decision B", "Which workflow answers this query?\n(per-query routing)")):
        box(s, x, 4.3, 3.85, 1.55, fill=WHITE, line=ORANGE)
        text(s, x + 0.2, 4.4, 3.5, 0.45, lab, size=18, font=HEAD, bold=True, color=ORANGE)
        text(s, x + 0.2, 4.85, 3.5, 0.95, q, size=15)
        arrow(s, x + 1.9, ys + hb, x + 1.9, 4.3, color=ORANGE)
    text(s, 0.6, 4.4, 3.85, 1.4, [[("offline, once", {"bold": True, "size": 15, "color": MUTED})],
                                  [("workflow node feature = embedding of a written description of the workflow, not its code",
                                    {"size": 14, "color": MUTED})]], size=14)
    text(s, 0.6, 6.15, 12.1, 0.6, "Stage-2 coverage is an oracle quantity on train queries; Stage-3 accuracy is what a deployed router achieves on test.",
         size=15, color=MUTED)


# ----------------------------------------------------------------------------------------- 3
def s3():
    s = new_slide("We reproduced the released accuracies exactly — with two caveats",
                  tag="[original] shipped artifacts · [reproduced] our re-runs · results/p1_reproduction.csv, results/p0/",
                  notes=("[1:00] First we checked the released artifacts on CPU. All four shipped routers reproduce the "
                         f"accuracies of paper Table 1 to two decimals, including MATH {v('paper_acc_math')}; only the MBPP cost "
                         f"differs slightly, {v('repro_cost_mbpp')} versus {v('paper_cost_mbpp')}. Our CuraFlow re-run "
                         f"matches the reference output in {v('repro_curaflow_n_match')} of {v('repro_curaflow_n')} values. "
                         "Two caveats matter for everything after. One: CuraFlow at tau 0.96 picks k-star equal to "
                         f"{v('k_star')}, but the shipped MATH router uses the k equals 4 portfolio; the paper passes both k-star "
                         "and k-star minus one to Stage 3. Two: the released training code selects the checkpoint on the "
                         f"test set when no validation split exists, and all {v('ship_n_test_selected')} shipped checkpoints "
                         f"equal the best test epoch; for MATH that is epoch {v('ship_math_argmax_epoch')}. Retraining with the "
                         f"shipped seed on our CPU gives {v('retrain1881_acc')} exactly, so the pipeline itself reproduces."))
    stat(s, 0.7, 1.9, 3.8, f"{v('repro_n_match_acc')} / 4", f"shipped routers' accuracy = paper Table 1\n(MATH {v('repro_acc_math')}; oracle {v('oracle_test_math')} = Table 2)")
    stat(s, 4.75, 1.9, 3.8, f"{v('repro_curaflow_n_match')} / {v('repro_curaflow_n')}", "CuraFlow reference values\nreproduced exactly")
    stat(s, 8.8, 1.9, 3.8, f"{v('retrain1881_acc')}", "retraining the router with its\nshipped seed (exact)")
    box(s, 0.6, 4.25, 5.9, 1.9, fill=TINT)
    text(s, 0.85, 4.4, 5.5, 1.7, [[("Caveat 1 · portfolio size", {"bold": True, "size": 18, "font": HEAD, "color": ORANGE})],
                                  [(f"CuraFlow at τ = 0.96 picks k* = {v('k_star')}; the shipped MATH router uses k = 4 "
                                    f"(= k* − 1: {v('map_W1')}, {v('map_W2')}, {v('map_W3')}, {v('map_W4')}).", {"size": 16})]], size=16)
    box(s, 6.85, 4.25, 5.9, 1.9, fill=TINT)
    text(s, 7.1, 4.4, 5.5, 1.7, [[("Caveat 2 · test-set checkpoint", {"bold": True, "size": 18, "font": HEAD, "color": ORANGE})],
                                 [(f"With no validation split the code keeps the best TEST epoch; {v('ship_n_test_selected')}/4 shipped "
                                   f"checkpoints equal the max test epoch (MATH: epoch {v('ship_math_argmax_epoch')}).", {"size": 16})]], size=16)


# ----------------------------------------------------------------------------------------- 4
def s4():
    s = new_slide("Our question: can one query decide which workflows FlowBank keeps?",
                  tag="curve [reproduced] from the released 31×119 MATH pool; annotation [ours] · results/p2/baseline_curve.csv",
                  notes=("[0:45] Here is the coverage curve CuraFlow uses. At tau 0.96 the cut-off is "
                         f"{v('cutoff')} percent and k equals {v('k_star')} clears it by only {v('margin_pp')} points. With "
                         f"{v('pool_n_q')} queries, a single query is worth {v('one_query_pp')} points, eight times the margin. "
                         "So our hypothesis: the size and membership of the portfolio may hinge on a single query. "
                         "The question for Stage 3: do small bank changes move the router's per-query choices and accuracy, "
                         "and can we explain the moves?"))
    picture(s, os.path.join(FIG, "p2_coverage_curve.png"), 0.6, 1.75, w=8.4, h=5.0)
    box(s, 9.3, 2.0, 3.45, 4.5, fill=TINT)
    text(s, 9.5, 2.15, 3.1, 4.3, [[(f"{v('margin_pp')} pp", {"size": 40, "bold": True, "font": HEAD, "color": ORANGE})],
                                  [("margin of k* over the τ cut-off", {"size": 15})],
                                  [(" ", {"size": 10})],
                                  [(f"{v('one_query_pp')} pp", {"size": 40, "bold": True, "font": HEAD, "color": BLUE})],
                                  [("= one of 119 train queries", {"size": 15})],
                                  [(" ", {"size": 10})],
                                  [("Hypothesis: k* and membership hinge on a single query.", {"size": 15, "bold": True})]], size=15)


# ----------------------------------------------------------------------------------------- 5
def s5():
    s = new_slide("What we changed — every change compared against a noise floor",
                  tag="all perturbations [ours]; real workflow re-execution blocked (API key without credit) → simulated edits",
                  notes=("[1:00] We perturbed the bank in six ways. Stage 2: sweep tau; drop each candidate; remove each "
                         f"query; flip every single score cell, {v('flip_n')} of them; and bootstrap the queries {v('boot_B')} times. "
                         "For the noise floor we needed re-execution noise; our API key had no credit, so we measured it from "
                         "the authors' own three-run labels on AMC: two runs of a fixed workflow disagree on "
                         f"{v('exec_noise_amc_fixed_pct')} percent of queries. Stage 3: we retrained the router over ten seeds "
                         "under three checkpoint rules, and pushed controlled single-point edits of one portfolio workflow, "
                         "W2, through Stages 2 and 3, plus description swaps; these edits are simulated changes to W2's scores. "
                         "The real code edits are written and tested with a mock client but could not be executed."))
    cards = [("τ sweep", "0.90 – 0.99", "Stage 2"), ("drop one candidate", f"{v('pool_n_wf')} leave-one-out runs", "Stage 2"),
             ("one query / one score", f"{v('pool_n_q')} removals · {v('flip_n')} single flips", "Stage 2"),
             ("bootstrap queries", f"{v('boot_B')} resamples", "Stage 2"),
             ("re-execution noise", f"{v('exec_noise_amc_fixed_pct')}% per cell, from shipped AMC 3-run labels (simulated re-runs)", "Stage 2 + 3"),
             ("single-point edits of W2", "cost, random / type-targeted Δe, description swaps (simulated)", "Stage 2 + 3")]
    for i, (t, d, st) in enumerate(cards):
        r, c = divmod(i, 3)
        x, y = 0.6 + c * 4.15, 1.9 + r * 2.45
        box(s, x, y, 3.9, 2.15, fill=TINT)
        text(s, x + 0.2, y + 0.15, 3.5, 0.35, st, size=13, color=ORANGE if "3" in st else BLUE, bold=True)
        text(s, x + 0.2, y + 0.5, 3.5, 0.55, t, size=20, font=HEAD, bold=True)
        text(s, x + 0.2, y + 1.1, 3.5, 0.95, d, size=15, color=INK)


# ----------------------------------------------------------------------------------------- 6
def s6():
    s = new_slide(f"One flipped score changes k* in {v('flip_kstar_pct')}% and the members in {v('flip_member_pct')}% of cases",
                  tag="[ours] all 31×119 single-score flips, exact CuraFlow re-selection · results/p2/single_cell_flips.csv, results/p5/stage2_mechanisms.csv",
                  notes=("[1:15] Each cell is one workflow's score on one query, flipped and re-curated. Blue: k-star changes; "
                         f"that happens for {v('flip_kstar_n')} of {v('flip_n')} flips, and {v('mech_kstar_on_unsolved_pct')} percent of them sit on "
                         f"the {v('n_unsolved')} queries no workflow solves: one new solve lifts the ceiling, the cut-off moves up, "
                         "and k equals 5 no longer clears it. Orange: same size but different members; "
                         f"{v('mech_member_tie_pct')} percent of those swap in another of the {v('ties_k5')} subsets that tie exactly at k "
                         f"equals 5, whose tie-break correlations span only {v('tie5_corr_best')} to {v('tie5_corr_max')}. "
                         "Removing a whole query never changed k-star, because coverage and cut-off drop together, but it changed "
                         f"the members in {v('rmq_member_changed')} of {v('pool_n_q')} cases. So the hypothesis holds for membership "
                         "and for score flips, not for k-star under query removal."))
    picture(s, os.path.join(FIG, "p2_cell_flips.png"), 0.6, 1.7, w=8.9, h=5.2)
    box(s, 9.75, 1.9, 3.0, 4.8, fill=TINT)
    text(s, 9.9, 2.0, 2.75, 4.6, [[(f"{v('mech_kstar_on_unsolved_pct')}%", {"size": 34, "bold": True, "font": HEAD, "color": BLUE})],
                                  [(f"of k* changes: a query no workflow solved becomes solved (ceiling ↑)", {"size": 14})],
                                  [(" ", {"size": 8})],
                                  [(f"{v('mech_member_tie_pct')}%", {"size": 34, "bold": True, "font": HEAD, "color": ORANGE})],
                                  [(f"of same-k* member changes swap in another of {v('ties_k5')} exactly tied subsets", {"size": 14})],
                                  [(" ", {"size": 8})],
                                  [(f"{v('rmq_kstar_changed')} / {v('pool_n_q')}", {"size": 34, "bold": True, "font": HEAD, "color": INK})],
                                  [(f"query removals change k* (members: {v('rmq_member_changed')} / {v('pool_n_q')})", {"size": 14})]], size=14)


# ----------------------------------------------------------------------------------------- 7
def s7():
    s = new_slide(f"Simulated re-runs of the pool at measured noise change its members in {v('mc_homog_member_pct')}% of draws",
                  tag="rates: [original] AMC/MBPP 3-run labels, [ours] analysis · re-execution: [ours, simulated] · results/p4/exec_noise_rates.csv, stage2_reexec_summary.csv",
                  notes=("[1:00] How big is evaluation noise? The released AMC and MBPP labels average three executions, so we "
                         f"can read off run-to-run disagreement: on AMC {v('exec_noise_amc_fixed_min_pct')} to {v('exec_noise_amc_fixed_max_pct')} "
                         f"percent of queries for fixed workflows, {v('exec_noise_sf_min_pct')} to {v('exec_noise_sf_max_pct')} percent for "
                         "ScoreFlow generators; MBPP's fixed workflow is lower, so we also ran one percent, which still changes the "
                         f"members in {v('mc_homog001_member_pct')} percent of draws. A simulated re-execution of the 31-workflow MATH pool "
                         "at the AMC rate flips about "
                         f"{v('mc_homog_cells')} cells, and CuraFlow then picks a different k-star in {v('mc_homog_kstar_pct')} percent and "
                         f"different members in {v('mc_homog_member_pct')} percent of {v('mc_homog_n')} simulated re-runs; concentrating the noise "
                         f"on contested queries still gives {v('mc_diff_kstar_pct')} and {v('mc_diff_member_pct')} percent. "
                         f"Re-executing only W2 changes members in {v('mc_w2only_member_pct')} percent. So decision A is not identifiable "
                         "from one execution of 119 queries."))
    picture(s, os.path.join(FIG, "p4_exec_noise.png"), 0.6, 1.75, w=12.1, h=5.15)


# ----------------------------------------------------------------------------------------- 8
def s8():
    s = new_slide(f"Without picking the checkpoint on test the router scores {v('no_selection_acc_mean')} ± {v('no_selection_acc_std')}, "
                  f"not {v('paper_acc_math')}",
                  tag="checkpoint on test [reproduced]; no selection and on val [ours]; 10 seeds each · results/p3/agreement.csv, runs.csv, baselines.csv",
                  notes=("[1:00] Stage 3 on the shipped k equals 4 portfolio, ten seeds per protocol. The authors' code picks the "
                         f"checkpoint with test labels: {v('authors_protocol_acc_mean')} plus or minus {v('authors_protocol_acc_std')}; only the "
                         f"shipped seed, the star, reaches {v('retrain1881_acc')}. With no selection at all, keeping the last epoch, the router "
                         f"scores {v('no_selection_acc_mean')}, still {v('nosel_gain')} points above the best single workflow chosen on "
                         f"train, at {v('best_single_acc')}, but far from the oracle at {v('oracle_test_math')}; it uses the shipped "
                         "hyper-parameters. Picking checkpoints on "
                         f"{v('p3_n_val')} validation queries is worse: in {v('val_collapse_n')} of {v('val_n_seeds')} seeds one workflow gets at least eighty percent of queries. "
                         f"On the right, the routing mix per seed: seeds agree on {v('no_selection_agree')} of per-query routes. That is our "
                         "Stage-3 noise floor."))
    picture(s, os.path.join(FIG, "p3_noise_floor.png"), 0.6, 1.75, w=12.1, h=5.15)


# ----------------------------------------------------------------------------------------- 9
def s9():
    s = new_slide("Simulated score edits move accuracy beyond noise; of the description edits only a collision does",
                  tag="[ours, simulated] edits of W2's released per-query scores, 5 paired seeds, no-selection protocol (last epoch) · results/p4/sim_summary.csv",
                  notes=("[1:15] Each row edits one workflow, W2, with a known per-query change, then retrains the router with the "
                         "same five seeds; grey rows are three re-execution-noise draws. Losing ten percent of W2's solves changes routed "
                         f"accuracy by {v('sim_degrade_uniform10_dacc')} points, losing half its Number-Theory solves by "
                         f"{v('sim_degrade_numtheory50_dacc')}, gaining half its Precalculus failures by {v('sim_improve_precalc50_dacc')}: "
                         f"all beyond the noise band. A cost-only edit gives {v('sim_cost_down25_dacc')}. These edits also re-route "
                         f"about a third of test queries, versus about {v('sim_noise_moved_mean')} for noise. Of the description controls, only "
                         f"giving W2 the same description as W4 matters: it re-routes {v('sim_desc_swap_w4_moved')} of queries and changes accuracy "
                         f"by {v('sim_desc_swap_w4_dacc')} points; zero, random and permuted descriptions stay within noise. The router uses "
                         "descriptions mostly as identifiers."))
    picture(s, os.path.join(FIG, "p4_sim_edits.png"), 0.6, 1.75, w=12.1, h=5.15)


# ----------------------------------------------------------------------------------------- 10
def s10():
    s = new_slide("What is real, what is noise, and what we can explain",
                  tag="[ours]; rows marked (sim) and the re-run figures are [ours, simulated] · results/p5/verdicts.csv, stage2_mechanisms.csv, stage3_types.csv",
                  notes=VERDICT_NOTES)
    rows = VERDICT_ROWS
    tbl = s.shapes.add_table(len(rows) + 1, 3, Inches(0.6), Inches(1.7), Inches(12.1), Inches(0.45 + 0.55 * len(rows))).table
    tbl.columns[0].width, tbl.columns[1].width, tbl.columns[2].width = Inches(3.4), Inches(5.3), Inches(3.4)
    for r_ in tbl.rows:
        r_.height = Inches(0.5)
    for j, h in enumerate(["change", "what explains it", "vs noise floor"]):
        c = tbl.cell(0, j)
        c.text = h
        para = c.text_frame.paragraphs[0]
        para.runs[0].font.size = Pt(15)
        para.runs[0].font.bold = True
        para.runs[0].font.color.rgb = WHITE
        c.fill.solid()
        c.fill.fore_color.rgb = NAVY
    for i, r in enumerate(rows, 1):
        for j, t in enumerate(r):
            c = tbl.cell(i, j)
            c.text = t
            para = c.text_frame.paragraphs[0]
            para.runs[0].font.size = Pt(14)
            para.runs[0].font.color.rgb = (ORANGE if (j == 2 and "noise" in t.lower()) else INK)
            para.runs[0].font.bold = (j == 2)
            c.fill.solid()
            c.fill.fore_color.rgb = TINT if i % 2 else WHITE


# ----------------------------------------------------------------------------------------- 11
def s11():
    s = new_slide("What did not work, and what we conclude", dark=True, notes=CONCLUSION_NOTES)
    text(s, 0.6, 1.75, 5.9, 0.5, "Did not work / limits", size=22, font=HEAD, bold=True, color=ORANGE)
    text(s, 0.6, 2.3, 5.9, 4.5, [[(t, {"size": 16, "color": WHITE, "space_after": 6})] for t in LIMITS], size=16, color=WHITE)
    text(s, 6.9, 1.75, 5.9, 0.5, "Conclusion", size=22, font=HEAD, bold=True, color=ORANGE)
    text(s, 6.9, 2.3, 5.9, 4.5, [[(t, {"size": 16, "color": WHITE, "space_after": 6})] for t in CONCLUSIONS], size=16, color=WHITE)


# ----------------------------------------------------------------------------------------- 12 (backup)
def s12():
    s = new_slide(f"Backup: dropping F12, F21, F27 or F30 changes the k* = 5 portfolio (Jaccard {v('loo_min_jaccard')})",
                  tag="[ours] · results/p2/loo.csv, bootstrap_inclusion.csv",
                  notes="[0:00] Backup slide, shown only if asked.")
    picture(s, os.path.join(FIG, "p2_loo.png"), 0.6, 1.7, w=12.1, h=2.6)
    picture(s, os.path.join(FIG, "p2_bootstrap_inclusion.png"), 0.6, 4.35, w=12.1, h=2.6)


def build():
    if os.path.exists(OUT_DIR):
        for f in os.listdir(OUT_DIR):
            os.remove(os.path.join(OUT_DIR, f))
    os.makedirs(OUT_DIR, exist_ok=True)
    for fn in (s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12):
        fn()
    prs.save(OUT)
    print("saved", OUT)
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", OUT_DIR, OUT], check=False,
                       capture_output=True, timeout=300)
        print("pdf:", os.path.exists(OUT.replace(".pptx", ".pdf")))


# Text blocks that depend on the final verdicts are filled in by p6_slide_text.py-style constants
# below (set after reading results/p5/verdicts.csv); kept here so the whole deck is one script.
from p6_text import CONCLUSIONS, CONCLUSION_NOTES, LIMITS, VERDICT_NOTES, VERDICT_ROWS  # noqa: E402

if __name__ == "__main__":
    build()
