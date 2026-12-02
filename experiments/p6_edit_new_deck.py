"""P6 — apply the review fixes to the team's hand-made simplified deck.

The team made the simplified deck by hand (first committed as slides/FlowBank_Robustness_new.pptx) and it
was reviewed claim by claim against results/. This script rebuilds the final talk deck from that first
commit, so it is rerunnable (it needs this repository's git history, or --src with the team's original):

    python experiments/p6_edit_new_deck.py      # -> slides/FlowBank_Robustness_final.pptx and .pdf

Fixes: hypothesis chart drawn as flat lines in the .pptx; wrong backup title; replication result
missing (added as a new slide after the paper slide; the team's overview slide is kept as slide 2);
noise floors and decompositions added to the Stage-2/3 result slides; caveats, tags, terminology,
contrast, alignment and leftover build notes. Team requests: no name after the paper line on the
title slide; course label 'CMSC848A COURSE PROJECT' top-left on the title slide and in the bottom-left
footer of every slide. Every number written here is read from results/p6_numbers.json
(experiments/p6_numbers.py); experiments/p6_check.py then verifies the deck.
PDF export uses LibreOffice; set FONTCONFIG_FILE to a config that provides the 'Inter' font if it is
not installed system-wide, otherwise LibreOffice substitutes a wider font.
"""
import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile

from lxml import etree
from pptx import Presentation
from pptx.oxml.ns import qn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, RESULTS  # noqa: E402

DECK = os.path.join(REPO, "slides", "FlowBank_Robustness_final.pptx")
ORIG_REL = "slides/FlowBank_Robustness_new.pptx"    # the team's hand-made deck, as first committed
N = json.load(open(os.path.join(RESULTS, "p6_numbers.json")))
EMU = 914400

# deck palette
NAVY, INK, GREY, BLUE, TEAL, ORANGE = "12263B", "1D2B38", "637589", "2677B9", "158F8E", "DC7544"
PEACH, TRACK = "FDF0E8", "EDF2F6"
TEAL_LIGHT, ORANGE_LIGHT, BAND = "96CDCC", "EFC1AB", "D9E1EA"
# darker text variants: >= 4.5:1 for small text, >= 3:1 for large text on the deck's light fills
ORANGE_TXT, ORANGE_BIG, TEAL_TXT, BLUE_BANNER = "A9471B", "C55A28", "0F6E6D", "1F65A0"


def V(k):
    return N[k]["value"]


def M(k):                       # display form with a typographic minus
    return V(k).replace("-", "−")


def R(k):
    return N[k]["raw"]


def A(tag):
    return qn("a:" + tag)


def emu(x):
    return int(round(x * EMU))


def flows(keys=("map_W1", "map_W2", "map_W3", "map_W4")):
    return ["F" + V(k).split("_")[1] for k in keys]


# ---------------------------------------------------------------- low-level helpers
def fmt_rpr(rp, size=None, color=None, bold=None):
    if size is not None:
        rp.set("sz", str(int(round(size * 100))))
    if bold is not None:
        rp.set("b", "1" if bold else "0")
    if color is not None:
        rp.find(A("solidFill")).find(A("srgbClr")).set("val", color)


def set_text(el, lines, size=None, color=None, bold=None, align=None, anchor=None, bullets=False,
             space_after=None):
    """Replace the text of a shape, keeping the first run's formatting. A line is a string or a list of
    (text, {size, color, bold}) segments."""
    tx = el.find(qn("p:txBody"))
    ps = tx.findall(A("p"))
    p0 = ps[0]
    pPr, rPr, end = p0.find(A("pPr")), p0.find(A("r")).find(A("rPr")), p0.find(A("endParaRPr"))
    for p in ps:
        tx.remove(p)
    for line in ([lines] if isinstance(lines, str) else lines):
        p = etree.SubElement(tx, A("p"))
        pp = copy.deepcopy(pPr) if pPr is not None else etree.Element(A("pPr"))
        if align:
            pp.set("algn", align)
        if bullets or space_after:
            for c in list(pp):
                pp.remove(c)
            if space_after:
                etree.SubElement(etree.SubElement(pp, A("spcAft")), A("spcPts")).set("val", str(int(space_after * 100)))
            if bullets:
                pp.set("marL", "171450")
                pp.set("indent", "-171450")
                etree.SubElement(pp, A("buFont")).set("typeface", "Arial")
                etree.SubElement(pp, A("buChar")).set("char", "•")
            else:
                etree.SubElement(pp, A("buNone"))
        p.append(pp)
        for txt, f in (line if isinstance(line, list) else [(line, {})]):
            r = etree.SubElement(p, A("r"))
            rp = copy.deepcopy(rPr)
            r.append(rp)
            fmt_rpr(rp, f.get("size", size), f.get("color", color), f.get("bold", bold))
            etree.SubElement(r, A("t")).text = txt
        if end is not None:
            e = copy.deepcopy(end)
            if size is not None:
                e.set("sz", str(int(round(size * 100))))
            p.append(e)
    na = tx.find(A("bodyPr")).find(A("normAutofit"))
    if na is not None:
        for k in ("fontScale", "lnSpcReduction"):
            na.attrib.pop(k, None)
    if anchor:
        tx.find(A("bodyPr")).set("anchor", anchor)


class Ed:
    """Edit one slide by shape name (the deck's shapes are named 'Text N' / 'Shape N')."""

    def __init__(self, slide):
        self.s = slide
        self.tree = slide.shapes._spTree

    def shapes(self):
        return [c for c in self.tree if c.tag == qn("p:sp")]

    def el(self, name):
        if not isinstance(name, str):
            return name
        hits = [c for c in self.shapes() if c.find(qn("p:nvSpPr")).find(qn("p:cNvPr")).get("name") == name]
        assert len(hits) == 1, (name, len(hits))
        return hits[0]

    def box(self, name):
        xf = self.el(name).find(qn("p:spPr")).find(A("xfrm"))
        off, ext = xf.find(A("off")), xf.find(A("ext"))
        return [int(off.get("x")), int(off.get("y")), int(ext.get("cx")), int(ext.get("cy"))]

    def geom(self, name, x=None, y=None, w=None, h=None, raw=False):
        """Set position/size in inches (raw=True: EMU)."""
        el = self.el(name)
        xf = el.find(qn("p:spPr")).find(A("xfrm"))
        off, ext = xf.find(A("off")), xf.find(A("ext"))
        conv = (lambda v: int(v)) if raw else emu
        for node, key, v in ((off, "x", x), (off, "y", y), (ext, "cx", w), (ext, "cy", h)):
            if v is not None:
                node.set(key, str(conv(v)))
        return el

    def text(self, name, lines, **kw):
        set_text(self.el(name), lines, **kw)
        return self.el(name)

    def delete(self, *names):
        for n in names:
            e = self.el(n)
            e.getparent().remove(e)

    def _next_id(self):
        ids = [int(c.get("id")) for c in self.tree.iter(qn("p:cNvPr"))]
        return max(ids) + 1

    def clone(self, src, name, x=None, y=None, w=None, h=None, before=None, raw=False):
        """Copy a shape (from this or another slide) and place it; appended on top unless `before`."""
        el = copy.deepcopy(self.el(src) if isinstance(src, str) else src)
        c = el.find(qn("p:nvSpPr")).find(qn("p:cNvPr"))
        c.set("id", str(self._next_id()))
        c.set("name", name)
        if before is not None:
            self.el(before).addprevious(el)
        else:
            last = self.tree[-1]
            (last.addprevious(el) if last.tag == qn("p:extLst") else self.tree.append(el))
        old = self.box(el)
        self.geom(el, x, y, w, h, raw=raw)
        new = self.box(el)
        gd = el.find(qn("p:spPr")).find(A("prstGeom"))
        if gd is not None and gd.get("prst") == "roundRect" and gd.find(A("avLst")).find(A("gd")) is not None \
                and min(new[2:]) > 0:
            g = gd.find(A("avLst")).find(A("gd"))
            adj = int(g.get("fmla").split()[1]) * min(old[2:]) / min(new[2:])
            g.set("fmla", f"val {min(50000, int(round(adj)))}")
        return el

    def fill(self, name, color, line=True):
        sp = self.el(name).find(qn("p:spPr"))
        sp.find(A("solidFill")).find(A("srgbClr")).set("val", color)
        if line and sp.find(A("ln")) is not None and sp.find(A("ln")).find(A("solidFill")) is not None:
            sp.find(A("ln")).find(A("solidFill")).find(A("srgbClr")).set("val", color)

    def bg(self, name, color):
        """Give a (no-fill) text box a solid background."""
        sp = self.el(name).find(qn("p:spPr"))
        nf = sp.find(A("noFill"))
        fill = etree.Element(A("solidFill"))
        etree.SubElement(fill, A("srgbClr")).set("val", color)
        if nf is not None:
            nf.addprevious(fill)
            sp.remove(nf)
        else:
            sp.find(A("prstGeom")).addnext(fill)

    def no_line(self, name):
        sp = self.el(name).find(qn("p:spPr"))
        ln = sp.find(A("ln"))
        for c in list(ln):
            ln.remove(c)
        etree.SubElement(ln, A("noFill"))

    def line_style(self, name, color=None, width=None, dash=None):
        ln = self.el(name).find(qn("p:spPr")).find(A("ln"))
        if width is not None:
            ln.set("w", str(width))
        if color is not None:
            ln.find(A("solidFill")).find(A("srgbClr")).set("val", color)
        if dash is not None:
            pd = ln.find(A("prstDash"))
            if pd is None:
                pd = etree.SubElement(ln, A("prstDash"))
            pd.set("val", dash)

    def connect(self, name, a, b):
        """Make a straight line shape run from point a to point b (EMU centres)."""
        xf = self.el(name).find(qn("p:spPr")).find(A("xfrm"))
        xf.find(A("off")).set("x", str(min(a[0], b[0])))
        xf.find(A("off")).set("y", str(min(a[1], b[1])))
        xf.find(A("ext")).set("cx", str(abs(b[0] - a[0])))
        xf.find(A("ext")).set("cy", str(abs(b[1] - a[1])))
        if (b[1] < a[1]) != (b[0] < a[0]):
            xf.set("flipV", "1")

    def centre(self, name):
        x, y, w, h = self.box(name)
        return (x + w // 2, y + h // 2)

    def find_at(self, x, y, tol=0.03):
        hits = [c for c in self.shapes()
                if abs(int(c.find(qn("p:spPr")).find(A("xfrm")).find(A("off")).get("x")) - emu(x)) < emu(tol)
                and abs(int(c.find(qn("p:spPr")).find(A("xfrm")).find(A("off")).get("y")) - emu(y)) < emu(tol)]
        assert len(hits) == 1, (x, y, len(hits))
        return hits[0]

    def footer(self, text):
        """Provenance footer: larger, wider, no repository paths."""
        el = self.find_at(4.02, 7.15)
        set_text(el, text, size=10, align="r")
        self.geom(el, x=3.05, w=8.67)

    def notes(self, text):
        self.s.notes_slide.notes_text_frame.text = text


# final order, as indices of the original deck; index 12 is the replication slide appended by edit()
ORDER = (0, 1, 2, 12, 3, 4, 5, 6, 7, 8, 9, 10, 11)
PAGE = {orig: i for i, orig in enumerate(ORDER, 1)}
COURSE = "CMSC848A COURSE PROJECT"


def dup_frame(prs, src, keep):
    """Append a slide with src's layout and background, carrying copies of the shapes named in `keep`."""
    new = prs.slides.add_slide(src.slide_layout)
    tree = new.shapes._spTree
    for c in list(tree):
        if c.tag not in (qn("p:nvGrpSpPr"), qn("p:grpSpPr")):
            tree.remove(c)
    bg = src._element.cSld.find(qn("p:bg"))
    if bg is not None:
        new._element.cSld.insert(0, copy.deepcopy(bg))
    for c in Ed(src).shapes():
        if c.find(qn("p:nvSpPr")).find(qn("p:cNvPr")).get("name") in keep:
            tree.append(copy.deepcopy(c))
    # this deck's notes master has no body placeholder: take the notes page layout from src
    nt = new.notes_slide.shapes._spTree
    nt.getparent().replace(nt, copy.deepcopy(src.notes_slide.shapes._spTree))
    return new


def fix_app_props(prs):
    """python-pptx does not maintain docProps/app.xml: keep its slide, notes and slide-title counts in step."""
    part = next((p for p in prs.part.package.iter_parts() if str(p.partname) == "/docProps/app.xml"), None)
    if part is None:
        return
    ns = {"ep": "http://schemas.openxmlformats.org/officeDocument/2006/extended-properties",
          "vt": "http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"}
    root = etree.fromstring(part.blob)
    n = len(prs.slides)
    for tag in ("Slides", "Notes"):
        el = root.find(f"ep:{tag}", ns)
        if el is not None:
            el.text = str(n)
    hp, tp = root.find("ep:HeadingPairs/vt:vector", ns), root.find("ep:TitlesOfParts/vt:vector", ns)
    if hp is not None and tp is not None:
        var = hp.findall("vt:variant", ns)
        start = 0
        for name, cnt in zip(var[0::2], var[1::2]):
            k = int(cnt.find("vt:i4", ns).text)
            if name.find("vt:lpstr", ns).text == "Slide Titles":
                titles = tp.findall("vt:lpstr", ns)[start:start + k]
                for _ in range(n - k):
                    titles[-1].addnext(copy.deepcopy(titles[-1]))
                for t in titles[n:]:
                    tp.remove(t)
                cnt.find("vt:i4", ns).text = str(n)
                tp.set("size", str(len(tp.findall("vt:lpstr", ns))))
                break
            start += k
    part._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def recolor_text(prs):
    """Darken orange/teal text for projector contrast; fills (bars, accents, chips) keep the brand colours."""
    for s in prs.slides:
        for rp in s.shapes._spTree.iter(A("rPr")):
            clr = rp.find(A("solidFill"))
            if clr is None or clr.find(A("srgbClr")) is None:
                continue
            c = clr.find(A("srgbClr"))
            big = int(rp.get("sz", "1800")) >= 1800
            if c.get("val") == ORANGE:
                c.set("val", ORANGE_BIG if big else ORANGE_TXT)
            elif c.get("val") == TEAL and not big:
                c.set("val", TEAL_TXT)


def banner(ed, name, text, caveat=False):
    ed.text(name, text, size=12, color=ORANGE_TXT if caveat else BLUE_BANNER)


# ---------------------------------------------------------------- the edits
def edit(prs):
    frame = {"Shape 0", "Text 1", "Text 2", "Text 3", "Shape 35", "Text 36", "Text 37", "Text 38"}
    dup_frame(prs, prs.slides[1], frame)    # blank frame for the replication slide (original index 12)
    S = [Ed(s) for s in prs.slides]          # indices of the ORIGINAL deck, then the new slide
    title, ovw, paper, hyp, design, r1, r2, r3, r4, r5, concl, backup, repl = S
    F = flows()
    noise_keys = ["sim_noise_r1_dacc", "sim_noise_r2_dacc", "sim_noise_r3_dacc"]
    lo = min(noise_keys, key=R)
    hi = max(noise_keys, key=R)
    gain = f"{R('nosel_gain'):.2f}"

    # ---- 1 title
    title.text("Text 1", f"{COURSE}  /  12-MINUTE TALK")
    title.text("Text 8", "Re-examining FlowBank (Yuan et al., 2026)")
    title.footer("Paper: arXiv 2606.11290")
    title.notes(
        "[0:20] Today we look at FlowBank from a robustness angle: do its selection decisions survive small "
        "changes to the workflows or the queries?")

    # ---- 2 overview (the team's 'one picture' slide): queries added to PERTURB; build notes removed
    ovw.text("Text 19", ["Remove workflows or queries,", "flip or edit scores"])
    ovw.text("Text 34", "A STRESS TEST OF TWO DECISIONS: WHAT STAYS IN THE PORTFOLIO, AND WHAT ANSWERS EACH QUERY.")
    ovw.footer("[original] FlowBank's claim · [ours] the robustness study")
    ovw.notes(
        "[0:40] Here is the whole study in one picture. FlowBank claims that a compact bank of complementary "
        "workflows improves query-adaptive performance. That rests on two decisions: which workflows from a large "
        "pool of candidates stay in a small portfolio, and which portfolio workflow answers each query. We perturb "
        "the inputs to those decisions by removing workflows or queries and by flipping or editing scores. We "
        "measure what happens to the portfolio, to the routing and to task accuracy. Then we explain the changes "
        "through sensitivity and exact ties and, where we can, compare them with a noise floor from router seeds "
        "or simulated re-runs.")

    # ---- 3 the paper (decisions aligned under their stages; W1-W4 defined)
    paper.text("Text 4", "Three stages; our study tests what CuraFlow keeps and how QueryMatching routes.")
    cx, _, cw, _ = paper.box("Shape 12")
    qx, _, qw, _ = paper.box("Shape 19")
    for box, txts, x, w, label in (("Shape 25", ("Text 26", "Text 27"), cx, cw, "DECISION A · OFFLINE"),
                                   ("Shape 28", ("Text 29", "Text 30"), qx, qw, "DECISION B · PER QUERY")):
        paper.geom(box, x=x, w=w, raw=True)
        for t in txts:
            paper.geom(t, x=x + emu(0.24), w=w - emu(0.40), raw=True)
        paper.text(txts[0], label)
    for card in ("Shape 5", "Shape 12", "Shape 19"):   # taller cards so the W1-W4 mapping sits inside
        paper.geom(card, h=2.62)
    for arrow in ("Text 11", "Text 18"):
        paper.geom(arrow, y=paper.box(arrow)[1] / EMU + 0.145)
    wmap = paper.clone("Text 24", "Text Wmap", y=4.55, h=0.24)
    set_text(wmap, f"W1–W4 = {', '.join(F)}", size=10.5, color=GREY, bold=False)
    banner(paper, "Text 32", "Oracle train coverage ≠ deployed test accuracy. We evaluate these decisions separately.")
    paper.footer("[original] FlowBank method and shipped artifacts · [reproduced] MATH setup")
    paper.notes(
        "[1:05] FlowBank has three stages. DiverseFlow searches offline for candidate workflows; on MATH the "
        f"released pool has {V('pool_n_wf')} candidates, including one ScoreFlow generator. CuraFlow keeps the smallest set whose oracle coverage of the {V('pool_n_q')} "
        "training queries reaches tau = 0.96 of what the whole pool covers, breaking ties by the lowest "
        "correlation between workflows. That is decision A, made once, offline. Then a two-layer graph neural "
        "network scores every query-workflow pair and sends each query to one workflow. That is decision B, "
        f"made per query. Keep one detail in mind: at tau 0.96 CuraFlow picks k-star = {V('k_star')}, but the "
        "shipped MATH router uses the k-star-minus-one portfolio of four, which we call W1 to W4; they are "
        f"{', '.join(F[:3])} and {F[3]} in the pool. Before perturbing anything, we checked that we can reproduce their numbers.")

    # ---- 4 replication (new slide on the overview slide's frame)
    repl.text("Text 2", "REPLICATION")
    repl.text("Text 3", "We reproduced the released accuracies exactly")
    sub = repl.clone(paper.el("Text 4"), "Text sub", x=0.78, y=1.59, w=11.8, h=0.40)
    set_text(sub, "…but the trainer picks each checkpoint on the test set, so the shipped "
                  f"{V('paper_acc_math')} is a test-selected number.")
    for i, (bench, k) in enumerate((("MATH", "math"), ("DROP", "drop"), ("AMC", "amc"), ("MBPP", "mbpp"))):
        x, y, w, h = 0.78 + i * 3.0, 2.25, 2.78, 1.45
        repl.clone(hyp.el("Shape 9"), f"Card {bench}", x=x, y=y, w=w, h=h)
        repl.clone(hyp.el("Shape 10"), f"Accent {bench}", x=x, y=y, w=0.07, h=h)
        set_text(repl.clone(hyp.el("Text 12"), f"Label {bench}", x=x + 0.28, y=y + 0.16, w=w - 0.4, h=0.24),
                 f"{bench} ROUTER ACCURACY", size=10.5, color=GREY)
        set_text(repl.clone(hyp.el("Text 11"), f"Value {bench}", x=x + 0.26, y=y + 0.42, w=w - 0.4, h=0.58),
                 V(f"repro_acc_{k}"), size=32)
        set_text(repl.clone(hyp.el("Text 12"), f"Paper {bench}", x=x + 0.28, y=y + 1.06, w=w - 0.4, h=0.24),
                 f"paper Table 1: {V(f'paper_acc_{k}')}", size=11.5, bold=False)
    for side, x, head, items, fillc in (
        ("L", 0.78, ("ALSO REPRODUCED", BLUE),
         [f"CuraFlow on the {V('pool_n_wf')} × {V('pool_n_q')} MATH pool: "
          f"{V('repro_curaflow_n_match')} / {V('repro_curaflow_n')} reference values match",
          f"Retraining the MATH router with its shipped seed: {V('retrain1881_acc')} again"], None),
        ("R", 6.78, ("BUT: CHECKPOINTS WERE PICKED ON TEST", ORANGE_TXT),
         ["The trainer has no validation split, so it keeps the epoch with the best test score.",
          f"All {V('ship_n_test_selected')} shipped checkpoints are exactly their best test epoch "
          f"(MATH: epoch {V('ship_math_argmax_epoch')} of 500)."], PEACH)):
        card = repl.clone(design.el("Shape 5"), f"Card {side}", x=x, y=3.95, w=5.78, h=2.12)
        if fillc:
            repl.fill(card, fillc)
        set_text(repl.clone(design.el("Text 7"), f"Head {side}", x=x + 0.28, y=4.13, w=5.3, h=0.32),
                 head[0], size=13, color=head[1])
        set_text(repl.clone(design.el("Text 8"), f"Body {side}", x=x + 0.28, y=4.58, w=5.25, h=1.40),
                 items, size=14, anchor="t", bullets=True, space_after=6)
    repl.clone(hyp.el("Shape 33"), "Banner", x=0.75, y=6.39, w=11.83, h=0.37)
    set_text(repl.clone(hyp.el("Text 34"), "Banner text", x=0.94, y=6.46, w=11.42, h=0.22),
             "Exact reproduction rules out setup differences; the main effects are still compared with a noise floor.",
             size=12, color=BLUE_BANNER)
    repl.footer("[original] paper Table 1 and shipped checkpoints · [reproduced] our re-runs of their code")
    repl.notes(
        "[0:55] First, the replication. Running the four shipped routers gives exactly the accuracies in the "
        f"paper's Table 1: {V('repro_acc_math')} on MATH, {V('repro_acc_drop')} on DROP, {V('repro_acc_amc')} on "
        f"AMC and {V('repro_acc_mbpp')} on MBPP; only MBPP's cost differs slightly, {V('repro_cost_mbpp')} versus "
        f"{V('paper_cost_mbpp')}. Re-running CuraFlow on the released MATH pool reproduces all "
        f"{V('repro_curaflow_n')} reference values, and retraining the MATH router with its shipped seed gives "
        f"{V('retrain1881_acc')} again. One finding: the training code has no validation split, so it keeps the "
        "epoch with the best test score, and all four shipped checkpoints are exactly their best test epoch. "
        "Because the reproduction is exact, our starting point matches theirs; the main later effects are still "
        "compared with a seed or re-run noise floor.")

    # ---- 5 hypothesis: curve drawn dot to dot; margin visible
    c4, c5, c6 = hyp.centre("Shape 24"), hyp.centre("Shape 27"), hyp.centre("Shape 30")
    hyp.connect("Shape 22", c4, c5)
    hyp.connect("Shape 23", c5, c6)
    hyp.delete("Shape 16")                       # '83' gridline sat on top of the cutoff line
    for t in ("Text 15", "Text 17", "Text 19"):
        hyp.text(t, hyp.el(t).find(qn("p:txBody")).find(A("p")).find(A("r")).find(A("t")).text, size=11)
    set_text(hyp.clone("Text 21", "Text margin", x=c5[0] / EMU + 0.17, y=4.10, w=2.6, h=0.25),
             f"k = 5 clears it by {V('margin_pp')} pp", size=10.5, align="l")
    banner(hyp, "Text 34", "Hypothesis: a tiny score change could alter portfolio size or membership.")
    hyp.footer("[reproduced] released 31×119 MATH pool · [ours] margin calculation")
    hyp.notes(
        f"[1:00] On the released {V('pool_n_wf')}-by-{V('pool_n_q')} MATH score matrix, the full pool covers "
        f"{V('ceiling')} percent. At tau 0.96 the cutoff is {V('cutoff')} percent. The best portfolio of size five "
        f"clears the cutoff by just {V('margin_pp')} percentage points, while one training query is worth "
        f"{V('one_query_pp')} points. A one-query perturbation is therefore bigger than the margin. But changing a "
        "single query also changes the full-pool ceiling, so the hypothesis must be tested rather than assumed. "
        f"Reading the chart: four workflows reach {V('cov_k4')} percent, below the orange cutoff; five reach "
        f"{V('cov_kstar')}, just above it; six reach {V('cov_k6')}. The margin is so thin that raising tau from 0.96 "
        f"to 0.97 already makes k-star {V('tau_0.97_k')}.")

    # ---- 6 design: noise floors listed, W2 defined, tag legend
    flip_n = f"{int(R('flip_n')):,}"
    rows = [3.02, 3.52, 4.02, 4.52]
    a4 = design.clone("Text 9", "Text A4")
    b4 = design.clone("Text 14", "Text B4")
    for name, y in zip(("Text 8", "Text 9", "Text 10", a4), rows):
        design.geom(name, y=y, h=0.36)
    for name, y in zip(("Text 13", "Text 14", "Text 15", b4), rows):
        design.geom(name, y=y, h=0.36)
    set_text(a4, f"Noise floor: {V('mc_homog_n')} simulated re-runs [sim]")
    design.text("Text 13", "Ten GNN seeds × 3 checkpoint rules")
    design.text("Text 14", "Simulated W2 score, cost, description edits")
    design.text("Text 15", "Noise floor: 3 simulated W2 re-runs [sim]")
    set_text(b4, "Per-query routing agreement across seeds")
    design.text("Text 16", f"W2 = {F[1]}, one of the shipped k = 4 workflows", color=GREY, bold=False)
    banner(design, "Text 18", "Evidence boundary  ·  W2 edits change its released scores, cost or description; "
                              "no edited workflow was executed.", caveat=True)
    design.footer("Tags: [original] authors' release · [reproduced] we re-ran their code · "
                  "[ours] new experiment · [sim] simulated")
    design.notes(
        f"[0:55] We ran two groups of experiments. For curation, we deleted each of the {V('pool_n_wf')} candidates, "
        f"removed each of the {V('pool_n_q')} training queries, flipped every one of the {flip_n} score cells, and "
        f"drew {int(R('boot_B')):,} bootstrap resamples, re-running exact CuraFlow selection each time. Its noise "
        f"floor is {V('mc_homog_n')} simulated re-runs of the whole pool at the disagreement rate in the authors' "
        "three-run AMC labels. For routing, we retrained the shipped router with ten seeds under three checkpoint "
        "rules, and simulated edits to W2's scores, cost and description, compared with three simulated "
        "noise-only re-runs of W2. W2's code is not shipped, so we rebuilt it from its description and wrote real "
        "code edits, but our API key had no credit, so no edited workflow was ever run.")

    # ---- 7 result 1: overlap and denominators explicit
    r1.text("Text 3", "A single score flip often changes the portfolio")
    r1.text("Text 4", f"Exact re-curation after flipping each of the {flip_n} workflow–query scores, one at a time.")
    r1.text("Text 12", "of flips changed membership (incl. all k* changes)")
    r1.text("Text 18", [f"of the {V('mech_member_same_k_n')} same-size member changes",
                        "swapped to another tied k = 5 optimum"])
    _, cy, _, ch = r1.box("Shape 13")
    for t in ("Text 15", "Text 16", "Text 17", "Text 18"):
        r1.geom(t, y=(cy + (ch - r1.box("Text 16")[3]) / 2) / EMU)
    banner(r1, "Text 20", "Mechanism: the stopping threshold and exact ties amplify tiny score changes.")
    r1.footer(f"[ours] all {flip_n} single-score flips, each re-curated exactly")
    r1.notes(
        f"[1:05] We flipped each of the {flip_n} cells of the released MATH training score matrix and re-ran "
        f"exact curation. {V('flip_kstar_pct')} percent of single flips changed the portfolio size, k-star, and "
        f"{V('flip_member_pct')} percent changed which workflows are in it; that {V('flip_member_pct')} includes "
        f"every size change. Most of this is explainable. In {V('mech_kstar_on_unsolved_pct')} percent of the size "
        "changes, a query that no workflow solved becomes solved; that raises the full-pool ceiling and the cutoff "
        f"with it, so five workflows no longer clear it. The other {V('mech_member_same_k_n')} member changes, "
        f"{V('mech_member_same_k_pct')} percent of flips, keep k-star at five, and {V('mech_member_tie_pct')} percent "
        "of them just switch to another of the six exactly tied optimal sets. So most of the instability comes from "
        "the threshold rule and tie-breaking rather than from real differences in workflow quality. For scale, one "
        f"simulated re-execution at the noise rate measured on AMC flips about {V('mc_homog_cells')} cells, not one; "
        f"we come back to this on slide {PAGE[7]}.")

    # ---- 8 result 2: bars on a true 0-100 % track; bootstrap framed as sampling variability
    for t in ("Text 8", "Text 12"):
        r2.geom(t, w=3.85)
        r2.text(t, r2.el(t).find(qn("p:txBody")).find(A("p")).find(A("r")).find(A("t")).text, size=12.5)
    r2.text("Text 4", f"Deleting one query is a small change; resampling all {V('pool_n_q')} queries "
                      "measures sampling variability.")
    track = r2.box("Shape 15")[2]
    for bar, k in (("Shape 16", "boot_k3_pct"), ("Shape 20", "boot_k4_pct"), ("Shape 24", "boot_k5_pct")):
        r2.geom(bar, w=track * R(k) / 100, raw=True)
    r2.geom("Text 26", y=5.58, h=0.50)
    r2.text("Text 26", [f"Only {V('boot_same_portfolio_pct')}% of resamples reproduce the exact baseline portfolio.",
                        f"Not shown: k* = 2 ({V('boot_k2_pct')}%) and k* = 6 ({V('boot_k6_pct')}%)."],
            size=11, anchor="t")
    banner(r2, "Text 28", "k* survives deleting any one query, but a fresh sample of training queries would often change it.")
    r2.footer(f"[ours] exact query removals and {int(R('boot_B')):,} bootstrap resamples")
    r2.notes(
        f"[1:00] The motivating one-query hypothesis needs refining. Removing any one of the {V('pool_n_q')} "
        f"training queries never changed k-star, though it changed the members {V('rmq_member_changed')} times: when "
        "a query is removed, the attainable coverage and the cutoff move together. Resampling is a different kind "
        "of test. Each bootstrap resample drops about a third of the queries and duplicates others, so it measures "
        f"sampling variability rather than a small perturbation. Across {int(R('boot_B')):,} resamples, k-star was "
        f"three in {V('boot_k3_pct')} percent, four in {V('boot_k4_pct')} percent and five, the original size, in "
        f"only {V('boot_k5_pct')} percent; only {V('boot_same_portfolio_pct')} percent reproduce the exact baseline "
        f"portfolio. So k-star is stable to deleting one query, but a {V('pool_n_q')}-query sample does not pin it down.")

    # ---- 9 result 3: both noise models shown
    r3.text("Text 3", "Simulated re-execution noise reshuffles the portfolio")
    r3.geom("Text 8", y=3.98)
    r3.text("Text 8", ["chance that two runs of one", "fixed workflow disagree on a query"], anchor="t")
    set_text(r3.clone("Text 16", "Text kstar sub", x=5.75, y=4.34, w=3.25, h=0.5),
             [[("uniform noise; ", {}), (V("mc_diff_kstar_pct") + "%", {"bold": True}), (" if noise follows", {})],
              "AMC's per-difficulty profile"], size=12, color=INK, anchor="t")
    set_text(r3.clone("Text 16", "Text member sub", x=9.28, y=4.34, w=3.0, h=0.5), "under both noise models",
             size=12, color=INK, anchor="t")
    r3.text("Text 16", f"{V('mc_homog_n')} draws per noise model; mean flip rate "
                       f"{V('exec_noise_amc_fixed_pct')}% per score cell")
    banner(r3, "Text 18", "This supports sensitivity under the chosen noise model—not measured MATH re-execution "
                          "stability.", caveat=True)
    r3.footer("[original] AMC 3-run labels · [ours] disagreement rate · [sim] MATH re-runs")
    r3.notes(
        "[1:05] Could changes like these happen just by re-running workflows? The authors released three runs per "
        "workflow on AMC. From them, two runs of the same fixed workflow disagree on "
        f"{V('exec_noise_amc_fixed_min_pct')} to {V('exec_noise_amc_fixed_max_pct')} percent of queries. We applied "
        f"the mean rate, {V('exec_noise_amc_fixed_pct')} percent, to the MATH score matrix and simulated "
        f"{V('mc_homog_n')} re-executions of the whole pool. With uniform noise, k-star changes in "
        f"{V('mc_homog_kstar_pct')} percent of draws and the members in all of them; even at a 1 percent rate the "
        f"members change in {V('mc_homog001_member_pct')} percent. AMC's noise is not uniform, though: it is higher "
        "on queries that only some workflows solve. With that profile and the same mean rate, k-star changes in "
        f"{V('mc_diff_kstar_pct')} percent of draws, because never-solved queries rarely flip, but the members still "
        f"change in {V('mc_diff_member_pct')} percent. This is sensitivity under a borrowed noise model, not a "
        "measurement on MATH.")

    # ---- 10 result 4: baselines on the chart; val confound; tags
    r4.text("Text 3", "Routing helps, but less than reported")
    r4.text("Text 4", "Ten GNN seeds per checkpoint rule, all on the shipped k = 4 portfolio (W1–W4).")
    r4.text("Text 20", f"no checkpoint tuning · mean seed agreement {V('no_selection_agree')}")
    r4.text("Text 26", "Selected on validation")
    r4.text("Text 27", f"{V('p3_n_val')} held-out queries; trains on the other {V('p3_n_train')}")
    x60, x70 = r4.box("Shape 5")[0], r4.box("Shape 9")[0]
    gx = lambda acc: x60 + (acc - 60) * (x70 - x60) / 10   # noqa: E731
    top, height = r4.box("Shape 5")[1], r4.box("Shape 5")[3]
    for nm, acc, y0 in (("Ref single", float(V("best_single_acc")), top),
                        ("Ref shipped", float(V("paper_acc_math")), emu(2.40))):
        ref = r4.clone("Shape 5", nm)
        r4.geom(ref, x=gx(acc), y=y0, w=0, h=top + height - y0, raw=True)
        r4.line_style(ref, color=GREY, width=15875, dash="dash")
    lbl1 = r4.clone("Text 11", "Lbl single", x=gx(float(V("best_single_acc"))) / EMU + 0.06, y=5.10, w=2.35, h=0.44)
    set_text(lbl1, ["best train-chosen single", f"workflow ({V('best_single')}): {V('best_single_acc')}"],
             size=10.5, align="l")
    lbl2 = r4.clone("Text 11", "Lbl shipped", x=gx(float(V("paper_acc_math"))) / EMU + 0.06, y=5.10, w=1.7, h=0.44)
    set_text(lbl2, ["shipped checkpoint:", f"{V('paper_acc_math')}, picked on test"], size=10.5, align="l")
    for lbl in (lbl1, lbl2):                     # white backing so gridlines do not cut through the labels
        r4.bg(lbl, "FFFFFF")
    r4.geom("Text 11", x=x60, w=x70 - x60, raw=True)
    r4.text("Text 11", "MATH test accuracy (%) · mean ± SD over 10 seeds", align="ctr")
    for t in ("Text 6", "Text 8", "Text 10"):
        r4.text(t, r4.el(t).find(qn("p:txBody")).find(A("p")).find(A("r")).find(A("t")).text, size=11.5)
    banner(r4, "Text 34", f"Last epoch: +{gain} pp over the best train-chosen single workflow; val-selected: "
                          f"{M('val_minus_best_single')} pp; random routing: {V('random_acc')}%.")
    r4.footer(f"[reproduced] test-selected · [ours] last epoch, val-selected, best single · "
              f"[original] shipped {V('paper_acc_math')}")
    r4.notes(
        "[1:15] Now decision B. We retrained the router on the shipped four-workflow portfolio with ten new seeds "
        "under three checkpoint rules. The shipped code has no validation split, so it always keeps the epoch with "
        f"the best test score; that gives {V('authors_protocol_acc_mean')} plus or minus "
        f"{V('authors_protocol_acc_std')}. If we simply keep the last epoch, with no selection at all, we get "
        f"{V('no_selection_acc_mean')} plus or minus {V('no_selection_acc_std')}: still {gain} points above the best "
        f"single workflow chosen on training data, {V('best_single')} at {V('best_single_acc')}, so routing does "
        f"help, though less than the reported {V('paper_acc_math')}. Choosing the checkpoint on {V('p3_n_val')} "
        f"held-out training queries, and training on the other {V('p3_n_train')}, gives "
        f"{V('val_protocol_acc_mean')} plus or minus {V('val_protocol_acc_std')}. That is "
        f"{V('val_minus_best_single').lstrip('-')} points below the single workflow and close to random routing at "
        f"{V('random_acc')}; in {V('val_collapse_n')} of 10 of those seeds the router sends at least 80 percent of "
        "queries to one workflow. Two caveats: all runs reuse the shipped hyper-parameters, which may themselves "
        "have been tuned on test, and on average two last-epoch seeds pick the same workflow for only "
        f"{V('no_selection_agree')} of test queries.")

    # ---- 11 result 5: noise band, score/routing decomposition, even ticks
    r5.text("Text 3", "Simulated W2 score edits move accuracy well beyond noise")
    r5.delete("Text 6", "Shape 7", "Text 8")     # duplicated '0' label; uneven -3 tick
    for t, lab in (("Text 10", "−2"), ("Text 11", "0"), ("Text 13", "2"), ("Text 15", "4"), ("Text 17", "6")):
        r5.text(t, lab, size=11)
    x0 = r5.box("Shape 5")[0]
    ppx = (r5.box("Shape 16")[0] - x0) / 6
    ztop, zh = r5.box("Shape 5")[1], r5.box("Shape 5")[3]
    band = r5.clone("Shape 19", "Noise band", before="Shape 5")
    pg = band.find(qn("p:spPr")).find(A("prstGeom"))
    pg.set("prst", "rect")
    for g in list(pg.find(A("avLst"))):
        pg.find(A("avLst")).remove(g)
    r5.fill(band, BAND)
    r5.no_line(band)
    r5.geom(band, x=x0 + R(lo) * ppx, y=ztop, w=(R(hi) - R(lo)) * ppx, h=zh, raw=True)
    set_text(r5.clone("Text 27", "Lbl band", x=(x0 + R(lo) * ppx) / EMU, y=2.10, w=5.3, h=0.26),
             f"grey band: noise from 3 simulated re-runs of unedited W2 ({M(lo)} to {M(hi)} pp)", size=10.5, align="l")
    gap = emu(0.025)
    for bar, val, key, light in (("Shape 19", "Text 20", "improve_precalc50", TEAL_LIGHT),
                                 ("Shape 22", "Text 23", "degrade_uniform10", ORANGE_LIGHT),
                                 ("Shape 25", "Text 26", "degrade_numtheory50", ORANGE_LIGHT)):
        sc, rt = R(f"sim_{key}_score"), R(f"sim_{key}_routing")
        _, by, _, bh = r5.box(bar)
        a, b, c = x0, x0 + sc * ppx, x0 + (sc + rt) * ppx
        seg_sc = r5.clone(bar, f"{bar} score")
        r5.fill(seg_sc, light)
        r5.fill(bar, TEAL_TXT if light == TEAL_LIGHT else ORANGE_TXT)   # darker: white labels stay legible
        if sc >= 0:
            r5.geom(seg_sc, x=a, w=b - a, raw=True)
            r5.geom(bar, x=b + gap, w=c - b - gap, raw=True)
        else:
            r5.geom(seg_sc, x=b, w=a - b, raw=True)
            r5.geom(bar, x=c, w=b - c - gap, raw=True)
        for seg, k, colr in ((seg_sc, f"sim_{key}_score", INK), (bar, f"sim_{key}_routing", "FFFFFF")):
            sx, _, sw, _ = r5.box(seg)
            set_text(r5.clone(val, f"{bar} {k}", x=sx, y=by, w=sw, h=bh, raw=True), M(k), size=9.5,
                     color=colr, align="ctr")
        r5.text(val, f"{M(f'sim_{key}_dacc')} pp")
        if key == "improve_precalc50":            # direct labels for the two segment types
            for seg, lab, w_in in ((seg_sc, "edited labels only", 1.4), (bar, "+ re-routing by the GNN", 2.4)):
                sx, _, sw, _ = r5.box(seg)
                set_text(r5.clone("Text 27", f"Lbl {lab}", x=sx / EMU + 0.06, y=by / EMU - 0.29, w=w_in, h=0.24),
                         lab, size=10, align="l")
    sds = sorted(V(f"sim_{k}_dacc_sd") for k in ("improve_precalc50", "degrade_uniform10", "degrade_numtheory50"))
    r5.geom("Text 27", x=3.9, w=8.85)
    r5.text("Text 27", f"Δ routed MATH test accuracy vs unmodified W2 (pp, mean of 5 paired seeds; SD {sds[0]}–{sds[-1]})")
    banner(r5, "Text 29", "The light part of each bar is mechanical (W2's own test labels were edited); real code "
                          "edits were never executed.", caveat=True)
    r5.footer("[sim] edited W2 labels · 5 paired seeds · last-epoch weights · shipped k = 4 portfolio")
    r5.notes(
        "[1:20] Because the API key had no credit, the modification experiment is simulated: we edited W2's "
        "released scores and retrained the router on the fixed shipped portfolio. Gaining half of W2's Precalculus "
        f"failures raises routed accuracy by {V('sim_improve_precalc50_dacc').lstrip('+')} points; losing ten "
        f"percent of its solved queries costs {V('sim_degrade_uniform10_dacc').lstrip('-')}; losing half of its "
        f"Number-Theory solves costs {V('sim_degrade_numtheory50_dacc').lstrip('-')}. Three simulated noise-only "
        f"re-runs of W2, the grey band, move accuracy by only {M(lo)} to {M(hi)}, so all three edits are far outside "
        "noise. The light part of each bar is mechanical: W2's own test labels changed, so accuracy moves even with "
        "routes fixed. The dark part is the router reacting. Noise alone moves accuracy through re-routing by at "
        f"most {V('noise_routing_effect_absmax')} points, so the Number-Theory share, "
        f"{M('sim_degrade_numtheory50_routing')}, is barely above noise, while after the Precalculus gain the router "
        f"sends {V('type_precalc_w2_shift').lstrip('+')} points more of the Precalculus queries to W2, against at "
        f"most {V('noise_type_shift_max').lstrip('+')} under noise. Cost and description controls stay within the "
        f"{V('sim_noise_r2_dacc').lstrip('+')}-point noise magnitude, except copying W4's description, which costs "
        f"{V('sim_desc_swap_w4_dacc').lstrip('-')} points. One caveat: these effects hold for last-epoch weights "
        f"only. With val-selected checkpoints even noise re-routes up to {V('simval_noise_moved_max')} of queries, "
        f"and the two losses come out at {M('simval_degrade_uniform10_dacc')} and "
        f"{M('simval_degrade_numtheory50_dacc')} points instead.")

    # ---- 12 conclusion: findings with numbers + what did not work
    concl.text("Text 3", "Takeaways, limits, and the next step")
    for shp in ("Shape 4", "Shape 9", "Shape 14"):
        concl.geom(shp, w=7.85)
    for t in ("Text 7", "Text 8", "Text 12", "Text 13", "Text 17", "Text 18"):
        concl.geom(t, w=6.9)
    concl.text("Text 7", "One execution does not pin down the portfolio.")
    concl.text("Text 8", f"{V('flip_kstar_pct')}% of single flips change k*; {V('mc_homog_member_pct')}% of "
                         "simulated re-runs change members.")
    concl.text("Text 12", "Routing helps, but less than reported.")
    concl.text("Text 13", f"Last epoch: {V('no_selection_acc_mean')} vs {V('paper_acc_math')} shipped; still +{gain} pp "
                          f"over train-chosen {V('best_single')}.")
    concl.text("Text 17", "Simulated W2 score edits move accuracy beyond noise.")
    concl.text("Text 18", f"{M('sim_improve_precalc50_dacc')} / {M('sim_degrade_uniform10_dacc')} / "
                          f"{M('sim_degrade_numtheory50_dacc')} pp, against noise of {M(lo)} to {M(hi)} pp [sim].")
    concl.clone("Shape 4", "Card limits", x=8.82, y=2.15, w=3.74, h=3.25)
    concl.clone("Shape 15", "Accent limits", x=8.82, y=2.15, w=0.07, h=3.25)
    set_text(concl.clone("Text 20", "Head limits", x=9.10, y=2.32, w=3.3, h=0.26), "WHAT DID NOT WORK",
             color=ORANGE_TXT)
    set_text(concl.clone("Text 8", "Body limits", x=9.10, y=2.70, w=3.30, h=2.60), [
        f"Real W2 code edits were never run (no API credit; ${V('api_spend_usd')} spent)",
        f"Val checkpoint selection: {M('val_minus_best_single')} pp vs the best train-chosen single workflow; "
        f"in {V('val_collapse_n')} of 10 seeds one workflow gets at least 80% of queries",
        "Noise rate borrowed from AMC, not measured on MATH",
        "Stage 3 cannot follow a changed portfolio: other workflows have no test scores"],
        size=12, anchor="t", bullets=True, space_after=5)
    concl.footer(f"[ours] + [sim] · MATH data, noise rate from AMC labels · [original] shipped {V('paper_acc_math')}")
    concl.notes(
        "[1:00] Three takeaways. First, one execution does not pin down the portfolio: "
        f"{V('flip_kstar_pct')} percent of single score flips change k-star, and simulated re-runs at the noise rate "
        "measured on AMC change the members in every draw; the threshold rule and exact ties make curation this "
        "fragile. Second, routing helps, but less than reported: without test-based checkpoint selection the router "
        f"reaches {V('no_selection_acc_mean')} rather than {V('paper_acc_math')}, still {gain} points above the single "
        "workflow chosen on training data. Third, simulated score edits to one workflow move routed accuracy well "
        "beyond noise; cost and most description edits do not. On the right is what did not work: the real code "
        "edits never ran, validation-based checkpoint selection collapsed, our noise rate is borrowed from AMC, and "
        "Stage 3 cannot follow a changed portfolio, because only the shipped four workflows have test scores. The "
        "next step is repeated workflow executions and held-out data for breaking ties and choosing checkpoints.")

    # ---- 13 backup: correct title, shared member shown
    backup.text("Text 3", f"Backup · dropping {', '.join(F[:3])} or {F[3]} swaps 4 of 5 members")
    _, y6, _, h6 = backup.box("Text 6")
    backup.geom("Text 18", y=y6, h=h6, raw=True)
    backup.text("Text 18", "After removing any one of them", size=17)
    backup.fill("Shape 19", BLUE)                # F1 is kept: baseline colour
    backup.text("Text 29", f"Only F1 is kept · Jaccard overlap = {V('loo_min_jaccard')}")
    set_text(backup.clone("Text 29", "Text shipped", x=1.06, y=4.56, w=5.0, h=0.26),
             f"{', '.join(F)} = the shipped router's W1–W4", size=12, color=GREY, bold=False)
    banner(backup, "Text 31", f"The new set is another of the {V('ties_k5')} exactly tied k = 5 optima (same "
                              f"{V('cov_kstar')}% coverage), the only one without {F[0]}, {F[2]} or {F[3]}.")
    backup.footer(f"[ours] leave-one-out on all {V('pool_n_wf')} candidates · backup only")
    backup.notes(
        f"[0:00] Backup, only if asked. Removing any one of {', '.join(F[:3])} or {F[3]}, the four workflows of the "
        "shipped router, makes curation return F1, F3, F7, F20 and F26. Only F1 survives, a Jaccard overlap of "
        f"{V('loo_min_jaccard')}. This is the tie mechanism again: the new set is another of the six exactly tied "
        f"k = 5 optima, with the same {V('cov_kstar')} percent coverage. It is the only tied optimum without {F[0]}, "
        f"{F[2]} or {F[3]}; when {F[1]} is the one removed, it also wins the correlation tie-break over two others. "
        "It is not a better or worse portfolio.")

    recolor_text(prs)

    # ---- order: title, overview, paper, replication, hypothesis, ... ; renumber pages; course footer
    lst = prs.slides._sldIdLst
    ids = list(lst)
    for e in ids:
        lst.remove(e)
    for i in ORDER:
        lst.append(ids[i])
    for i, s in enumerate(prs.slides, 1):
        ed = Ed(s)
        ed.text(ed.find_at(12.01, 7.14), f"{i:02d}")
        ed.text(ed.find_at(0.75, 7.16), COURSE)


def git_original():
    """The deck as first committed (the team's hand-made version)."""
    rel = ORIG_REL
    shas = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", rel], cwd=REPO,
                          capture_output=True, text=True, check=True).stdout.split()
    assert shas, "original deck not found in git history: pass --src <team's original .pptx>"
    data = subprocess.run(["git", "show", f"{shas[-1]}:{rel}"], cwd=REPO, capture_output=True, check=True).stdout
    tmp = tempfile.NamedTemporaryFile(suffix=".pptx", delete=False)
    tmp.write(data)
    tmp.close()
    return tmp.name, shas[-1]


def export_pdf(path):
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        print("soffice not found: PDF not exported")
        return
    fc = subprocess.run(["fc-list", ":family=Inter"], capture_output=True, text=True).stdout
    if not fc.strip():
        print("WARNING: font 'Inter' not available to LibreOffice; the PDF will use a substitute font")
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run([soffice, f"-env:UserInstallation=file://{prof}", "--headless", "--convert-to", "pdf",
                        "--outdir", os.path.dirname(path), path], check=True, capture_output=True)
    print("wrote", os.path.splitext(path)[0] + ".pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="input deck (default: the version first committed to git)")
    ap.add_argument("--out", default=DECK)
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()
    src, sha = (a.src, None) if a.src else git_original()
    prs = Presentation(src)
    edit(prs)
    cp = prs.core_properties                     # document properties travel into the PDF
    cp.author = "Yoonkyo Jung, Heechan Yoon, Kien Vinh Ngo"
    cp.subject = "FlowBank course project: robustness study"
    fix_app_props(prs)
    prs.save(a.out)
    print(f"wrote {a.out} (from {'git ' + sha[:7] if sha else src})")
    if not a.no_pdf:
        export_pdf(a.out)


if __name__ == "__main__":
    main()
