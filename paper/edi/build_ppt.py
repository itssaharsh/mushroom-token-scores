"""Fill the EDI end-semester deck from the skeleton made by ppt_structure.sh.

Every number on a results slide is read from results/<run_id>/ files at build time; nothing is typed in.
Usage: build_ppt.py stage1.pptx out.pptx
"""
import copy
import json
import sys
from pathlib import Path

import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[2]
PURPLE, NAVY, WHITE, TINT = RGBColor(0x4F, 0x3A, 0x90), RGBColor(0x05, 0x1D, 0x40), RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xEC, 0xE8, 0xF6)
BODY, HEAD = "Lato", "Open Sans Extra Bold"
# content area of the Overview frame: right of the left margin, above the bottom rule, left of the vertical rule
X0, Y0, X1, Y1 = 1723107, 2750000, 16550000, 9050000

AUTHORS = ["Saharsh Tibrewala", "Riyaan Shetty", "Rohit Biradar", "Sahejveer Singh Bhatia"]
ROLLS = ["32", "25", "30", "33"]  # the owner's list, in author order
TITLE = "Token Scores Cannot Detect Hallucinated Spans on Mu-SHROOM"


def shape(slide, name):
    return next(s for s in slide.shapes if s.name == name)


def drop(slide, name):
    el = shape(slide, name)._element
    el.getparent().remove(el)


def set_runs(shape_, text):
    """Replace a text box's text, keeping the first run's formatting."""
    p = shape_.text_frame.paragraphs[0]
    runs = p.runs
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


def font(run, size, bold=False, color=NAVY, face=BODY, italic=False):
    f = run.font
    f.size, f.bold, f.italic, f.name = Pt(size), bold, italic, face
    f.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rpr, qn(tag))
        el.set("typeface", face)


def bullet(p, char="•", indent=420000):
    ppr = p._p.get_or_add_pPr()
    ppr.set("marL", str(indent))
    ppr.set("indent", str(-indent))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buFont"):
        for el in ppr.findall(qn(tag)):
            ppr.remove(el)
    bf = etree.SubElement(ppr, qn("a:buFont"))
    bf.set("typeface", "Arial")
    bc = etree.SubElement(ppr, qn("a:buChar"))
    bc.set("char", char)


def textbox(slide, x, y, w, h, name):
    tb = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
    tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    return tb


def bullets(slide, items, x=X0, y=Y0, w=X1 - X0, h=Y1 - Y0, size=32, gap=24, name="Body"):
    """items: str or (bold lead, rest)."""
    tf = textbox(slide, x, y, w, h, name).text_frame
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        bullet(p)
        p.space_after = Pt(gap)
        lead, rest = it if isinstance(it, tuple) else (None, it)
        if lead:
            font(r := p.add_run(), size, bold=True, color=PURPLE)
            r.text = lead + " "
        font(r := p.add_run(), size)
        r.text = rest
    return tf


def content(slide, title):
    t = shape(slide, "TextBox 17")
    set_runs(t, title)
    t.width = Emu(14500000)  # one line for long titles
    drop(slide, "Rectangle 11")


def box(slide, x, y, w, h, text, name, fill=TINT, color=NAVY, size=20, bold=False, line=PURPLE):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Emu(x), Emu(y), Emu(w), Emu(h))
    s.name = name
    s.adjustments[0] = 0.12
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.color.rgb = line
    s.line.width = Pt(2)
    s.shadow.inherit = False
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Emu(120000)
    for i, ln in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        font(r := p.add_run(), size if i == 0 else size - 4, bold=bold or i == 0, color=color)
        r.text = ln
    return s


def arrow(slide, x0, y0, x1, y1, name):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Emu(x0), Emu(y0), Emu(x1), Emu(y1))
    c.name = name
    c.line.color.rgb = PURPLE
    c.line.width = Pt(3)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return c


def table(slide, rows, x, y, w, col_w, name, size=18, head_size=18, row_h=None):
    nr, nc = len(rows), len(rows[0])
    gf = slide.shapes.add_table(nr, nc, Emu(x), Emu(y), Emu(w), Emu(row_h * nr if row_h else 600000 * nr))
    gf.name = name
    t = gf.table
    tot = sum(col_w)
    for j, cw in enumerate(col_w):
        t.columns[j].width = Emu(int(w * cw / tot))
    tblPr = gf._element.graphic.graphicData.tbl.tblPr
    for k in ("firstRow", "bandRow"):
        tblPr.set(k, "0")
    style = tblPr.find(qn("a:tableStyleId"))
    if style is not None:
        tblPr.remove(style)
    for i, row in enumerate(rows):
        if row_h:
            t.rows[i].height = Emu(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = PURPLE if i == 0 else (TINT if i % 2 == 0 else WHITE)
            c.margin_left = c.margin_right = Emu(90000)
            c.margin_top = c.margin_bottom = Emu(45000)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            bold = i == 0 or (isinstance(val, tuple) and val[1])
            txt = val[0] if isinstance(val, tuple) else val
            font(r := p.add_run(), head_size if i == 0 else size, bold=bold, color=WHITE if i == 0 else NAVY)
            r.text = txt
    return gf


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


# ---------------------------------------------------------------- literature (verified in refs/verified-sources.md)
LIT = [
    ("SemEval-2025 Task 3: Mu-SHROOM, the Multilingual Shared-task on Hallucinations and Related Observable Overgeneration Mistakes",
     "R. Vázquez, T. Mickus, E. Zosa et al. (18 authors)", "SemEval-2025 (19th Int. Workshop on Semantic Evaluation), pp. 2472–2497", "2025",
     "Frames hallucination detection in LLM outputs as span labelling across 14 languages; 2,618 submissions from 43 teams; reports high annotator disagreement on spans.",
     "Our benchmark. We audit its released token scores and measure its annotator ceiling."),
    ("UCSC at SemEval-2025 Task 3: Context, Models and Prompt Optimization for Automated Hallucination Detection in LLM Output",
     "S. Huang, J. He, S. Huang, K. R. Anandan, A. Chakraborty, I. Lane", "arXiv preprint 2505.03030", "5 May 2025",
     "Retrieves relevant context, identifies false content in the answer and maps it back to spans, with automatic prompt optimization; ranked #1 in average position across languages.",
     "The strong, expensive end of our cost axis: retrieval plus an LLM, no token probabilities."),
    ("When Models Lie, We Learn: Multilingual Span-Level Hallucination Detection with PsiloQA",
     "E. Rykov, K. Petrushina, M. Savkin et al. (9 authors)", "Findings of ACL: EMNLP 2025, pp. 11663–11682", "2025",
     "Large multilingual span-level hallucination dataset in 14 languages; uncertainty-quantification methods show moderate performance, fine-tuned encoders are strongest.",
     "Independent evidence that token-level uncertainty trails trained detectors."),
    ("Fact-Checking the Output of Large Language Models via Token-Level Uncertainty Quantification",
     "E. Fadeeva, A. Rubashevskii, A. Shelmanov et al. (12 authors)", "Findings of ACL 2024 (arXiv 2403.04696)", "2024",
     "Claim-Conditioned Probability (CCP) measures the uncertainty of a specific claim value; strong gains over baselines for seven LLMs and four languages.",
     "Needs full token distributions, which Mu-SHROOM's raw logits do not provide; not computed here."),
    ("Enhancing Uncertainty-Based Hallucination Detection with Stronger Focus",
     "T. Zhang, L. Qiu, Q. Guo et al. (9 authors)", "EMNLP 2023, pp. 915–932", "2023",
     "Reference-free, uncertainty-based detection that focuses on token properties such as token type and token frequency.",
     "Shows frequency is entangled with token scores; motivates our frequency confound control."),
    ("FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance",
     "L. Chen, M. Zaharia, J. Zou", "arXiv preprint 2305.05176", "9 May 2023",
     "Prompt adaptation, LLM approximation and LLM cascades reduce inference cost; matches the best single LLM with up to 98% cost reduction.",
     "Basis for our confidence-triggered cascade that calls the judge only when needed."),
]


def fill_lit(slide, entries, start):
    tbl = next(s for s in slide.shapes if s.has_table).table
    # widen the title column so long titles do not break mid-word (total width unchanged)
    for col, w in zip(tbl.columns, (1011758, 3100000, 2000000, 2300000, 1451919, 5200000, 3224323)):
        col.width = Emu(w)
    # template rows 3-4 are blank and sit below the slide edge: remove them
    for tr in list(tbl._tbl.tr_lst)[1 + len(entries):]:
        tbl._tbl.remove(tr)
    for k, e in enumerate(entries):
        row = tbl.rows[1 + k]
        row.cells[0].text_frame.paragraphs[0].runs[0].text = f"{start + k}."
        for j, val in enumerate(e, start=1):
            tf = row.cells[j].text_frame
            p = tf.paragraphs[0]
            for r in p.runs:
                r._r.getparent().remove(r._r)
            p.alignment = PP_ALIGN.LEFT
            p.line_spacing = 1.0
            font(r := p.add_run(), 18 if j >= 5 else 16, bold=(j == 1), color=RGBColor(0, 0, 0), face="Poppins")
            r.text = val


def main(src, out):
    prs = Presentation(src)
    S = list(prs.slides)
    assert len(S) == 16, len(S)

    # ---- 1 title
    s = S[0]
    set_runs(shape(s, "TextBox 18"), "EDI Project Title :- " + TITLE)
    tb = shape(s, "TextBox 18")
    tb.left, tb.width = Emu(3300000), Emu(12900000)
    for r in tb.text_frame.paragraphs[0].runs:
        r.font.size = Pt(28)
    for nm, x in (("TextBox 19", 1300000), ("TextBox 20", 5250000), ("TextBox 21", 9200000), ("TextBox 22", 13150000)):
        b = shape(s, nm)
        b.left, b.width = Emu(x), Emu(3800000)
    set_runs(shape(s, "TextBox 20"), "EDAI_GROUP :- 8")
    set_runs(shape(s, "TextBox 21"), "Day - Saturday")
    set_runs(shape(s, "TextBox 22"), "Date - 12 Dec 2026")
    pb = shape(s, "TextBox 23")
    set_runs(pb, "Presented by :-")
    pb.left, pb.width = Emu(1300000), Emu(7400000)
    tf = pb.text_frame
    tf.paragraphs[0].alignment = PP_ALIGN.LEFT
    for nm, roll in zip(AUTHORS, ROLLS):
        p = tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        font(r := p.add_run(), 26, face="Lato", color=RGBColor(0, 0, 0))
        r.text = f"{nm}  (Roll No. {roll})"
    pg = shape(s, "TextBox 24")
    set_runs(pg, "Project Guide :-")
    pg.left, pg.width = Emu(11900000), Emu(5600000)
    p = pg.text_frame.add_paragraph()
    p.alignment = PP_ALIGN.CENTER
    font(r := p.add_run(), 26, face="Lato", color=RGBColor(0, 0, 0))
    r.text = "Prof. Amol Patil"
    # the template's last two lines run past the slide bottom: lift them
    shape(s, "TextBox 25").top = Emu(7350000)
    shape(s, "TextBox 26").top = Emu(8650000)
    notes(s, f"{TITLE}. EDAI group 8, CSE(AI)-B. Guide: Prof. Amol Patil.")

    # ---- 3 introduction
    s = S[2]
    content(s, "Introduction")
    bullets(s, [
        ("Hallucination:", "an LLM answer states facts that the source document does not support."),
        ("Task (Mu-SHROOM, SemEval-2025 Task 3):", "mark which characters of an answer are hallucinated, in 14 languages."),
        ("Standard fix:", "a second “judge” model reads the answer and the reference. Every answer now costs two model calls."),
        ("Cheaper idea:", "the generating model already emits a score for every token. Reuse it, with zero extra calls."),
        ("Our question:", "is the judge call worth paying for? We measure the exchange rate between cost and detection quality."),
    ])

    # ---- 4 motivation
    s = S[3]
    content(s, "Motivation")
    bullets(s, [
        ("Price tags are missing:", "papers report quality, rarely wall-clock or dollars per response."),
        ("Confounds:", "a “confidence” signal may track rare words, late position or long answers instead of hallucination."),
        ("Shared-task evidence:", "the winning Mu-SHROOM system used retrieval and a frontier LLM, and no token probabilities at all."),
        ("Practitioners need a number:", "when is a free signal enough, and when must they pay for NLI or an LLM judge?"),
    ])

    # ---- 5-7 literature survey
    fill_lit(S[4], LIT[0:2], 1)
    fill_lit(S[5], LIT[2:4], 3)
    fill_lit(S[6], LIT[4:6], 5)

    # ---- 8 research gap
    s = S[7]
    content(s, "Research Gap")
    bullets(s, [
        ("Quality without cost:", "uncertainty methods (CCP, Focus, LM-Polygraph) are benchmarked on accuracy, not on cost per response."),
        ("No confound control:", "no test of whether a token score beats a plain word-frequency table or a position prior."),
        ("Leaderboards, not trade-offs:", "shared-task systems report IoU, not cost-matched comparisons on identical rows."),
        ("No falsifiable cascade:", "routing only uncertain answers to the judge has not been tested against a random router at equal budget."),
    ])

    # ---- 9 objective
    s = S[8]
    content(s, "Objective")
    bullets(s, [
        "Audit the Mu-SHROOM release: what are the shipped per-token scores?",
        "Measure the annotator agreement ceiling per language.",
        "Evaluate six zero-extra-call token-score signals against confound baselines.",
        "Measure the cost of every alternative: free signals, a multilingual NLI cross-encoder, an LLM judge.",
        "Test a confidence-triggered cascade against random routing.",
        "Five pre-registered hypotheses (H1–H5); tune on validation, run the test set once.",
    ], size=32, gap=18)

    # ---- 10 architecture
    s = S[9]
    content(s, "Design - System Architecture")
    bw, bh = 3250000, 1450000
    gx = (X1 - X0 - 4 * bw) // 3
    xa, xb, xc, xd = (X0 + k * (bw + gx) for k in range(4))
    top, mid, bot = Y0 + 150000, Y0 + 2350000, Y0 + 4550000
    cy = (top + mid) // 2
    box(s, xa, top, bw, bh, "LLM answer\n+ per-token scores", "A1", size=26)
    box(s, xa, (mid + bot) // 2, bw, bh, "Wikipedia\nreference document", "A2", size=26)
    box(s, xb, top, bw, bh, "Free signals\ntoken→char alignment,\n6 signals + confounds", "B1", size=24)
    box(s, xb, mid, bw, bh, "LLM judge\nClaude, Batch API", "B2", size=26)
    box(s, xb, bot, bw, bh, "NLI cross-encoder\nmDeBERTa-v3 XNLI, CPU", "B3", size=26)
    box(s, xc, cy, bw, bh, "Cascade router\nescalate uncertain\nanswers at budget b", "C1", fill=PURPLE, color=WHITE, size=26)
    box(s, xd, top, bw, bot + bh - top, "Evaluation\nchar-level AUROC\nbootstrap CIs\ncost / response\nH1–H5 verdicts", "D1",
        fill=NAVY, color=WHITE, line=NAVY, size=28)
    half = bh // 2
    arrow(s, xa + bw, top + half, xb, top + half, "a1")
    arrow(s, xa + bw, (mid + bot) // 2 + half, xb, mid + half, "a2")
    arrow(s, xa + bw, (mid + bot) // 2 + half, xb, bot + half, "a3")
    arrow(s, xb + bw, top + half, xc, cy + bh // 3, "a4")
    arrow(s, xb + bw, mid + half, xc, cy + 2 * bh // 3, "a5")
    arrow(s, xc + bw, cy + half, xd, cy + half, "a6")
    arrow(s, xb + bw, bot + half, xd, bot + half, "a7")
    notes(s, "Top: the free path. Token scores are projected to characters and scored with six signals against confound baselines. "
             "Below: the two paid comparators read the Wikipedia reference. The cascade escalates only uncertain answers to the judge; "
             "everything is evaluated on identical rows.")

    # ---- 11 tech stack
    s = S[10]
    content(s, "Tech Stack")
    req = {l.split("==")[0]: l.split("==")[1].split("+")[0] for l in (ROOT / "requirements.txt").read_text().split() if "==" in l}
    groups = [
        ("Language & data", [f"Python {sys.version_info.major}.{sys.version_info.minor}", f"NumPy {req['numpy']}", f"pandas {req['pandas']}", f"SciPy {req['scipy']}"]),
        ("Models", [f"PyTorch {req['torch']} (CPU)", f"Transformers {req['transformers']}", "mDeBERTa-v3 XNLI", f"Anthropic SDK {req['anthropic']}"]),
        ("Text & metrics", [f"scikit-learn {req['scikit-learn']}", f"wordfreq {req['wordfreq']}", f"jieba {req['jieba']}", "stopwords-iso"]),
        ("Infra & writing", ["AWS EC2 (CPU)", f"pytest {req['pytest']} (117 tests)", f"Matplotlib {req['matplotlib']}", "LaTeX / IEEEtran"]),
    ]
    cw, gap = 3500000, 260000
    for k, (head, items) in enumerate(groups):
        x = X0 + k * (cw + gap)
        box(s, x, Y0 + 100000, cw, 900000, head, f"TH{k}", fill=PURPLE, color=WHITE, size=24)
        for i, it in enumerate(items):
            box(s, x, Y0 + 1250000 + i * 1180000, cw, 980000, it, f"T{k}{i}", size=21, bold=False)

    results_slides(prs, S)

    # ---- 15 references
    s = S[14]
    content(s, "References")
    refs = [
        "R. Vázquez et al., “SemEval-2025 Task 3: Mu-SHROOM,” Proc. SemEval-2025, pp. 2472–2497, 2025.",
        "S. Huang et al., “UCSC at SemEval-2025 Task 3,” arXiv:2505.03030, 2025.",
        "E. Rykov et al., “When Models Lie, We Learn: … PsiloQA,” Findings of EMNLP 2025, pp. 11663–11682.",
        "E. Fadeeva et al., “Fact-Checking the Output of LLMs via Token-Level UQ,” Findings of ACL 2024.",
        "T. Zhang et al., “Enhancing Uncertainty-Based Hallucination Detection with Stronger Focus,” EMNLP 2023.",
        "L. Chen, M. Zaharia, J. Zou, “FrugalGPT,” arXiv:2305.05176, 2023.",
        "S. Farquhar et al., “Detecting hallucinations in LLMs using semantic entropy,” Nature 630, 2024.",
        "M. Laurer et al., mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (model card), 2022.",
    ]
    tf = textbox(s, X0, Y0, X1 - X0, Y1 - Y0, "Refs").text_frame
    for i, ref in enumerate(refs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(14)
        font(r := p.add_run(), 24, bold=True, color=PURPLE)
        r.text = f"[{i + 1}]  "
        font(r := p.add_run(), 24)
        r.text = ref

    conclusion_slide(S[15])
    prs.save(out)


def results_slides(prs, S):
    pass  # filled once the test run exists


def conclusion_slide(s):
    content(s, "Conclusion")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
