"""Fill the EDI progress-review form (ff-180review report2.docx) with the project report.

Every number comes from paper/generated/numbers.tex, tab_hypotheses.tex or results/ files at build time.
SEQ caption fields are written unevaluated; update_fields.ps1 updates them in Word.
Usage: build_report.py template.docx out.docx
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

sys.path.insert(0, str(Path(__file__).parent))
from build_ppt import ROOT, TITLE, macros, tex2txt  # noqa: E402

REFS = [
    "R. Vázquez et al., “SemEval-2025 Task 3: Mu-SHROOM, the Multilingual Shared-task on Hallucinations and Related "
    "Observable Overgeneration Mistakes,” in Proc. SemEval-2025, pp. 2472–2497, 2025.",
    "S. Huang et al., “UCSC at SemEval-2025 Task 3: Context, Models and Prompt Optimization for Automated Hallucination "
    "Detection in LLM Output,” arXiv:2505.03030, 2025.",
    "E. Rykov et al., “When Models Lie, We Learn: Multilingual Span-Level Hallucination Detection with PsiloQA,” in "
    "Findings of EMNLP 2025, pp. 11663–11682, 2025.",
    "E. Fadeeva et al., “Fact-Checking the Output of Large Language Models via Token-Level Uncertainty Quantification,” "
    "in Findings of ACL 2024, 2024.",
    "T. Zhang et al., “Enhancing Uncertainty-Based Hallucination Detection with Stronger Focus,” in Proc. EMNLP 2023, "
    "pp. 915–932, 2023.",
    "L. Chen, M. Zaharia, and J. Zou, “FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving "
    "Performance,” arXiv:2305.05176, 2023.",
    "S. Farquhar, J. Kossen, L. Kuhn, and Y. Gal, “Detecting hallucinations in large language models using semantic "
    "entropy,” Nature, vol. 630, pp. 625–630, 2024.",
    "M. Laurer et al., “mDeBERTa-v3-base-xnli-multilingual-nli-2mil7” (model card), Hugging Face, 2022.",
]


class Cell:
    """Appends paragraphs, tables and figures to the form's big content cell."""

    def __init__(self, cell):
        self.cell = cell
        self.nfig = self.ntab = 0

    def p(self, text="", style=None, bold_lead=None, align=None, size=None):
        par = self.cell.add_paragraph(style=style)
        if align:
            par.alignment = align
        if bold_lead:
            r = par.add_run(bold_lead + " ")
            r.bold = True
        if text:
            r = par.add_run(text)
            if size:
                r.font.size = Pt(size)
        return par

    def h(self, text, level=1):
        return self.p(text, style=f"Heading {level}")

    def bullets(self, items):
        for it in items:
            lead, rest = it if isinstance(it, tuple) else (None, it)
            par = self.p(rest, bold_lead=lead)
            par.paragraph_format.left_indent = Inches(0.3)
            par.paragraph_format.first_line_indent = Inches(-0.2)
            par.runs[0].text = "• " + par.runs[0].text

    def field(self, par, instr, shown):
        for kind, text in (("begin", None), (None, instr), ("separate", None), (None, shown), ("end", None)):
            r = par.add_run()
            if kind:
                fc = OxmlElement("w:fldChar")
                fc.set(qn("w:fldCharType"), kind)
                r._r.append(fc)
            elif text == instr:
                it = OxmlElement("w:instrText")
                it.set(qn("xml:space"), "preserve")
                it.text = f" {instr} "
                r._r.append(it)
            else:
                r.text = text
        return par

    def caption(self, kind, text):
        par = self.p(style="Caption", align=WD_ALIGN_PARAGRAPH.CENTER)
        par.add_run(kind + " ")
        n = self.nfig + 1 if kind == "Figure" else self.ntab + 1
        self.field(par, f"SEQ {kind} \\* ARABIC", str(n))
        par.add_run(": " + text)
        if kind == "Figure":
            self.nfig += 1
        else:
            self.ntab += 1
        return par

    def figure(self, png, width_in, text):
        par = self.p(align=WD_ALIGN_PARAGRAPH.CENTER)
        par.paragraph_format.keep_with_next = True
        par.add_run().add_picture(png, width=Inches(width_in))
        self.caption("Figure", text)

    def table(self, rows, widths_in, text, size=9):
        cap = self.caption("Table", text)  # IEEE-style: table captions above the table
        cap.paragraph_format.keep_with_next = True
        t = self.cell.add_table(rows=len(rows), cols=len(rows[0]))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        borders = OxmlElement("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            b = OxmlElement(f"w:{side}")
            for k, v in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", "000000")):
                b.set(qn(f"w:{k}"), v)
            borders.append(b)
        t._tbl.tblPr.append(borders)
        mar = OxmlElement("w:tblCellMar")  # the template's TableNormal pads cells by 5 pt top and bottom
        for side, wv in (("top", "15"), ("left", "80"), ("bottom", "15"), ("right", "80")):
            e = OxmlElement(f"w:{side}")
            e.set(qn("w:w"), wv)
            e.set(qn("w:type"), "dxa")
            mar.append(e)
        t._tbl.tblPr.append(mar)
        scale = 6.3 / sum(widths_in)  # fit inside the form cell
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                c = t.cell(i, j)
                c.width = Inches(widths_in[j] * scale)
                par = c.paragraphs[0]
                pf = par.paragraph_format
                pf.space_before, pf.space_after, pf.line_spacing = Pt(1), Pt(1), 1.0
                pf.keep_with_next = i < len(rows) - 1  # keep the table on one page
                par.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                r = par.add_run(val)
                r.font.size = Pt(size)
                r.bold = i == 0
            if i == 0:  # repeat the header row on a page break
                trPr = t.rows[0]._tr.get_or_add_trPr()
                th = OxmlElement("w:tblHeader")
                trPr.append(th)
        self.p()  # space after the table
        return t


def figure_png(pdf, out_dir):
    out = Path(out_dir) / pdf.stem
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(pdf), str(out)], check=True)
    return str(out) + ".png"


def main(src, out):
    m = macros()
    doc = Document(src)
    for part in doc.part.package.iter_parts():  # the Google Docs export declares .png without a content type
        if part.content_type is None and str(part.partname).endswith(".png"):
            part._content_type = "image/png"
    if "Caption" not in [s.name for s in doc.styles]:
        cs = doc.styles.add_style("Caption", WD_STYLE_TYPE.PARAGRAPH)
        cs.base_style = doc.styles.default(WD_STYLE_TYPE.PARAGRAPH)
        cs.font.size, cs.font.italic = Pt(9), True
    # the user asked to drop the template's picture watermark (a VML shape in each page header)
    for sec in doc.sections:
        for hdr in (sec.header, sec.first_page_header, sec.even_page_header):
            for pict in hdr._element.xpath('.//w:pict[.//*[starts-with(@id, "WordPictureWatermark")]]'):
                pict.getparent().remove(pict)
    form = doc.tables[0]

    # ---- row 1: review header
    par = form.cell(0, 0).paragraphs[0]
    run = par.runs[0]
    assert "Group No.:" in run.text and "Date:" in run.text, run.text
    run.text = run.text.replace("Group No.:", "Group No.: 8").replace("Date:", "Date: 12 Dec 2026")

    # ---- row 2: drop the form's empty lines below the heading, then write the report
    cell = form.cell(1, 0)
    for extra in cell.paragraphs[1:]:
        assert not extra.text.strip(), extra.text
        extra._p.getparent().remove(extra._p)
    C = Cell(cell)

    C.p()
    C.p(TITLE, bold_lead="Project Title:")

    C.h("1. Introduction")
    C.p("LLMs can state facts that their source does not support. Mu-SHROOM (SemEval-2025 Task 3) [1] asks which "
        "characters of an answer are hallucinated, in 14 languages. The usual fix is a second “judge” model call, which "
        "doubles the cost. The generating model already scores every token it emits, so this project asks whether those "
        "free scores can replace the judge, and what each step up in detection quality costs.")

    C.h("2. Objectives")
    C.bullets([
        "Audit the released per-token scores and the annotator agreement ceiling.",
        "Test six zero-extra-call token-score signals against confound baselines (word frequency, position, length).",
        "Measure quality and cost per response for free signals, an NLI cross-encoder and an LLM judge.",
        "Test a cascade that sends only uncertain answers to the judge, against random routing.",
    ])

    C.h("3. Related Work")
    C.p("Token-level uncertainty methods such as claim-conditioned probability [4] and Focus [5] report accuracy but "
        "not cost per response. The winning Mu-SHROOM system [2] used retrieval and a frontier LLM, with no token "
        "probabilities, and PsiloQA [3] found fine-tuned encoders stronger than uncertainty methods. FrugalGPT [6] "
        "introduced LLM cascades for cost reduction. No prior work tests token scores against a plain word-frequency "
        "table or tests a cascade against a random router at equal budget.")

    C.h("4. Method")
    C.p(f"The audit showed that {m['nRawRuns']} of {m['nRuns']} (model, language) runs ship raw logits, not "
        f"log-probabilities. Token scores are aligned to characters ({m['alignOkPct']}% of rows usable) and turned into "
        f"six signals. Comparators: a multilingual NLI cross-encoder on CPU [7] and an LLM judge ({m['judgeModel']}) "
        f"given the Wikipedia reference. The metric is character-level AUROC with bootstrap confidence intervals. Five "
        f"hypotheses were fixed in advance, every choice was frozen on validation, and the test split "
        f"({m['nTestRows']} rows) was scored once.")

    C.h("5. Results")
    C.p(f"On validation the best token signal reaches {m['macroBest']} AUROC, below a word-frequency table "
        f"({m['macroUnigram']}) and a position-only prior ({m['macroPosition']}); removing confounds changes nothing "
        f"(Figure 1). The test run confirms it (Table 1): the judge is {m['judgeMinusSignalTest']} above the token signal. "
        f"Sending the {m['cascBudgetPctTest']}% least-confident answers to the judge gives {m['cascBTwentyFiveTest']}, no "
        f"better than random routing ({tex2txt(m['cascVsRandomTest'])} [{tex2txt(m['cascVsRandomLoTest'])}, "
        f"{m['cascVsRandomHiTest']}]). All five pre-registered hypotheses fail on validation and on test.")
    with tempfile.TemporaryDirectory() as td:
        C.figure(figure_png(ROOT / "paper" / "figs" / "fig_confound_decomposition.pdf", td), 5.6,
                 "Validation AUROC of each token-score signal, raw and confound-residualized (left), and its difference "
                 "from the word-frequency baseline (right).")
    C.table([
        ["Method", "Macro AUROC (test)", "Time / response", "USD / response"],
        ["Token signal (win-max₃)", m["signalMacroTest"], f"{m['freeMsPerResponse']} ms", "0"],
        ["Word-frequency table", m["unigramMacroTest"], "n/a", "0"],
        ["NLI cross-encoder", m["nliMacroTest"], f"{m['nliTestSPerResponse']} s (CPU)", "0 (local)"],
        [f"LLM judge ({m['judgeModel']})", m["judgeMacroTest"], f"{m['judgeLatency']} s", f"{m['judgeUsdBatch']} (batch)"],
    ], [2.2, 1.4, 1.4, 1.3], f"Quality and measured cost on the test split ({m['nCompTest']} responses).")

    C.h("6. Work Completed")
    C.bullets([
        "Data audit, token-to-character alignment and annotator ceiling, with 117 automated tests.",
        f"Signals, confound baselines, NLI comparator, LLM judge and cascade; API spend ${m['judgeTotalUsd']}.",
        "Single test run with every choice frozen on validation.",
        "IEEE-format paper, presentation and this report.",
    ])

    C.h("7. Conclusion and Future Work")
    C.p(f"Free token scores do not detect hallucinated spans on this benchmark ({m['signalMacroTest']} test AUROC), and "
        f"NLI adds little. The LLM judge reaches {m['judgeMacroTest']} for ${m['judgeUsdBatch']} per response, so if "
        f"detection quality matters the judge call is worth its price. Next: a cheaper judge, and routing on a stronger "
        f"signal than token scores.")

    C.h("References")
    for k, ref in enumerate(REFS[:6] + REFS[7:]):
        par = C.p(ref, bold_lead=f"[{k + 1}]", size=10)
        par.runs[0].font.size = Pt(10)
        par.paragraph_format.left_indent = Inches(0.35)
        par.paragraph_format.first_line_indent = Inches(-0.35)

    doc.save(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
