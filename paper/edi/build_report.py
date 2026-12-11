"""Fill the EDI progress-review form (ff-180review report2.docx) with the project report.

Every number comes from paper/generated/numbers.tex, tab_hypotheses.tex or results/ files at build time.
Fields (TOC, lists of figures/tables, SEQ captions) are written unevaluated; update_fields.ps1 updates them in Word.
Usage: build_report.py template.docx out.docx
"""
import copy
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

sys.path.insert(0, str(Path(__file__).parent))
from build_ppt import AUTHORS, LIT, ROLLS, ROOT, TITLE, hypothesis_rows, macros, tex2txt  # noqa: E402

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
    C.p(f"{TITLE} (Is the Judge Call Worth It? Cost-Calibrated Hallucination Detection from Token Log-Probabilities)",
        bold_lead="Project Title:")
    C.p("", bold_lead="Group Members:")
    for name, roll in zip(AUTHORS, ROLLS):
        C.p(f"{name} (Roll No. {roll})").paragraph_format.left_indent = Inches(0.3)
    C.p("CSE(AI)-B, Department of Computer Science Engineering (Artificial Intelligence), Vishwakarma Institute of "
        "Technology, Pune", bold_lead="Division:")
    C.p("Prof. Amol Patil", bold_lead="Project Guide:")

    C.p("Contents", bold_lead=None).runs[0].bold = True
    C.field(C.p(), 'TOC \\o "1-2" \\h \\z \\u', "Update field to build the table of contents.")
    C.p("List of Figures").runs[0].bold = True
    C.field(C.p(), 'TOC \\h \\z \\c "Figure"', "Update field to build the list of figures.")
    C.p("List of Tables").runs[0].bold = True
    C.field(C.p(), 'TOC \\h \\z \\c "Table"', "Update field to build the list of tables.")

    # ---- 1
    C.h("1. Introduction")
    C.p("A large language model (LLM) can answer a factual question fluently and still state facts that its source does "
        "not support. Detecting such hallucinations at the level of individual characters is the task set by Mu-SHROOM, "
        "SemEval-2025 Task 3 [1]: given an answer, mark which of its characters are hallucinated, in 14 languages.")
    C.p("The standard fix is a second model call. A “judge” model reads the answer together with a reference document "
        "and marks the unsupported spans, so every answer costs two calls. A cheaper path appears to exist: while "
        "generating, the model already assigns a score to every token it emits, and a model that is unsure should give "
        "lower scores to the tokens it invents. If those scores carry the signal, hallucination detection would come "
        "with zero extra model calls.")
    C.p("This project measures that exchange rate honestly. We price every alternative in measured wall-clock time and "
        "dollars per response, control for simple confounds such as word rarity and position, and test a cascade that "
        "sends only uncertain answers to the judge. The hypotheses were written down before any validation metric was "
        "computed, every choice was frozen on the validation split, and the test split was scored exactly once.")

    # ---- 2
    C.h("2. Problem Statement and Objectives")
    C.p("Problem statement: can the per-token scores that an LLM already produces replace a second verification call "
        "for character-level hallucination detection, and what does each step up in detection quality cost?")
    C.bullets([
        "Audit the Mu-SHROOM release and establish what the shipped per-token scores actually are.",
        "Measure the annotator agreement ceiling per language, so that every score has an anchor.",
        "Evaluate six zero-extra-call token-score signals against confound baselines (word frequency, content-word "
        "status, position, length, random).",
        "Measure the cost of every alternative on identical rows: free signals, a multilingual NLI cross-encoder and an "
        "LLM judge.",
        "Test a confidence-triggered cascade against a random router at equal budget.",
        "Report five pre-registered hypotheses (H1–H5) on validation and on a single test run.",
    ])

    # ---- 3
    C.h("3. Literature Review")
    for k, (title, authors, venue, year, summary, remark) in enumerate(LIT):
        C.h(f"3.{k + 1} {title}", 2)
        C.p(f"{authors}; {venue}; {year} [{k + 1}].")
        C.p(summary, bold_lead="Summary:")
        C.p(remark, bold_lead="Relevance to this project:")
    C.p("Gap. Uncertainty methods are benchmarked on accuracy rather than cost per response; no prior study tests "
        "whether a token score beats a plain word-frequency table or a position prior; shared-task systems report IoU "
        "rather than cost-matched comparisons on identical rows; and confidence-routed cascades have not been tested "
        "against a random router at equal budget. Sampling-based methods such as semantic entropy [7] need several "
        "extra generations per answer, the opposite of a zero-extra-call signal.")

    # ---- 4
    C.h("4. Dataset and Data Audit")
    C.h("4.1 Dataset", 2)
    C.p(f"Mu-SHROOM contains LLM answers to Wikipedia-grounded questions with per-annotator character-level "
        f"hallucination spans. Hallucination is content whose facts are not supported by a provided reference. We loaded "
        f"the released files and verified every fact used below from the data itself. The validation split has "
        f"{m['nValRows']} rows across {m['nLangsVal']} languages; the test split has {m['nTestRows']} rows across "
        f"{m['nLangsTest']} languages, {m['nLangsSurpriseTest']} of which ({m['langsSurpriseTest']}) plus Basque exist only "
        f"in the test set. All development used the validation split.")
    C.h("4.2 What the released “log-probabilities” are", 2)
    C.p(f"Each row holds one scalar per token, never a vocabulary distribution. Across {m['nModels']} generating models "
        f"and {m['nRuns']} (model, language) runs, {m['nRawRuns']} runs carry raw, unnormalized logits (per-run medians "
        f"from {tex2txt(m['rawMedianMin'])} to {m['rawMedianMax']}); only {m['nLogprobRuns']} runs carry true "
        f"log-probabilities, all of them Swedish. Entropy-family methods (predictive entropy, top-k entropy, margins) "
        f"therefore cannot be computed from the release and were not substituted.")
    C.h("4.3 Token-to-character alignment", 2)
    C.p(f"Gold offsets are Python character indices. Tokens arrive in three surface conventions (SentencePiece pieces, "
        f"byte-level BPE and plain pieces); we decode each token to bytes, handle invalid sequences the way Python's "
        f"decoder does, and map characters back to the token that produced them. {m['alignOkPct']}% of the "
        f"{m['nRowsAll']} released rows meet the 90% coverage threshold; {m['nFlaggedVal']} validation rows from one "
        f"Hindi model are excluded and counted, not dropped silently.")
    C.h("4.4 Annotator ceiling", 2)
    C.p(f"We computed agreement among the human annotators themselves. The leave-one-annotator-out IoU on validation "
        f"ranges from {m['looMinVal']} to {m['looMaxVal']} (macro {m['looMacroVal']}; {m['looMacroTest']} on the test "
        f"split), and Krippendorff's α from {m['alphaMinVal']} to {m['alphaMaxVal']}. The ceiling is low and uneven, so "
        f"per-language comparisons must be read against it. We also found that the Spanish validation soft labels were "
        f"aggregated from only 3 of the 6 listed annotators: a size-3 subset reproduces the official probabilities on "
        f"{m['nSubsetES']} of 50 rows.")

    # ---- 5
    C.h("5. Methodology")
    C.h("5.1 Token-score signals and confound baselines", 2)
    C.p("Each token's score is negated so that a higher value means more suspicion, z-scored within the response, and "
        "projected onto characters. Six signals are derived from it: the raw score, the z-score, the within-response "
        "rank and windowed maxima over 3, 5 and 10 tokens. The confound baselines never see the model's scores: "
        "unigram frequency (Zipf frequency from wordfreq; jieba for Chinese), content-word status (stopword lists), "
        "relative position in the answer, answer length, and a seeded random draw.")
    C.h("5.2 NLI cross-encoder", 2)
    C.p(f"A multilingual XNLI cross-encoder (mDeBERTa-v3 [8]) runs on CPU. Each answer is split into sentences, the "
        f"Wikipedia reference is cut into 600-character chunks, and the four chunks with the highest overlap serve as "
        f"premises. The character-level score is one minus the maximum entailment probability. It cost "
        f"{m['nliSPerResponse']} s per response on the laptop CPU and {m['nliTestSPerResponse']} s per response on a "
        f"{m['nliTestThreads']}-thread cloud CPU for the test run.")
    C.h("5.3 LLM judge", 2)
    C.p(f"The judge ({m['judgeModel']}) receives the reference document (truncated at {m['judgeMaxRefChars']} "
        f"characters), the question and the answer, and returns the unsupported spans as verbatim quotes in a "
        f"schema-constrained JSON output. Two prompt variants were compared on validation and the better one (claim "
        f"decomposition) was frozen for the test run. Calls went through the Message Batches API at half price: "
        f"${m['judgeUsdBatch']} per response, or ${m['judgeUsdSync']} synchronously, at {m['judgeLatency']} s latency. "
        f"There were {m['judgeParseFail']} parse failures.")
    C.h("5.4 Confidence-triggered cascade", 2)
    C.p("The cascade scores every answer with the free signal and escalates only the answers inside an uncertainty band "
        "to the judge. Quality is recorded as a function of the realized judge-call budget, and the falsifier is a "
        "random router at the same budget: if confidence routing does not beat random routing, the cascade is "
        "worthless. The band was fixed on validation before the test run.")
    C.h("5.5 Evaluation protocol", 2)
    C.p("The headline metric is character-level AUROC pooled within each language, with 95% confidence intervals from a "
        "1,000-resample bootstrap over responses; macro averages weight languages equally. Every number comes from a "
        "committed script whose output directory records the code version, seed, arguments and input hashes.")

    # ---- 6
    C.h("6. Results")
    C.h("6.1 Free signals on validation", 2)
    C.p(f"The best token-score signal, a windowed maximum over three tokens, reaches a macro AUROC of {m['macroBest']} "
        f"on validation, where 0.5 is chance. A word-frequency table that never sees the model reaches "
        f"{m['macroUnigram']}, so the paired difference is {tex2txt(m['deltaMacroBest'])}. The position of a character "
        f"in the answer alone reaches {m['macroPosition']}, better than every token signal. Swedish, the only language "
        f"with true log-probabilities, gives {m['svBest']}. Regressing out frequency, content-word status, position and "
        f"length leaves the best signal at {m['residMacroBest']} (Figure 1).")
    with tempfile.TemporaryDirectory() as td:
        C.figure(figure_png(ROOT / "paper" / "figs" / "fig_confound_decomposition.pdf", td), 6.2,
                 "Confound decomposition on validation. Left: raw and confound-residualized AUROC of each token-score "
                 "signal. Right: paired AUROC difference against the unigram-frequency baseline; the dashed line is the "
                 "pre-registered +0.05 threshold.")

        C.h("6.2 Cost and quality on the test set", 2)
        C.p(f"The single test run scored {m['nCompTest']} responses in the {m['nCompLangsTest']} validation languages "
            f"with all four methods (Table 1). The judge reaches {m['judgeMacroTest']}, {m['judgeMinusSignalTest']} above "
            f"the token signal (95% CI {tex2txt(m['judgeMinusSignalLoTest'])} to {m['judgeMinusSignalHiTest']}). The NLI "
            f"comparator adds {m['nliMinusSignalTest']}. Routing the {m['cascBudgetPctTest']}% least-confident answers to "
            f"the judge yields {m['cascBTwentyFiveTest']}, between the floor of {m['cascFloorTest']} and the ceiling of "
            f"{m['cascCeilTest']}, and differs from random routing by {tex2txt(m['cascVsRandomTest'])} "
            f"[{tex2txt(m['cascVsRandomLoTest'])}, {m['cascVsRandomHiTest']}].")
        C.table([
            ["Method", "Macro AUROC (test)", "95% CI", "Time / response", "USD / response"],
            ["Token signal (win-max₃)", m["signalMacroTest"], f"[{m['signalLoTest']}, {m['signalHiTest']}]",
             f"{m['freeMsPerResponse']} ms (all six signals)", "0"],
            ["Word-frequency table", m["unigramMacroTest"], f"[{m['unigramLoTest']}, {m['unigramHiTest']}]", "n/a", "0"],
            ["NLI cross-encoder", m["nliMacroTest"], f"[{m['nliLoTest']}, {m['nliHiTest']}]",
             f"{m['nliTestSPerResponse']} s (CPU)", "0 (local)"],
            [f"LLM judge ({m['judgeModel']})", m["judgeMacroTest"], f"[{m['judgeLoTest']}, {m['judgeHiTest']}]",
             f"{m['judgeLatency']} s", f"{m['judgeUsdBatch']} (batch)"],
        ], [1.9, 1.1, 1.1, 1.5, 1.1], "Detection quality and measured cost per response on the test split "
                                       "(validation languages, identical rows).")

        C.h("6.3 Per-language results on the test set", 2)
        df = pd.read_csv(ROOT / "results" / "t7_eval_test" / "test_per_lang.csv").sort_values("lang")
        # languages as columns: a short table, since Word cannot keep a nested table on one page
        rows = [["Method", *df.lang, "Macro (10)", f"Macro ({m['nLangsAllTest']})"]]
        for col, name, k in (("signal", "Token signal", "signal"), ("unigram", "Word freq.", "unigram"),
                             ("nli", "NLI", "nli"), ("judge", "LLM judge", "judge")):
            rows.append([name, *(f"{v:.3f}" for v in df[col]), m[f"{k}MacroTest"], m[f"{k}MacroAllTest"]])
        C.p(f"The judge leads in every language (Table 2). On the three languages never seen during development "
            f"({m['langsSurpriseTest']}), the token signal reaches {m['signalMacroSurpriseTest']} and the judge "
            f"{m['judgeMacroSurpriseTest']}. Basque is absent because no Basque word-frequency resource exists. Macro (10) "
            f"averages the validation languages; Macro ({m['nLangsAllTest']}) averages all languages in the table.")
        C.table(rows, [0.9] + [0.37] * len(df) + [0.55, 0.55], "Per-language character-level AUROC on the test split.",
                size=7)

        C.h("6.4 Tokenizer fertility", 2)
        C.p(f"Hypothesis H4 predicted that the signal would weaken in languages the tokenizer splits into more pieces. "
            f"Fertility ranges from {m['fertMinLang']} to {m['fertMaxLang']} tokens per character, yet the Spearman "
            f"correlation with per-language AUROC is {tex2txt(m['hFourRhoVal'])} on validation (p = {m['hFourPVal']}) and "
            f"{tex2txt(m['hFourRhoTest'])} on test (p = {m['hFourPTest']}) (Figure 2).")
        C.figure(figure_png(ROOT / "paper" / "figs" / "fig_fertility.pdf", td), 6.2,
                 "Per-language validation AUROC of the best token-score signal and of the z-scored signal against "
                 "measured tokenizer fertility, with Spearman ρ and its bootstrap interval.")

    C.h("6.5 Pre-registered hypotheses", 2)
    hr = hypothesis_rows()
    C.p("All five pre-registered hypotheses fail, on validation and on the single test run (Table 3). This negative "
        "result is reported as measured.")
    C.table([["ID", "Hypothesis", "Validation", "Test (single run)"]] + hr, [0.4, 1.9, 2.2, 2.2],
            "Pre-registered hypotheses and their outcomes.")

    # ---- 7
    C.h("7. Work Completed in This Review Period")
    C.bullets([
        ("Data audit and alignment:", "loaded and verified the Mu-SHROOM release; built and fuzz-tested the "
                                      "token-to-character alignment."),
        ("Annotator ceiling:", "computed per-language agreement and found the Spanish soft-label aggregation issue."),
        ("Signals and confounds:", "implemented six token-score signals, five confound baselines and residualization."),
        ("Comparators:", f"ran the NLI cross-encoder on both splits and the LLM judge on validation and test "
                         f"(total API spend ${m['judgeTotalUsd']})."),
        ("Cascade:", "implemented the confidence-triggered cascade with a random-router falsifier."),
        ("Single test run:", "scored the test split once with every choice frozen on validation."),
        ("Software quality:", "117 automated tests; every result directory carries a manifest with code version, seed "
                              "and input hashes."),
        ("Deliverables:", "research paper in IEEE conference format, end-semester presentation and this report."),
    ])

    # ---- 8
    C.h("8. Limitations")
    C.bullets([
        "For most runs the released score is a raw logit, so entropy-based, CCP and Focus methods could not be "
        "computed; the result does not refute them.",
        "A named-entity confound was pre-registered but could not be computed, as no multilingual NER model was "
        "available.",
        "Annotation quality varies by language, so per-language comparisons must be read against the annotator "
        "ceiling.",
        "One NLI model, one judge model with one frozen prompt, and one cascade design were evaluated.",
        "Hallucination here is reference-grounded; Mu-SHROOM does not label general factuality.",
    ])

    # ---- 9
    C.h("9. Conclusion and Future Work")
    C.p(f"The free signal fails on this benchmark. Token scores reach {m['signalMacroTest']} AUROC on the test split, "
        f"no better than a word-frequency table ({tex2txt(m['signalMinusUnigramTest'])}). A multilingual NLI "
        f"cross-encoder buys little ({m['nliMacroTest']}). One call to an LLM judge with the reference supplied "
        f"reaches {m['judgeMacroTest']} for ${m['judgeUsdBatch']} per response in batch, and routing only "
        f"low-confidence answers to it does no better than random routing. If detection quality matters, the judge "
        f"call is worth its price.")
    C.p("Future work: a cheaper judge model would move the cost axis, and a cascade routed on a stronger signal than "
        "these token scores could still recover part of the judge's quality at lower cost.")

    C.h("References")
    for k, ref in enumerate(REFS):
        par = C.p(ref, bold_lead=f"[{k + 1}]")
        par.paragraph_format.left_indent = Inches(0.35)
        par.paragraph_format.first_line_indent = Inches(-0.35)
    C.p()

    doc.save(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
