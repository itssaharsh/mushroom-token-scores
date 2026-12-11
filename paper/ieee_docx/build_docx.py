#!/usr/bin/env python3
"""LaTeX (IEEEtran conference) -> Word, filling the OFFICIAL IEEE conference Word template.

Usage:
  python build_docx.py --tex ../final.tex --template conference-template-letter.docx \
         --out paper-IEEE.docx [--pdf paper-IEEE.pdf]

Pipeline (everything is regenerated from the LaTeX sources on every run; no number is typed here):
  1. copy the paper dir to a temp dir and run `latexmk -pdf` there (gives the IEEEtran-formatted .bbl);
  2. pandoc reads the (macro-expanded) LaTeX -> JSON AST;
  3. the AST is written into the template package using the template's OWN named styles
     (papertitle, Author, Abstract, Keywords, Heading1-5, BodyText, tablehead, tablecolhead, tablecopy,
     figurecaption, references). The template is OOXML *strict*, so XML is written directly in the
     strict namespaces (python-docx cannot open strict files);
  4. optional --pdf: Word (Windows host, PowerShell COM) renders the PDF.
Needs: pandoc>=3, latexmk, pdftoppm. Optional venv deps: see requirements.txt (lxml, only for a well-formedness check).
"""
import argparse, json, re, shutil, struct, subprocess, sys, tempfile, zipfile
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
W_NS = 'http://purl.oclc.org/ooxml/wordprocessingml/main'
R_NS_IMG = 'http://purl.oclc.org/ooxml/officeDocument/relationships/image'
BODY_W = 612 - 2 * 45.35          # one-column width inside body margins (pt)
COL_W = (BODY_W - 18) / 2         # two-column width (pt)
WARN = []


def warn(msg):
    WARN.append(msg)
    print('WARNING:', msg, file=sys.stderr)


# ----------------------------------------------------------------------------- LaTeX build + preprocess
def latex_build(tex: Path, work: Path):
    src = tex.parent
    shutil.copytree(src, work, ignore=shutil.ignore_patterns('ieee_docx', '*.aux', '*.log', '*.out', '*.bbl', '*.blg',
                                                             '*.fls', '*.fdb_latexmk', 'main.*', 'final.pdf', 'build.*'))
    r = subprocess.run(['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', tex.name],
                       cwd=work, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit('latexmk failed:\n' + r.stdout[-3000:])
    bbl = work / (tex.stem + '.bbl')
    if not bbl.exists():
        sys.exit('no .bbl produced')
    return bbl


def roman(n):
    out = ''
    for v, s in [(10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')]:
        while n >= v:
            out += s; n -= v
    return out


def preprocess(t):
    """Return (tex for pandoc, section label->number, float list [(kind, star, label)])."""
    sec, sub, labels = 0, 0, {}
    for m in re.finditer(r'\\(sub)?section\*?\{[^}]*\}\s*(?:\\label\{([^}]*)\})?|\\(?:sub)?section\*?\{', t):
        pass
    for m in re.finditer(r'\\(subsection|section)\*?\{[^}]*\}(\s*\\label\{([^}]*)\})?', t):
        if m.group(1) == 'section':
            sec += 1; sub = 0; num = roman(sec)
        else:
            sub += 1; num = f'{roman(sec)}-{chr(64 + sub)}'
        if m.group(3):
            labels[m.group(3)] = num
    floats = []
    for m in re.finditer(r'\\begin\{(table|figure)(\*?)\}(.*?)\\end\{\1\*?\}', t, flags=re.S):
        lab = re.search(r'\\label\{([^}]*)\}', m.group(3))
        floats.append((m.group(1), bool(m.group(2)), lab.group(1) if lab else None))
    t = re.sub(r'\\begin\{(table|figure)\*\}(\[[^\]]*\])?', r'\\begin{\1}', t)
    t = re.sub(r'\\end\{(table|figure)\*\}', r'\\end{\1}', t)
    for cmd in (r'\\maketitle', r'\\balance', r'\\bibliographystyle\{[^}]*\}', r'\\bibliography\{[^}]*\}'):
        t = re.sub(cmd, '', t)
    placeholders = {}

    def ph(m):
        key = 'ZZREF' + re.sub('[^A-Za-z0-9]', '', m.group(1)) + 'ZZ'
        placeholders[key] = m.group(1)
        return key
    t = re.sub(r'\\ref\{([^}]*)\}', ph, t)
    # \label stays: pandoc turns it into the id of the Header/Div/Figure
    return t, labels, floats, placeholders


def parse_tex_authors(t):
    m = re.search(r'\\IEEEauthorblockN\{([^}]*)\}\s*\\IEEEauthorblockA\{(.*?)\}\s*(?:\\and|\})', t, flags=re.S)
    if not m:
        sys.exit('cannot find IEEEauthorblockN/A in the .tex')
    lines = [x.strip() for x in m.group(2).split('\\\\')]
    return m.group(1).strip(), lines[0], lines[1:]


# ----------------------------------------------------------------------------- bibliography
def parse_bbl(path):
    t = Path(path).read_text(encoding='utf8')
    body = t[t.index('\\bibitem'):t.index('\\end{thebibliography}')]
    items = []
    for m in re.finditer(r'\\bibitem\{([^}]*)\}(.*?)(?=\\bibitem\{|\Z)', body, flags=re.S):
        items.append((m.group(1), bbl_runs(m.group(2))))
    return items


def bbl_runs(s):
    s = re.sub(r'\\BIBentry\w+', '', s)
    s = ' '.join(s.split())
    s = s.replace("\\'y", 'ý').replace('\\,', '\u2009').replace('~', '\u00a0')
    s = s.replace('``', '\u201c').replace("''", '\u201d').replace('---', '\u2014').replace('--', '\u2013')
    s = re.sub(r'\\url\{([^}]*)\}', r'\1', s)
    runs, pos = [], 0
    for m in re.finditer(r'\\emph\{((?:[^{}]|\{[^{}]*\})*)\}', s):
        runs.append((s[pos:m.start()], False)); runs.append((m.group(1), True)); pos = m.end()
    runs.append((s[pos:], False))
    out = []
    for txt, it in runs:
        txt = txt.replace('{', '').replace('}', '')
        if '\\' in txt:
            warn('unconverted TeX in bbl entry: ' + txt[:80])
        if txt:
            out.append(dict(text=txt, i=it))
    return out


# ----------------------------------------------------------------------------- math (tiny TeX subset)
GREEK = {'Delta': '\u0394', 'rho': '\u03c1', 'alpha': '\u03b1'}
SYMS = {'le': ('rel', '\u2264'), 'ge': ('rel', '\u2265'), 'in': ('rel', '\u2208'), 'times': ('op', '\u00d7')}


def _group(s, i):
    while s[i] == ' ':
        i += 1
    if s[i] == '{':
        d, j = 1, i + 1
        while d:
            d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
        return s[i + 1:j - 1], j
    if s[i] == '\\':
        m = re.match(r'\\[A-Za-z]+', s[i:]); return m.group(0), i + len(m.group(0))
    return s[i], i + 1


def _tok(s):
    i, out = 0, []
    while i < len(s):
        c = s[i]
        if c.isspace():
            i += 1
        elif c == '\\':
            m = re.match(r'\\([A-Za-z]+)', s[i:])
            if not m:
                out.append(('punct', s[i + 1])); i += 2; continue
            n = m.group(1); i += len(m.group(0))
            if n in GREEK: out.append(('id', GREEK[n], False))
            elif n in SYMS: out.append(SYMS[n])
            elif n == 'max': out.append(('fn', 'max'))
            elif n in ('mathrm', 'text'):
                a, i = _group(s, i); out.append(('txt', a))
            elif n == 'bar':
                a, i = _group(s, i); out.append(('id', a + '\u0304', True))
            else:
                raise ValueError(f'unsupported math command \\{n} in ${s}$')
        elif c in '_^':
            a, i = _group(s, i + 1)
            out.append(('script', 'subscript' if c == '_' else 'superscript', _tok(a)))
        elif c.isdigit() or c == '.':
            m = re.match(r'[0-9.]+', s[i:]); out.append(('num', m.group(0))); i += len(m.group(0))
        elif c.isalpha():
            out.append(('id', c, True)); i += 1
        elif c in '=<>':
            out.append(('rel', c)); i += 1
        elif c in '+-':
            out.append(('pm', c)); i += 1
        else:
            out.append(('punct', c)); i += 1
    return out


def _layout(toks, vert=None):
    runs = []
    for k, t in enumerate(toks):
        prev = toks[k - 1] if k else None
        nxt = toks[k + 1] if k + 1 < len(toks) else None
        kind = t[0]
        if kind == 'script':
            runs += _layout(t[2], t[1])
            if prev and prev[0] == 'fn' and nxt: runs.append(dict(text='\u2009', i=False, vert=None))
            continue
        if kind == 'id': txt, it = t[1], t[2]
        elif kind in ('num', 'fn', 'txt'): txt, it = t[1], False
        elif kind == 'rel':
            txt, it = t[1], False
            if prev and nxt: txt = f' {txt} '
        elif kind == 'op': txt, it = (f' {t[1]} ' if prev and nxt else t[1]), False
        elif kind == 'pm':
            txt, it = ('\u2212' if t[1] == '-' else '+'), False
            if prev and nxt and prev[0] in ('id', 'num', 'fn', 'txt', 'script') or (prev and prev[0] == 'punct' and prev[1] in ')]}' and nxt):
                txt = f' {txt} '
        else:
            txt, it = t[1], False
            if t[1] == ',' and nxt: txt = ', '
        runs.append(dict(text=txt, i=it, vert=vert))
    return runs


def math_runs(s):
    return _layout(_tok(s))


# ----------------------------------------------------------------------------- inline rendering
class Ctx:
    def __init__(self, cites, refs, base_i=False, base_b=False, sz=None):
        self.cites, self.refs, self.base_i, self.base_b, self.sz = cites, refs, base_i, base_b, sz


def fmt_cites(nums):
    nums = sorted(set(nums)); out, k = [], 0
    while k < len(nums):
        j = k
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
        if j - k >= 2: out.append(f'[{nums[k]}]\u2013[{nums[j]}]')
        else: out += [f'[{n}]' for n in nums[k:j + 1]]
        k = j + 1
    return ', '.join(out)


def inl(nodes, ctx, st=None):
    """AST inlines -> list of run dicts."""
    st = st or {}
    out = []
    for n in nodes:
        t, c = n['t'], n.get('c')
        if t == 'Str':
            txt = re.sub(r'ZZREF[A-Za-z0-9]+ZZ', lambda m: ctx.refs[m.group(0)], c)
            out.append(dict(text=txt, **st))
        elif t in ('Space', 'SoftBreak'): out.append(dict(text=' ', **st))
        elif t == 'LineBreak': out.append(dict(text='', br=True, **st))
        elif t == 'Emph': out += inl(c, ctx, {**st, 'i': not st.get('i', ctx.base_i)})
        elif t == 'Strong': out += inl(c, ctx, {**st, 'b': not st.get('b', ctx.base_b)})
        elif t == 'SmallCaps': out += inl(c, ctx, {**st, 'sc': True})
        elif t == 'Superscript': out += inl(c, ctx, {**st, 'vert': 'superscript'})
        elif t == 'Subscript': out += inl(c, ctx, {**st, 'vert': 'subscript'})
        elif t in ('Span', 'Link', 'Underline', 'Strikeout'): out += inl(c if t != 'Span' and t != 'Link' else c[1], ctx, st)
        elif t == 'Quoted':
            q = ('\u201c', '\u201d') if c[0]['t'] == 'DoubleQuote' else ('\u2018', '\u2019')
            out += [dict(text=q[0], **st)] + inl(c[1], ctx, st) + [dict(text=q[1], **st)]
        elif t == 'Code':
            out.append(dict(text=c[1], code=True, **st))
        elif t == 'Math':
            for r in math_runs(c[1]):
                r2 = {**st, **{k: v for k, v in r.items() if v is not None}}
                if r['i'] is False: r2['i'] = st.get('i', ctx.base_i) if False else False
                out.append(r2)
        elif t == 'Cite':
            nums = [ctx.cites[x['citationId']] for x in c[0]]
            out.append(dict(text=fmt_cites(nums), **st))
        elif t == 'RawInline':
            raise ValueError('raw LaTeX left in AST: ' + c[1])
        else:
            raise ValueError('unhandled inline ' + t)
    return out


def runs_text(runs):
    return ''.join(r['text'] for r in runs)


def run_xml(r, ctx):
    p = ''
    if r.get('code'): p += '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/>'
    b = r.get('b', ctx.base_b)
    if b != ctx.base_b: p += '<w:b/><w:bCs/>' if b else '<w:b w:val="0"/><w:bCs w:val="0"/>'
    it = r.get('i', ctx.base_i)
    if it != ctx.base_i: p += '<w:i/><w:iCs/>' if it else '<w:i w:val="0"/><w:iCs w:val="0"/>'
    if r.get('sc'): p += '<w:smallCaps/>'
    if r.get('code') and ctx.sz: p += f'<w:sz w:val="{ctx.sz - 2}"/><w:szCs w:val="{ctx.sz - 2}"/>'
    if r.get('vert'): p += f'<w:vertAlign w:val="{r["vert"]}"/>'
    p = f'<w:rPr>{p}</w:rPr>' if p else ''
    if r.get('br'): return f'<w:r>{p}<w:br/></w:r>'
    return f'<w:r>{p}<w:t xml:space="preserve">{escape(r["text"])}</w:t></w:r>'


def para(style, runs, ctx, ppr='', sect=''):
    body = ''.join(run_xml(r, ctx) for r in runs)
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{ppr}{sect}</w:pPr>{body}</w:p>'


# ----------------------------------------------------------------------------- sections
def sectpr(cols, first=False, margin=45.35):
    typ = '' if first else '<w:type w:val="continuous"/>'
    ref = '<w:footerReference w:type="first" r:id="rId8"/>' if first else ''
    c = '<w:cols w:space="36pt"/>' if cols == 1 else f'<w:cols w:num="{cols}" w:space="{"10.80" if cols == 4 else "18"}pt"/>'
    return (f'<w:sectPr>{ref}{typ}<w:pgSz w:w="612pt" w:h="792pt" w:code="1"/>'
            f'<w:pgMar w:top="54pt" w:right="{margin}pt" w:bottom="72pt" w:left="{margin}pt" w:header="36pt" w:footer="36pt" w:gutter="0pt"/>'
            f'{c}{"<w:titlePg/>" if first else ""}<w:docGrid w:linePitch="360"/></w:sectPr>')


def spacer(sect):
    return f'<w:p><w:pPr><w:spacing w:before="0pt" w:after="0pt" w:line="1pt" w:lineRule="exact"/><w:rPr><w:sz w:val="2"/><w:szCs w:val="2"/></w:rPr>{sect}</w:pPr></w:p>'


# ----------------------------------------------------------------------------- tables
def cell_blocks_inlines(blocks):
    out = []
    for b in blocks:
        if b['t'] in ('Plain', 'Para'):
            out += b['c']
        else:
            raise ValueError('unsupported block in table cell: ' + b['t'])
    return out


def table_xml(tb, ctx, avail, keep):
    _, _, colspecs, thead, tbodies, _ = tb['c']
    ncol = len(colspecs)
    aligns = [{'AlignLeft': 'start', 'AlignRight': 'end', 'AlignCenter': 'center'}.get(cs[0]['t'], 'start') for cs in colspecs]
    rows = [(True, r) for r in thead[1]]
    for tbody in tbodies:
        rows += [(False, r) for r in tbody[2]] + [(False, r) for r in tbody[3]]
    # estimate widths from cells that span one column
    need = [0.0] * ncol
    minw = [0.0] * ncol
    parsed = []
    for hdr, (_, cells) in rows:
        prow, col = [], 0
        for cell in cells:
            _, al, rs, cs, blocks = cell
            runs = inl(cell_blocks_inlines(blocks), Ctx(ctx.cites, ctx.refs, sz=16))
            txt = runs_text(runs)
            prow.append((col, cs, runs, hdr))
            if cs == 1:
                need[col] = max(need[col], len(txt) * (4.7 if hdr else 4.2) + 14)
                longest = max([len(w) for w in txt.split()] + [1])
                minw[col] = max(minw[col], longest * (4.7 if hdr else 4.3) + 14)
            col += cs
        parsed.append(prow)
    if sum(need) <= avail:
        widths = need[:]
    else:
        spare = max(avail - sum(minw), 0)
        extra = [max(n - m, 0) for n, m in zip(need, minw)]
        tot = sum(extra) or 1
        widths = [m + spare * e / tot for m, e in zip(minw, extra)]
        s = sum(widths)
        if s > avail: widths = [w * avail / s for w in widths]
    # span rows (multicolumn) need room too: if a spanning cell text is longer than span width it wraps; fine.
    tw = sum(widths)
    b = '<w:{0} w:val="single" w:sz="2" w:space="0" w:color="auto"/>'
    xml = ['<w:tbl><w:tblPr><w:tblW w:w="%.2fpt" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>%s</w:tblBorders>'
           '<w:tblLayout w:type="fixed"/><w:tblLook w:firstRow="0" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="0" w:noVBand="0"/></w:tblPr>'
           % (tw, ''.join(b.format(x) for x in ('top', 'start', 'bottom', 'end', 'insideH', 'insideV'))),
           '<w:tblGrid>' + ''.join('<w:gridCol w:w="%d"/>' % round(w * 20) for w in widths) + '</w:tblGrid>']
    for ri, prow in enumerate(parsed):
        hdr = prow[0][3] if prow else False
        trpr = '<w:cantSplit/>' + ('<w:tblHeader/>' if hdr else '') + '<w:jc w:val="center"/>'
        xml.append(f'<w:tr><w:trPr>{trpr}</w:trPr>')
        for col, cs, runs, h in prow:
            w = sum(widths[col:col + cs])
            span = f'<w:gridSpan w:val="{cs}"/>' if cs > 1 else ''
            style = 'tablecolhead' if h else 'tablecopy'
            jc = 'center' if h else aligns[col]
            kn = '<w:keepNext/>' if keep and ri < len(parsed) - 1 else ''
            c2 = Ctx(ctx.cites, ctx.refs, base_b=h, sz=16)
            xml.append(f'<w:tc><w:tcPr><w:tcW w:w="{w:.2f}pt" w:type="dxa"/>{span}<w:vAlign w:val="center"/></w:tcPr>'
                       + para(style, runs, c2, ppr=f'{kn}<w:jc w:val="{jc}"/>') + '</w:tc>')
        xml.append('</w:tr>')
    xml.append('</w:tbl>')
    return ''.join(xml)


# ----------------------------------------------------------------------------- images
def png_size(path):
    with open(path, 'rb') as f:
        h = f.read(24)
    return struct.unpack('>II', h[16:24])


def image_xml(rid, docid, name, wpt, hpt):
    cx, cy = int(wpt * 12700), int(hpt * 12700)
    return ('<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="%d" cy="%d"/>'
            '<wp:docPr id="%d" name="%s" descr="%s"/><wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic><a:graphicData uri="http://purl.oclc.org/ooxml/drawingml/picture"><pic:pic>'
            '<pic:nvPicPr><pic:cNvPr id="%d" name="%s"/><pic:cNvPicPr/></pic:nvPicPr>'
            '<pic:blipFill><a:blip r:embed="%s"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            '<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="%d" cy="%d"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>'
            % (cx, cy, docid, name, name, docid, name, rid, cx, cy))


# ----------------------------------------------------------------------------- main assembly
def walk_labels(x, acc):
    s = json.dumps(x)
    for m in re.finditer(r'ZZREF[A-Za-z0-9]+ZZ', s):
        acc.append(m.group(0))
    return acc


def build(args):
    tex = Path(args.tex).resolve()
    tmp = Path(tempfile.mkdtemp(prefix='ieeeconv_'))
    try:
        work = tmp / 'tex'
        bbl = latex_build(tex, work)
        raw = tex.read_text(encoding='utf8')
        pre, seclabels, floats, placeholders = preprocess(raw)
        (work / '_pre.tex').write_text(pre, encoding='utf8')
        r = subprocess.run(['pandoc', '-f', 'latex', '-t', 'json', '_pre.tex'], cwd=work, capture_output=True, text=True)
        if r.returncode:
            sys.exit('pandoc failed: ' + r.stderr)
        if r.stderr.strip():
            warn('pandoc: ' + r.stderr.strip()[:400])
        ast = json.loads(r.stdout)
        out = assemble(args, ast, raw, work, bbl, seclabels, floats, placeholders)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def assemble(args, ast, raw, work, bbl, seclabels, floats, placeholders):
    blocks = ast['blocks']
    # ---- citations: numbers = position in the IEEEtran .bbl (== order of first \cite)
    bib = parse_bbl(bbl)
    cites = {k: i + 1 for i, (k, _) in enumerate(bib)}
    order = []
    def collect(x):
        if isinstance(x, dict):
            if x.get('t') == 'Cite':
                order.extend(c['citationId'] for c in x['c'][0])
            for v in x.values(): collect(v)
        elif isinstance(x, list):
            for v in x: collect(v)
    collect(ast['blocks']); collect(ast['meta'])
    seen = list(dict.fromkeys(order))
    if seen != [k for k, _ in bib]:
        warn('first-citation order differs from .bbl order; using .bbl numbering')
    missing = [k for k in seen if k not in cites]
    if missing:
        sys.exit('cited but not in bbl: %s' % missing)

    # ---- classify top-level blocks; floats are re-placed after their first mention
    def is_float(b):
        return b['t'] == 'Figure' or (b['t'] == 'Div' and b['c'][0][0].startswith(('tab:', 'tbl:')))
    flo = {}   # label -> (block, kind, wide)
    star = {lab: (kind, st) for kind, st, lab in floats}
    for b in blocks:
        if is_float(b):
            lab = b['c'][0][0]
            kind, st = star.get(lab, ('table' if b['t'] == 'Div' else 'figure', False))
            flo[lab] = (b, kind, st)
    main = [b for b in blocks if not is_float(b)]
    # keywords div is not a body block
    kw_div = next((b for b in main if b['t'] == 'Div' and 'IEEEkeywords' in b['c'][0][1]), None)
    main = [b for b in main if b is not kw_div]
    ph_label = {k: v for k, v in placeholders.items()}
    plan = []                      # ('blk', block) | ('flt', label)
    placed = set()
    # first mention of each float label
    first_mention = {}
    for idx, b in enumerate(main):
        for ph in walk_labels(b, []):
            lab = ph_label[ph]
            if lab in flo and lab not in first_mention:
                first_mention[lab] = idx
    src_pos = {}   # position of a float in source relative to main blocks
    cnt = 0
    for b in blocks:
        if is_float(b): src_pos[b['c'][0][0]] = cnt
        elif b is not kw_div: cnt += 1
    for idx, b in enumerate(main):
        plan.append(('blk', b))
        here = []
        for ph in walk_labels(b, []):
            lab = ph_label[ph]
            if lab in flo and first_mention.get(lab) == idx and lab not in placed and lab not in here:
                here.append(lab)
        for lab in here:
            plan.append(('flt', lab)); placed.add(lab)
        # floats never mentioned: keep source position
        for lab, p in src_pos.items():
            if lab not in first_mention and p == idx + 1 and lab not in placed:
                plan.append(('flt', lab)); placed.add(lab)
    for lab in flo:
        if lab not in placed:
            warn(f'float {lab} never referenced; appended at end'); plan.append(('flt', lab))
    # ---- numbering by emission order
    n_t = n_f = 0
    refs = {}
    for it in plan:
        if it[0] == 'flt':
            lab = it[1]; kind = flo[lab][1]
            if kind == 'table':
                n_t += 1; refs_lab = roman(n_t)
            else:
                n_f += 1; refs_lab = str(n_f)
            refs[lab] = refs_lab
    for ph, lab in placeholders.items():
        if lab in refs: continue
        if lab in seclabels: refs[lab] = seclabels[lab]
        else: sys.exit(f'unresolved \\ref{{{lab}}}')
    refmap = {ph: refs[lab] for ph, lab in placeholders.items()}
    ctx = Ctx(cites, refmap)

    # ---- template package
    zin = zipfile.ZipFile(args.template)
    parts = {n: zin.read(n) for n in zin.namelist()}
    order_names = zin.namelist()
    docxml = parts['word/document.xml'].decode('utf8')
    head = docxml[:docxml.index('<w:body>')]
    media, rels, docid = [], [], [0]

    def png_for(rel):
        pdf = work / rel
        base = work / ('_img_' + pdf.stem)
        subprocess.run(['pdftoppm', '-r', '300', '-png', '-singlefile', str(pdf), str(base)], check=True)
        return Path(str(base) + '.png')

    body = []
    # ---- title (single column section) with the template's title paragraph formatting
    title_runs = inl(ast['meta']['title']['c'], ctx)
    body.append(para('papertitle', title_runs, Ctx(cites, refmap), ppr='<w:spacing w:before="5pt" w:beforeAutospacing="1" w:after="5pt" w:afterAutospacing="1"/>',
                     sect=sectpr(1, first=True, margin=44.65)))
    # ---- authors
    tex_name, aff, rest = parse_tex_authors(raw)
    cfg = json.loads(Path(args.authors).read_text(encoding='utf8'))
    names = cfg['authors']
    owner = next((n for n in names if n.split()[0] == tex_name.split()[0]), None)
    if owner is None or not owner.startswith(tex_name):
        sys.exit('author config does not contain the .tex author "%s"' % tex_name)
    org, _, tail = aff.partition(',')
    runs = []  # one paragraph, blocks split by column breaks, so every block starts on the same line
    for k, nm in enumerate(names):
        lines = [[dict(text=nm, sz=18)],
                 [dict(text=org, i=True, sz=18)] + ([dict(text=',' + tail, sz=18)] if tail else [])]
        if nm == owner:
            lines += [[dict(text=l, sz=18)] for l in rest]
        for li, ln in enumerate(lines):
            if li: runs.append('<w:r><w:br/></w:r>')
            for r in ln:
                runs.append('<w:r><w:rPr>%s<w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr><w:t xml:space="preserve">%s</w:t></w:r>'
                            % ('<w:i/><w:iCs/>' if r.get('i') else '', escape(r['text'])))
        if nm == owner:  # tallest block: one trailing blank line sets the gap above the abstract (space-before is dropped after a continuous break)
            runs.append('<w:r><w:br/></w:r>')
        if k < len(names) - 1:
            runs.append('<w:r><w:br w:type="column"/></w:r>')
    body.append('<w:p><w:pPr><w:pStyle w:val="Author"/><w:spacing w:before="5pt" w:beforeAutospacing="1" w:after="240"/>%s</w:pPr>%s</w:p>'
                % (sectpr(4, margin=44.65), ''.join(runs)))
    # ---- abstract + keywords (two-column body)
    abs_runs = inl(ast['meta']['abstract']['c'][0]['c'], ctx)
    body.append(para('Abstract', [dict(text='Abstract', i=True), dict(text='\u2014')] + abs_runs, Ctx(cites, refmap, base_b=False))
                )
    kw_runs = inl(kw_div['c'][1][0]['c'], ctx)
    body.append(para('Keywords', [dict(text='Keywords\u2014')] + kw_runs, Ctx(cites, refmap, base_i=False)))

    # ---- body flow
    pending_wide = []   # wide floats collected to be emitted as one single-column section

    def flush_wide():
        if not pending_wide: return
        # close the 2-col section on the previous paragraph (a spacer would waste space)
        body[-1] = attach_sect(body[-1], sectpr(2))
        for k, (xml_parts) in enumerate(pending_wide):
            body.extend(xml_parts)
        body.append(spacer(sectpr(1)))
        pending_wide.clear()

    def attach_sect(pxml, sect):
        if pxml.startswith('<w:tbl>'):
            return pxml + spacer(sect)
        if '</w:pPr>' in pxml.split('</w:p>')[0] and pxml.startswith('<w:p>'):
            i = pxml.index('</w:pPr>')
            return pxml[:i] + sect + pxml[i:]
        raise ValueError('cannot attach sectPr')

    def float_xml(lab):
        b, kind, wide = flo[lab]
        avail = BODY_W if wide else COL_W
        if kind == 'table':
            tb = b['c'][1][0]
            cap = tb['c'][1][1]
            cap_inl = [x for blk in cap for x in blk['c']]
            cap_p = para('tablehead', inl(cap_inl, ctx), Ctx(cites, refmap, sz=16), ppr='<w:keepNext/>')
            nrows = len(tb['c'][3][1]) + sum(len(t[2]) + len(t[3]) for t in tb['c'][4])
            return [cap_p, table_xml(tb, ctx, avail, keep=(nrows <= 20))]
        # figure
        cap_inl = [x for blk in b['c'][1][1] for x in blk['c']]
        img = b['c'][2][0]['c'][0]
        attrs = dict(img['c'][0][2])
        frac = float(attrs.get('width', '100%').rstrip('%')) / 100
        png = png_for(img['c'][2][0])
        pw, ph_ = png_size(png)
        wpt = frac * avail
        hpt = wpt * ph_ / pw
        docid[0] += 1
        rid = f'rId{100 + docid[0]}'
        mname = f'media/image{docid[0]}.png'
        media.append((f'word/{mname}', png.read_bytes()))
        rels.append(f'<Relationship Id="{rid}" Type="{R_NS_IMG}" Target="{mname}"/>')
        ip = ('<w:p><w:pPr><w:keepNext/><w:spacing w:before="6pt" w:after="0pt"/></w:pPr>%s</w:p>'
              % image_xml(rid, docid[0], Path(mname).name, wpt, hpt))
        return [ip, para('figurecaption', inl(cap_inl, ctx), Ctx(cites, refmap, sz=16))]

    def emit_float(lab):
        parts_ = float_xml(lab)
        if flo[lab][2]:
            pending_wide.append(parts_)
        else:
            flush_wide()
            body.extend(parts_)
            if parts_[-1].startswith('<w:tbl>'):
                body.append(spacer(''))

    ol_num = 'LISTNUM'
    for kind, v in plan:
        if kind == 'flt':
            emit_float(v)
            continue
        b = v
        if pending_wide and kind == 'blk':
            flush_wide()
            # continue the two-column flow: previous section was closed, nothing else to do
        t = b['t']
        if t == 'Header':
            lvl = b['c'][0]
            runs = inl(b['c'][2], ctx)
            if 'unnumbered' in b['c'][1][1]:  # \section* (appendix): unnumbered style, as References
                body.append(para('Heading5', runs, ctx))
            else:
                body.append(para(f'Heading{lvl}', runs, Ctx(cites, refmap, base_i=(lvl in (2, 3, 4)))))
        elif t == 'CodeBlock':
            for ln in b['c'][1].split('\n'):
                body.append('<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="200" w:lineRule="exact"/><w:ind w:start="0" w:firstLine="0"/><w:jc w:val="start"/></w:pPr>'
                            '<w:r><w:rPr><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/>'
                            '<w:sz w:val="13"/><w:szCs w:val="13"/></w:rPr><w:t xml:space="preserve">%s</w:t></w:r></w:p>' % escape(ln))
        elif t in ('Para', 'Plain'):
            body.append(para('BodyText', inl(b['c'], ctx), ctx))
        elif t == 'OrderedList':
            for item in b['c'][1]:
                for blk in item:
                    body.append(para('BodyText', inl(blk['c'], ctx), ctx,
                                     ppr=f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{ol_num}"/></w:numPr><w:ind w:start="28.80pt" w:hanging="14.40pt"/>'))
        else:
            raise ValueError('unhandled block ' + t)
    flush_wide()

    # ---- references
    body.append(para('Heading5', [dict(text='References')], ctx))
    for _, runs in bib:
        body.append(para('references', runs, Ctx(cites, refmap, sz=16)))

    # ---- number-list definition for the enumerate (decimal "1)")
    numxml = parts['word/numbering.xml'].decode('utf8')
    absn = ('<w:abstractNum w:abstractNumId="90"><w:multiLevelType w:val="singleLevel"/><w:lvl w:ilvl="0"><w:start w:val="1"/>'
            '<w:numFmt w:val="decimal"/><w:lvlText w:val="%1)"/><w:lvlJc w:val="start"/><w:pPr><w:ind w:start="28.80pt" w:hanging="14.40pt"/></w:pPr></w:lvl></w:abstractNum>')
    i = numxml.index('<w:num ')
    numxml = numxml[:i] + absn + numxml[i:]
    numxml = numxml.replace('</w:numbering>', '<w:num w:numId="90"><w:abstractNumId w:val="90"/></w:num></w:numbering>')
    body = [x.replace('w:val="LISTNUM"', 'w:val="90"') for x in body]
    parts['word/numbering.xml'] = numxml.encode('utf8')

    # ---- final document.xml
    # IEEE: equal columns on the last page; Word balances a 2-col section that ends at a continuous break
    body[-1] = attach_sect(body[-1], sectpr(2))
    final_sect = sectpr(1)
    declare = ' xmlns:a="http://purl.oclc.org/ooxml/drawingml/main" xmlns:pic="http://purl.oclc.org/ooxml/drawingml/picture"'
    head = head.replace('<w:document ', '<w:document' + declare + ' ', 1)
    parts['word/document.xml'] = (head + '<w:body>' + ''.join(body) + final_sect + '</w:body></w:document>').encode('utf8')

    # ---- footer: remove the conference-supplied copyright placeholder
    f = parts['word/footer1.xml'].decode('utf8')
    f = re.sub(r'(<w:ftr [^>]*>).*(</w:ftr>)', r'\1<w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr></w:p>\2', f, flags=re.S)
    parts['word/footer1.xml'] = f.encode('utf8')

    # ---- rels: drop template hyperlinks, add images
    rl = parts['word/_rels/document.xml.rels'].decode('utf8')
    rl = re.sub(r'<Relationship [^>]*TargetMode="External"/>', '', rl)
    rl = rl.replace('</Relationships>', ''.join(rels) + '</Relationships>')
    parts['word/_rels/document.xml.rels'] = rl.encode('utf8')
    ct = parts['[Content_Types].xml'].decode('utf8')
    if 'Extension="png"' not in ct:
        ct = ct.replace('<Default ', '<Default Extension="png" ContentType="image/png"/><Default ', 1)
    parts['[Content_Types].xml'] = ct.encode('utf8')
    # ---- core properties
    core = parts['docProps/core.xml'].decode('utf8')
    core = re.sub(r'(<dc:title>).*?(</dc:title>)', lambda m: m.group(1) + escape(runs_text(title_runs)) + m.group(2), core, flags=re.S)
    core = re.sub(r'(<dc:creator>).*?(</dc:creator>)', lambda m: m.group(1) + escape('; '.join(names)) + m.group(2), core, flags=re.S)
    core = re.sub(r'(<dc:subject>).*?(</dc:subject>)', r'\1\2', core, flags=re.S)
    parts['docProps/core.xml'] = core.encode('utf8')

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for n in order_names:
            z.writestr(n, parts[n])
        for n, data in media:
            z.writestr(n, data)

    # ---- self checks on the produced text
    txt = re.sub(r'<[^>]+>', ' ', parts['word/document.xml'].decode('utf8'))
    for bad in ('\\', 'ZZREF', 'TODO', 'XXX', 'Given Name', 'template'):
        if bad in txt.replace('\\w', ''):  # \w is the paper's own \verb|\w| example
            warn(f'output text contains {bad!r}')
    for m in re.finditer(r'\[PENDING\]', txt):
        pass
    print('[PENDING] occurrences in output:', len(re.findall(r'\[PENDING\]', txt)))
    try:
        import lxml.etree as ET
        for n in ('word/document.xml', 'word/numbering.xml', 'word/footer1.xml', 'word/_rels/document.xml.rels'):
            ET.fromstring(parts[n])
    except ImportError:
        pass
    return out


def render_pdf(docx, pdf):
    tdir = Path('/mnt/c/Users/ASUS/AppData/Local/Temp/ieeeconv'); tdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(docx, tdir / 'in.docx')
    (tdir / 'in.pdf').unlink(missing_ok=True)
    wp = lambda p: subprocess.check_output(['wslpath', '-w', str(p)], text=True).strip()
    ps = ("$w=New-Object -ComObject Word.Application; $w.Visible=$false; $w.DisplayAlerts=0; "
          "try { $d=$w.Documents.Open('%s',$false,$true); $d.SaveAs2('%s',17); $d.Close($false) } finally { $w.Quit() }"
          % (wp(tdir / 'in.docx'), wp(tdir / 'in.pdf')))
    r = subprocess.run(['powershell.exe', '-NoProfile', '-Command', ps], capture_output=True, text=True, timeout=300)
    if not (tdir / 'in.pdf').exists():
        sys.exit('Word PDF export failed: ' + r.stdout + r.stderr)
    shutil.copy(tdir / 'in.pdf', pdf)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tex', required=True)
    ap.add_argument('--template', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pdf')
    ap.add_argument('--authors', default=str(HERE / 'authors.json'))
    a = ap.parse_args()
    out = build(a)
    print('wrote', out)
    if a.pdf:
        render_pdf(out, a.pdf)
        print('wrote', a.pdf)


if __name__ == '__main__':
    main()
