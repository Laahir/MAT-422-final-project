import re
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

FONT = "Times New Roman"
FIGSCALE = 0.85

def new_doc():
    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = Inches(8.5), Inches(11)
    s.left_margin = s.right_margin = Inches(1); s.top_margin = s.bottom_margin = Inches(1)
    st = d.styles["Normal"]; st.font.name = FONT; st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.paragraph_format.space_after = Pt(5); st.paragraph_format.space_before = Pt(0)
    st.paragraph_format.line_spacing = 1.0
    for name, size in [("Heading 1", 13), ("Heading 2", 11.5), ("Heading 3", 11)]:
        h = d.styles[name]; h.font.name = FONT; h.font.size = Pt(size); h.font.bold = True
        h.font.color.rgb = RGBColor(0, 0, 0); h.font.italic = (name == "Heading 3")
        rf = h.element.rPr.rFonts
        for a in ["w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"]:
            if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
        for a in ["w:eastAsia", "w:ascii", "w:hAnsi", "w:cs"]: rf.set(qn(a), FONT)
        h.paragraph_format.space_before = Pt(12 if name == "Heading 1" else 8); h.paragraph_format.space_after = Pt(4)
        h.paragraph_format.keep_with_next = True
    # page number footer
    fp = s.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run()
    for t, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
        if t:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t); r._r.append(e)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)
    r.font.size = Pt(10); r.font.name = FONT
    return d

TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|\^\{.+?\}|_\{.+?\})")
def add_runs(p, text, size=None, bold=None, italic=None):
    for part in TOKEN.split(text):
        if not part: continue
        b, i, sup, sub = bold, italic, False, False
        if part.startswith("**") and part.endswith("**"): part, b = part[2:-2], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2: part, i = part[1:-1], True
        elif part.startswith("^{"): part, sup = part[2:-1], True
        elif part.startswith("_{"): part, sub = part[2:-1], True
        r = p.add_run(part); r.font.name = FONT
        r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        if size: r.font.size = Pt(size)
        if b: r.bold = True
        if i: r.italic = True
        if sup: r.font.superscript = True
        if sub: r.font.subscript = True
    return p

def para(d, text, align="justify", size=None, after=None, before=None, indent=None, keep=False):
    p = d.add_paragraph()
    p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER}[align]
    if after is not None: p.paragraph_format.space_after = Pt(after)
    if before is not None: p.paragraph_format.space_before = Pt(before)
    if indent: p.paragraph_format.left_indent = Inches(indent)
    if keep: p.paragraph_format.keep_with_next = True
    add_runs(p, text, size=size)
    return p

def eq(d, text, number=None):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(5); p.paragraph_format.space_before = Pt(2)
    # center equation with tab-aligned number on the right
    add_runs(p, text, italic=True)
    if number:
        r = p.add_run("    (" + str(number) + ")"); r.font.name = FONT
    return p

def bullets(d, items, size=None):
    for it in items:
        p = d.add_paragraph(style="List Bullet"); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(2); p.paragraph_format.left_indent = Inches(0.3)
        add_runs(p, it, size=size)
    d.paragraphs[-1].paragraph_format.space_after = Pt(6)

def figure(d, path, width, caption):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2); p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(4)
    p.add_run().add_picture(path, width=Inches(width * FIGSCALE))
    c = d.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; c.paragraph_format.space_after = Pt(8)
    add_runs(c, caption, size=9.5)

def _borders(cell, top=False, bottom=False, color="000000", sz=6):
    tcPr = cell._tc.get_or_add_tcPr(); b = tcPr.find(qn("w:tcBorders"))
    if b is None: b = OxmlElement("w:tcBorders"); tcPr.append(b)
    for edge, on in [("top", top), ("bottom", bottom)]:
        if on:
            e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:color"), color); b.append(e)

def table(d, header, rows, caption, widths=None, size=9, align=None, bold_rows=()):
    cp = d.add_paragraph(); cp.paragraph_format.keep_with_next = True; cp.paragraph_format.space_after = Pt(3); cp.paragraph_format.space_before = Pt(4)
    cp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; add_runs(cp, caption, size=9.5)
    t = d.add_table(rows=1 + len(rows), cols=len(header)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]; c.text = ""; p = c.paragraphs[0]; add_runs(p, h, size=size, bold=True)
        p.paragraph_format.space_after = Pt(1); _borders(c, top=True, bottom=True)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.rows[i + 1].cells[j]; c.text = ""; p = c.paragraphs[0]
            add_runs(p, str(v), size=size, bold=(i in bold_rows) or None)
            p.paragraph_format.space_after = Pt(1)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 or (align and align[j] == "l")) else WD_ALIGN_PARAGRAPH.CENTER
            if i == len(rows) - 1: _borders(c, bottom=True)
    if widths:
        tblPr = t._tbl.tblPr
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
        tw = tblPr.find(qn("w:tblW"))
        if tw is None: tw = OxmlElement("w:tblW"); tblPr.append(tw)
        tw.set(qn("w:type"), "dxa"); tw.set(qn("w:w"), str(int(sum(widths) * 1440)))
        grid = t._tbl.tblGrid
        for j, gc in enumerate(grid.findall(qn("w:gridCol"))): gc.set(qn("w:w"), str(int(widths[j] * 1440)))
        for row in t.rows:
            for j, w in enumerate(widths): row.cells[j].width = Inches(w)
    # keep rows together
    for row in t.rows:
        trPr = row._tr.get_or_add_trPr(); e = OxmlElement("w:cantSplit"); trPr.append(e)
    sp = d.add_paragraph(); sp.paragraph_format.space_after = Pt(4)
    return t
