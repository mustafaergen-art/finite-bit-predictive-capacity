# md2docx.py -- convert HANDOFF_stage4_v4.md to Word and append the final-checkpoint figures
# Run: venv/bin/python md2docx.py
import re
from docx import Document
from docx.shared import Pt, Inches

SRC, DST = 'HANDOFF_stage4_v4.md', 'HANDOFF_stage4_v4.docx'
doc = Document()
doc.styles['Normal'].font.size = Pt(10)
for s in doc.sections:
    s.left_margin = s.right_margin = Inches(0.8)

def runs(par, text, size=None):
    for part in re.split(r'(\*\*.+?\*\*|`.+?`)', text):
        if not part:
            continue
        if part.startswith('**'):
            r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith('`'):
            r = par.add_run(part[1:-1]); r.font.name = 'Consolas'
        else:
            r = par.add_run(part)
        if size:
            r.font.size = Pt(size)

lines = open(SRC).read().split('\n')
i = 0
while i < len(lines):
    ln = lines[i]
    if ln.startswith('#'):
        lvl = len(ln) - len(ln.lstrip('#'))
        doc.add_heading(ln.lstrip('# ').strip(), level=0 if lvl == 1 else lvl - 1)
    elif ln.startswith('|'):
        rows = []
        while i < len(lines) and lines[i].startswith('|'):
            cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
            if not all(set(c) <= set('-: ') for c in cells):
                rows.append(cells)
            i += 1
        t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = 'Light Grid Accent 1'
        for a, row in enumerate(rows):
            for b, c in enumerate(row):
                cell = t.cell(a, b); cell.paragraphs[0].text = ''
                runs(cell.paragraphs[0], c, 8)
        doc.add_paragraph()
        continue
    elif re.match(r'\s*- ', ln):
        deep = len(ln) - len(ln.lstrip()) >= 2
        runs(doc.add_paragraph(style='List Bullet 2' if deep else 'List Bullet'), ln.strip()[2:])
    elif re.match(r'\d+\. ', ln):
        runs(doc.add_paragraph(style='List Number'), ln.split('. ', 1)[1])
    elif ln.strip():
        runs(doc.add_paragraph(), ln)
    i += 1

doc.add_heading('Figures (final checkpoint)', level=1)
for name, cap in (('fig5_final_network_vs_lattice', 'Fig. 5 (final checkpoint).'),
                  ('fig6_final_stage4_summary', 'Fig. 6 (final checkpoint).'),
                  ('fig7_final_precision_knee', 'Fig. 7 (final checkpoint).')):
    doc.add_picture('figs/%s.png' % name, width=Inches(4.2 if 'fig7' in name else 6.8))
    doc.add_paragraph(cap + ' Caption text: figs/captions_fig5-7_final.tex.')
doc.save(DST)
print('wrote', DST)
