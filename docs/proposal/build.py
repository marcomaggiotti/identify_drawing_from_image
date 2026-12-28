"""Build the project proposal: HTML -> PDF with Chromium (two passes, so the contents get page numbers).

Usage: python docs/proposal/build.py docs/project_proposal.pdf
Needs Node with Playwright and Chromium, and pypdf. The text is in content.py, the figures in figures.py.
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from pypdf import PdfReader

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import content  # noqa: E402

TITLE = "Hand-Drawing Identifier"
VERSION = "1.0"
DATE = "28 December 2026"
REF = "HDI-PROP-001"

CSS = """
@page { size: A4; margin: 20mm 18mm 18mm 18mm;
  @top-left { content: "Hand-Drawing Identifier · Project proposal"; font: 500 7.5pt Inter; color: #98a2b3; }
  @top-right { content: "Draft for client validation · v1.0"; font: 500 7.5pt Inter; color: #98a2b3; }
  @bottom-left { content: "HDI-PROP-001 · 28 December 2026"; font: 400 7.5pt Inter; color: #98a2b3; }
  @bottom-right { content: "Page " counter(page) " of " counter(pages); font: 500 7.5pt Inter; color: #667085; } }
@page :first { margin: 0; @top-left { content: none } @top-right { content: none } @bottom-left { content: none } @bottom-right { content: none } }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: Inter, sans-serif; font-size: 9.6pt; line-height: 1.5; color: #1d2939; margin: 0; }
p { margin: 0 0 7pt; } ul, ol { margin: 0 0 8pt; padding-left: 16pt; } li { margin-bottom: 3pt; }
b { font-weight: 650; }
.m { font-family: "JetBrains Mono", monospace; font-size: 8.4pt; color: #344054; background: #f2f4f7; padding: 0 3px; border-radius: 3px; }
h2 { font-size: 17pt; font-weight: 700; color: #1f4e79; margin: 0 0 12pt; padding-bottom: 6pt; border-bottom: 2px solid #1f4e79; display: flex; gap: 10pt; align-items: baseline; }
h2 .num { color: #fff; background: #1f4e79; border-radius: 6px; padding: 1pt 7pt; font-size: 13pt; }
h3 { font-size: 11.5pt; font-weight: 650; color: #1f4e79; margin: 14pt 0 6pt; break-after: avoid; }
h4 { font-size: 10pt; margin: 0 0 6pt; color: #344054; }
section.page { break-before: page; }
section.flow { margin-top: 22pt; }
.lead { font-size: 10.6pt; color: #344054; }
table { width: 100%; border-collapse: collapse; margin: 4pt 0 10pt; font-size: 8.9pt; table-layout: fixed; }
table.small { font-size: 8.4pt; } table.tight td { padding-top: 3pt; padding-bottom: 3pt; }
th { background: #1f4e79; color: #fff; font-weight: 600; text-align: left; padding: 5pt 6pt; }
td { padding: 4.5pt 6pt; border-bottom: 1px solid #e4e7ec; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f8fafc; }
tr { break-inside: avoid; } thead { display: table-header-group; }
.tag { display: inline-block; font-size: 6.9pt; font-weight: 700; letter-spacing: .3pt; text-transform: uppercase; padding: 1pt 5pt; border-radius: 8pt; vertical-align: 1pt; white-space: nowrap; }
.tag.av { background: #e3f4ef; color: #0e7c66; border: 1px solid #9fd9c8; }
.tag.ex { background: #fef3e2; color: #b54708; border: 1px solid #f6cf97; }
.tag.op { background: #efebfa; color: #5b3fb0; border: 1px solid #c9bdf0; }
.cards { display: grid; grid-template-columns: 1fr 1fr; gap: 8pt; margin: 10pt 0; }
.card { border: 1px solid #d0d5dd; border-radius: 8px; padding: 8pt 10pt 8pt 34pt; position: relative; font-size: 9pt; background: #fcfcfd; }
.card .k { position: absolute; left: 9pt; top: 8pt; width: 18pt; height: 18pt; border-radius: 50%; background: #1f4e79; color: #fff; font-weight: 700; text-align: center; line-height: 18pt; font-size: 9pt; }
.figs { display: grid; grid-template-columns: repeat(6, 1fr); gap: 6pt; margin: 12pt 0; }
.figs div { background: #e8f0f8; border-radius: 8px; padding: 7pt 6pt; text-align: center; }
.figs b { display: block; font-size: 16pt; color: #1f4e79; line-height: 1.1; }
.figs span { font-size: 7.4pt; color: #475467; line-height: 1.25; display: block; margin-top: 2pt; }
.note { border-left: 3px solid #1f4e79; background: #f2f6fb; padding: 7pt 10pt; margin: 8pt 0 10pt; font-size: 9pt; border-radius: 0 6px 6px 0; }
figure { margin: 6pt 0 12pt; break-inside: avoid; }
figcaption { font-size: 8.4pt; color: #475467; margin-top: 4pt; }
ul.q li { font-style: italic; color: #344054; }
.choice { display: inline-block; width: 10pt; height: 10pt; border: 1.2px solid #475467; border-radius: 2px; vertical-align: -1pt; }
table.decisions td:last-child { text-align: center; } table.decisions .choice { width: 70%; height: 16pt; }
.sign { margin-top: 10pt; }
.sign .row { display: flex; gap: 10pt; align-items: flex-end; margin: 10pt 0; font-size: 9pt; }
.sign .row > span:first-child { width: 92pt; color: #475467; font-weight: 600; flex: none; }
.sign .line { flex: 1; border-bottom: 1px solid #98a2b3; height: 16pt; } .sign .line.tall { height: 38pt; }
.sign .two { display: grid; grid-template-columns: 1fr 1fr; gap: 22pt; margin-top: 16pt; }
.sign .two > div { border: 1px solid #d0d5dd; border-radius: 8px; padding: 10pt 12pt 4pt; }
/* cover */
.cover { height: 297mm; width: 210mm; position: relative; overflow: hidden; }
.cover .band { background: linear-gradient(135deg, #163a5c 0%, #1f4e79 55%, #2b6aa3 100%); color: #fff; padding: 34mm 22mm 20mm; height: 150mm; position: relative; }
.cover .kicker { font-size: 10pt; letter-spacing: 2.5pt; text-transform: uppercase; opacity: .8; font-weight: 600; }
.cover h1 { font-size: 34pt; line-height: 1.08; margin: 10pt 0 12pt; font-weight: 750; letter-spacing: -.5pt; }
.cover .sub { font-size: 13pt; line-height: 1.4; opacity: .92; max-width: 150mm; }
.cover .art { position: absolute; right: 16mm; bottom: 12mm; opacity: .9; }
.cover .meta { padding: 16mm 22mm 0; }
.cover .meta table { font-size: 10pt; width: 120mm; }
.cover .meta td { border: 0; padding: 4pt 0; background: none !important; }
.cover .meta td:first-child { color: #667085; width: 40mm; }
.cover .status { display: inline-block; background: #fef3e2; color: #b54708; border: 1px solid #f6cf97; padding: 2pt 9pt; border-radius: 10pt; font-weight: 700; font-size: 9pt; }
.cover .foot { position: absolute; bottom: 16mm; left: 22mm; right: 22mm; font-size: 8.5pt; color: #667085; border-top: 1px solid #e4e7ec; padding-top: 8pt; }
/* contents */
.toc { font-size: 10pt; }
.toc .e { display: flex; align-items: baseline; gap: 6pt; padding: 2.4pt 0; }
.toc .e.l2 { padding-left: 22pt; font-size: 9pt; color: #475467; padding-top: 1.1pt; padding-bottom: 1.1pt; }
.toc .e .n { width: 18pt; font-weight: 700; color: #1f4e79; flex: none; }
.toc .e.l2 .n { width: 26pt; font-weight: 500; }
.toc .e .t { flex: none; } .toc .e.l1 .t { font-weight: 600; } .toc .e.l1:not(:first-child) { margin-top: 3pt; }
.toc .e .dots { flex: 1; border-bottom: 1px dotted #98a2b3; transform: translateY(-3pt); }
.toc .e .p { width: 18pt; text-align: right; flex: none; font-variant-numeric: tabular-nums; }
"""

COVER_ART = """<svg width="210" height="120" viewBox="0 0 210 120" fill="none" stroke="#fff" stroke-linecap="round">
 <ellipse cx="105" cy="60" rx="98" ry="52" stroke-width="2.2" opacity=".55"/>
 <ellipse cx="128" cy="62" rx="52" ry="28" stroke-width="2.2" opacity=".8"/>
 <path d="M22 60 L92 60" stroke-width="6" opacity=".95"/>
 <text x="26" y="50" fill="#fff" stroke="none" font-family="Inter" font-size="13" font-style="italic" opacity=".9">man</text>
 <text x="104" y="67" fill="#fff" stroke="none" font-family="Inter" font-size="13" font-style="italic" opacity=".95">mortal</text>
</svg>"""


def cover() -> str:
    """The title page: a blue band with the title and a small existential graph, then the document's details."""
    return f"""<div class="cover"><div class="band">
<div class="kicker">Project proposal</div>
<h1>{TITLE}</h1>
<div class="sub">Automatic reading of hand-drawn diagrams in handwritten manuscripts: from a set of scanned images to
validated, searchable existential graphs, with a multi-agent framework and a consensus of vision-language models.</div>
<div class="art">{COVER_ART}</div></div>
<div class="meta"><table>
<tr><td>Document</td><td>{REF} · version {VERSION}</td></tr>
<tr><td>Date</td><td>{DATE}</td></tr>
<tr><td>Status</td><td><span class="status">Draft for client validation</span></td></tr>
<tr><td>Prepared for</td><td>[Client name]</td></tr>
<tr><td>Prepared by</td><td>[Supplier name]</td></tr>
</table></div>
<div class="foot">This proposal describes the solution, what already works in the current code, what is proposed, and the
decisions the client is asked to take. It becomes binding only once signed (section 14).</div></div>"""


def control() -> str:
    """Document control: version history, distribution, and the meaning of the status labels."""
    return f"""<section class="page"><h2>Document control</h2>
{content.table(["Version", "Date", "Author", "Change"], [[VERSION, DATE, "[Supplier]", "First issue, for validation by the client"]], widths=["12%", "22%", "20%", "46%"])}
<h3>Distribution</h3>
{content.table(["Name", "Organisation", "Role", "Action"], [["[ ]", "[Client]", "Sponsor", "Approve"], ["[ ]", "[Client]", "Domain expert (the notation)", "Review"], ["[ ]", "[Client]", "IT / architecture", "Review sections 5, 8 and 12"], ["[ ]", "[Supplier]", "Project lead", "Author"]], widths=["22%", "22%", "34%", "22%"])}
<h3>Status labels used in this document</h3>
{content.table(["Label", "Meaning"], [[content.AV, "works in the current code and can be demonstrated"], [content.EX, "proposed; builds on the existing code"], [content.OP, "offered on request; included only if the client chooses it (section 13)"]], widths=["22%", "78%"])}
</section>"""


def toc(entries, pages) -> str:
    """The contents page; page numbers come from the first rendering (empty on the first pass)."""
    rows = []
    for level, num, title, key in entries:
        p = pages.get(key, "")
        rows.append(f'<div class="e l{level}"><span class="n">{num}</span><span class="t">{title}</span><span class="dots"></span><span class="p">{p}</span></div>')
    return f'<section class="page"><h2>Contents</h2><div class="toc">{"".join(rows)}</div></section>'


def strip_tags(s: str) -> str:
    """The text of an HTML fragment, without its tags (to find a heading in the PDF text)."""
    return re.sub(r"<[^>]+>", "", s)


def body(pages) -> tuple[str, list]:
    """The whole document as HTML, and the list of contents entries (level, number, title, key)."""
    entries, parts = [], []
    for num, title, html, new_page in content.SECTIONS:
        entries.append((1, num, title.replace("Appendix A — ", "").replace("Appendix B — ", ""), f"s{num}"))
        for m in re.finditer(r'<h3 id="[^"]+">(\d+\.\d+) ([^<]+?)(?: <span|</h3>)', html):
            entries.append((2, m.group(1), m.group(2).strip(), f"h{m.group(1)}"))
        label = num if len(num) <= 2 else num
        head = f'<h2><span class="num">{label}</span>{title}</h2>'
        parts.append(f'<section class="{"page" if new_page else "flow"}" id="s{num}">{head}{html}</section>')
    doc = (f'<!doctype html><html><head><meta charset="utf-8"><title>{TITLE} — Project proposal</title><style>{CSS}</style></head>'
           f'<body>{cover()}{control()}{toc(entries, pages)}{"".join(parts)}</body></html>')
    return doc, entries


def render(html: str, pdf: Path) -> None:
    """Print the HTML to PDF with headless Chromium (CSS page boxes give the running header and page numbers)."""
    work = Path(tempfile.mkdtemp(prefix="proposal-"))
    src = work / "proposal.html"
    src.write_text(html, encoding="utf-8")
    js = work / "pdf.js"
    js.write_text("""const { chromium } = require('playwright');
(async () => { const [inp, out] = process.argv.slice(2); const b = await chromium.launch(); const p = await b.newPage();
  await p.goto('file://' + inp, { waitUntil: 'networkidle' }); await p.evaluate(() => document.fonts.ready);
  await p.pdf({ path: out, preferCSSPageSize: true, printBackground: true, tagged: true, outline: true }); await b.close(); })();""")
    npm_root = subprocess.run(["npm", "root", "-g"], capture_output=True, text=True).stdout.strip()
    subprocess.run(["node", str(js), str(src), str(pdf.resolve())], check=True, env={**os.environ, "NODE_PATH": npm_root})


def find_pages(pdf: Path, entries, first_body_page: int) -> dict:
    """The page each contents entry starts on, found by looking for its number and title in the PDF text."""
    texts = [re.sub(r"\s+", "", (pg.extract_text() or "")).lower() for pg in PdfReader(str(pdf)).pages]
    pages = {}
    for level, num, title, key in entries:
        needle = re.sub(r"\s+", "", (num + strip_tags(title))).lower()
        needle = needle.replace("—", "")
        for i in range(first_body_page - 1, len(texts)):
            if needle[:40] in texts[i].replace("—", ""):
                pages[key] = i + 1
                break
    return pages


if __name__ == "__main__":
    out = Path(sys.argv[1])
    html, entries = body({})
    render(html, out)
    pages = find_pages(out, entries, first_body_page=4)
    missing = [e for e in entries if e[3] not in pages]
    html, _ = body(pages)
    render(html, out)
    again = find_pages(out, entries, first_body_page=4)
    print("pages:", len(PdfReader(str(out)).pages), "| toc entries:", len(entries), "| missing:", [m[1] for m in missing],
          "| stable:", again == pages)
