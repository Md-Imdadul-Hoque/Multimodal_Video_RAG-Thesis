r"""Turn the three guides in docs/ into self-rendering HTML pages.

The page renders the Markdown with marked and every ```mermaid block with
Mermaid, both from jsDelivr at pinned versions. Clicking a diagram opens it
at full size. Run after editing the Markdown: python docs/build_pipeline_html.py

For a PDF (A4, numbered pages), print the built page with Chrome. The time
budget lets the two scripts load and Mermaid draw before the page is printed.
For another guide, change both file names (PERCEPTUAL_HASHING draws its
pictures with docs/make_phash_figures.py first):

    "C:\Program Files\Google\Chrome\Application\chrome.exe" --headless=new --no-pdf-header-footer --virtual-time-budget=40000 --print-to-pdf="D:\RAG_openai_gemini\docs\SYSTEM_PIPELINE.pdf" "file:///D:/RAG_openai_gemini/docs/SYSTEM_PIPELINE.html"
"""
import pathlib

DOCS = pathlib.Path(__file__).resolve().parent
# Markdown file -> page title. The simple guide comes first, the reference second.
PAGES = {
    "SYSTEM_PIPELINE.md": "How the System Works",
    "SYSTEM_PIPELINE_TECHNICAL.md": "Pipeline Technical Reference",
    "PERCEPTUAL_HASHING.md": "How Perceptual Hashing Works",
}

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  --bg: #f6f7f9; --surface: #ffffff; --text: #1f2328; --muted: #57606a;
  --line: #d8dee4; --accent: #1a73e8; --code-bg: #f1f3f5; --quote: #fff8e6;
  --quote-line: #e8a33d; --diagram-bg: #ffffff;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0f1216; --surface: #171b21; --text: #e6e8eb; --muted: #9aa4af;
    --line: #2c333b; --accent: #7ab3ff; --code-bg: #1e242b; --quote: #2a2416;
    --quote-line: #c98a2b; --diagram-bg: #ffffff;
  }
}
:root[data-theme="dark"] {
  --bg: #0f1216; --surface: #171b21; --text: #e6e8eb; --muted: #9aa4af;
  --line: #2c333b; --accent: #7ab3ff; --code-bg: #1e242b; --quote: #2a2416;
  --quote-line: #c98a2b; --diagram-bg: #ffffff;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 16px/1.6 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
.layout { display: grid; grid-template-columns: 1fr; max-width: 1480px; margin: 0 auto; }
nav#toc { display: none; }
@media (min-width: 1200px) {
  .layout { grid-template-columns: 300px minmax(0, 1fr); gap: 28px; padding: 0 24px; }
  nav#toc { display: block; position: sticky; top: 0; height: 100vh; overflow-y: auto;
    padding: 24px 8px 40px 0; font-size: 13.5px; border-right: 1px solid var(--line); }
}
nav#toc h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); margin: 18px 0 6px; }
nav#toc a { display: block; color: var(--text); text-decoration: none; padding: 3px 8px; border-radius: 6px; }
nav#toc a:hover { background: var(--code-bg); }
nav#toc a.l3 { padding-left: 20px; color: var(--muted); }
nav#toc a.fig { color: var(--muted); font-size: 12.5px; }
main { padding: 24px 16px 80px; min-width: 0; }
@media (min-width: 700px) { main { padding: 32px 28px 96px; } }
article { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 20px 18px; }
@media (min-width: 700px) { article { padding: 36px 44px; } }
h1 { font-size: 30px; line-height: 1.25; margin: 0 0 12px; }
h2 { font-size: 24px; margin: 48px 0 12px; padding-top: 12px; border-top: 1px solid var(--line); }
h3 { font-size: 19px; margin: 32px 0 8px; }
h4 { font-size: 16.5px; margin: 26px 0 8px; }
h3[id^="figure"], h4[id^="figure"] { color: var(--accent); }
a { color: var(--accent); }
p, li { max-width: 78ch; }
code { font-family: Consolas, "SFMono-Regular", Menlo, monospace; font-size: .9em; background: var(--code-bg);
  padding: 1px 5px; border-radius: 5px; }
pre { background: var(--code-bg); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px;
  overflow-x: auto; white-space: pre-wrap; word-break: break-word; font-size: 13.5px; line-height: 1.5; }
pre code { background: none; padding: 0; }
blockquote { margin: 16px 0; padding: 10px 16px; background: var(--quote); border-left: 4px solid var(--quote-line);
  border-radius: 0 10px 10px 0; }
blockquote p, blockquote li { max-width: none; }
.table-wrap { overflow-x: auto; margin: 14px 0 20px; border: 1px solid var(--line); border-radius: 10px; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { border-bottom: 1px solid var(--line); padding: 7px 10px; text-align: left; vertical-align: top; }
th { background: var(--code-bg); position: sticky; top: 0; }
tr:last-child td { border-bottom: none; }
.diagram { background: var(--diagram-bg); border: 1px solid var(--line); border-radius: 12px; padding: 14px;
  margin: 10px 0 18px; overflow-x: auto; cursor: zoom-in; text-align: center; }
.diagram svg { max-width: 100%; height: auto; }
.diagram.failed { cursor: default; text-align: left; border-color: #d93025; }
.diagram.wide { text-align: left; }
.diagram .hint { display: block; position: sticky; left: 0; font-size: 12px; color: #5f6368; margin-top: 6px; }
#zoom { position: fixed; inset: 0; background: rgba(15,18,22,.86); display: none; z-index: 50;
  overflow: auto; padding: 24px; cursor: zoom-out; }
#zoom .box { background: #fff; border-radius: 12px; padding: 18px; display: inline-block; min-width: 100%; }
#zoom svg { max-width: none !important; }
#status { font-size: 13px; color: var(--muted); margin: 0 0 16px; }
/* Pictures drawn by a script (docs/images): white panels like the diagrams. */
article img { display: block; max-width: 100%; height: auto; margin: 10px auto 18px;
  background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 8px; }
hr { border: none; border-top: 1px solid var(--line); margin: 32px 0; }
/* Print and PDF: A4, numbered pages, light colours, every diagram and table
   shrunk to the page width instead of scrolling. */
@page { size: A4; margin: 16mm 15mm 18mm;
  @bottom-center { content: counter(page) " / " counter(pages); font: 9pt "Segoe UI", Arial, sans-serif; color: #57606a; } }
@media print {
  :root, :root[data-theme="dark"], :root:not([data-theme="light"]) {
    --bg: #ffffff; --surface: #ffffff; --text: #1f2328; --muted: #57606a; --line: #d8dee4;
    --accent: #1a73e8; --code-bg: #f1f3f5; --quote: #fff8e6; --quote-line: #e8a33d; }
  * { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  body { background: #fff; font-size: 10.5pt; line-height: 1.5; }
  nav#toc, #status, #zoom, .diagram .hint { display: none !important; }
  .layout { display: block; max-width: none; padding: 0; }
  main { padding: 0; }
  article { border: none; border-radius: 0; padding: 0; }
  p, li { max-width: none; }
  h1 { font-size: 21pt; }
  h2 { font-size: 15pt; margin-top: 26px; }
  h3 { font-size: 12.5pt; margin-top: 20px; }
  h4 { font-size: 11pt; margin-top: 16px; }
  h1, h2, h3, h4 { break-after: avoid; }
  .diagram { break-inside: avoid; overflow: visible; padding: 8px; }
  /* Mermaid's own max-width keeps a small diagram at its natural size;
     only the wide ones, which scroll on screen, are shrunk to the page. */
  .diagram svg { max-height: 185mm; height: auto !important; }
  .diagram.wide svg { width: 100% !important; max-width: 100% !important; }
  article img { break-inside: avoid; max-height: 200mm; padding: 4px; }
  .table-wrap { overflow: visible; break-inside: auto; }
  th { position: static; }
  tr, pre, blockquote { break-inside: avoid; }
}
</style>
</head>
<body>
<div class="layout">
  <nav id="toc" aria-label="Contents"></nav>
  <main>
    <p id="status">Rendering the document and its diagrams…</p>
    <article id="content"></article>
  </main>
</div>
<div id="zoom" role="dialog" aria-label="Diagram at full size"><div class="box"></div></div>
<script type="text/markdown" id="src">__MARKDOWN__</script>
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js"></script>
<script>
(async function () {
  const status = document.getElementById('status');
  const src = document.getElementById('src').textContent;
  const content = document.getElementById('content');
  content.innerHTML = marked.parse(src, { gfm: true });

  // GitHub-style heading ids, so the Markdown's own links work here too.
  const used = {};
  content.querySelectorAll('h1, h2, h3, h4').forEach(function (h) {
    let slug = h.textContent.trim().toLowerCase().replace(/[^\w\- ]+/g, '').replace(/\s/g, '-');
    if (used[slug] !== undefined) { used[slug] += 1; slug = slug + '-' + used[slug]; } else { used[slug] = 0; }
    if (!h.id) { h.id = slug; }
  });

  // Wide tables scroll inside their own box instead of the page.
  content.querySelectorAll('table').forEach(function (t) {
    const w = document.createElement('div'); w.className = 'table-wrap';
    t.parentNode.insertBefore(w, t); w.appendChild(t);
  });

  // Contents in the sidebar: sections, then the list of figures.
  const toc = document.getElementById('toc');
  let htmlToc = '<h2>Sections</h2>';
  content.querySelectorAll('h2, h3').forEach(function (h) {
    if (/^Figure/.test(h.textContent) || h.textContent === 'Contents') { return; }
    htmlToc += '<a class="' + (h.tagName === 'H3' ? 'l3' : 'l2') + '" href="#' + h.id + '">' + h.textContent + '</a>';
  });
  htmlToc += '<h2>Figures</h2>';
  content.querySelectorAll('h3, h4').forEach(function (h) {
    if (/^Figure/.test(h.textContent)) {
      htmlToc += '<a class="fig" href="#' + h.id + '">' + h.textContent + '</a>';
    }
  });
  toc.innerHTML = htmlToc;

  // Mermaid blocks become diagrams.
  const blocks = Array.from(content.querySelectorAll('pre > code.language-mermaid'));
  blocks.forEach(function (code, i) {
    const div = document.createElement('div');
    div.className = 'diagram';
    div.dataset.index = String(i);
    div.dataset.source = code.textContent;
    code.parentNode.replaceWith(div);
  });
  mermaid.initialize({
    startOnLoad: false, theme: 'default', securityLevel: 'strict',
    flowchart: { htmlLabels: true, useMaxWidth: true, curve: 'basis' },
    sequence: { useMaxWidth: true }, er: { useMaxWidth: true },
    gantt: { useMaxWidth: true, barHeight: 22, fontSize: 12 },
    themeVariables: { fontFamily: '-apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif' }
  });
  window.__mermaidErrors = [];
  const diagrams = Array.from(content.querySelectorAll('.diagram'));
  for (const div of diagrams) {
    const id = 'mmd' + div.dataset.index;
    try {
      const out = await mermaid.render(id, div.dataset.source);
      div.innerHTML = out.svg + '<span class="hint">Click to enlarge</span>';
      // A diagram much wider than the column would shrink to unreadable
      // text. Keep it at no less than 65 % of its natural size and let
      // its card scroll sideways instead.
      const svgEl = div.querySelector('svg');
      const vbw = svgEl && svgEl.viewBox && svgEl.viewBox.baseVal ? svgEl.viewBox.baseVal.width : 0;
      if (vbw && vbw * 0.65 > div.clientWidth - 28) {
        svgEl.style.maxWidth = 'none';
        svgEl.style.width = Math.round(vbw * 0.65) + 'px';
        svgEl.style.height = 'auto';
        div.classList.add('wide');
        div.querySelector('.hint').textContent = 'Scroll sideways, or click to enlarge';
      }
    } catch (err) {
      window.__mermaidErrors.push({ index: Number(div.dataset.index), message: String(err && err.message || err) });
      div.classList.add('failed');
      div.innerHTML = '<strong>Diagram could not be drawn.</strong><pre></pre>';
      div.querySelector('pre').textContent = div.dataset.source;
      const stray = document.getElementById('d' + id);
      if (stray) { stray.remove(); }
    }
  }
  window.__mermaidDone = true;
  status.textContent = diagrams.length + ' diagrams drawn' +
    (window.__mermaidErrors.length ? ', ' + window.__mermaidErrors.length + ' failed' : '') +
    '. Click a diagram to see it at full size.';

  // Full-size view of a diagram.
  const zoom = document.getElementById('zoom');
  content.addEventListener('click', function (e) {
    const d = e.target.closest('.diagram');
    if (!d || d.classList.contains('failed')) { return; }
    const svg = d.querySelector('svg'); if (!svg) { return; }
    const copy = svg.cloneNode(true);
    const vb = (svg.getAttribute('viewBox') || '').split(/\s+/).map(Number);
    if (vb.length === 4 && vb[2] > 0) { copy.setAttribute('width', String(Math.max(vb[2], 900))); copy.removeAttribute('style'); }
    zoom.querySelector('.box').innerHTML = ''; zoom.querySelector('.box').appendChild(copy);
    zoom.style.display = 'block';
  });
  zoom.addEventListener('click', function () { zoom.style.display = 'none'; });
  document.addEventListener('keydown', function (e) { if (e.key === 'Escape') { zoom.style.display = 'none'; } });

  if (location.hash) { const t = document.getElementById(location.hash.slice(1)); if (t) { t.scrollIntoView(); } }
})();
</script>
</body>
</html>
"""

for name, title in PAGES.items():
    md = (DOCS / name).read_text(encoding="utf-8")
    assert "</script" not in md.lower() and "<!--" not in md and "<script" not in md.lower()
    # The guides link to each other's Markdown, which GitHub shows as a page.
    # In the built pages the same links lead to the HTML versions.
    for other in PAGES:
        md = md.replace("](" + other, "](" + other.replace(".md", ".html"))
    # Raw on purpose: a script element does not decode HTML entities.
    out = TEMPLATE.replace("__TITLE__", title).replace("__MARKDOWN__", md)
    target = DOCS / name.replace(".md", ".html")
    target.write_text(out, encoding="utf-8")
    print("wrote", target, len(out), "characters")
