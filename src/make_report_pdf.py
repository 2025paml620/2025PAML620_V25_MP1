"""Build report.pdf from docs/final_report.md (Markdown -> HTML -> PDF).

The HTML is printed to PDF by headless Microsoft Edge or Chrome, which also
renders the Mermaid architecture diagram (mermaid.js is loaded from a CDN, so
this step needs internet access). The page count of the main body (everything
before "Appendix A") is reported, because the brief allows at most 8 pages
plus appendices.

    python -m src.make_report_pdf
"""

import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "docs" / "final_report.md"
OUTPUT = PROJECT_ROOT / "report.pdf"
BROWSERS = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
)

CSS = """
@page { size: A4; margin: 12mm 14mm 12mm 14mm; }
body { font-family: Calibri, 'Segoe UI', Arial, sans-serif; font-size: 10pt; line-height: 1.22; color: #111; }
h1 { font-size: 16pt; margin: 0 0 4pt; }
h2 { font-size: 13pt; margin: 10pt 0 4pt; border-bottom: 1px solid #999; padding-bottom: 1pt; }
h3 { font-size: 11pt; margin: 8pt 0 3pt; }
p { margin: 3pt 0; }
ul, ol { margin: 2pt 0 3pt; padding-left: 16pt; }
li { margin: 0.5pt 0; }
table { border-collapse: collapse; margin: 4pt 0 6pt; font-size: 9pt; }
th, td { border: 1px solid #aaa; padding: 1.5pt 4pt; vertical-align: top; }
th { background: #eee; }
code { font-family: Consolas, monospace; font-size: 8.6pt; }
blockquote { margin: 3pt 0; padding-left: 8pt; border-left: 3px solid #bbb; color: #333; }
img { max-width: 100%; }
pre.mermaid { text-align: center; margin: 4pt 0; }
pre.mermaid svg { width: 100% !important; max-width: 100% !important; height: auto; max-height: 232mm; }
.newpage { break-before: page; }
.appendix { break-before: page; }
"""

MERMAID = """
<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
<script>
  mermaid.initialize({ startOnLoad: true, theme: 'neutral',
                       flowchart: { useMaxWidth: true, htmlLabels: true, nodeSpacing: 25, rankSpacing: 28 },
                       themeVariables: { fontSize: '15px' } });
</script>
"""


def render_html(markdown_text, title):
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    default_fence = md.renderer.rules.get("fence")

    def fence(tokens, idx, options, env):
        token = tokens[idx]
        if token.info.strip() == "mermaid":
            return f'<pre class="mermaid">{html.escape(token.content)}</pre>\n'
        return default_fence(tokens, idx, options, env)

    md.renderer.rules["fence"] = fence
    body = md.render(markdown_text)
    # Images are linked relative to docs/; make them absolute for the browser.
    body = body.replace('src="../', f'src="{PROJECT_ROOT.as_uri()}/')
    # Appendices start on a new page.
    body = body.replace("<h2>Appendix A", '<h2 class="appendix">Appendix A', 1)
    # The architecture diagram gets a page of its own.
    body = body.replace("<h2>2. Architecture", '<h2 class="newpage">2. Architecture', 1)
    body = body.replace("<h2>3. Tasks 1 to 5", '<h2 class="newpage">3. Tasks 1 to 5', 1)
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{CSS}</style>{MERMAID}</head><body>{body}</body></html>")


def find_browser():
    for path in BROWSERS:
        if Path(path).is_file():
            return path
    sys.exit("Microsoft Edge or Google Chrome is needed to print the PDF.")


def print_pdf(browser, html_text, pdf_path, workdir):
    page = Path(workdir) / (pdf_path.stem + ".html")
    page.write_text(html_text, encoding="utf-8")
    profile = Path(workdir) / "profile"
    subprocess.run([browser, "--headless", "--disable-gpu", f"--user-data-dir={profile}",
                    "--no-pdf-header-footer", "--virtual-time-budget=20000",
                    f"--print-to-pdf={pdf_path}", page.as_uri()],
                   check=True, capture_output=True, timeout=180)


def page_count(pdf_path):
    data = pdf_path.read_bytes()
    return len(re.findall(rb"/Type\s*/Page[^s]", data))


def main():
    text = SOURCE.read_text(encoding="utf-8")
    browser = find_browser()
    with tempfile.TemporaryDirectory() as workdir:
        print_pdf(browser, render_html(text, "RecallBot V25 report"), OUTPUT, workdir)
        body_only = text.split("## Appendix A", 1)[0]
        body_pdf = Path(workdir) / "body.pdf"
        print_pdf(browser, render_html(body_only, "body"), body_pdf, workdir)
        body_pages = page_count(body_pdf)
    total = page_count(OUTPUT)
    print(f"Wrote {OUTPUT}: {total} pages in all; main body {body_pages} pages "
          f"(limit 8), appendices {total - body_pages}.")
    if body_pages > 8:
        print("WARNING: the main body is over the 8-page limit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
