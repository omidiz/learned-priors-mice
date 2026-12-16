"""Build reports/project_report.pdf from reports/project_report.html (Chromium via Playwright).

Usage: python reports/build_report.py [--html ...] [--figdir figures] [--pdf ...]
Image paths written as src="FIG/<name>.png" are resolved against --figdir.
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", default="reports/project_report.html")
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--pdf", default="reports/project_report.pdf")
    args = ap.parse_args()
    html = (ROOT / args.html).read_text()
    html = html.replace('src="FIG/', f'src="{(ROOT / args.figdir).as_uri()}/')
    tmp = Path(tempfile.mkdtemp()) / "report.html"
    tmp.write_text(html)
    pdf = ROOT / args.pdf
    js = f"""
const {{ chromium }} = require('playwright');
(async () => {{
  const b = await chromium.launch(); const p = await b.newPage();
  await p.goto('{tmp.as_uri()}', {{ waitUntil: 'networkidle' }});
  await p.evaluate(() => document.fonts.ready);
  await p.pdf({{ path: '{pdf}', format: 'A4', printBackground: true, displayHeaderFooter: true,
    headerTemplate: '<div></div>',
    footerTemplate: '<div style="width:100%;font-size:8px;color:#888;text-align:center;font-family:sans-serif"><span class="pageNumber"></span> / <span class="totalPages"></span></div>',
    margin: {{ top: '16mm', bottom: '16mm', left: '14mm', right: '14mm' }} }});
  await b.close();
}})();"""
    (tmp.parent / "render.js").write_text(js)
    subprocess.run(["node", str(tmp.parent / "render.js")], check=True, cwd=tmp.parent)
    print("saved", pdf)


if __name__ == "__main__":
    main()
