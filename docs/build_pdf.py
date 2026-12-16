"""Convert docs/Documentation.md to docs/Documentation.html and docs/Documentation.pdf (headless Edge/Chrome).

Run from the project root:  python docs/build_pdf.py
"""
import shutil
import subprocess
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
md_text = (DOCS / "Documentation.md").read_text(encoding="utf-8")
body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Egyptian Real Estate Price Intelligence System</title>
<style>
 @page {{ size: A4; margin: 16mm 14mm; }}
 body {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1d2733; }}
 h1 {{ color: #17324d; font-size: 22pt; border-bottom: 3px solid #2a6f97; padding-bottom: 6px; }}
 h2 {{ color: #17324d; border-bottom: 1px solid #c9d6e2; padding-bottom: 3px; margin-top: 22px; page-break-after: avoid; }}
 h3 {{ color: #2a6f97; page-break-after: avoid; }}
 table {{ border-collapse: collapse; width: 100%; margin: 8px 0 14px; font-size: 9pt; page-break-inside: avoid; }}
 th {{ background: #17324d; color: #fff; padding: 5px 6px; text-align: left; }}
 td {{ border: 1px solid #c9d6e2; padding: 4px 6px; vertical-align: top; }}
 tr:nth-child(even) td {{ background: #f3f7fa; }}
 p:has(+ p > img) {{ break-after: avoid; page-break-after: avoid; }}
 img {{ max-width: 100%; max-height: 225mm; display: block; margin: 8px auto 14px; page-break-inside: avoid; }}
 code {{ background: #eef2f5; padding: 1px 4px; border-radius: 3px; font-size: 9pt; }}
</style></head><body>{body}</body></html>"""
html_path = DOCS / "Documentation.html"
html_path.write_text(html, encoding="utf-8")

browsers = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            shutil.which("msedge") or "", shutil.which("chrome") or ""]
exe = next((b for b in browsers if b and Path(b).exists()), None)
if exe is None:
    raise SystemExit("No Edge/Chrome found: open docs/Documentation.html and print it to PDF.")
pdf = DOCS / "Documentation.pdf"
subprocess.run([exe, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", html_path.as_uri()], check=True, timeout=120)
print("wrote", pdf)
