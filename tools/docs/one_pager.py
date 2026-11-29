"""Build the judges' one-pager: docs/one-pager.md -> docs/one-pager.pdf (exactly one A4 page).

usage: python3 tools/docs/one_pager.py

Steps: draw docs/one-pager/scores.svg from docs/one-pager/scores.csv, render the Markdown to HTML with pandoc
(images embedded, two-column print CSS), print it with headless Chrome, and shrink the type until pdfinfo reports
one page. Needs pandoc, google-chrome (or chromium) and pdfinfo on PATH. Dev tooling only; never imported by policy/.
"""
from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
SOURCE = DOCS / "one-pager.md"
ASSETS = DOCS / "one-pager"
OUT_PDF = DOCS / "one-pager.pdf"
FONT_SIZES_PT = (9.0, 8.75, 8.5, 8.25, 8.0, 7.75, 7.5, 7.25, 7.0)

CSS = """
@page {{ size: A4; margin: 9mm 10mm; }}
html {{ font-family: Helvetica, Arial, sans-serif; font-size: {size}pt; line-height: 1.28; color: #1a1a1a; }}
body {{ margin: 0; column-count: 2; column-gap: 7mm; }}
h1 {{ column-span: all; font-size: 1.75em; margin: 0 0 0.15em; }}
h1 + p {{ column-span: all; margin: 0 0 0.5em; color: #444; }}
h2 {{ font-size: 1.12em; margin: 0.55em 0 0.2em; color: #1d4fa6; break-after: avoid; }}
p {{ margin: 0 0 0.4em; }}
ul {{ margin: 0 0 0.4em; padding-left: 1.1em; }}
li {{ margin: 0 0 0.12em; }}
table {{ border-collapse: collapse; width: 100%; margin: 0 0 0.45em; font-size: 0.92em; break-inside: avoid; }}
th, td {{ border-bottom: 1px solid #d8dbe0; padding: 1px 4px; text-align: left; vertical-align: top; }}
th {{ background: #f1f4f9; }}
figure {{ margin: 0 0 0.4em; break-inside: avoid; }}
figure.wide, .wide {{ column-span: all; }}
figure img {{ width: 100%; }}
figure.wide img {{ width: 64%; display: block; margin: 0 auto; }}
figcaption {{ font-size: 0.85em; color: #666; }}
code {{ font-size: 0.92em; }}
a {{ color: #1d4fa6; text-decoration: none; }}
"""


def tool(*names: str) -> str:
    for name in names:
        path = shutil.which(name)
        if path:
            return path
    sys.exit(f"one_pager: none of {names} on PATH")


def draw_scores() -> None:
    """Official score per submission (grey dots), best so far (blue step line), latest marked."""
    rows = list(csv.DictReader((ASSETS / "scores.csv").open()))
    left, right, y_top, base = 52, 740, 52, 250
    step = (right - left) / max(1, len(rows) - 1)
    x = lambda i: left + i * step  # noqa: E731
    y = lambda s: base - s / 100 * (base - y_top)  # noqa: E731
    best, path, dots, ticks = 0.0, [], [], []
    for i, r in enumerate(rows):
        score = float(r["score"])
        best = max(best, score)
        path.append(f"M{x(i):.1f} {y(best):.1f}" if i == 0 else f"H{x(i):.1f}V{y(best):.1f}")
        last = i == len(rows) - 1
        dots.append(f'<circle cx="{x(i):.1f}" cy="{y(score):.1f}" r="{5.5 if last else 4}" '
                    f'fill="{"#2f6fd6" if last else "#b9bdc4"}"><title>#{r["sub"]} {r["scored"]}: '
                    f'{score:.2f}. {r["change"]}</title></circle>')
        ticks.append(f'<text x="{x(i):.1f}" y="{base + 18}" text-anchor="middle" font-size="10.5" fill="#666">'
                     f'{r["sub"]}</text>')
    latest = rows[-1]
    grid = "".join(f'<line x1="{left}" x2="{right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e3e5e9"/>'
                   f'<text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#666">{v}</text>'
                   for v in (0, 25, 50, 75, 100))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 290" font-family="Helvetica, Arial, sans-serif" '
           f'font-size="12" role="img" aria-label="Official score per submission">'
           f'<text x="24" y="24" font-size="15" font-weight="600" fill="#1a1a1a">Official score: 0 to '
           f'{float(latest["score"]):.2f} in {len(rows)} submissions</text>'
           f'{grid}<path d="{"".join(path)}" fill="none" stroke="#2f6fd6" stroke-width="2"/>{"".join(dots)}'
           f'{"".join(ticks)}<text x="{x(len(rows) - 1) - 8:.1f}" y="{y(float(latest["score"])) - 12:.1f}" '
           f'text-anchor="end" font-weight="600" fill="#1a1a1a">#{latest["sub"]} {float(latest["score"]):.2f}</text>'
           f'<text x="{left}" y="{base + 36}" font-size="11" fill="#666">EngineExchange total per submission '
           f'(Sat 28 - Sun 29 Nov 2026); blue line = best so far</text></svg>\n')
    (ASSETS / "scores.svg").write_text(svg)


def pages(pdf: Path) -> int:
    info = subprocess.run([tool("pdfinfo"), str(pdf)], capture_output=True, text=True, check=True).stdout
    return int(next(line.split()[-1] for line in info.splitlines() if line.startswith("Pages:")))


def build() -> None:
    draw_scores()
    pandoc, chrome = tool("pandoc"), tool("google-chrome", "chromium", "chromium-browser")
    with tempfile.TemporaryDirectory() as tmp:
        html, pdf = Path(tmp) / "one-pager.html", Path(tmp) / "one-pager.pdf"
        for size in FONT_SIZES_PT:
            css = Path(tmp) / "print.css"
            css.write_text(CSS.format(size=size))
            subprocess.run([pandoc, str(SOURCE), "-s", "--embed-resources", f"--resource-path={DOCS}",
                            f"--css={css}", "--metadata", "pagetitle=JobSeekers one-pager", "-o", str(html)],
                           check=True)
            subprocess.run([chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                            f"--user-data-dir={tmp}/profile", f"--print-to-pdf={pdf}", html.as_uri()],
                           check=True, capture_output=True)
            if pages(pdf) == 1:
                shutil.copyfile(pdf, OUT_PDF)
                print(f"one_pager: {OUT_PDF.relative_to(ROOT)} = 1 page at {size} pt")
                return
        sys.exit(f"one_pager: still {pages(pdf)} pages at {FONT_SIZES_PT[-1]} pt; shorten docs/one-pager.md")


if __name__ == "__main__":
    build()
