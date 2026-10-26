"""Build the MenthorQ vol-surface site (Cloudflare Pages): public/index.html from saved payloads.

    PYTHONPATH=../volatility_surface/src python build.py payloads.json
    npx wrangler pages deploy public --project-name menthorq-vol-surface --branch main

The page is mqvol.web.render_html (the reference page in the package) restyled for the site: the
Bergoom typeface (https://github.com/dchest/bergoom, SIL Open Font License 1.1, licence in
public/fonts/OFL.txt) served from the site itself instead of Google Fonts. The site is kept out of
the package itself; functions/_middleware.js puts it behind a login (Pages secrets SITE_USER
and SITE_PASSWORD) and public/_headers sets the security headers.
"""
import json
import re
import sys
from pathlib import Path

from mqvol.web import render_html

ROOT = Path(__file__).parent

# Bergoom has equal-width digits (497 units), so number columns still line up.
SITE_CSS = """<style>
@font-face { font-family: "Bergoom"; src: url("fonts/Bergoom-Regular.woff2") format("woff2"); font-weight: 400; font-display: swap; }
@font-face { font-family: "Bergoom"; src: url("fonts/Bergoom-Semibold.woff2") format("woff2"); font-weight: 500 600; font-display: swap; }
@font-face { font-family: "Bergoom"; src: url("fonts/Bergoom-Bold.woff2") format("woff2"); font-weight: 700; font-display: swap; }
:root { --font-data: "Bergoom", "Source Sans 3", "Helvetica Neue", Arial, sans-serif; }
</style>
"""


def restyle(html: str) -> str:
    html, n = re.subn(r'<link rel="(?:preconnect|stylesheet)" href="https://fonts\.g[^"]*"[^>]*>\n', "", html)
    if n != 3 or "</head>" not in html:
        raise ValueError("unexpected page template: font links or </head> not found")
    return html.replace("</head>", SITE_CSS + "</head>", 1)


if __name__ == "__main__":
    payloads = json.loads(Path(sys.argv[1]).read_text())
    out = ROOT / "public" / "index.html"
    out.write_text(restyle(render_html(payloads)), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(payloads)} underlyings)")
