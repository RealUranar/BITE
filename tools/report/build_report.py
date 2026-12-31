"""Build the artifact page from REPORT.md and template.html.
usage: py -3 build_report.py <docs/history/report-2026-11-26.md> <template.html> <out.html>
"""
import html
import re
import sys

import mistune

SCALE = 2.0  # chart axis 0 .. 2.0 (bite time / libcint time)

# (group, label, description, low, high) -- speed-4, single thread
ROWS = [
    ("One-electron", "V", "nuclear attraction", 0.13, 0.13),
    (None, "T", "kinetic energy", 0.43, 0.43),
    (None, "S", "overlap", 0.68, 0.68),
    (None, "r r", "second moment", 0.78, 0.78),
    (None, "r", "dipole", 0.89, 0.89),
    ("Coulomb and three-centre", "(P|Q)", "two-centre", 0.83, 0.87),
    (None, "(ab|P)", "three-centre", 0.43, 0.62),
    (None, "∫abP", "three-centre overlap", 0.62, 0.62),
    (None, "(ab|cd)", "four-centre", 0.43, 0.56),
    ("Single uncontracted blocks through the engine", "(dd|f)", "one block", 1.37, 1.37),
    (None, "(ff|g)", "one block", 1.03, 1.03),
    (None, "∇(dd|f)", "int3c2e_ip1", 1.72, 1.72),
    (None, "∇(ff|g)", "int3c2e_ip1", 1.97, 1.97),
]


def pct(v):
    return f"{v / SCALE * 100:.2f}%"


def chart():
    out = []
    for grp, lab, desc, lo, hi in ROWS:
        if grp:
            out.append(f'      <div class="grp">{html.escape(grp)}</div>')
        cls = "fast" if hi < 1.0 else "slow"
        single = lo == hi
        if single:
            bar = f'<span class="bar single" style="left:{pct(lo)}"></span>'
            txt = f"{lo:.2f}"
        else:
            bar = f'<span class="bar" style="left:{pct(lo)};width:{pct(hi - lo)}"></span>'
            txt = f"{lo:.2f}–{hi:.2f}"
        # keep the label clear of the reference line at 1.0 and of the right edge
        if hi > 1.5 or 0.7 <= hi < 1.0:
            val = f'<span class="val before" style="left:{pct(lo)}">{txt}</span>'
        else:
            val = f'<span class="val after" style="left:{pct(hi)}">{txt}</span>'
        out.append(
            f'      <div class="row {cls}"><div class="lab"><b>{html.escape(lab)}</b> '
            f'<span>{html.escape(desc)}</span></div><div class="track">{bar}{val}</div></div>'
        )
    ticks = ""
    for t in (0.0, 0.5, 1.0, 1.5, 2.0):
        cls = ' class="ref"' if t == 1.0 else ""
        txt = "1.0 = libcint" if t == 1.0 else f"{t:.1f}"
        ticks += f'<span{cls} style="left:{pct(t)}">{txt}</span>'
    out.append(f'      <div class="row axis-row"><div class="lab"></div><div class="axis">{ticks}</div></div>')
    return "\n".join(out)


class Renderer(mistune.HTMLRenderer):
    def __init__(self):
        super().__init__(escape=True)
        self.sections = []

    def heading(self, text, level, **attrs):
        if level == 1:
            return ""
        if level == 2:
            n = len(self.sections) + 1
            text = re.sub(r"^\d+\.\s+", "", text)
            sid = f"sec-{n}"
            self.sections.append((sid, text))
            close = "</section>\n" if n > 1 else ""
            return f'{close}<section id="{sid}">\n<h2><span class="n">{n}</span>{text}</h2>\n'
        return f"<h{level}>{text}</h{level}>\n"

    def link(self, text, url, title=None):
        if url.startswith("http://") or url.startswith("https://"):
            return f'<a href="{html.escape(url)}">{text}</a>'
        return f'<span class="f">{text}</span>'  # repository-relative: show the path, no link

    def table(self, text):
        head = text.split("</thead>")[0]
        cls = ' class="wide"' if head.count("<th") >= 4 else ""
        return f'<div class="tbl"><table{cls}>\n{text}</table></div>\n'

    def paragraph(self, text):
        if re.match(r"\s*(<em>)?Sources?:", text):
            return f'<p class="src">{text}</p>\n'
        return f"<p>{text}</p>\n"


def main():
    src, tpl, dst = sys.argv[1:4]
    md = open(src, encoding="utf-8").read()
    r = Renderer()
    body = mistune.create_markdown(renderer=r, plugins=["table", "strikethrough"])(md)
    if r.sections:
        body += "</section>\n"
    toc = "\n".join(f'      <li><a href="#{sid}">{t}</a></li>' for sid, t in r.sections)
    page = open(tpl, encoding="utf-8").read()
    page = page.replace("{{CHART}}", chart()).replace("{{TOC}}", toc).replace("{{BODY}}", body)
    open(dst, "w", encoding="utf-8", newline="\n").write(page)
    print(f"sections: {len(r.sections)}; tables: {body.count('<table>')}; bytes: {len(page.encode('utf-8'))}")
    leftovers = re.findall(r"\{\{[A-Z]+\}\}", page)
    if leftovers:
        print("UNREPLACED:", leftovers)


if __name__ == "__main__":
    main()
