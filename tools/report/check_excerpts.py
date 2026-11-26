"""Check that the C++ excerpts in a Markdown document are verbatim source.

Every ```cpp fence must be preceded by a line of the form
    Source: `src/path/file.cpp` lines 120-141
(en dash or hyphen). Each line inside the fence, except blank lines and lines that
are only `// ...`, must occur (whitespace-stripped) in that file within the stated
range, widened by SLACK lines.

usage: py -3.11 tools/report/check_excerpts.py <doc.md> [<doc.md> ...]   (run from the project root)
"""
import re
import sys
from pathlib import Path

SLACK = 12
SRC = re.compile(r"^Source:\s*`([^`]+)`\s*,?\s*lines?\s*(\d+)\s*(?:[–—-]\s*(\d+))?")


def check(doc: Path) -> int:
    lines = doc.read_text(encoding="utf-8").splitlines()
    bad = blocks = 0
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("```cpp"):
            blocks += 1
            j = i - 1
            while j >= 0 and not lines[j].strip():
                j -= 1
            m = SRC.match(lines[j].strip()) if j >= 0 else None
            end = i + 1
            while end < len(lines) and not lines[end].strip().startswith("```"):
                end += 1
            body = lines[i + 1:end]
            if not m:
                print(f"{doc.name}:{i + 1}: cpp block without a Source line")
                bad += 1
            else:
                path, lo, hi = m.group(1), int(m.group(2)), int(m.group(3) or m.group(2))
                f = Path(path)
                if not f.is_file():
                    print(f"{doc.name}:{i + 1}: file not found: {path}")
                    bad += 1
                else:
                    src = f.read_text(encoding="utf-8", errors="replace").splitlines()
                    window = {s.strip() for s in src[max(0, lo - 1 - SLACK):hi + SLACK]}
                    missing = [b for b in body if b.strip() and b.strip() != "// ..." and b.strip() not in window]
                    if missing:
                        bad += 1
                        print(f"{doc.name}:{i + 1}: {len(missing)}/{len(body)} lines not in {path} {lo}-{hi}; first: {missing[0].strip()[:90]}")
            i = end
        i += 1
    print(f"{doc.name}: {blocks} cpp blocks, {bad} with problems")
    return bad


if __name__ == "__main__":
    sys.exit(1 if sum(check(Path(p)) for p in sys.argv[1:]) else 0)
