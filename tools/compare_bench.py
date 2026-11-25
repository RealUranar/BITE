#!/usr/bin/env python
"""Compact table of a gtoint_bench JSON run.

usage: py -3.11 tools/compare_bench.py new.json [old.json]

Columns: case, gtoint ms, libcint ms, ratio (= gtoint/libcint, min times); with old.json also the
speed-up of gtoint vs the old run (old gtoint min time / new gtoint min time). Micro cases are
times per single shell tuple (reported in ms as well, hence the small numbers); a trailing '*' marks
sampled (extrapolated) cases.
"""
import json
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d, {(c["suite"], c["name"]): c for c in d["cases"]}


def fmt(x):
    return f"{x:10.4g}" if x < 1e4 else f"{x:10.0f}"


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    new_meta, new = load(argv[1])
    old = load(argv[2])[1] if len(argv) > 2 else None
    m = new_meta["metadata"]
    head = f"{m.get('date', '?')}  pin={m.get('cpu_pin', '?')}  {m.get('arch_option', '?')}  {m.get('build_type', '')}"
    if m.get("quick"):
        head += "  QUICK"
    lines = [head]
    hdr = f"{'case':<50}{'gtoint ms':>11}{'libcint ms':>11}{'ratio':>8}"
    if old is not None:
        hdr += f"{'speedup':>9}"
    lines.append(hdr)
    for key, c in new.items():
        name = f"{c['suite']}: {c['name']}" + ("*" if c.get("sampled") else "")
        if len(name) > 49:
            name = name[:48] + "~"
        row = f"{name:<50}{fmt(c['gtoint_s_min'] * 1e3):>11}{fmt(c['libcint_s_min'] * 1e3):>11}{c['ratio']:>8.2f}"
        if old is not None:
            o = old.get(key)
            row += f"{o['gtoint_s_min'] / c['gtoint_s_min']:>8.2f}x" if o else f"{'-':>9}"
        lines.append(row)
    failed = m.get("failed_cases") or []
    if failed:
        lines.append("FAILED CASES: " + ", ".join(failed))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
