"""Summarise the JSON files of tools/overnight_bench.ps1.

usage: py -3 tools/overnight_summary.py <results dir> [--md <out.md>]

Per case, over the rounds: n, median of the per-run minimum time of both sides, and the ratio
(first side / second side) as the geometric mean with a 95 % interval (t distribution on log ratios).
For the A/B jobs (ab-base-*, ab-new-*): the ratio new / base per case, paired inside each round.
A ratio whose interval contains 1 is reported as "no difference".
"""
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

try:
    from scipy.stats import t as _t

    def tq(n):
        return float(_t.ppf(0.975, n - 1))
except Exception:  # pragma: no cover - scipy missing: normal quantile, said in the output
    def tq(n):
        return 1.96


def ci(logs):
    """geometric mean and 95 % interval of ratios given their logs"""
    n = len(logs)
    m = statistics.fmean(logs)
    if n < 2:
        return math.exp(m), None, None
    h = tq(n) * statistics.stdev(logs) / math.sqrt(n)
    return math.exp(m), math.exp(m - h), math.exp(m + h)


def first(case, *keys):
    for k in keys:
        if k in case:
            return case[k]
    return 0.0


def main():
    d = Path(sys.argv[1])
    md = Path(sys.argv[sys.argv.index("--md") + 1]) if "--md" in sys.argv else None
    runs = defaultdict(dict)  # label -> round -> {case name: (a_min, b_min)}
    meta = {}
    for f in sorted(d.glob("*-r*.json")):
        m = re.match(r"(.+)-r(\d+)\.json$", f.name)
        try:
            js = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"unreadable: {f.name}: {e}")
            continue
        meta = js.get("metadata", meta)
        failed = js.get("metadata", {}).get("failed_cases", [])
        if failed:
            print(f"{f.name}: failed cases: {failed}")
        cases = {}
        for c in js.get("cases", []):
            a = first(c, "bite_s_min", "gtoint_s_min")
            b = first(c, "libcint_s_min")
            # "|" in a case name such as (ab|P) would break the Markdown tables
            cases[(c["suite"] + "/" + c["name"]).replace("|", "\\|")] = (a, b)
        runs[m.group(1)][int(m.group(2))] = cases

    out = []
    out.append(f"# Timing summary: {d.name}")
    out.append("")
    out.append(f"CPU: {meta.get('cpu', '?')}; compiler: {meta.get('compiler', '?')}; "
               f"arch: {meta.get('arch_option', '?')}; build: {meta.get('build_type', '?')}.")
    out.append("Times are the minimum over the repetitions inside one benchmark run; n = number of runs (rounds). "
               "Ratio = first side / second side, geometric mean over the runs with a 95 % interval.")
    out.append("")

    for label in sorted(k for k in runs if not re.match(r"ab\d*-", k)):
        rounds = runs[label]
        names = []
        for r in sorted(rounds):
            for nm in rounds[r]:
                if nm not in names:
                    names.append(nm)
        out.append(f"## {label} ({len(rounds)} runs)")
        out.append("")
        out.append("| case | n | first side, median of minima (s) | second side (s) | ratio | 95 % interval | verdict |")
        out.append("|---|---|---|---|---|---|---|")
        for nm in names:
            a = [rounds[r][nm][0] for r in sorted(rounds) if nm in rounds[r] and rounds[r][nm][0] > 0]
            b = [rounds[r][nm][1] for r in sorted(rounds) if nm in rounds[r] and rounds[r][nm][1] > 0]
            pairs = [(rounds[r][nm][0], rounds[r][nm][1]) for r in sorted(rounds)
                     if nm in rounds[r] and rounds[r][nm][0] > 0 and rounds[r][nm][1] > 0]
            am = f"{statistics.median(a):.4g}" if a else "-"
            bm = f"{statistics.median(b):.4g}" if b else "-"
            if pairs:
                g, lo, hi = ci([math.log(x / y) for x, y in pairs])
                iv = f"{lo:.3f} .. {hi:.3f}" if lo is not None else "n = 1"
                verdict = "-" if lo is None else ("no difference" if lo <= 1.0 <= hi else ("first faster" if hi < 1 else "first slower"))
                out.append(f"| {nm} | {len(pairs)} | {am} | {bm} | {g:.3f} | {iv} | {verdict} |")
            else:
                out.append(f"| {nm} | {max(len(a), len(b))} | {am} | {bm} | - | - | - |")
        out.append("")

    for group in sorted({k.split("-")[0] for k in runs if k.startswith("ab")}):
        base = {k: v for k, v in runs.items() if k.startswith(group + "-base")}
        new = {k: v for k, v in runs.items() if k.startswith(group + "-new")}
        if not (base and new):
            continue
        out.append(f"## A/B of two builds, group {group} (new / base, paired inside each round)")
        out.append("")
        out.append("| case | n pairs | base, median (s) | new, median (s) | new / base | 95 % interval | verdict |")
        out.append("|---|---|---|---|---|---|---|")
        logs = defaultdict(list)
        bt = defaultdict(list)
        nt = defaultdict(list)
        for bl in sorted(base):
            nl = bl.replace(group + "-base", group + "-new")
            if nl not in new:
                continue
            for r in sorted(base[bl]):
                if r not in new[nl]:
                    continue
                for nm, (ta, _) in base[bl][r].items():
                    tb = new[nl][r].get(nm, (0, 0))[0]
                    if ta > 0 and tb > 0:
                        logs[nm].append(math.log(tb / ta))
                        bt[nm].append(ta)
                        nt[nm].append(tb)
        for nm in logs:
            g, lo, hi = ci(logs[nm])
            iv = f"{lo:.3f} .. {hi:.3f}" if lo is not None else "n = 1"
            verdict = "-" if lo is None else ("no difference" if lo <= 1.0 <= hi else ("new faster" if hi < 1 else "new slower"))
            out.append(f"| {nm} | {len(logs[nm])} | {statistics.median(bt[nm]):.4g} | {statistics.median(nt[nm]):.4g} "
                       f"| {g:.3f} | {iv} | {verdict} |")
        out.append("")

    log = d / "driver.log"
    if log.exists():
        out.append("## Driver log")
        out.append("")
        out.append("```")
        out.extend(log.read_text(encoding="utf-8", errors="replace").splitlines())
        out.append("```")
    text = "\n".join(out) + "\n"
    if md:
        md.write_text(text, encoding="utf-8")
        print(f"written: {md}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
