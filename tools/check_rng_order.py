#!/usr/bin/env python3
"""Finds statements in the tests whose random draws depend on the compiler's evaluation order.

Two expressions that consume the same random engine are a problem when they are arguments of one call or
operands of one operator: C++ leaves their order open, GCC and clang choose differently, and the test then
checks different random cases per compiler. Elements of a braced list are ordered and are fine.

  python tools/check_rng_order.py [dir ...]     exit code 1 if a statement is found (default dir: tests)
  python tools/check_rng_order.py --self-test
"""
import re
import sys
from pathlib import Path

ENGINE_DECL = re.compile(r"std::mt19937(?:_64)?\s*&?\s*(\w+)")
OPEN, CLOSE = "([{", ")]}"


def strip(src: str) -> str:
    """Comments and string/char literals replaced by spaces (positions kept)."""
    pat = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
    return pat.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), src)


def findings(src: str):
    src = strip(src)
    engines = set(ENGINE_DECL.findall(src))
    if not engines:
        return []
    src = src.replace("::", "  ")   # not the ':' of a conditional
    use = re.compile(r"[(,]\s*(?:%s)\s*[,)]" % "|".join(map(re.escape, sorted(engines))))
    uses = {m.start() for m in use.finditer(src)}
    # per use: position, the brackets around the consuming call, and how deep the position sits inside them
    info, stack = [], []
    for i, ch in enumerate(src):
        if i in uses:   # '(' opens the consuming call itself; ',' is already inside it
            info.append((i, tuple(stack) if ch == "(" else tuple(stack[:-1]), 0 if ch == "(" else 1,
                         i if ch == "(" else stack[-1][1]))
        if ch in OPEN:
            stack.append((ch, i))
        elif ch in CLOSE and stack:
            stack.pop()
    out = []
    for (p, sp, dp, call), (q, sq, _, _) in zip(info, info[1:]):
        if any(pos == call for _, pos in sq):
            continue   # the second draw is an argument of the first call: evaluated before the call runs
        common = 0
        while common < min(len(sp), len(sq)) and sp[common] == sq[common]:
            common += 1
        in_brace = common == 0 or sp[common - 1][0] == "{"
        # depth is relative to the first draw. Ordered if a ';' follows that is not inside a bracket opened
        # after it, or a ',' at the level of the innermost common bracket when that is a brace (braced list,
        # declarators, block)
        depth, ordered, level = dp, False, common - len(sp)
        for ch in src[p:q]:
            if ch in OPEN:
                depth += 1
            elif ch in CLOSE:
                depth -= 1
            elif (ch == ";" and depth <= 0) or (ch == "," and in_brace and depth == level):
                ordered = True
            # shortcut: any '?' or ':' at the first draw's level counts as a conditional (condition first, one
            # branch); f(c ? a(rng) : 1, b(rng)) is missed. Upgrade if such a call ever appears in the tests.
            elif ch in "?:" and depth <= 0:
                ordered = True
        if not ordered:
            out.append(src.count("\n", 0, q) + 1)
    return sorted(set(out))


def self_test():
    eng = "std::mt19937_64 rng(1);\n"
    bad = ["f(u(rng), u(rng));", "double x = u(rng) + v(rng);", "s.push_back(make(a(rng), {1, 2}, b(rng)));"]
    good = ["Vec3 c = {u(rng), u(rng), u(rng)};", "double a = u(rng);\ndouble b = u(rng);",
            "for (int i = 0; i < n; ++i) v.push_back(u(rng));", "f({u(rng), u(rng)}, 1);",
            "// f(u(rng), u(rng))\ndouble a = u(rng);"]
    for s in bad:
        assert findings(eng + s), s
    for s in good:
        assert not findings(eng + s), s
    print("self-test ok")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
        sys.exit(0)
    roots = [Path(a) for a in sys.argv[1:]] or [Path(__file__).resolve().parent.parent / "tests"]
    n = 0
    for root in roots:
        for f in sorted(root.rglob("*.[ch]pp")):
            for line in findings(f.read_text(encoding="utf-8", errors="replace")):
                print(f"{f.as_posix()}:{line}: two random draws in one call or expression (order is compiler-dependent)")
                n += 1
    print(f"{n} statement(s)")
    sys.exit(1 if n else 0)
