#!/usr/bin/env python3
"""Reference values of the Boys function F_m(T) = int_0^1 t^(2m) exp(-T t^2) dt.

Writes tests/unit/data/boys_ref.txt (deterministic; standard library only).

Method (exact arithmetic up to the working precision of `decimal`, 60 digits):
  F_M(T) = exp(-T) * sum_k (2T)^k / ((2M+1)(2M+3)...(2M+2k+1))      (all terms positive)
for the top order M = 40, then the downward recursion
  F_m = (2T F_{m+1} + exp(-T)) / (2m+1)                             (positive terms, stable)
for m = 39..0. Every T is an exact binary double; it is converted exactly to Decimal.
A few large-T points are cross-checked against the erf form F_0 = 1/2 sqrt(pi/T) erf(sqrt T)
(upward recursion in high precision, which is harmless at 60 digits for T >= 60).

File format: comment lines start with '#'. Each data line: T followed by F_0..F_40, all in
'%.16e' (17 significant digits, round-trips doubles exactly).
"""
from __future__ import annotations

import math
import os
import random
import sys
from decimal import Decimal, getcontext

MMAX = 40
PREC = 60
getcontext().prec = PREC

# Must match src/math/boys.cpp (grid spacing of the Taylor table, upward-recursion switch).
GRID_H = 0.125


def boys_switch(mmax: int) -> float:
    """T above which boys.cpp uses the asymptotic + upward-recursion branch (keep in sync)."""
    return max(36.0, 1.25 * mmax + 4.0)


def boys_all(T: float, mmax: int = MMAX) -> list[Decimal]:
    """[F_0(T), ..., F_mmax(T)] to ~PREC digits for an exact double T >= 0."""
    t = Decimal(T)  # exact
    if t == 0:
        return [Decimal(1) / (2 * m + 1) for m in range(mmax + 1)]
    eps = Decimal(10) ** (-(PREC + 5))
    x = 2 * t
    term = Decimal(1) / (2 * mmax + 1)
    s = term
    k = 0
    while True:
        k += 1
        term = term * x / (2 * mmax + 2 * k + 1)
        s += term
        # terms decrease once 2T < 2M+2k+1; stop when negligible
        if 2 * mmax + 2 * k + 1 > x and term < s * eps:
            break
    e = (-t).exp()
    F = [Decimal(0)] * (mmax + 1)
    F[mmax] = e * s
    for m in range(mmax - 1, -1, -1):
        F[m] = (x * F[m + 1] + e) / (2 * m + 1)
    return F


def _erfc_cf(z: Decimal) -> Decimal:
    """erfc(z) for z >= ~6 via the continued fraction (Lentz), working precision."""
    # erfc(z) = exp(-z^2)/sqrt(pi) * 1/(z + 1/2/(z + 1/(z + 3/2/(z + 2/(z + ...)))))
    pi = _pi()
    tiny = Decimal(10) ** (-(PREC + 20))
    f = z
    C = z
    D = Decimal(0)
    n = 1
    while True:
        a = Decimal(n) / 2
        D = z + a * D
        D = tiny if D == 0 else D
        C = z + a / C
        C = tiny if C == 0 else C
        D = 1 / D
        delta = C * D
        f = f * delta
        if abs(delta - 1) < Decimal(10) ** (-(PREC + 3)):
            break
        n += 1
    return (-(z * z)).exp() / pi.sqrt() / f


_PI = None


def _pi() -> Decimal:
    global _PI
    if _PI is None:  # Machin formula
        getcontext().prec = PREC + 10

        def arctan_inv(n: int) -> Decimal:
            x = Decimal(1) / n
            x2 = x * x
            s = x
            term = x
            k = 1
            while True:
                term = -term * x2
                d = term / (2 * k + 1)
                if abs(d) < Decimal(10) ** (-(PREC + 15)):
                    break
                s += d
                k += 1
            return s

        p = 4 * (4 * arctan_inv(5) - arctan_inv(239))
        getcontext().prec = PREC
        _PI = +p
    return _PI


def boys_erf_upward(T: float, mmax: int = MMAX) -> list[Decimal]:
    t = Decimal(T)
    st = t.sqrt()
    F0 = (_pi() / t).sqrt() / 2 * (1 - _erfc_cf(st))
    e = (-t).exp()
    F = [F0]
    for m in range(mmax):
        F.append(((2 * m + 1) * F[m] - e) / (2 * t))
    return F


def sample_points() -> list[float]:
    pts: set[float] = set()
    pts.add(0.0)
    pts.add(5e-324)  # smallest denormal
    pts.add(2.2250738585072014e-308)
    # tiny T: 1e-12 .. 1e-1, 4 per decade
    for i in range(-48, -3):
        pts.add(10.0 ** (i / 4.0))
    rng = random.Random(20261125)
    h = GRID_H
    # dense 0..60: around every grid point and every cell boundary (worst Taylor distance)
    n = int(round(60.0 / h))
    for i in range(n + 1):
        t0 = i * h
        mid = t0 + 0.5 * h
        if mid <= 60.0:
            pts.add(mid)                                # exactly on the rounding boundary
        pts.add(t0 + rng.uniform(0.0, h))               # random interior point
        if i < 8:
            pts.add(math.nextafter(mid, 0.0))           # other side of the boundary
    # branch boundaries T_sw(mmax) for every mmax (both sides)
    for m in range(MMAX + 1):
        s = boys_switch(m)
        for v in (s, math.nextafter(s, 0.0), s - 1e-9, s + 1e-9, s - 0.05, s + 0.05):
            pts.add(v)
    # erf(sqrt T) == 1 neighbourhood, upper end of the table
    for v in (35.0, 36.0, 37.0, 59.99, 60.0, 64.0, 69.0, 70.0, 75.0):
        pts.add(v)
    # 60 .. 1e4 logarithmic
    nl = 140
    for i in range(nl + 1):
        pts.add(float(f"{60.0 * (1e4 / 60.0) ** (i / nl):.6g}"))
    return sorted(p for p in pts if p >= 0.0)


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "tests", "unit", "data", "boys_ref.txt")
    pts = sample_points()
    # cross-check two independent formulas at large T
    for T in (60.0, 100.0, 1234.5, 1e4):
        a = boys_all(T)
        b = boys_erf_upward(T)
        worst = max(abs(x - y) / x for x, y in zip(a, b))
        if worst > Decimal("1e-40"):
            print(f"cross-check failed at T={T}: {worst}", file=sys.stderr)
            return 1
    lines = [
        "# Boys function reference F_m(T), m = 0..40; generated by tools/boys_ref.py (do not edit)",
        f"# decimal precision {PREC}; columns: T F_0 ... F_40",
        f"# npoints {len(pts)}",
    ]
    for T in pts:
        F = boys_all(T)
        vals = " ".join(f"{float(f):.16e}" for f in F)  # float(Decimal) is correctly rounded
        lines.append(f"{T:.16e} {vals}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {out}: {len(pts)} points, {os.path.getsize(out)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
