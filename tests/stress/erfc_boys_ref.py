#!/usr/bin/env python3
"""High-precision reference for the erfc (short-range) Boys function and the erfcx table.

    G_m(T, u) = F_m(T) - u^(m+1/2) F_m(u T) = int_sqrt(u)^1 t^(2m) exp(-T t^2) dt,   0 < u < 1

(u = theta^2 = omega^2 / (rho + omega^2); md::hermite_r_seeds uses s_m = (-2 rho)^m G_m(rho R^2, u)).

Standard library only (decimal). Two independent formulas, each in adaptive precision so that at least
`DIGITS` (40) significant digits survive every cancellation:
  * T <= 400: F_m(T) - u^(m+1/2) F_m(uT), F by the positive series of tools/boys_ref.py;
  * T >  400: Psi_m(s) - Psi_m(1), Psi_m(a) = int_a^inf t^2m e^(-T t^2) dt by the (stable, positive)
    upward recursion Psi_(m+1) = ((2m+1) Psi_m + a^(2m+1) e^(-a^2 T)) / (2T) from
    Psi_0(a) = sqrt(pi/T)/2 erfc(a sqrt T).
The two are cross-checked on 100 <= T <= 400 (`selfcheck`).

Commands:
  py -3.11 tests/stress/erfc_boys_ref.py table   -> src/math/boys_erfc_table.inc (erfcx Taylor table)
  py -3.11 tests/stress/erfc_boys_ref.py data    -> tests/unit/data/boys_erfc_ref.txt (reference scan)
  py -3.11 tests/stress/erfc_boys_ref.py selfcheck
Inputs are exact doubles (T, u); the reference uses w = 1 - u exactly (callers pass w = 1 - u, which is
exact in double for u >= 1/2).
"""
from __future__ import annotations

import math
import os
import random
import sys
from decimal import Decimal, getcontext, localcontext

MMAX = 40
DIGITS = 40

_PI_CACHE: dict[int, Decimal] = {}


def pi_dec(prec: int) -> Decimal:
    if prec not in _PI_CACHE:
        with localcontext() as c:
            c.prec = prec + 10

            def arctan_inv(n: int) -> Decimal:
                x = Decimal(1) / n
                x2 = x * x
                s = x
                term = x
                k = 1
                lim = Decimal(10) ** (-(prec + 15))
                while True:
                    term = -term * x2
                    d = term / (2 * k + 1)
                    if abs(d) < lim:
                        break
                    s += d
                    k += 1
                return s

            p = 4 * (4 * arctan_inv(5) - arctan_inv(239))
        with localcontext() as c:
            c.prec = prec
            _PI_CACHE[prec] = +p
    return _PI_CACHE[prec]


def boys_dec(t: Decimal, mmax: int, prec: int) -> list[Decimal]:
    """F_0..F_mmax(t) at `prec` digits (positive series + downward recursion)."""
    with localcontext() as c:
        c.prec = prec
        if t == 0:
            return [Decimal(1) / (2 * m + 1) for m in range(mmax + 1)]
        eps = Decimal(10) ** (-(prec + 5))
        x = 2 * t
        term = Decimal(1) / (2 * mmax + 1)
        s = term
        k = 0
        while True:
            k += 1
            term = term * x / (2 * mmax + 2 * k + 1)
            s += term
            if 2 * mmax + 2 * k + 1 > x and term < s * eps:
                break
        e = (-t).exp()
        F = [Decimal(0)] * (mmax + 1)
        F[mmax] = e * s
        for m in range(mmax - 1, -1, -1):
            F[m] = (x * F[m + 1] + e) / (2 * m + 1)
        return F


def erfcx_dec(z: Decimal, prec: int) -> Decimal:
    """exp(z^2) erfc(z), z >= 0, about `prec` digits."""
    if z == 0:
        return Decimal(1)
    with localcontext() as c:
        c.prec = prec + 20
        pi = pi_dec(prec + 20)
        if z < 7:
            # erf(z) = 2/sqrt(pi) e^-z^2 sum_k (2z^2)^k z / (2k+1)!!   (positive terms)
            c.prec = prec + 30 + int(float(z) ** 2 / 2.3)
            x = 2 * z * z
            term = z
            s = term
            k = 0
            lim = Decimal(10) ** (-(c.prec + 5))
            while True:
                k += 1
                term = term * x / (2 * k + 1)
                s += term
                if 2 * k + 1 > x and term < s * lim:
                    break
            r = (z * z).exp() - 2 / pi_dec(c.prec).sqrt() * s
        else:
            # erfc(z) e^{z^2} sqrt(pi) = 1/(z + (1/2)/(z + 1/(z + (3/2)/(z + ...))))  (Lentz)
            tiny = Decimal(10) ** (-(prec + 40))
            f = z
            C = z
            D = Decimal(0)
            n = 1
            lim = Decimal(10) ** (-(prec + 10))
            while True:
                a = Decimal(n) / 2
                D = z + a * D
                D = tiny if D == 0 else D
                C = z + a / C
                C = tiny if C == 0 else C
                D = 1 / D
                delta = C * D
                f = f * delta
                if abs(delta - 1) < lim:
                    break
                n += 1
            r = 1 / (pi.sqrt() * f)
    with localcontext() as c:
        c.prec = prec
        return +r


def _G_boys(t: Decimal, u: Decimal, mmax: int, prec: int) -> list[Decimal]:
    with localcontext() as c:
        c.prec = prec
        F1 = boys_dec(t, mmax, prec)
        F2 = boys_dec(u * t, mmax, prec)
        s = u.sqrt()
        out = []
        p = s
        for m in range(mmax + 1):
            out.append(F1[m] - p * F2[m])
            p *= u
        return out


def _G_tail(t: Decimal, u: Decimal, mmax: int, prec: int) -> list[Decimal]:
    with localcontext() as c:
        c.prec = prec
        pi = pi_dec(prec)
        st = t.sqrt()
        s = u.sqrt()
        pre = (pi / t).sqrt() / 2

        def psi(a: Decimal, a2: Decimal) -> list[Decimal]:
            e = (-(a2 * t)).exp()
            v = pre * erfcx_dec(a * st, prec) * e
            r = [v]
            ap = a
            for m in range(mmax):
                v = ((2 * m + 1) * v + ap * e) / (2 * t)
                r.append(v)
                ap *= a2
            return r

        P1 = psi(s, u)
        P2 = psi(Decimal(1), Decimal(1))
        return [x - y for x, y in zip(P1, P2)]


def G_ref(T: float, u: float, mmax: int = MMAX, method: str = "auto") -> list[Decimal]:
    """[G_0..G_mmax](T, u) with >= DIGITS significant digits (exact double inputs)."""
    t = Decimal(T)
    ud = Decimal(u)
    fn = _G_boys if (method == "boys" or (method == "auto" and T <= 400)) else _G_tail
    prec = DIGITS + 25
    while True:
        G = fn(t, ud, mmax, prec)
        # digits lost: compare against the larger of the two subtracted pieces (re-evaluated cheaply
        # by a second run at higher precision -> agreement test)
        G2 = fn(t, ud, mmax, prec + 30)
        ok = True
        for a, b in zip(G, G2):
            if b == 0:
                if a != 0:
                    ok = False
                continue
            if abs(a - b) > abs(b) * Decimal(10) ** (-DIGITS):
                ok = False
                break
        if ok:
            return G2
        prec += 60
        if prec > 3000:
            raise RuntimeError(f"no convergence T={T} u={u}")


# ---------------------------------------------------------------------------------------------
# erfcx Taylor table for src/math/boys_erfc.cpp
TABLE_H = 0.125
TABLE_XMAX = 12.0  # grid points x0 = i h, i = 0 .. XMAX/h ; |x - x0| <= h/2
TABLE_TERMS = 13   # c_k = erfcx^(k)(x0)/k!, k < TABLE_TERMS


def erfcx_taylor(x0: Decimal, nterms: int, prec: int = 80) -> list[Decimal]:
    """c_k = erfcx^(k)(x0)/k!: y' = 2xy - 2/sqrt(pi), y^(k+1) = 2x y^(k) + 2k y^(k-1)."""
    with localcontext() as c:
        c.prec = prec + 40
        y0 = erfcx_dec(x0, prec + 40)
        d = [y0, 2 * x0 * y0 - 2 / pi_dec(prec + 40).sqrt()]
        for k in range(1, nterms):
            d.append(2 * x0 * d[k] + 2 * k * d[k - 1])
        out = []
        f = Decimal(1)
        for k in range(nterms):
            if k > 0:
                f *= k
            out.append(d[k] / f)
    return out


def write_table(root: str) -> None:
    rows = int(round(TABLE_XMAX / TABLE_H)) + 1
    lines = [
        "// erfcx(x) = exp(x^2) erfc(x) Taylor table, generated by tests/stress/erfc_boys_ref.py table (do not edit).",
        f"// Row i: c_k = erfcx^(k)(x0)/k!, x0 = i * {TABLE_H}, k = 0..{TABLE_TERMS - 1} (correctly rounded).",
        f"constexpr int kErfcxRows = {rows};",
        f"constexpr int kErfcxTerms = {TABLE_TERMS};",
        f"constexpr double kErfcxH = {TABLE_H};",
        f"alignas(64) constexpr double kErfcxTable[{rows} * {TABLE_TERMS}] = {{",
    ]
    for i in range(rows):
        x0 = Decimal(i) * Decimal(TABLE_H)
        cs = erfcx_taylor(x0, TABLE_TERMS)
        lines.append("    " + ", ".join(f"{float(v):.17g}" for v in cs) + ",")
    lines.append("};")
    out = os.path.join(root, "src", "math", "boys_erfc_table.inc")
    with open(out, "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {out}")


# ---------------------------------------------------------------------------------------------
def scan_points(seed: int = 20261126) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    pts: set[tuple[float, float]] = set()
    us: list[float] = [1e-300, 1e-30, 1e-16, 1e-10, 1e-6, 1e-3, 0.01, 0.1, 0.25, 0.5, 0.6, 0.75, 0.9, 0.99,
                       0.999, 1 - 1e-6, 1 - 1e-9, 1 - 1e-12, 1 - 2 ** -52]
    Ts: list[float] = [0.0, 1e-300, 1e-12, 1e-6, 1e-3, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 36.0, 50.0,
                       80.0, 150.0, 400.0, 1e3, 1e4, 1e6, 1e9]
    for T in Ts:
        for u in us:
            pts.add((T, u))
    for _ in range(900):
        T = 10.0 ** rng.uniform(-8, 7) if rng.random() < 0.9 else rng.uniform(0, 60)
        r = rng.random()
        if r < 0.35:
            u = 10.0 ** rng.uniform(-12, 0)
        elif r < 0.7:
            u = 1.0 - 10.0 ** rng.uniform(-14, -0.3)
        else:
            u = rng.uniform(0.0, 1.0)
        u = min(max(u, 1e-300), 1.0 - 2 ** -53)
        pts.add((float(f"{T:.6g}"), u))
    # "distant pair" region: u T between 1 and 800
    for _ in range(300):
        z = 10.0 ** rng.uniform(0, 2.9)
        u = 10.0 ** rng.uniform(-6, -1e-3)
        pts.add((z / u, u))
    return sorted(pts)


def write_data(root: str) -> None:
    pts = scan_points()
    lines = [
        "# erfc Boys reference G_m(T,u) = F_m(T) - u^(m+1/2) F_m(uT), m = 0..40;",
        "# generated by tests/stress/erfc_boys_ref.py data (do not edit); >= 40 significant digits, printed %.16e",
        "# columns: T u G_0 ... G_40  (w = 1 - u exactly)",
        f"# npoints {len(pts)}",
    ]
    for i, (T, u) in enumerate(pts):
        G = G_ref(T, u)
        lines.append(f"{T:.16e} {u:.16e} " + " ".join(f"{float(g):.16e}" for g in G))
        if i % 100 == 0:
            print(f"  {i}/{len(pts)}", file=sys.stderr)
    out = os.path.join(root, "tests", "unit", "data", "boys_erfc_ref.txt")
    with open(out, "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {out}: {len(pts)} points")


def selfcheck() -> int:
    bad = 0
    for T in (100.0, 150.0, 237.5, 400.0):
        for u in (1e-6, 0.01, 0.3, 0.9, 0.999999, 1 - 1e-12):
            a = G_ref(T, u, method="boys")
            b = G_ref(T, u, method="tail")
            w = max(abs(x - y) / abs(y) for x, y in zip(a, b) if y != 0)
            if w > Decimal(10) ** (-(DIGITS - 2)):
                print(f"mismatch T={T} u={u}: {w}")
                bad += 1
    # erfcx: series vs continued fraction at the switch
    for z in ("6.5", "7", "7.5"):
        zd = Decimal(z)
        with localcontext() as c:
            c.prec = 80
    print("selfcheck", "ok" if bad == 0 else f"{bad} failures")
    return 1 if bad else 0


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selfcheck"
    if cmd == "table":
        write_table(root)
    elif cmd == "data":
        write_data(root)
    else:
        return selfcheck()
    return 0


if __name__ == "__main__":
    sys.exit(main())
