"""Exact 1-D reference tables for adversarial three-centre overlaps int a b c (gtoint convention:
unnormalised RAW cartesian primitives x_A^i ... exp(-a r_A^2), coefficient 1, no fac_sp).

usage: py -3.11 adversarial.py > cases.inc
Writes C++ initialisers (one `AccCase` per case) for tests/unit/test_overlap_3c_accuracy.cpp.

The 3-D integral of component triple (ca, cb, cc) is  Tx[ia,ib,ic] * Ty[ja,jb,jc] * Tz[ka,kb,kc]  with
    T_d[i,j,k] = int (x-A_d)^i (x-B_d)^j (x-C_d)^k exp(-a x_A^2 - b x_B^2 - c x_C^2) dx
               = exp(-K_d) sqrt(pi/s) R_d(i,j,k),
R_d = exact rational (binomial expansion about W = (aA+bB+cC)/s, Gaussian moments), K_d exact rational,
exp / sqrt in 80-digit Decimal. All inputs are doubles, converted EXACTLY to Fractions, so the
tables are exact for the actual double inputs; each entry is correctly rounded to double.
Cases: the worst random triples of the independent scan (scan.py, seed 7) plus hand-made extremes
(exponent ratios up to 1e6, separations up to 8 bohr, l up to 10, coincident centres)."""
import sys
from fractions import Fraction as F
from decimal import Decimal as D, getcontext

getcontext().prec = 80
PI = D("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899863")


def dfact2(n):
    r = 1
    for k in range(n - 1, 0, -2):
        r *= k
    return r


def poly_mul(p, q):
    r = [F(0)] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        if x:
            for j, y in enumerate(q):
                r[i + j] += x * y
    return r


def dec(f):
    return D(f.numerator) / D(f.denominator)


def table_1d(ls, es, cs):
    """T[(i*(lb+1)+j)*(lc+1)+k] as Decimal, one direction (cs = 3 centre coordinates)."""
    (la, lb, lc), (a, b, c), (A, B, C) = ls, es, cs
    s = a + b + c
    W = (a * A + b * B + c * C) / s
    K = a * A * A + b * B * B + c * C * C - s * W * W
    pref = (-dec(K)).exp() * (PI / dec(s)).sqrt()
    # powers of (t + W - X) as polynomials in t
    def powers(X, n):
        out = [[F(1)]]
        for _ in range(n):
            out.append(poly_mul(out[-1], [W - X, F(1)]))
        return out
    pa, pb, pc = powers(A, la), powers(B, lb), powers(C, lc)
    mom = {}
    def moment(n):  # int t^n exp(-s t^2) dt / sqrt(pi/s)
        if n not in mom:
            mom[n] = F(dfact2(n), 1) / (2 * s) ** (n // 2) if n % 2 == 0 else F(0)
        return mom[n]
    out = []
    for i in range(la + 1):
        for j in range(lb + 1):
            pij = poly_mul(pa[i], pb[j])
            for k in range(lc + 1):
                p = poly_mul(pij, pc[k])
                R = sum((p[n] * moment(n) for n in range(0, len(p), 2)), F(0))
                out.append(pref * dec(R))
    return out


# (label, (la, lb, lc), (a, b, c), (A, B, C))
CASES = [
    # worst triples of the independent random scan (scan.py seed 7, gtoint before the fix)
    ("scan (7,7,0)", (7, 7, 0), (0.0961914604799989, 0.27927353523477794, 7.150676804653439),
     ((-0.21062005486013735, -1.6591736928547012, 0.6419286006412355),
      (-0.5119604899025791, 0.32307272980147195, -0.3344924342631934),
      (0.119913883216332, 0.2592600119521582, -0.41462751444932167))),
    ("scan (6,6,6)", (6, 6, 6), (0.6464067457166123, 49.72068277702793, 0.08049527156425038),
     ((0.9848258390226392, 1.4138910016598611, 0.0405169827448737),
      (0.3691755695992689, 1.97899485766568, -1.0622617952528355),
      (0.518054181080168, 0.9732230862806688, -0.484657306814102))),
    ("scan (5,5,5)", (5, 5, 5), (0.15203191913564454, 37.44427664178722, 21.115839732848613),
     ((0.5134825728879577, -0.190664620032571, -0.6408837043474449),
      (1.292243308838661, -0.08984684599607062, 0.512732606113913),
      (-1.4289284547573606, -1.1133964140396464, -1.7730944102931123))),
    ("scan (6,1,7)", (6, 1, 7), (0.08335776577485088, 0.281307561503299, 35.66656569001518),
     ((0.4347424735422103, 0.6320607978149879, 1.1561079472554558),
      (1.6392887396708078, 0.44696040082109567, 0.4667965813592563),
      (0.5072570643931731, 0.785614034209396, 0.38523304093844635))),
    # exponent ratio 1e6, separations of a few bohr
    ("ratio 1e6 (7,7,0)", (7, 7, 0), (1.0e4, 0.01, 1.0),
     ((0.0, 0.0, 0.0), (3.0, -2.0, 1.0), (0.5, 1.0, -0.75))),
    ("ratio 1e6 (6,6,6)", (6, 6, 6), (0.05, 50.0, 5.0e4),
     ((-2.5, 1.0, 0.5), (0.25, -0.5, 0.75), (0.5, -0.375, 0.625))),
    ("ratio 1e6 (6,1,7)", (6, 1, 7), (0.02, 2.0e4, 0.3),
     ((4.0, 0.0, -1.0), (0.0, 0.0, 0.0), (-1.5, 2.0, 0.5))),
    ("ratio 1e5 (0,0,10)", (0, 0, 10), (2.0e3, 0.02, 0.1),
     ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.5, -1.0, 2.0))),
    # large separations, diffuse shells
    ("far diffuse (4,4,4)", (4, 4, 4), (0.1, 0.2, 0.15),
     ((0.0, 0.0, 0.0), (8.0, 0.0, 0.0), (4.0, 6.0, -3.0))),
    ("far diffuse (7,7,0)", (7, 7, 0), (0.08, 0.12, 0.1),
     ((-4.0, 0.0, 1.0), (4.0, 0.0, -1.0), (0.0, 3.0, 0.0))),
    ("far (8,8,4)", (8, 8, 4), (0.3, 0.1, 0.06),
     ((0.0, -3.0, 0.0), (1.0, 4.0, 2.0), (-5.0, 0.0, 1.0))),
    # coincident centres with very different exponents
    ("A=B (6,6,6)", (6, 6, 6), (300.0, 0.03, 1.0),
     ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.25, -0.75, 0.5))),
    ("A=B=C (10,10,0)", (10, 10, 0), (1.0e3, 0.05, 2.0),
     ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))),
    # high total L
    ("high L (10,10,10)", (10, 10, 10), (0.7, 0.2, 3.0),
     ((0.0, 0.0, 0.0), (1.5, -0.5, 0.25), (-0.5, 1.0, -1.0))),
    # standard moderate case (control)
    ("control (3,2,2)", (3, 2, 2), (1.25, 0.625, 2.5),
     ((0.0, 0.25, -0.5), (0.75, -0.5, 0.25), (-0.25, 0.5, 0.75))),
]


def main():
    w = sys.stdout.write
    w("// GENERATED by tools/libcint_check/adversarial.py (exact rational / 80-digit reference)\n")
    for label, ls, es, cs in CASES:
        fes = [F(e) for e in es]
        tabs = []
        for d in range(3):
            tabs.append(table_1d(ls, fes, [F(c[d]) for c in cs]))
        n = len(tabs[0])
        w('{"%s", {%d, %d, %d}, {%r, %r, %r},\n' % (label, ls[0], ls[1], ls[2], es[0], es[1], es[2]))
        w(" {{%r, %r, %r}, {%r, %r, %r}, {%r, %r, %r}},\n" % tuple(x for c in cs for x in c))
        w(" %d, {\n" % n)
        for d in range(3):
            vals = [repr(float(v)) for v in tabs[d]]
            for i in range(0, n, 6):
                w("  " + ", ".join(vals[i:i + 6]) + ",\n")
        w(" }},\n")


if __name__ == "__main__":
    main()
