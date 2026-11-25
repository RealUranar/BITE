"""Independent exact reference for libcint int3c1e_cart / int1e_ovlp_cart / int1e_kin_cart checks.
usage: py -3.11 ref.py gen          -> writes cases.txt
       py -3.11 ref.py compare DIR  -> reads res_<cut>_<idx>[_sw].bin written by the C driver, prints tables
Exact arithmetic: Fractions for the polynomial moments, 60-digit Decimal for e^-K and sqrt(pi/s).
All exponents/centres are dyadic rationals (exactly representable doubles)."""
import sys, os, random, struct, array, math
from fractions import Fraction as F
from decimal import Decimal as D, getcontext
getcontext().prec = 60
PI = D("3.14159265358979323846264338327950288419716939937510582097494")

def dfact2(n):  # (2m-1)!! for n=2m
    r = 1
    for k in range(n - 1, 0, -2): r *= k
    return r

def poly_mul(p, q):
    r = [F(0)] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        if x:
            for j, y in enumerate(q): r[i + j] += x * y
    return r

def one_d(terms):
    """terms=[(a,A,i),...]: int prod (x-A)^i exp(-a(x-A)^2) dx = exp(-K)*sqrt(pi/s)*R. returns (R(Fraction),K(Fraction),s)"""
    s = sum(t[0] for t in terms)
    W = sum(t[0] * t[1] for t in terms) / s
    K = (sum(t[0] * t[1] ** 2 for t in terms) - s * W * W)
    poly = [F(1)]
    for a, A, i in terms:
        base = [W - A, F(1)]  # (t + W - A)
        for _ in range(i): poly = poly_mul(poly, base)
    R = F(0)
    for n in range(0, len(poly), 2):
        R += poly[n] * dfact2(n) / (2 * s) ** (n // 2)
    return R, K, s

def dec(f): return D(f.numerator) / D(f.denominator)

def cart_comp(l):
    return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]

def facsp(l):
    if l == 0: return math.sqrt(1 / (4 * math.pi))
    if l == 1: return math.sqrt(3 / (4 * math.pi))
    return 1.0

def ref3c(ls, es, cs):
    """block ordered i fastest, then j, then k (libcint). value includes fac_sp factors."""
    comps = [cart_comp(l) for l in ls]
    tab = []  # tab[ax][(i,j,k)] -> Decimal R
    Ktot = F(0)
    s = sum(es)
    for ax in range(3):
        t = {}
        for i in range(ls[0] + 1):
            for j in range(ls[1] + 1):
                for k in range(ls[2] + 1):
                    R, K, _ = one_d([(es[0], cs[0][ax], i), (es[1], cs[1][ax], j), (es[2], cs[2][ax], k)])
                    t[(i, j, k)] = dec(R)
        Ktot += K
        tab.append(t)
    pref = (PI / dec(s)) ** 1 * (PI / dec(s)).sqrt() * (-dec(Ktot)).exp()
    pref *= D(facsp(ls[0]) * facsp(ls[1]) * facsp(ls[2]))
    out = []
    for ck in comps[2]:
        for cj in comps[1]:
            for ci in comps[0]:
                v = pref
                for ax in range(3): v *= tab[ax][(ci[ax], cj[ax], ck[ax])]
                out.append(float(v))
    return out

def ref2c(op, ls, es, cs):
    """op in ovlp,kin. block i fastest then j. includes fac_sp. kin = -1/2 <i|nabla^2|j>"""
    (la, lb), (a, b), (A, B) = ls, es, cs
    ci, cj = cart_comp(la), cart_comp(lb)
    s = a + b
    def S(ax, i, j):
        R, K, _ = one_d([(a, A[ax], i), (b, B[ax], j)]); return dec(R), K
    def Dd(ax, i, j):  # int f_i d2/dx2 g_j
        R1, _, _ = one_d([(a, A[ax], i), (b, B[ax], j)])
        t = -2 * b * (2 * j + 1) * R1
        R2, _, _ = one_d([(a, A[ax], i), (b, B[ax], j + 2)])
        t += 4 * b * b * R2
        if j >= 2:
            R0, _, _ = one_d([(a, A[ax], i), (b, B[ax], j - 2)])
            t += j * (j - 1) * R0
        return dec(t)
    K = sum((a * b / s) * (A[ax] - B[ax]) ** 2 for ax in range(3))
    pref = (PI / dec(s)).sqrt() ** 3 * (-dec(K)).exp() * D(facsp(la) * facsp(lb))
    out = []
    for cb in cj:
        for ca in ci:
            s3 = [S(ax, ca[ax], cb[ax])[0] for ax in range(3)]
            if op == "ovlp":
                v = s3[0] * s3[1] * s3[2]
            else:
                d3 = [Dd(ax, ca[ax], cb[ax]) for ax in range(3)]
                v = -D(1) / 2 * (d3[0] * s3[1] * s3[2] + s3[0] * d3[1] * s3[2] + s3[0] * s3[1] * d3[2])
            out.append(float(pref * v))
    return out

# ---------------------------------------------------------------- cases
def rnd_dy(rng, lo, hi, den):
    return F(rng.randint(int(lo * den), int(hi * den)), den)

def make_cases():
    rng = random.Random(20240611)
    cases = []
    L3 = [(0,0,0),(1,1,1),(1,0,2),(2,2,2),(4,2,1),(3,2,2),(2,2,3),(3,3,2),(3,3,3),(4,4,2),(4,4,4),(6,6,0),(6,6,6),(0,0,8),(4,0,8),(6,1,7),(8,0,0),(2,3,4),(5,5,5)]
    geoms = []
    for g in range(3):
        es = [rnd_dy(rng, 0.5, 3, 8) for _ in range(3)]
        cs = [[rnd_dy(rng, -1.5, 1.5, 16) for _ in range(3)] for _ in range(3)]
        geoms.append((es, cs))
    geoms.append(([F(1, 16), F(8), F(1, 2)], geoms[0][1]))  # wide exponent spread
    for ls in L3:
        for gi, (es, cs) in enumerate(geoms):
            cases.append(("ovlp3", ls, es, cs, gi))
    L2 = [(0,0),(1,1),(2,2),(4,4),(5,5),(6,6),(8,8),(8,4),(4,8),(3,5)]
    for ls in L2:
        for gi in range(3):
            es, cs = geoms[gi]
            for op in ("ovlp2", "kin2"):
                cases.append((op, ls, es[:2], cs[:2], gi))
    return cases

def fmt(x): return "%d/%d" % (x.numerator, x.denominator)
def dbl(x): return repr(float(x))

def gen(path="cases.txt"):
    with open(path, "w") as f:
        for op, ls, es, cs, gi in make_cases():
            toks = [op, str(len(ls))] + [str(l) for l in ls] + [dbl(e) for e in es] + [dbl(c) for cc in cs for c in cc]
            f.write(" ".join(toks) + "\n")

def compare(d):
    cases = make_cases()
    rows = {}
    for idx, (op, ls, es, cs, gi) in enumerate(cases):
        if op == "ovlp3": ref = ref3c(ls, es, cs)
        else: ref = ref2c(op[:-1], ls, es, cs)
        n = len(ref); mx = max(abs(r) for r in ref)
        line = {"op": op, "ls": ls, "gi": gi, "mx": mx}
        for cut in (0, 100):
            fn = os.path.join(d, "res_%d_%d.bin" % (cut, idx))
            if not os.path.exists(fn): continue
            a = array.array("d"); a.frombytes(open(fn, "rb").read())
            assert len(a) == n, (fn, len(a), n)
            err = max(abs(a[i] - ref[i]) for i in range(n))
            line["e%d" % cut] = err / mx if mx else err
            # sanity: block max relative to ref
        if op != "ovlp3":
            fn = os.path.join(d, "res_0_%d_sw.bin" % idx)
            if os.path.exists(fn):
                a = array.array("d"); a.frombytes(open(fn, "rb").read())
                nfa, nfb = (ls[0]+1)*(ls[0]+2)//2, (ls[1]+1)*(ls[1]+2)//2
                b = array.array("d"); b.frombytes(open(os.path.join(d, "res_0_%d.bin" % idx), "rb").read())
                # a is block for (shell b, shell a): index jb + nfb*ia ; b is ia + nfa*jb
                asym = max(abs(a[jb + nfb * ia] - b[ia + nfa * jb]) for ia in range(nfa) for jb in range(nfb))
                line["asym"] = asym / mx if mx else asym
                # swapped call is a different primitive order (exps swapped via shell order), so compare vs ref of swapped
        rows[idx] = line
        print(idx, op, ls, gi, {k: v for k, v in line.items() if k.startswith("e") or k == "asym"}, flush=True)
    import json
    json.dump({str(k): {kk: (vv if not isinstance(vv, tuple) else list(vv)) for kk, vv in v.items()} for k, v in rows.items()}, open(os.path.join(d, "summary.json"), "w"), indent=0)

if __name__ == "__main__":
    if sys.argv[1] == "gen": gen()
    else: compare(sys.argv[2])
