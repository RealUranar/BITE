"""High-precision (Decimal, 50 digits) McMurchie-Davidson reference for bite_stress case dumps.

usage:  bite_stress --class C --seed S --case K --maxl L --dump case.txt
        py -3.11 hp_ref.py case.txt

Recomputes the CARTESIAN contracted block of the dumped case with the dumped (internal) coefficients and
prints the error of the library and oracle blocks relative to the exact block (relative to the case scale
and to max|exact|); spherical blocks are checked with the dumped cart->sph matrices. Classes: overlap,
kinetic, nuclear, multipole, pnucp, coulomb_2c, coulomb_3c, coulomb_4c (omega: 0 = 1/r, > 0 erf, < 0 erfc).
Independent of the C++ code (only the Gaussian-product / Hermite / Boys mathematics is shared)."""
import sys
from decimal import Decimal as D, getcontext
from functools import lru_cache

getcontext().prec = 50
PI = D("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899862803482534211706798")


def cart_comp(l):
    return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


def parse(path):
    c = {"shells": [], "blocks": {}, "sph": {}, "c2s": {}, "charges": [], "omega": D(0), "order": None}
    with open(path) as f:
        lines = [ln.split() for ln in f if ln.strip()]
    i = 0
    while i < len(lines):
        t = lines[i]
        k = t[0]
        if k == "class":
            c["cls"] = t[1]
        elif k == "omega":
            c["omega"] = D(t[1])
        elif k == "scale":
            c["scale"] = float(t[1])
        elif k == "deriv":
            c["deriv"] = (int(t[1]), int(t[2]))
        elif k == "derivgroup":
            c["derivgroup"] = [int(x) for x in t[1:]]
        elif k == "order":
            c["order"] = int(t[1])
            c["origin"] = [D(x) for x in t[2:5]]
        elif k == "charge":
            c["charges"].append((D(t[1]), [D(x) for x in t[2:5]]))
        elif k == "shell":
            l, npr, nco = int(t[1]), int(t[2]), int(t[3])
            ctr = [D(x) for x in t[4:7]]
            ex = [D(x) for x in lines[i + 1][1:]]
            co = [D(x) for x in lines[i + 2][1:]]
            assert len(ex) == npr and len(co) == npr * nco
            c["shells"].append({"l": l, "nprim": npr, "ncontr": nco, "C": ctr, "e": ex, "c": co})
            i += 2
        elif k == "block":
            c["blocks"][t[1]] = [float(x) for x in t[3:]]
        elif k == "sphblock":
            c["sph"][t[1]] = [float(x) for x in t[3:]]
        elif k == "c2s":
            c["c2s"][int(t[1])] = [D(x) for x in t[2:]]
        i += 1
    return c


def hermite_e(la, lb, a, b, XA, XB):
    """E[i][j][t], i <= la, j <= lb (Gaussian factor included)."""
    p = a + b
    P = (a * XA + b * XB) / p
    PA, PB = P - XA, P - XB
    mu = a * b / p
    o2p = 1 / (2 * p)
    E = [[[D(0)] * (la + lb + 2) for _ in range(lb + 1)] for _ in range(la + 1)]
    E[0][0][0] = (-mu * (XA - XB) ** 2).exp()
    for i in range(la + 1):
        for j in range(lb + 1):
            if i == 0 and j == 0:
                continue
            for t in range(i + j + 1):
                if i > 0:
                    src, X = E[i - 1][j], PA
                else:
                    src, X = E[i][j - 1], PB
                v = X * src[t]
                if t > 0:
                    v += o2p * src[t - 1]
                v += (t + 1) * src[t + 1]
                E[i][j][t] = v
    return E


def boys(m, T):
    if T == 0:
        return [D(1) / (2 * k + 1) for k in range(m + 1)]
    eT = (-T).exp()
    F = [D(0)] * (m + 1)
    if T > 120:
        F[0] = (PI / T).sqrt() / 2  # erf(sqrt T) = 1 to 50 digits
        for k in range(m):
            F[k + 1] = ((2 * k + 1) * F[k] - eT) / (2 * T)
        return F
    term = D(1) / (2 * m + 1)
    s = term
    k = 0
    while True:
        term *= 2 * T / (2 * m + 2 * k + 3)
        s += term
        k += 1
        if term < s * D("1e-55"):
            break
    F[m] = eT * s
    for k in range(m - 1, -1, -1):
        F[k] = (2 * T * F[k + 1] + eT) / (2 * k + 1)
    return F


def hermite_r(L, alpha, X, Y, Z, u=None):
    """R^0_{tuv}(alpha, (X,Y,Z)) for t+u+v <= L as dict. With u = omega^2/(omega^2 + alpha): the erfc table,
    seeds from the direct short-range Boys function G_n(T, u) (erfc_boys_ref.py, >= 40 digits; no 1/r - erf
    cancellation, so exponentially small erfc integrals at large separation are resolved)."""
    T = alpha * (X * X + Y * Y + Z * Z)
    if u is None:
        F = boys(L, T)
    else:
        import erfc_boys_ref
        F = erfc_boys_ref.G_ref(T, u, L)
    base = [(-2 * alpha) ** n * F[n] for n in range(L + 1)]

    @lru_cache(maxsize=None)
    def R(n, t, u, v):
        if t < 0 or u < 0 or v < 0:
            return D(0)
        if t == 0 and u == 0 and v == 0:
            return base[n]
        if t > 0:
            return (t - 1) * R(n + 1, t - 2, u, v) + X * R(n + 1, t - 1, u, v)
        if u > 0:
            return (u - 1) * R(n + 1, t, u - 2, v) + Y * R(n + 1, t, u - 1, v)
        return (v - 1) * R(n + 1, t, u, v - 2) + Z * R(n + 1, t, u, v - 1)

    out = {}
    for t in range(L + 1):
        for u in range(L + 1 - t):
            for v in range(L + 1 - t - u):
                out[(t, u, v)] = R(0, t, u, v)
    return out


def coulomb_hermite(L, p, q, PQ, omega):
    """prefactor * R_{tuv} for the operator of omega."""
    alpha = p * q / (p + q)
    pref = 2 * PI * PI * PI.sqrt() / (p * q * (p + q).sqrt())
    if omega == 0:
        return {k: pref * v for k, v in hermite_r(L, alpha, *PQ).items()}
    w2 = omega * omega
    f = w2 / (w2 + alpha)
    if omega < 0:
        return {k: pref * v for k, v in hermite_r(L, alpha, *PQ, u=f).items()}
    er = hermite_r(L, alpha * f, *PQ)
    ps = pref * f.sqrt()
    return {k: ps * v for k, v in er.items()}


def pair_terms(la, lb, a, b, A, B, components_a=None, components_b=None):
    """For each cartesian pair (ca, cb): list of ((t,u,v), E) and p, P."""
    Ex = hermite_e(la, lb, a, b, A[0], B[0])
    Ey = hermite_e(la, lb, a, b, A[1], B[1])
    Ez = hermite_e(la, lb, a, b, A[2], B[2])
    p = a + b
    P = [(a * A[d] + b * B[d]) / p for d in range(3)]
    terms = []
    for ca in cart_comp(la) if components_a is None else components_a:
        for cb in cart_comp(lb) if components_b is None else components_b:
            tl = []
            for t in range(ca[0] + cb[0] + 1):
                ex = Ex[ca[0]][cb[0]][t]
                if ex == 0:
                    continue
                for u in range(ca[1] + cb[1] + 1):
                    ey = Ey[ca[1]][cb[1]][u]
                    if ey == 0:
                        continue
                    for v in range(ca[2] + cb[2] + 1):
                        ez = Ez[ca[2]][cb[2]][v]
                        if ez != 0:
                            tl.append(((t, u, v), ex * ey * ez))
            terms.append(tl)
    return terms, p, P


def one_centre(l, a, A):
    return pair_terms(l, 0, a, D(0), A, A)


def coulomb_prim(bra, ket, omega, Lb, Lk):
    """bra/ket: (terms, p, P). returns flat [nbra][nket] list."""
    bt, p, P = bra
    kt, q, Q = ket
    V = coulomb_hermite(Lb + Lk, p, q, [P[d] - Q[d] for d in range(3)], omega)
    # W[tuv_bra][ket comp] = sum_{t'u'v'} (-1)^{t'+u'+v'} Eket R[t+t'..]
    bra_h = sorted({h for tl in bt for h, _ in tl})
    W = {}
    for h in bra_h:
        row = []
        for tl in kt:
            s = D(0)
            for (t2, u2, v2), e in tl:
                val = V[(h[0] + t2, h[1] + u2, h[2] + v2)] * e
                s += -val if (t2 + u2 + v2) & 1 else val
            row.append(s)
        W[h] = row
    nk = len(kt)
    out = []
    for tl in bt:
        acc = [D(0)] * nk
        for h, e in tl:
            w = W[h]
            for j in range(nk):
                acc[j] += e * w[j]
        out.extend(acc)
    return out


def contract(shells, prim_fn):
    """Generic contraction over the primitives of all shells: prim_fn(prim indices) -> flat primitive block
    [comp][c0][c1]... (cartesian); returns flat contracted block [comp][k0 c0][k1 c1]..."""
    n = len(shells)
    nc = [len(cart_comp(s["l"])) for s in shells]
    nk = [s["ncontr"] for s in shells]
    npr = [s["nprim"] for s in shells]
    out = None
    import itertools

    for prims in itertools.product(*[range(x) for x in npr]):
        blk = prim_fn(prims)
        if blk is None:
            continue
        ncomp = len(blk) // eval("*".join(str(x) for x in nc))
        if out is None:
            tot = ncomp
            for d in range(n):
                tot *= nk[d] * nc[d]
            out = [D(0)] * tot
        for ks in itertools.product(*[range(x) for x in nk]):
            w = D(1)
            for d in range(n):
                w *= shells[d]["c"][ks[d] * npr[d] + prims[d]]
            if w == 0:
                continue
            # scatter
            for comp in range(ncomp):
                for cs in itertools.product(*[range(x) for x in nc]):
                    src = comp
                    for d in range(n):
                        src = src * nc[d] + cs[d]
                    dst = comp
                    for d in range(n):
                        dst = dst * (nk[d] * nc[d]) + ks[d] * nc[d] + cs[d]
                    out[dst] += w * blk[src]
    return out


def compute(case):
    sh = case["shells"]
    cls = case["cls"]
    om = case["omega"]
    if cls == "pnucp":
        # With both electron derivatives reversed in sign, W is the mixed derivative of nuclear
        # attraction with respect to the two function centres. Keep the point charges fixed.
        h = D("1e-12")
        a, b = sh
        total = None
        for axis in range(3):
            for sa, sb in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                A, B = list(a["C"]), list(b["C"])
                A[axis] += sa * h
                B[axis] += sb * h
                part = compute({**case, "cls": "nuclear", "shells": [{**a, "C": A}, {**b, "C": B}]})
                if total is None:
                    total = [D(0)] * len(part)
                for i, value in enumerate(part):
                    total[i] += sa * sb * value
        return [value / (4 * h * h) for value in total]
    if cls in ("coulomb_2c", "coulomb_3c", "coulomb_4c"):
        def prim(pr):
            s = [sh[d] for d in range(len(sh))]
            ex = [s[d]["e"][pr[d]] for d in range(len(s))]
            if cls == "coulomb_2c":
                bra = one_centre(s[0]["l"], ex[0], s[0]["C"])
                ket = one_centre(s[1]["l"], ex[1], s[1]["C"])
                return coulomb_prim(bra, ket, om, s[0]["l"], s[1]["l"])
            bra = pair_terms(s[0]["l"], s[1]["l"], ex[0], ex[1], s[0]["C"], s[1]["C"])
            if cls == "coulomb_3c":
                ket = one_centre(s[2]["l"], ex[2], s[2]["C"])
                return coulomb_prim(bra, ket, om, s[0]["l"] + s[1]["l"], s[2]["l"])
            ket = pair_terms(s[2]["l"], s[3]["l"], ex[2], ex[3], s[2]["C"], s[3]["C"])
            return coulomb_prim(bra, ket, om, s[0]["l"] + s[1]["l"], s[2]["l"] + s[3]["l"])
        return contract(sh, prim)
    if cls == "overlap_3c":
        def gauss1d(terms):
            # int prod (x - X)^i exp(-sum a (x - X)^2) dx, terms = [(a, X, i)]
            s = sum(t[0] for t in terms)
            W = sum(t[0] * t[1] for t in terms) / s
            Kx = sum(t[0] * t[1] * t[1] for t in terms) - s * W * W
            poly = [D(1)]
            for _, X, i in terms:
                for _ in range(i):
                    new = [D(0)] * (len(poly) + 1)
                    for k, v in enumerate(poly):
                        new[k] += v * (W - X)
                        new[k + 1] += v
                    poly = new
            tot = D(0)
            df = D(1)
            for nn in range(0, len(poly), 2):
                if nn > 0:
                    df *= (nn - 1)
                tot += poly[nn] * df / (2 * s) ** (nn // 2)
            return tot * (PI / s).sqrt(), Kx

        def prim3(pr):
            ex = [sh[d]["e"][pr[d]] for d in range(3)]
            ls = [sh[d]["l"] for d in range(3)]
            tabs = []
            Ktot = D(0)
            for ax in range(3):
                t = {}
                for i in range(ls[0] + 1):
                    for j in range(ls[1] + 1):
                        for k in range(ls[2] + 1):
                            v, Kx = gauss1d([(ex[0], sh[0]["C"][ax], i), (ex[1], sh[1]["C"][ax], j),
                                             (ex[2], sh[2]["C"][ax], k)])
                            t[(i, j, k)] = v
                Ktot += Kx
                tabs.append(t)
            ek = (-Ktot).exp()
            out = []
            for ca in cart_comp(ls[0]):
                for cb in cart_comp(ls[1]):
                    for cc in cart_comp(ls[2]):
                        v = ek
                        for ax in range(3):
                            v *= tabs[ax][(ca[ax], cb[ax], cc[ax])]
                        out.append(v)
            return out
        return contract(sh, prim3)
    a, b = sh
    la, lb = a["l"], b["l"]

    def prim(pr):
        ea, eb = a["e"][pr[0]], b["e"][pr[1]]
        p = ea + eb
        extra = 4 if cls == "multipole" else 2
        E = [hermite_e(la, lb + extra, ea, eb, a["C"][d], b["C"][d]) for d in range(3)]
        sq = (PI / p).sqrt()
        S1 = lambda d, i, j: E[d][i][j][0] * sq if j >= 0 else D(0)
        out = []
        if cls == "multipole":
            k = case["order"]
            O = case["origin"]
            from math import comb
            for c in cart_comp(k):
                for ca in cart_comp(la):
                    for cb in cart_comp(lb):
                        v = D(1)
                        for d in range(3):
                            BO = b["C"][d] - O[d]
                            m1 = D(0)
                            for m in range(c[d] + 1):
                                m1 += comb(c[d], m) * BO ** (c[d] - m) * S1(d, ca[d], cb[d] + m)
                            v *= m1
                        out.append(v)
            return out
        if cls == "nuclear":
            P = [(ea * a["C"][d] + eb * b["C"][d]) / p for d in range(3)]
            terms, _, _ = pair_terms(la, lb, ea, eb, a["C"], b["C"])
            acc = [D(0)] * len(terms)
            for q, C in case["charges"]:
                if q == 0:
                    continue
                R = hermite_r(la + lb, p, P[0] - C[0], P[1] - C[1], P[2] - C[2])
                for i, tl in enumerate(terms):
                    acc[i] += -q * 2 * PI / p * sum(e * R[h] for h, e in tl)
            return acc
        for ca in cart_comp(la):
            for cb in cart_comp(lb):
                s3 = [S1(d, ca[d], cb[d]) for d in range(3)]
                if cls == "overlap":
                    out.append(s3[0] * s3[1] * s3[2])
                else:  # kinetic
                    t3 = []
                    for d in range(3):
                        j = cb[d]
                        v = -2 * eb * (2 * j + 1) * S1(d, ca[d], j) + 4 * eb * eb * S1(d, ca[d], j + 2)
                        if j >= 2:
                            v += j * (j - 1) * S1(d, ca[d], j - 2)
                        t3.append(v)
                    out.append(-(t3[0] * s3[1] * s3[2] + s3[0] * t3[1] * s3[2] + s3[0] * s3[1] * t3[2]) / 2)
        return out

    return contract(sh, prim)


def to_sph(case, cart):
    """apply the dumped cart->sph matrices to every shell index (leading component index kept)."""
    sh = case["shells"]
    nc = [len(cart_comp(s["l"])) for s in sh]
    ns = [2 * s["l"] + 1 for s in sh]
    nk = [s["ncontr"] for s in sh]
    dims = [nk[d] * nc[d] for d in range(len(sh))]
    tot = 1
    for x in dims:
        tot *= x
    ncomp = len(cart) // tot
    cur = cart
    cur_dims = [ncomp] + dims
    for d in range(len(sh)):
        M = case["c2s"][sh[d]["l"]]
        ax = d + 1
        outer = 1
        for x in cur_dims[:ax]:
            outer *= x
        inner = 1
        for x in cur_dims[ax + 1:]:
            inner *= x
        new = [D(0)] * (outer * nk[d] * ns[d] * inner)
        for o in range(outer):
            for k in range(nk[d]):
                for m in range(ns[d]):
                    for c in range(nc[d]):
                        w = M[m * nc[d] + c]
                        if w == 0:
                            continue
                        src = ((o * nk[d] + k) * nc[d] + c) * inner
                        dst = ((o * nk[d] + k) * ns[d] + m) * inner
                        for i in range(inner):
                            new[dst + i] += w * cur[src + i]
        cur = new
        cur_dims[ax] = nk[d] * ns[d]
    return cur


def report(tag, exact, blocks, scale):
    mx = max(abs(x) for x in exact) if exact else D(0)
    print("%s: n=%d max|exact|=%.6e scale=%.6e" % (tag, len(exact), float(mx), scale))
    for name, v in blocks.items():
        assert len(v) == len(exact), (name, len(v), len(exact))
        worst, wi = D(0), 0
        for i, x in enumerate(v):
            d = abs(D(x) - exact[i])
            if d > worst:
                worst, wi = d, i
        print("   %-8s max|err|=%.3e  rel(scale)=%.3e  rel(max)=%.3e  worst idx %d: got %.17g exact %.17g" % (
            name, float(worst), float(worst) / scale if scale else float("inf"),
            float(worst / mx) if mx else float("inf"), wi, v[wi], float(exact[wi])))


def main():
    case = parse(sys.argv[1])
    if "deriv" in case:
        # derivative w.r.t. coordinate x of the centre of shell d: central difference in 50-digit arithmetic
        d, x = case["deriv"]
        h = D("1e-15")
        group = case.get("derivgroup", [d])  # shells moved together (one atom)
        c0 = [case["shells"][g]["C"][x] for g in group]
        for g, v in zip(group, c0):
            case["shells"][g]["C"][x] = v + h
        fp = compute(case)
        for g, v in zip(group, c0):
            case["shells"][g]["C"][x] = v - h
        fm = compute(case)
        for g, v in zip(group, c0):
            case["shells"][g]["C"][x] = v
        exact = [(p - m) / (2 * h) for p, m in zip(fp, fm)]
        print("derivative w.r.t. centre of shell %d, direction %d (central difference, h = 1e-15)" % (d, x))
    else:
        exact = compute(case)
    report("cartesian", exact, case["blocks"], case.get("scale", 0.0))
    if case["sph"]:
        report("spherical", to_sph(case, exact), case["sph"], case.get("scale", 0.0))


if __name__ == "__main__":
    main()
