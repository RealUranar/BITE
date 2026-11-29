#!/usr/bin/env python
"""Reference data for BITE's ECP integrals from PySCF (second, independent reference).

Run on the cluster (PySCF 2.15.1):
    OMP_NUM_THREADS=2 ~/source/bite-linux/pyscf-venv/bin/python pyscf_ecp_ref.py pyscf_ecp.txt
and copy pyscf_ecp.txt to data/pyscf/pyscf_ecp.txt (read by tests/golden/test_golden_pyscf_ecp.cpp).
Date of the data: 2026-11-29.

Everything BITE needs is written into the file, nothing is looked up by name on the BITE side:
  * geometry in bohr, orbital shells exactly as in mol._basis (exponents and the coefficients of NORMALISED
    primitives, i.e. the file convention; BITE's Normalization::Unit then normalises the contracted function
    to unit self-overlap, as PySCF does; the overlap matrix is stored too and checked, which pins ordering and
    normalisation),
  * the ECP of every atom as PySCF holds it (mol._ecpbas): local part (l = -1 row, "ul") and the semi-local
    channels U_l - U_L, terms c r^(n-2) exp(-zeta r^2), n = list index (all 2 for def2),
  * matrices as the upper triangle (row-major, i <= j), 17 significant digits:
      S    int1e_ovlp
      U    ECPscalar (spherical) / ECPscalar_cart (Cartesian)
      D    a seeded random symmetric "density" (numpy default_rng(seed)), stored, not regenerated
      g    ECP gradient, natom x 3: sum_ij D_ij d U_ij / d R_atom, built as in pyscf/grad/rhf.py
           get_hcore + hcore_generator: h1 = -ECPscalar_ipnuc (3 x n x n); for atom A
           v = [ECPscalar_iprinv with_rinv_at_nucleus(A), only if A carries an ECP]; v[:, p0:p1] += h1[:, p0:p1]
           (p0:p1 = AOs of A); g_A = einsum('xij,ij->x', v + v^T, D).
    Before it is written the gradient is checked against a 4-point central finite difference of
    sum(D * ECPscalar) in PySCF itself (the check is printed).
  * for the one-centre case also the exact matrix from closed-form radial integrals (E = ...).
"""
import sys
import numpy as np
from math import gamma, pi, exp
from pyscf import gto
import pyscf

OUT = sys.argv[1] if len(sys.argv) > 1 else 'pyscf_ecp.txt'
SEED = 20261129

# -------------------------------------------------------------------------------------------- basis helpers
def prim(l, e):
    return [l, [e, 1.0]]

def svp(sym, extra=()):
    return list(gto.basis.load('def2-svp', sym)) + [prim(l, e) for l, e in extra]

# -------------------------------------------------------------------------------------------- cases
# name -> dict(atoms, basis, ecp, cart)
CASES = {}
CASES['HI_short'] = dict(  # ECP28 of I (semi-local s,p,d, local f); off-centre d, f, g on H, g and f on I
    atoms=[('I', 0.0, 0.0, 0.0), ('H', 0.3, -0.4, 3.0)],
    basis={'I': svp('I', [(3, 0.45), (4, 0.6)]), 'H': svp('H', [(2, 0.8), (3, 1.1), (4, 1.4)])},
    ecp='def2-svp', cart=True)
CASES['HI_long'] = dict(
    atoms=[('I', 0.0, 0.0, 0.0), ('H', 2.0, -3.0, 7.0)],
    basis={'I': svp('I', [(3, 0.45)]), 'H': svp('H', [(2, 0.8), (4, 1.4)])},
    ecp='def2-svp', cart=False)
CASES['RbSr_two_centres'] = dict(  # two ECP centres (ECP28MWB, s,p,d + local f), short distance 4.1 bohr
    atoms=[('Rb', 0.0, 0.0, 0.0), ('Sr', 1.5, 0.8, 3.7)],
    basis={'Rb': svp('Rb', [(3, 0.5)]), 'Sr': svp('Sr', [(4, 0.7)])},
    ecp='def2-svp', cart=False)
CASES['AuHCl_ecp60'] = dict(  # Au ECP60MDF: semi-local s,p,d,f + local g; Cl and H without ECP
    atoms=[('Au', 0.0, 0.0, 0.0), ('H', 0.5, 0.2, 3.1), ('Cl', -3.0, 1.2, -2.4)],
    basis={'Au': svp('Au', [(4, 0.5)]), 'H': svp('H', [(3, 1.0), (4, 1.3)]), 'Cl': svp('Cl')},
    ecp='def2-svp', cart=False,
    # PySCF returns exactly 0 for these shell-pair blocks (H f/g x Cl s/p; ~1e-10 in truth, see the test); a second
    # gradient with these density blocks zeroed is stored so that the rest can be compared tightly
    mask=[(16, 22), (17, 19), (17, 22)])
# one-centre case with closed form: two uncontracted primitives per l = 0..4 on the ECP atom (real def2 I ECP)
CASES['I_one_centre_exact'] = dict(
    atoms=[('I', 0.0, 0.0, 0.0)],
    basis={'I': [prim(l, e) for l in range(5) for e in (0.35, 1.7)]},
    ecp='def2-svp', cart=False, exact_one_centre=True)
# purely local power-2 ECP on an atom away from two s functions: closed form (product of three Gaussians)
CASES['local_only_s_exact'] = dict(
    atoms=[('Ne', 0.0, 0.0, 0.0), ('He', 0.9, -0.3, 1.7), ('Li', -1.1, 1.0, 0.4)],
    basis={'Ne': [prim(0, 0.6), prim(0, 2.3)], 'He': [prim(0, 0.45), prim(0, 1.2)], 'Li': [prim(0, 0.8)]},
    ecp={'Ne': [2, [[-1, [[], [], [[0.8, 3.0], [2.5, -1.4]]]]]]}, cart=False, exact_local_s=True)

# -------------------------------------------------------------------------------------------- PySCF helpers
def build(c, atoms=None, cart=False):
    atoms = atoms if atoms is not None else c['atoms']
    mol = gto.M(atom=[(a[0], (a[1], a[2], a[3])) for a in atoms], unit='B', basis=c['basis'],
                ecp=c['ecp'], cart=cart, spin=None, verbose=0)
    return mol

def ecp_matrix(mol):
    return mol.intor('ECPscalar')

def ecp_grad(mol, D):
    """ECP part of the nuclear gradient, as pyscf/grad/rhf.py (get_hcore, hcore_generator)."""
    h1 = -mol.intor('ECPscalar_ipnuc', comp=3)
    ecp_atoms = set(mol._ecpbas[:, gto.ATOM_OF])
    aosl = mol.aoslice_by_atom()
    g = np.zeros((mol.natm, 3))
    for a in range(mol.natm):
        p0, p1 = aosl[a][2], aosl[a][3]
        v = np.zeros_like(h1)
        if a in ecp_atoms:
            with mol.with_rinv_at_nucleus(a):
                v += mol.intor('ECPscalar_iprinv', comp=3)
        v[:, p0:p1] += h1[:, p0:p1]
        g[a] = np.einsum('xij,ij->x', v + v.transpose(0, 2, 1), D)
    return g

def fd_grad(c, cart, D, h=1.0e-3):
    atoms = c['atoms']
    g = np.zeros((len(atoms), 3))
    def e(da, x, s):
        at = [list(a) for a in atoms]
        at[da][1 + x] += s
        return np.sum(D * ecp_matrix(build(c, [tuple(a) for a in at], cart)))
    for a in range(len(atoms)):
        for x in range(3):
            g[a, x] = (8 * (e(a, x, h) - e(a, x, -h)) - (e(a, x, 2 * h) - e(a, x, -2 * h))) / (12 * h)
    return g

# -------------------------------------------------------------------------------------------- exact references
def radial(k, s):  # int_0^inf r^k exp(-s r^2) dr
    return gamma((k + 1) / 2.0) / (2.0 * s ** ((k + 1) / 2.0))

def ecp_of_atom(mol, a):
    """(lmax, ncore, local terms, [semilocal terms per l]) of atom a from mol._ecpbas; terms (power, zeta, c)."""
    loc, semi = [], {}
    for r in mol._ecpbas:
        if r[gto.ATOM_OF] != a:
            continue
        n = r[gto.NPRIM_OF]
        ex = mol._env[r[gto.PTR_EXP]:r[gto.PTR_EXP] + n]
        co = mol._env[r[gto.PTR_COEFF]:r[gto.PTR_COEFF] + n]
        terms = [(int(r[gto.RADI_POWER]), float(x), float(y)) for x, y in zip(ex, co)]
        if r[gto.ANG_OF] == -1:
            loc = terms
        else:
            semi[int(r[gto.ANG_OF])] = terms
    lmax = (max(semi) + 1) if semi else 0
    return lmax, loc, [semi.get(l, []) for l in range(lmax)]

def exact_one_centre(mol):
    """U for uncontracted primitives (one per shell) on the single ECP atom, from closed-form radial integrals."""
    lmax, loc, semi = ecp_of_atom(mol, 0)
    n = mol.nao
    U = np.zeros((n, n))
    off = 0
    sh = []
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        sh.append((off, l, float(mol.bas_exp(ib)[0])))
        off += 2 * l + 1
    for (oa, la, a) in sh:
        for (ob, lb, b) in sh:
            if la != lb:
                continue
            l = la
            na = 1.0 / np.sqrt(radial(2 * l + 2, 2 * a))
            nb = 1.0 / np.sqrt(radial(2 * l + 2, 2 * b))
            terms = loc + (semi[l] if l < lmax else [])
            v = sum(cc * na * nb * radial(2 * l + p, a + b + z) for (p, z, cc) in terms)
            for m in range(2 * l + 1):
                U[oa + m, ob + m] = v
    return U

def exact_local_s(mol):
    """Purely local power-2 ECP on atom 0, s primitives only: c * N_a N_b * (pi/(a+b+z))^1.5 exp(-...)."""
    lmax, loc, semi = ecp_of_atom(mol, 0)
    assert lmax == 0 and all(p == 2 for p, _, _ in loc)
    C = np.array(mol.atom_coord(0))
    fn = []
    for ib in range(mol.nbas):
        assert mol.bas_angular(ib) == 0
        fn.append((np.array(mol.atom_coord(mol.bas_atom(ib))), float(mol.bas_exp(ib)[0])))
    n = len(fn)
    U = np.zeros((n, n))
    for i, (A, a) in enumerate(fn):
        for j, (B, b) in enumerate(fn):
            nn = (2 * a / pi) ** 0.75 * (2 * b / pi) ** 0.75
            for (p, z, cc) in loc:
                s = a + b + z
                ex = (a * b * np.sum((A - B) ** 2) + a * z * np.sum((A - C) ** 2) + b * z * np.sum((B - C) ** 2)) / s
                U[i, j] += cc * nn * (pi / s) ** 1.5 * exp(-ex)
    return U

# -------------------------------------------------------------------------------------------- output
def fmt(vals):
    return ' '.join('%.17g' % v for v in vals)

def tri(M):
    n = M.shape[0]
    return M[np.triu_indices(n)]

def write_case(f, name, c, cart_list, rng):
    mol0 = build(c, cart=False)
    f.write('case %s\n' % name)
    for a in c['atoms']:
        f.write('atom %s %.17g %.17g %.17g\n' % (a[0], a[1], a[2], a[3]))
    nb = 0
    for ia, a in enumerate(c['atoms']):
        for sh in mol0._basis[a[0]]:
            l = sh[0]
            rows = np.array([r for r in sh[1:]], dtype=float)
            nprim, ncontr = rows.shape[0], rows.shape[1] - 1
            f.write('shell %d %d %d %d\n' % (ia, l, nprim, ncontr))
            f.write(' exps %s\n' % fmt(rows[:, 0]))
            for k in range(ncontr):
                f.write(' coef %s\n' % fmt(rows[:, 1 + k]))
            nb += 1
    assert nb == mol0.nbas, (nb, mol0.nbas)
    for ia in range(len(c['atoms'])):
        lmax, loc, semi = ecp_of_atom(mol0, ia)
        if not loc and not any(semi):
            continue
        f.write('ecp %d %d %d\n' % (ia, lmax, int(mol0._ecp[c['atoms'][ia][0]][0])))
        f.write(' local %d %s\n' % (len(loc), ' '.join('%d %.17g %.17g' % t for t in loc)))
        for l, t in enumerate(semi):
            f.write(' semi %d %d %s\n' % (l, len(t), ' '.join('%d %.17g %.17g' % x for x in t)))
    for cart in cart_list:
        mol = build(c, cart=cart)
        tag = 'cart' if cart else 'sph'
        n = mol.nao
        S, U = mol.intor('int1e_ovlp'), ecp_matrix(mol)
        A = rng.standard_normal((n, n))
        D = 0.5 * (A + A.T)
        g = ecp_grad(mol, D)
        gfd = fd_grad(c, cart, D)
        print('%-20s %-4s nbf=%3d  max|U|=%.4g  asym(U)=%.2e  max|g|=%.4g  analytic-vs-FD gradient max diff=%.2e'
              % (name, tag, n, np.abs(U).max(), np.abs(U - U.T).max(), np.abs(g).max(), np.abs(g - gfd).max()))
        f.write('nbf_%s %d\n' % (tag, n))
        f.write('S_%s %s\n' % (tag, fmt(tri(S))))
        f.write('U_%s %s\n' % (tag, fmt(tri(U))))
        f.write('D_%s %s\n' % (tag, fmt(tri(D))))
        f.write('g_%s %s\n' % (tag, fmt(g.ravel())))
        if c.get('mask') and not cart:
            loc = mol.ao_loc_nr()
            Dm = D.copy()
            for (I, J) in c['mask']:
                Dm[loc[I]:loc[I+1], loc[J]:loc[J+1]] = 0.0
                Dm[loc[J]:loc[J+1], loc[I]:loc[I+1]] = 0.0
                f.write('mask %d %d\n' % (I, J))
            f.write('gm_%s %s\n' % (tag, fmt(ecp_grad(mol, Dm).ravel())))
        if c.get('exact_one_centre') and not cart:
            Ue = exact_one_centre(mol)
            print('   one-centre closed form vs PySCF: max|U|=%.4g, max abs dev=%.2e (rel %.2e)'
                  % (np.abs(Ue).max(), np.abs(Ue - U).max(), np.abs(Ue - U).max() / np.abs(Ue).max()))
            f.write('E_%s %s\n' % (tag, fmt(tri(Ue))))
        if c.get('exact_local_s') and not cart:
            Ue = exact_local_s(mol)
            print('   local-only s-s closed form vs PySCF: max|U|=%.4g, max abs dev=%.2e (rel %.2e)'
                  % (np.abs(Ue).max(), np.abs(Ue - U).max(), np.abs(Ue - U).max() / np.abs(Ue).max()))
            f.write('E_%s %s\n' % (tag, fmt(tri(Ue))))
    f.write('end\n')

def main():
    rng = np.random.default_rng(SEED)
    with open(OUT, 'w') as f:
        f.write('# BITE ECP reference data from PySCF %s, generated 2026-11-29 by tools/pyscf_ecp_ref.py (seed %d)\n'
                % (pyscf.__version__, SEED))
        f.write('# units bohr; matrices: upper triangle, row-major, i<=j; see the docstring of the script\n')
        for name, c in CASES.items():
            write_case(f, name, c, [False, True] if c['cart'] else [False], rng)

if __name__ == '__main__':
    main()
