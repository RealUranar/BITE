#!/usr/bin/env python
"""Diagnostics of the PySCF ECP gradient (2026-11-29): translational sum rule and per-shell-pair gradient blocks.
Run next to pyscf_ecp_ref.py and pyscf_ecp.txt on the cluster:  python pyscf_ecp_au_diag.py <case> [pairs_out.txt]
For the stored density of the case: residual of sum_A g_A (must be 0), and with a pairs file the PySCF gradient
contribution of every shell pair block (D = 1 on block (I,J) and (J,I), 0 elsewhere): 9 numbers (atom, xyz).
"""
import sys
import numpy as np
sys.argv, argv = sys.argv[:1], sys.argv[1:]
import pyscf_ecp_ref as R
from pyscf import gto

def stored_density(name, n):
    cur = None
    for line in open('pyscf_ecp.txt'):
        if line.startswith('case '):
            cur = line.split()[1]
        elif cur == name and line.startswith('D_sph '):
            t = np.array(line.split()[1:], dtype=float)
            D = np.zeros((n, n)); D[np.triu_indices(n)] = t
            return D + D.T - np.diag(np.diag(D))

def vsym(mol):
    h1 = -mol.intor('ECPscalar_ipnuc', comp=3)
    ecp_atoms = set(mol._ecpbas[:, gto.ATOM_OF])
    aosl = mol.aoslice_by_atom()
    out = []
    for a in range(mol.natm):
        p0, p1 = aosl[a][2], aosl[a][3]
        v = np.zeros_like(h1)
        if a in ecp_atoms:
            with mol.with_rinv_at_nucleus(a):
                v += mol.intor('ECPscalar_iprinv', comp=3)
        v[:, p0:p1] += h1[:, p0:p1]
        out.append(v + v.transpose(0, 2, 1))
    return np.array(out)  # natm, 3, n, n

name = argv[0]
c = R.CASES[name]
mol = R.build(c, cart=False)
n = mol.nao
V = vsym(mol)
D = stored_density(name, n)
g = np.einsum('axij,ij->ax', V, D)
print(name, 'max|g| %.6g' % np.abs(g).max(), ' sum over atoms (x,y,z):', g.sum(axis=0), ' max|sum| %.3e' % np.abs(g.sum(axis=0)).max())
if len(argv) > 1:
    loc = mol.ao_loc_nr()
    with open(argv[1], 'w') as f:
        for I in range(mol.nbas):
            for J in range(I, mol.nbas):
                M = np.zeros((n, n))
                M[loc[I]:loc[I+1], loc[J]:loc[J+1]] = 1.0
                M = M + M.T if I != J else M
                gp = np.einsum('axij,ij->ax', V, M)
                f.write('%d %d %s\n' % (I, J, ' '.join('%.17g' % x for x in gp.ravel())))
    with open(argv[1] + '.shells', 'w') as f:
        for I in range(mol.nbas):
            e = mol.bas_exp(I)
            f.write('%d atom %d l %d nprim %d expmin %.5g expmax %.5g\n' % (I, mol.bas_atom(I), mol.bas_angular(I), len(e), e.min(), e.max()))

if len(argv) > 2 and argv[2] == 'mask':  # zero the density blocks (I,J) given in argv[3:] as I-J and print g
    loc = mol.ao_loc_nr()
    Dm = D.copy()
    for t in argv[3:]:
        I, J = map(int, t.split('-'))
        Dm[loc[I]:loc[I+1], loc[J]:loc[J+1]] = 0.0
        Dm[loc[J]:loc[J+1], loc[I]:loc[I+1]] = 0.0
    gm = np.einsum('axij,ij->ax', V, Dm)
    for i, x in enumerate(gm.ravel()):
        print('PYMASK %d masked %.15g full %.15g' % (i, x, g.ravel()[i]))
