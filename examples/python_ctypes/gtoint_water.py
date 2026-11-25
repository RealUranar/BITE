"""gtoint through ctypes: water / def2-SVP, traces of S and T, a basis built from arrays, error handling.

usage:  py -3.11 gtoint_water.py <path to gtoint shared library> [path/to/data/basis]

gtoint is built as a static library by default; this script needs a SHARED build (see README.md in
this directory for how to obtain one). On Windows the directory of the DLL (and the directory of
libiomp5md.dll if it is elsewhere) must be loadable: the script adds the DLL's directory to the search
path with os.add_dll_directory.

Layout: gtoint matrices are ROW-MAJOR, so a numpy array of shape (nbf, nbf) filled by gtoint_overlap
is S[mu, nu] exactly (no transpose); a tensor [mu][nu][P] is an array of shape (nbf, nbf, naux).
"""
import ctypes as C
import os
import sys

import numpy as np

lib_path = os.path.abspath(sys.argv[1])
basis_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join("data", "basis")
if hasattr(os, "add_dll_directory"):  # Windows: dependent DLLs are NOT searched on PATH since Python 3.8
    os.add_dll_directory(os.path.dirname(lib_path))
    for d in filter(None, os.environ.get("GTOINT_DLL_DIRS", "").split(os.pathsep)):  # e.g. dir of libiomp5md.dll
        os.add_dll_directory(d)
lib = C.CDLL(lib_path)

c_void_p, c_int, c_int64, c_double = C.c_void_p, C.c_int, C.c_int64, C.c_double
dptr = C.POINTER(c_double)
lib.gtoint_last_error.restype = C.c_char_p
lib.gtoint_version_string.restype = C.c_char_p
lib.gtoint_build_info.restype = C.c_char_p
lib.gtoint_basis_from_gaussian94.argtypes = [C.POINTER(c_void_p), C.c_char_p, c_int, C.POINTER(c_int), dptr, c_int, c_int]
lib.gtoint_basis_create.argtypes = [C.POINTER(c_void_p), c_int, C.POINTER(c_int), dptr, C.POINTER(c_int),
                                    C.POINTER(c_int), dptr, dptr, c_int, c_int]
lib.gtoint_basis_destroy.argtypes = [c_void_p]
lib.gtoint_basis_nbf.argtypes = [c_void_p, C.POINTER(c_int64)]
for name in ("gtoint_overlap", "gtoint_kinetic"):
    getattr(lib, name).argtypes = [c_void_p, dptr, c_int64, c_int]
NORM_UNIT = 0


def check(status):
    if status != 0:  # every gtoint function returns a status; the message is per thread
        raise RuntimeError(f"gtoint status {status}: {lib.gtoint_last_error().decode()}")


def as_ptr(a, ctype):
    return a.ctypes.data_as(C.POINTER(ctype))


def water_basis(path):
    f = 1.8897261246257702  # angstrom -> bohr
    Z = np.array([8, 1, 1], dtype=np.intc)
    xyz = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]]) * f  # [atom][xyz], bohr
    h = c_void_p()
    check(lib.gtoint_basis_from_gaussian94(C.byref(h), path.encode(), 3, as_ptr(Z, c_int), as_ptr(xyz, c_double),
                                           1, NORM_UNIT))
    return h


print("gtoint", lib.gtoint_version_string().decode(), "(" + lib.gtoint_build_info().decode() + ")")

# --- water / def2-SVP -------------------------------------------------------------------------------
basis = water_basis(os.path.join(basis_dir, "def2-svp.gbs"))
nbf = c_int64()
check(lib.gtoint_basis_nbf(basis, C.byref(nbf)))
n = nbf.value
S = np.empty((n, n))
T = np.empty((n, n))
check(lib.gtoint_overlap(basis, as_ptr(S, c_double), S.size, 0))
check(lib.gtoint_kinetic(basis, as_ptr(T, c_double), T.size, 0))
print(f"nbf = {n}")
print(f"trace(S) = {np.trace(S):.10f}")
print(f"trace(T) = {np.trace(T):.10f}")
print(f"max |S - S^T| = {np.abs(S - S.T).max():.1e}")
check(lib.gtoint_basis_destroy(basis))

# --- a basis built from arrays: two s shells, one of them contracted (3 primitives) ------------------------
l = np.array([0, 0], dtype=np.intc)
centers = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.4])  # bohr
nprim = np.array([3, 1], dtype=np.intc)
ncontr = np.array([1, 1], dtype=np.intc)
exps = np.array([3.42525091, 0.62391373, 0.16885540, 0.5])
coef = np.array([0.15432897, 0.53532814, 0.44463454, 1.0])  # STO-3G H 1s, d refers to normalised primitives
h = c_void_p()
check(lib.gtoint_basis_create(C.byref(h), 2, as_ptr(l, c_int), as_ptr(centers, c_double), as_ptr(nprim, c_int),
                              as_ptr(ncontr, c_int), as_ptr(exps, c_double), as_ptr(coef, c_double), 1, NORM_UNIT))
S2 = np.empty((2, 2))
check(lib.gtoint_overlap(h, as_ptr(S2, c_double), 4, 0))
print(f"S(2 s shells) = [[{S2[0, 0]:.10f}, {S2[0, 1]:.10f}], [{S2[1, 0]:.10f}, {S2[1, 1]:.10f}]]")
check(lib.gtoint_basis_destroy(h))

# --- error handling ------------------------------------------------------------------------------------------
try:
    water_basis(os.path.join(basis_dir, "no-such-basis.gbs"))
except RuntimeError as e:
    print("expected error:", e)
