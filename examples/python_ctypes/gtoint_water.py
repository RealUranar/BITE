"""gtoint through ctypes (no numpy needed): water / def2-SVP, traces of S and T, a basis built from arrays,
the options struct, size checks and error handling.

usage:  python gtoint_water.py <path to the gtoint shared library> [path/to/data/basis]

Needs a shared build (cmake -DGTOINT_BUILD_SHARED=ON, see docs/guide.md); ctest runs this script as
examples.python_ctypes. On Windows the directory of the DLL (and the directories in the environment
variable GTOINT_DLL_DIRS, e.g. the one with libiomp5md.dll) are added with os.add_dll_directory.

Layout: matrices are ROW-MAJOR, so a flat array filled by gtoint_overlap is S[mu * nbf + nu].
"""
import ctypes as C
import os
import sys

lib_path = os.path.abspath(sys.argv[1])
basis_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join("data", "basis")
if hasattr(os, "add_dll_directory"):  # Windows: dependent DLLs are NOT searched on PATH since Python 3.8
    os.add_dll_directory(os.path.dirname(lib_path))
    for d in filter(None, os.environ.get("GTOINT_DLL_DIRS", "").split(os.pathsep)):
        os.add_dll_directory(d)
lib = C.CDLL(lib_path)

c_void_p, c_int, c_int64, c_double = C.c_void_p, C.c_int, C.c_int64, C.c_double
dptr, iptr = C.POINTER(c_double), C.POINTER(c_int)


class ExecOptions(C.Structure):  # gtoint_exec_options
    _fields_ = [("nthreads", c_int), ("omega", c_double), ("screening", c_int), ("threshold", c_double),
                ("buffer_bytes", c_int64)]


lib.gtoint_last_error.restype = C.c_char_p
lib.gtoint_version_string.restype = C.c_char_p
lib.gtoint_build_info.restype = C.c_char_p
lib.gtoint_exec_options_init.argtypes = [C.POINTER(ExecOptions)]
lib.gtoint_basis_from_gaussian94.argtypes = [C.POINTER(c_void_p), C.c_char_p, c_int64, iptr, dptr, c_int, c_int]
lib.gtoint_basis_create.argtypes = [C.POINTER(c_void_p), c_int64, iptr, dptr, iptr, iptr, dptr, c_int64, dptr,
                                    c_int64, c_int, c_int]
lib.gtoint_basis_destroy.argtypes = [c_void_p]
lib.gtoint_basis_nbf.argtypes = [c_void_p, C.POINTER(c_int64)]
for name in ("gtoint_overlap", "gtoint_kinetic"):  # (basis, out, nout, opts); opts may be NULL
    getattr(lib, name).argtypes = [c_void_p, dptr, c_int64, C.POINTER(ExecOptions)]
NORM_UNIT = 0
ERR_BUFFER_TOO_SMALL = 2


def check(status):
    if status != 0:  # every gtoint function returns a status; the one message is per thread
        raise RuntimeError(f"gtoint status {status}: {lib.gtoint_last_error().decode()}")


def arr(ctype, values):
    return (ctype * len(values))(*values)


def water_basis(path):
    f = 1.8897261246257702  # angstrom -> bohr
    Z = arr(c_int, [8, 1, 1])
    xyz = arr(c_double, [x * f for x in (0.0, 0.0, 0.1173, 0.0, 0.7572, -0.4692, 0.0, -0.7572, -0.4692)])  # [atom][xyz]
    h = c_void_p()
    check(lib.gtoint_basis_from_gaussian94(C.byref(h), path.encode(), 3, Z, xyz, 1, NORM_UNIT))
    return h


def trace(m, n):
    return sum(m[i * n + i] for i in range(n))


print("gtoint", lib.gtoint_version_string().decode(), "(" + lib.gtoint_build_info().decode() + ")")

# --- water / def2-SVP -------------------------------------------------------------------------------
basis = water_basis(os.path.join(basis_dir, "def2-svp.gbs"))
nbf = c_int64()
check(lib.gtoint_basis_nbf(basis, C.byref(nbf)))
n = nbf.value
S = (c_double * (n * n))()
T = (c_double * (n * n))()
opts = ExecOptions()
check(lib.gtoint_exec_options_init(C.byref(opts)))  # defaults; NULL would mean the same
opts.nthreads = 2
check(lib.gtoint_overlap(basis, S, n * n, C.byref(opts)))
check(lib.gtoint_kinetic(basis, T, n * n, None))
print(f"nbf = {n}")
trS, trT = trace(S, n), trace(T, n)
print(f"trace(S) = {trS:.10f}")
print(f"trace(T) = {trT:.10f}")
print(f"max |S - S^T| = {max(abs(S[i * n + j] - S[j * n + i]) for i in range(n) for j in range(n)):.1e}")

# a buffer that is one element too small is refused (nothing is written), not overrun
status = lib.gtoint_overlap(basis, S, n * n - 1, None)
assert status == ERR_BUFFER_TOO_SMALL, status
print("expected error:", lib.gtoint_last_error().decode())
check(lib.gtoint_basis_destroy(basis))

# --- a basis built from arrays: two s shells, one of them contracted (3 primitives) ------------------------
l = arr(c_int, [0, 0])
centers = arr(c_double, [0.0, 0.0, 0.0, 0.0, 0.0, 1.4])  # bohr
nprim = arr(c_int, [3, 1])
ncontr = arr(c_int, [1, 1])
exps = arr(c_double, [3.42525091, 0.62391373, 0.16885540, 0.5])
coef = arr(c_double, [0.15432897, 0.53532814, 0.44463454, 1.0])  # STO-3G H 1s, d refers to normalised primitives
h = c_void_p()
check(lib.gtoint_basis_create(C.byref(h), 2, l, centers, nprim, ncontr, exps, len(exps), coef, len(coef), 1, NORM_UNIT))
S2 = (c_double * 4)()
check(lib.gtoint_overlap(h, S2, 4, None))
print(f"S(2 s shells) = [[{S2[0]:.10f}, {S2[1]:.10f}], [{S2[2]:.10f}, {S2[3]:.10f}]]")
check(lib.gtoint_basis_destroy(h))

# --- error handling ------------------------------------------------------------------------------------------
try:
    water_basis(os.path.join(basis_dir, "no-such-basis.gbs"))
except RuntimeError as e:
    print("expected error:", e)
print(f"ctypes example OK: nbf = {n}, trace(S) = {trS:.10f}, trace(T) = {trT:.10f}")
