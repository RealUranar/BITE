# gtoint from Python with ctypes

`gtoint_water.py` calls the C ABI (`include/gtoint/gtoint.h`) through `ctypes` (no numpy): water / def2-SVP
traces of S and T, the options struct, a basis built from arrays, a too-small buffer, and the error path.
It needs a **shared** library and runs as the ctest entry `examples.python_ctypes` in a shared build:

    powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Preset win-clang-release -BuildDir build\a-shared ^
        -CMakeArgs "-DGTOINT_BUILD_SHARED=ON" -Test -Filter python

By hand (Python 3.8+):

    set GTOINT_DLL_DIRS=D:\Claude_Integration\.mambaenv\env\Library\bin
    py -3.11 gtoint_water.py <builddir>\gtoint.dll D:\Claude_Integration\data\basis

`GTOINT_DLL_DIRS` lists directories to add with `os.add_dll_directory` (here the one with `libiomp5md.dll`;
since Python 3.8 dependent DLLs are not searched on `PATH`). On Linux/macOS the library is `libgtoint.so` /
`libgtoint.dylib`.

Output (ctest checks the last line):

    gtoint 0.1.0 (openmp=IOMP blas=MKL arch=x86-64-v3)
    nbf = 24
    trace(S) = 24.0000000000
    trace(T) = 81.3286519308
    max |S - S^T| = 0.0e+00
    expected error: output buffer too small: 576 doubles required, capacity is 575
    S(2 s shells) = [[1.0000000000, 0.6247714477], [0.6247714477, 1.0000000000]]
    expected error: gtoint status 3: cannot open basis file: .../no-such-basis.gbs
    ctypes example OK: nbf = 24, trace(S) = 24.0000000000, trace(T) = 81.3286519308

## Conventions seen from Python

* Row-major tensors: a flat `(c_double * (n*n))()` filled by `gtoint_overlap` is `S[mu*n + nu]`.
* Every function returns a status; the message is `gtoint_last_error()` (one channel for all functions).
* Sizes and indices are `int64_t`; the trailing `gtoint_exec_options*` may be `None` (defaults) or a
  `ctypes.Structure` initialised with `gtoint_exec_options_init`.
* Release handles with `gtoint_basis_destroy`.
