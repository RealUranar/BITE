# gtoint from Python with ctypes

`gtoint_water.py` calls the C ABI (`include/gtoint/gtoint.h`) through `ctypes` and `numpy`: water / def2-SVP
traces of S and T, a basis built from arrays, and the error path. It needs a **shared** library.

Status: **run and checked** against a shared build made as described below (Python 3.11, numpy 1.26,
Windows 11, clang-cl). It is not part of ctest, because the stock CMake files build only a static library.

Output of the run:

    gtoint 0.1.0 (openmp=IOMP blas=MKL arch=x86-64-v3)
    nbf = 24
    trace(S) = 24.0000000000
    trace(T) = 81.3286519308
    max |S - S^T| = 0.0e+00
    S(2 s shells) = [[1.0000000000, 0.6247714477], [0.6247714477, 1.0000000000]]
    expected error: gtoint status 3: cannot open basis file: data/basis\no-such-basis.gbs

## Getting a shared build

The header already supports it (`GTOINT_BUILDING_SHARED` while building, `GTOINT_SHARED` for consumers: the
`GTOINT_API` macro becomes `__declspec(dllexport/dllimport)` or default visibility), but `CMakeLists.txt`
always creates `add_library(gtoint STATIC ...)`. A shared library needs three small edits to a *copy* of the
tree (or to your tree if you accept them):

1. `CMakeLists.txt`: `add_library(gtoint STATIC ${GTOINT_SOURCES})` -> `add_library(gtoint SHARED ${GTOINT_SOURCES})`
2. `CMakeLists.txt`: after `gtoint_apply_options(gtoint)` add
   `target_compile_definitions(gtoint PRIVATE GTOINT_BUILDING_SHARED PUBLIC GTOINT_SHARED)`
3. `cmake/Options.cmake`, function `gtoint_apply_options`: change
   `if(_type STREQUAL "STATIC_LIBRARY")` to `if(_type STREQUAL "STATIC_LIBRARY" OR _type STREQUAL "SHARED_LIBRARY")`
   (so that the shared library links OpenMP and MKL).

Then build only the library, without tests and the libcint reference:

    powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Preset win-clang-release -BuildDir <dir> -Target gtoint ^
        -CMakeArgs '-DGTOINT_BUILD_TESTS=OFF -DGTOINT_WITH_LIBCINT_REF=OFF'

This produced `gtoint.dll` (about 17 MB: MKL is linked statically) and `gtoint.lib` (import library).
At run time the DLL needs the Intel OpenMP runtime `libiomp5md.dll` (from `.mambaenv\env\Library\bin`).
Since Python 3.8 dependent DLLs are *not* searched on `PATH`; the script adds the DLL's directory and every
directory in the environment variable `GTOINT_DLL_DIRS` with `os.add_dll_directory`.

## Running

    set GTOINT_DLL_DIRS=D:\Claude_Integration\.mambaenv\env\Library\bin
    py -3.11 gtoint_water.py <dir>\gtoint.dll D:\Claude_Integration\data\basis

(`py -3.11 -m pip install numpy` if numpy is missing.) On Linux/macOS the shared library is
`libgtoint.so` / `libgtoint.dylib` (not tried here).

## Conventions seen from Python

* Tensors are row-major: `np.empty((nbf, nbf))` filled by `gtoint_overlap` is `S[mu, nu]`; a three-index
  tensor is `np.empty((nbf, nbf, naux))`. Pass `array.ctypes.data_as(POINTER(c_double))` and the capacity in doubles.
* Every function returns a status; the message is `gtoint_last_error()` (the contracted drivers `gtoint_fitter_*`,
  `gtoint_build_jk`, ... use `gtoint_contracted_last_error()`).
* The handle returned by `gtoint_basis_*` must be released with `gtoint_basis_destroy`.
