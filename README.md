# gtoint

C++20 library for Gaussian molecular integrals (static library `gtoint`, alias `gtoint::gtoint`).
Windows 11 first (clang-cl + MSVC STL, MKL, one OpenMP runtime: `libiomp5md`); Linux/macOS presets are untested placeholders.

## Bootstrap (once)
Downloads micromamba and populates `.mambaenv/llvm` (clang 22, lld, compiler-rt) and `.mambaenv/env` (MKL, intel-openmp, ninja):

    cmake -P cmake/Bootstrap.cmake

Requires Visual Studio 2022 (MSVC STL + Windows SDK).

## Build / test (single entry point)
    powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Preset win-clang-release -Test
    ... -Preset win-clang-debug | win-clang-asan (configure stub)
    ... -BuildDir D:\some\dir      # parallel-safe alternative binary dir (default build\<preset>)
    ... -Target gtoint_tests_unit  # one target
    ... -Test -Label unit -Filter regex   # ctest -L / -R  (labels: unit, properties, ref, golden)
    ... -Clean                     # wipe the build dir first

Raw output goes to `<builddir>\logs\{configure,build,ctest}.log`; stdout is a short summary.

## Layout
`include/gtoint` public headers; `src/{core,math,md,integrals,drivers,capi}` globbed `*.cpp`;
`tests/{unit,properties,ref,golden}` globbed `*.cpp` (shared doctest main in `tests/main.cpp`);
`cmake/Options.cmake` has the options `GTOINT_OPENMP` (OFF|LLVM|IOMP), `GTOINT_BLAS`
(NONE|MKL|ACCELERATE|OPENBLAS), `GTOINT_ARCH`, `GTOINT_WITH_LIBCINT_REF`, `LIBCINT_SOURCE_DIR`.
No `-ffast-math`; `-ffp-contract=off` everywhere.
