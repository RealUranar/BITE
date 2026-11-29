# BITE – Basis-function Integral Engine

C++20 library for Gaussian molecular integrals (static library `bite`, CMake target `bite::bite`) with a
C ABI usable from C, Fortran, Python. Aimed at quantum-chemistry and quantum-crystallography codes
(including codes that now call libcint: see the migration guide).

**Scope**
- Integral classes over (generally) contracted cartesian or real-spherical Gaussians, `l <= 10`: overlap, kinetic,
  nuclear attraction for arbitrary point charges, multipoles (order 0-4, any origin), two-, three- and
  four-centre Coulomb integrals, three-centre overlap; screened, OpenMP-parallel, bit-identical for every thread count.
- Range separation: `erf(w r)/r` and `erfc(w r)/r` for every Coulomb class.
- First derivatives of all classes with respect to centre coordinates, with density-contracted gradient helpers.
- Density fitting and J/K drivers: density-contracted three-index drivers, `DensityFitter` (Coulomb or overlap
  metric, exact charge conservation), RI-J, integral-direct `build_jk`; packed and shell-pair-list three-centre outputs.
- Shell-block `Engine` / `DerivEngine` for your own loops; C++ API (`bite/bite.hpp`) and C ABI (`bite/bite.h`).

**Requirements.** CMake >= 3.25, C++20 compiler. Tested toolchain: Windows 11, clang-cl 22 with the MSVC STL
(Visual Studio 2022), MKL (static) and Intel OpenMP (`libiomp5md.dll`), x86-64 with AVX2/FMA (`x86-64-v3`).

## Quick start (Windows)
    cmake -P cmake/Bootstrap.cmake                                       # once: clang, MKL, Intel OpenMP, ninja in .mambaenv
    powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Preset win-clang-release -Test
    cmake --install build\win-clang-release --prefix D:\bite

`tools\build.ps1` options: `-BuildDir`, `-Target`, `-Test -Label unit|properties|ref|golden|install -Filter <regex>`,
`-Clean`, `-CMakeArgs '-DBITE_OPENMP=OFF'`; logs in `<builddir>\logs\`. Options (`cmake/Options.cmake`):
`BITE_OPENMP` (OFF|LLVM|IOMP), `BITE_BLAS` (NONE|MKL|ACCELERATE|OPENBLAS), `BITE_ARCH`
(portable|x86-64-v3|native), `BITE_BUILD_SHARED` (default OFF, see the guide), `BITE_BUILD_TESTS`, `BITE_BUILD_BENCH`, `BITE_WITH_LIBCINT_REF` (libcint is used for tests and
benchmarks only). Consume it:

    find_package(bite CONFIG REQUIRED)                  # cmake -DCMAKE_PREFIX_PATH=D:\bite
    target_link_libraries(app PRIVATE bite::bite)     # copy ${bite_OPENMP_RUNTIME} next to app.exe on Windows

## C++ (water / def2-SVP, spherical; geometry in bohr)
```cpp
#include <cstdio>
#include <vector>
#include <bite/bite.hpp>
int main() {
  using namespace bite;
  const double f = bohr_per_angstrom;
  const std::vector<Atom> water = {{8, {0, 0, 0.1173 * f}}, {1, {0, 0.7572 * f, -0.4692 * f}}, {1, {0, -0.7572 * f, -0.4692 * f}}};
  const Basis basis = make_basis(water, load_gaussian94("data/basis/def2-svp.gbs"), Angular::Spherical);
  const std::vector<double> S = overlap(basis), T = kinetic(basis);  // row-major nbf x nbf
  std::vector<PointCharge> nuclei;
  for (const Atom& a : water) nuclei.push_back({double(a.Z), a.position});
  const std::vector<double> V = nuclear(basis, nuclei);  // V = -sum_C Z_C/|r-R_C|
  const std::size_t n = basis.nbf();
  double trS = 0, trT = 0, trV = 0;
  for (std::size_t i = 0; i < n; ++i) { trS += S[i * n + i]; trT += T[i * n + i]; trV += V[i * n + i]; }
  std::printf("nbf=%zu  Tr S=%.6f  Tr T=%.6f  Tr V=%.6f\n", n, trS, trT, trV);
}  // prints: nbf=24  Tr S=24.000000  Tr T=81.328652  Tr V=-235.259527
```

## C
```c
#include <stdio.h>
#include <stdlib.h>
#include <bite/bite.h>
int main(void) {
  const int Z[3] = {8, 1, 1};
  const double f = 1.8897261246257702, xyz[9] = {0, 0, 0.1173 * f, 0, 0.7572 * f, -0.4692 * f, 0, -0.7572 * f, -0.4692 * f};
  bite_basis* basis = NULL;
  int64_t n = 0;
  if (bite_basis_from_gaussian94(&basis, "data/basis/def2-svp.gbs", 3, Z, xyz, /*spherical=*/1, BITE_NORM_UNIT) ||
      bite_basis_nbf(basis, &n)) { fprintf(stderr, "bite: %s\n", bite_last_error()); return 1; }
  double* S = malloc((size_t)(n * n) * sizeof *S);
  if (bite_overlap(basis, S, n * n, /*opts=*/NULL)) { fprintf(stderr, "bite: %s\n", bite_last_error()); return 1; }
  double tr = 0;
  for (int64_t i = 0; i < n; ++i) tr += S[i * n + i];
  printf("nbf=%lld  Tr S=%.6f\n", (long long)n, tr);  /* nbf=24  Tr S=24.000000 */
  free(S); bite_basis_destroy(basis);
}
```

## Performance
Against libcint 6.1.3 (CINTOpt, spherical) on an i9-13900, clang-cl 22, AVX2; ratio = bite time / libcint time
(below 1 = bite faster), from `bench/results/speed-4-*.json`:

| single thread | ratio | 8 threads (drivers) | ratio |
|---|---:|---|---:|
| overlap / kinetic / nuclear (benzene TZVP) | 0.68 / 0.43 / 0.13 | (ab\|P) benzene TZVP, decane SVP | 0.45 / 0.37 |
| (P\|Q) | 0.83-0.87 | (ab\|cd) benzene SVP, dense | 0.47 |
| (ab\|P), <abP> | 0.43-0.62 | gamma / J(c), J-engine, decane | 0.16 / 0.17 (vs libcint loop) |
| (ab\|cd) water TZVP, benzene SVP | 0.43, 0.56 | `build_jk` benzene SVP, decane | 0.73, 0.82 |

The density-contracted three-index drivers use a J-engine (density folded into the pair's Hermite expansion), cost
0.34-0.54 of the dense-tensor route (8 threads: 0.34-0.41) and never store the tensor. Slower than libcint: micro (dd|f) K=1 (1.37),
single-use first-derivative (ff|g) K=1 (1.97). Details, history and caveats: [docs/benchmarks.md](docs/benchmarks.md).

## Documentation
- [docs/guide.md](docs/guide.md): building, basis sets, the three levels of API (tensors, shell blocks, density-contracted),
  screening, threading, derivatives, error handling, memory, how it works.
- [docs/conventions.md](docs/conventions.md): exact basis-function, ordering, normalisation, sign and layout conventions.
- [docs/migrating_from_libcint.md](docs/migrating_from_libcint.md): `atm/bas/env` and function-by-function mapping.
- [docs/breaking-changes.md](docs/breaking-changes.md): every interface-breaking change, newest first, with what to
  change on the consumer side. There is no backward compatibility: read it before updating your BITE checkout.
- Examples (`examples/`): `cpp_overlap`, `c_api`, `df_fit` (density fitting + RI-J), `gradient` (finite-difference check), `c_df`
  (C ABI) are built and run against the installed tree by the ctest entry `install.consumer`;
  `fortran_overlap` (not compiled here) and `python_ctypes` (run by the ctest entry `examples.python_ctypes` in a
  `-DBITE_BUILD_SHARED=ON` build).
- Accuracy notes vs libcint: [docs/libcint_accuracy_notes.md](docs/libcint_accuracy_notes.md); timings: [docs/benchmarks.md](docs/benchmarks.md);
  design literature: [docs/literature.md](docs/literature.md).
- Before the first use: [docs/pitfalls.md](docs/pitfalls.md) (normalisation, ordering, signs, screening and other
  mistakes that give wrong numbers without an error). How the library works inside, with formulas and code:
  [docs/implementation.md](docs/implementation.md).

## Status and limitations
- Developed and tested on Windows 11 only (see the platform table below for anything else); Linux/macOS presets are untested placeholders.
- Maximum angular momentum 10 (derivatives 9); first derivatives only; no relativistic, spinor, spin-orbit or magnetic-field
  integrals, no F12/Yukawa kernels, no ECPs, no grid integrals, no complex-valued integrals.
- Static by default; `-DBITE_BUILD_SHARED=ON` builds a shared library (C ABI and C++ API exported; guide section 1.1).
- Bundled basis sets (`data/basis`, from the Basis Set Exchange) are not installed with the library.

## Licence
Licence to be decided by the owner.

## Platform status
Only Windows x64 (clang-cl 22 from `.mambaenv`, MSVC STL) has the full test suite behind it. Everything else is listed with what was
actually run; "untested" means no machine was available, not that it is known to fail. Counts are ctest entries unless noted.

| Platform / configuration | Status |
|---|---|
| Windows x64, clang-cl, `win-clang-release` (IOMP + MKL, AVX2) | built, full suite (unit, properties, golden, ref vs libcint, install consumers, stress) |
| Windows x64, `win-clang-debug` | built, full suite |
| Windows x64, `BITE_OPENMP=OFF`, `BITE_BLAS=NONE`, both, `BITE_OPENMP=LLVM` (libomp), `BITE_ARCH=portable` / `native`, SIMD width 1 / 2 | built, full suite |
| Windows x64, `BITE_WITH_LIBCINT_REF=OFF` (golden + unit + properties) | built, tested |
| Windows x64, `BITE_BUILD_TESTS=OFF` (library + install + all `examples/` consumers) | built, install and examples run |
| Windows x64, AddressSanitizer (`win-clang-asan`) | built; unit, properties, golden, ref run (`install.consumer` is not meaningful there) |
| Windows x64, UndefinedBehaviorSanitizer (clang-cl, standalone runtime) | built; unit, properties, golden run, no reports |
| Linux x86-64, g++ 11.4, `-O2`, portable (SSE2, width 2), `-march=native` (AVX2, width 4), widths 1 and 2, `-fopenmp`; no BLAS | built by a direct `g++` command line (WSL Ubuntu 22.04); unit, properties, golden run |
| Linux x86-64, g++ 11.4, `-fsanitize=address,undefined` | unit, properties, golden run, no reports |
| Linux, `linux-gcc-release` / `linux-clang-release` presets (CMake >= 3.25, Ninja) | untested (WSL only has CMake 3.22 and no clang) |
| Linux x86-64 (Xeon cluster node), clang 22 + MKL + Intel OpenMP, and GCC 11.5 (`linux-gcc-release`), libcint reference tests ON | built, full suite (since 2026-11-28; `docs/STATUS.md`) |
| macOS (AppleClang, `macos-clang-release`, Accelerate / optional libomp) | untested |
| ARM64 (Windows `aarch64-pc-windows-msvc`, also the NEON width-2 path) | every library source compiles with `clang-cl --target=aarch64-pc-windows-msvc -fsyntax-only`; nothing linked or run |
| `BITE_BLAS=OPENBLAS`, `BITE_BLAS=ACCELERATE` | untested; the library is linked, but the linear algebra (`src/drivers/linalg.cpp`) calls only MKL or the built-in routines |
