<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo/bite-lockup-dark.svg">
  <img src="docs/logo/bite-lockup.svg" alt="BITE" width="360">
</picture></p>

# BITE – Basis-function Integral Engine

BITE is a C++20 library for molecular integrals over Gaussian basis functions. It is written for
quantum-chemistry and quantum-crystallography programs: SCF, density fitting, gradients, wavefunction
fitting. It has a C++ API (`#include <bite/bite.hpp>`) and a C ABI (`#include <bite/bite.h>`) for C, Fortran
and Python. Programs that call libcint today can switch function by function
([docs/migrating_from_libcint.md](docs/migrating_from_libcint.md)).

```cpp
#include <bite/bite.hpp>
const bite::Basis basis = bite::make_basis(atoms, bite::load_gaussian94("data/basis/def2-svp.gbs"), bite::Angular::Spherical);
const std::vector<double> S = bite::overlap(basis);   // row-major nbf x nbf, OpenMP-parallel
```

Contents: [What it computes](#what-it-computes) · [Platforms](#platforms) · [Building](#building) ·
[Using BITE in your project](#using-bite-in-your-project) · [A first program](#a-first-program) ·
[Examples](#examples) · [Performance](#performance) · [Documentation](#documentation) · [Licence](#licence)

## What it computes

Contracted cartesian or real-spherical Gaussians up to `l = 10`, general contractions, three normalisation
modes. Every whole-tensor driver is OpenMP-parallel, screened with rigorous bounds, and gives **bit-identical
results for every thread count**.

| area | functions (C++; most also in the C ABI) |
|---|---|
| one-electron | `overlap`, `kinetic`, `nuclear` (any list of point charges), `multipole` (order 0–4, any origin), the X2C-1e integral `pnucp` |
| two-electron | `coulomb_2c` `(P\|Q)`, `coulomb_3c` `(ab\|P)`, `coulomb_4c` `(ab\|cd)`, three-centre overlap `overlap_3c`; packed and shell-pair-list forms of the three-index tensors; direct AO-to-MO `mo_eri` and its out-of-core form `mo_eri_half` (C++) |
| range separation | `erf(ωr)/r` and `erfc(ωr)/r` for every Coulomb class (`ExecOptions::omega`) |
| J and K | integral-direct `build_jk`; `StoredJK` (integrals kept in memory or in a file, small ones in single precision); both optionally with symmetry-unique quartets only (`ShellSymmetry`, C++) |
| density fitting | `contract_3c_density`, `contract_3c_coefficients`, `DensityFitter` (Coulomb or overlap metric, exact charge conservation, B tensors), `coulomb_matrix_ri` (RI-J), `RiExchange` (RI-K from the B tensor with per-orbital screening, also for response densities) |
| first derivatives | the one-, two- and three-centre classes and `(ab\|cd)` as tensors (`*_deriv`; `pnucp` only in the other two forms), as density-contracted gradients (`*_gradient`, `ri_jk_gradient`) and as matrices per atom for CPHF (`*_deriv_atoms`, `coulomb_4c_deriv_jk`) |
| second derivatives | density-contracted nuclear Hessians: `overlap_hessian`, `kinetic_hessian`, `nuclear_hessian`, `multipole_hessian`, `coulomb_2c/3c/4c_hessian`, `ecp_hessian`; general and low-rank weights for RI-K |
| effective core potentials | semi-local ECPs (`ecp`), their gradient, per-atom derivatives and Hessian |
| grids | basis functions and their first to fourth derivatives (`ao_values`), radii and shell-pair bounds for grid blocks; point potentials for COSX (`point_potential`, `contract_point_potential`, their gradient and Hessian), with reusable shell-pair data (`PointPotentialPlan`), potentials kept between SCF iterations (`PointPotentialGrid`) and optional single precision (`PointPotentialStore`, C++) |
| Fourier overlap (C++) | `fourier_overlap` at a batch of wave vectors, with density contraction and its adjoint for structure factors |
| your own loops | `Engine` / `DerivEngine`: one shell block at a time, one engine per thread |

Not included: the metric-response terms of RI-J/K second derivatives ([#17](https://github.com/RealUranar/BITE/issues/17)),
spinor or magnetic-field integrals, F12 / Yukawa kernels, and periodic integrals.

## Platforms

Every pull request and every push to `main` is built and tested by GitHub Actions on:

| platform | compiler | OpenMP, BLAS |
|---|---|---|
| Linux x86-64 (Ubuntu 24.04) | GCC 13 | libgomp, no BLAS |
| Linux x86-64 (Ubuntu 24.04) | clang 18 | OpenMP off, no BLAS |
| Windows x64 (Server 2022) | clang-cl 19 | LLVM OpenMP, no BLAS |
| macOS 26, universal binary (arm64 + x86-64) | Apple clang 21 | OpenMP off, Accelerate |

The jobs run the full test suite, all but the clang one including the comparison with libcint. The unit tests of the universal
binary also run as x86-64 on an Intel Mac, and the installed universal package can be downloaded from the run for 14 days.

These configurations are not in CI. They were run by hand, some only with an earlier version:

| platform | compiler | OpenMP, BLAS | tests |
|---|---|---|---|
| Windows 11 x64 | clang-cl 22 | Intel OpenMP, static MKL (the default on Windows) | full suite, 2026-12-31 |
| Windows 11 x64 | clang-cl 22 | the same as a shared library; OpenMP off without BLAS | full suite |
| Windows 11 x64 | clang-cl 22 | AddressSanitizer; UndefinedBehaviorSanitizer | all but the installation test; unit, property and golden tests |
| Linux x86-64 (cluster) | GCC 11.5 | libgomp, no BLAS | full suite |
| Linux x86-64 (cluster) | clang 22 | Intel OpenMP with static MKL; LLVM OpenMP with OpenBLAS; LLVM OpenMP as a shared library | full suite |
| Linux x86-64 (WSL) | GCC 13.3 | OpenBLAS, shared library; also inside an OpenBLAS parent project | full suite with the Fortran and Python examples |
| macOS, Apple M2 | Apple clang 21 | Accelerate, Homebrew `libomp` | full suite |
| Linux ARM64 (QEMU user mode) | GCC 13.3 | OpenMP off, no BLAS | 11 selected tests |
| Windows ARM64 | clang-cl 22 | OpenMP off, no BLAS | cross-compiled only, never run |
| Windows 11 x64 | MSVC 19.51 | OpenMP off, no BLAS | 24 unit tests, exploratory; MSVC is not supported |

Homebrew GCC, macOS shared builds, BITE as a subproject on macOS and execution on Windows ARM64 still need verification
([#4](https://github.com/RealUranar/BITE/issues/4)).

## Building

You need CMake ≥ 3.25, Ninja and a C++20 compiler (clang ≥ 14 or GCC ≥ 11; on Windows clang-cl, see below).
Get the source:

```bash
git clone https://github.com/RealUranar/BITE.git
cd BITE
```

The build tree goes to `build/<preset>`. Configure presets are in `CMakePresets.json`: `win-clang-release`,
`win-clang-debug`, `win-clang-asan`, `linux-gcc-release`, `linux-clang-release`, `macos-clang-release`.

### Windows (clang-cl, Intel OpenMP, MKL)

Requirements: Visual Studio 2022 or newer with the workload "Desktop development with C++" (it provides the
Windows SDK and the C++ standard library; the compiler itself is clang-cl), CMake, PowerShell, and about
6 GB of disk for the toolchain.

```powershell
cmake -P cmake/Bootstrap.cmake
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Preset win-clang-release -Test
cmake --install build\win-clang-release --prefix C:\opt\bite
```

1. `Bootstrap.cmake` (once) downloads micromamba and creates two environments inside the source tree:
   `.mambaenv/llvm` (clang-cl 22, lld) and `.mambaenv/env` (static MKL, Intel OpenMP, Ninja). Nothing is
   installed system-wide.
2. `tools\build.ps1` loads the Visual Studio x64 environment, configures, builds, and with `-Test` runs ctest.
   It prints a short summary; the complete output is in `build\<preset>\logs\`. Further switches:
   `-BuildDir <dir>`, `-Target <target>`, `-Label unit|properties|golden|ref|install|stress`,
   `-Filter <regex>`, `-Clean`, `-CMakeArgs '-DBITE_OPENMP=OFF -DBITE_BLAS=NONE'`.
3. `cmake --install` copies the headers, `bite.lib` and the CMake package to the prefix.

Without `build.ps1`, open an "x64 Native Tools Command Prompt for VS" and run
`cmake --preset win-clang-release`, `cmake --build build/win-clang-release`,
`ctest --test-dir build/win-clang-release`.

### Linux (GCC or clang)

With the system compiler and OpenMP runtime, no BLAS (this is what the preset selects):

```bash
cmake --preset linux-gcc-release            # or linux-clang-release (clang++ on PATH)
cmake --build build/linux-gcc-release -j 8
ctest --test-dir build/linux-gcc-release -j 8
cmake --install build/linux-gcc-release --prefix $HOME/opt/bite
```

With Intel OpenMP and static MKL, as on Windows: create a conda environment with the packages of
`environment.yaml` (`mkl-devel`, `mkl-static`, `intel-openmp`, `ninja`) and point BITE at it:

```bash
micromamba create -p $HOME/envs/bite -f environment.yaml
cmake --preset linux-clang-release -DBITE_OPENMP=IOMP -DBITE_BLAS=MKL -DBITE_ENV_PREFIX=$HOME/envs/bite
```

That configuration was tested with conda-forge's clang 22. On Linux, `cmake -P cmake/Bootstrap.cmake` can
create the project's `.mambaenv/env` (then `BITE_ENV_PREFIX` is optional). Bootstrap completed in a clean
Ubuntu WSL checkout, using the system compiler separately.
GCC 11 vectorises only at `-O3`, which BITE adds itself for GCC release builds.

For OpenBLAS, install an LP64 OpenBLAS development package and LAPACKE headers. Install the separate
LAPACKE library if your OpenBLAS distribution ships it separately. Configure with
`cmake --preset linux-gcc-release -DBITE_BLAS=OPENBLAS`. OpenBLAS uses the process's thread settings.

### macOS (Apple clang, Accelerate)

```bash
brew install cmake ninja
cmake --preset macos-clang-release
cmake --build build/macos-clang-release -j 4
ctest --test-dir build/macos-clang-release
```

The preset builds without OpenMP (drivers run serially). For threads install `libomp` and add
`-DBITE_OPENMP=SYSTEM -DOpenMP_ROOT=$(brew --prefix libomp)` to the configure line; programs that use the
installed BITE then need `-DOpenMP_ROOT` as well.

Building the tests needs Xcode 26 or newer (Apple clang 21): they read reference tables with floating-point
`std::from_chars`, which the libc++ of Xcode 16.4 (Apple clang 17) does not provide.

The macOS preset uses Apple's compiler and Accelerate. The steps above need no
micromamba environment. `cmake -P cmake/Bootstrap.cmake` prepares the Intel MKL environment
used by the Windows and Linux MKL builds and has been verified on those systems.

### Build options

| option | values (default) | |
|---|---|---|
| `BITE_OPENMP` | `OFF` `SYSTEM` `LLVM` `IOMP` (Windows `IOMP`, Linux `SYSTEM`, macOS `OFF`; as a subproject `IOMP` if the parent's MKL found libiomp5) | OpenMP runtime of the drivers: `SYSTEM` is the compiler's own, `IOMP` Intel's |
| `BITE_BLAS` | `NONE` `MKL` `ACCELERATE` `OPENBLAS` (Windows `MKL`, Linux `NONE`, macOS `ACCELERATE`; as a subproject `MKL` if the parent found MKL) | linear algebra of the density fitter; MKL is linked statically |
| `BITE_ARCH` | `portable` `x86-64-v2` `x86-64-v3` `x86-64-v4` `native` (`portable` everywhere) | `portable`: no `-march`, BITE uses the flags of your build or parent project. `x86-64-v3` (opt-in, faster standalone) needs AVX2 + FMA; a library compiled with AVX2/FMA/AVX-512 from any source (this option, a parent's `-mavx2`, `-march=native`) checks the CPU when it is loaded (before `main`) and aborts with one clear message instead of SIGILL later |
| `BITE_AVX2` | `OFF` | The obvious switch for AVX2 speed: default is the portable build; **pass `-DBITE_AVX2=ON` for AVX2 + FMA (recommended for DUSK builds on modern x86)**; with clang the portable build already selects AVX2 kernels at run time (`BITE_AVX2_DISPATCH`). `ON` builds the same code as `-DBITE_ARCH=x86-64-v3` (which keeps working): `BITE_ARCH` unset or `portable` becomes `x86-64-v3`, `x86-64-v3` / `v4` / `native` are kept, `x86-64` / `x86-64-v2` is an error. Only when `ON`, configure checks that the compiler accepts the flags and that the build machine has AVX2 + FMA (cpuid + xgetbv); a build machine without them gets a warning (cross-compiling for another machine is fine), the library aborts at load on a CPU without AVX2. x86 only |
| `BITE_AVX2_STRICT` | `OFF` | With `BITE_AVX2=ON`: a build machine without AVX2 + FMA is a configure error instead of a warning |
| `BITE_AVX512_DISPATCH` | `ON` | x86-64: AVX-512 copy of the `StoredJK` contraction kernels, chosen at run time (same results) |
| `BITE_AVX2_DISPATCH` | `ON` | x86-64, clang, `portable`: AVX2 + FMA copies of the hot integral, ECP, point-potential and `StoredJK` kernels (and of the built-in linear algebra without BLAS), chosen at run time, so a portable build runs them at x86-64-v3 speed (and with its bits) where the CPU has AVX2 + FMA; `BITE_ISA=baseline` (or `sse2`) forces the SSE2 kernels |
| `BITE_BUILD_SHARED` | `OFF` | shared library (`bite.dll`, `libbite.so`) |
| `BITE_BUILD_TESTS` | `ON` (`OFF` as a subproject) | test suite |
| `BITE_WITH_LIBCINT_REF` | `ON` on Windows, `OFF` elsewhere and as a subproject | comparison tests against libcint (test only) |
| `LIBCINT_SOURCE_DIR` | a libcint checkout; if none is found, libcint 6.1.3 is downloaded | |
| `BITE_BUILD_BENCH` | `OFF` | benchmarks against libcint |
| `BITE_BUILD_FUZZ` | `OFF` | libFuzzer harness of the C API (clang only, [docs/robustness.md](docs/robustness.md#6-tests-and-fuzzing)) |
| `BITE_ENV_PREFIX` | `.mambaenv/env` (empty as a subproject) | where MKL and Intel OpenMP are found |

Details and what each choice means for your program: [docs/guide.md](docs/guide.md#1-building-and-configuration).
`bite::build_info()` tells a running program how its BITE was built, e.g. `openmp=IOMP blas=MKL arch=x86-64-v3`.

### Tests

`ctest` runs unit tests, property tests (identities, symmetries, finite differences), golden values,
comparisons with libcint (`BITE_WITH_LIBCINT_REF=ON`), a short differential stress run, the code examples of the
documentation, and `install.consumer`, which installs the build tree and builds and runs the examples against it; a release build takes a few minutes
with 16 threads. What is tested and how: [docs/verification.md](docs/verification.md).

## Using BITE in your project

**An installed BITE**, found with `find_package` (pass `-DCMAKE_PREFIX_PATH=<install prefix>`):

```cmake
find_package(bite CONFIG REQUIRED)
add_executable(app main.cpp)
target_link_libraries(app PRIVATE bite::bite)   # brings C++20, OpenMP and MKL along
if(bite_OPENMP_RUNTIME AND EXISTS "${bite_OPENMP_RUNTIME}")   # Windows + Intel OpenMP: libiomp5md.dll
  add_custom_command(TARGET app POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${bite_OPENMP_RUNTIME}" "$<TARGET_FILE_DIR:app>")
endif()
```

Use the same compiler family as the BITE build. A C program links through the C++ linker: list `CXX` next to
`C` in `project()`.

**As a subproject** (git submodule, no installation):

```cmake
find_package(MKL CONFIG REQUIRED)       # only with BITE_BLAS=MKL: static, lp64, intel_thread; BITE reuses it
add_subdirectory(bite EXCLUDE_FROM_ALL)
target_link_libraries(app PRIVATE bite::bite)
get_target_property(_omp_dll bite::bite BITE_OPENMP_RUNTIME_DLL)   # Windows + Intel OpenMP, else empty
```

As a subproject only the library is built, with the parent's MSVC runtime setting, and the program ends up
with one MKL and one OpenMP runtime. Tested on Windows and Linux, not on macOS. More:
[docs/guide.md, section 2](docs/guide.md#2-using-bite-from-your-project).

**From C, Fortran or Python:** the C ABI in `bite/bite.h` (status codes, `bite_last_error()`, caller-owned
buffers; [guide section 2.1](docs/guide.md#21-the-c-api-in-one-page)). Fortran binds it with `iso_c_binding`,
Python with `ctypes` against the shared library (examples below).

## A first program

Water in def2-SVP, spherical functions, geometry in bohr:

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

The same in C:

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

Basis sets are read from Gaussian94 files as the [Basis Set Exchange](https://www.basissetexchange.org)
writes them. A few common sets are in `data/basis/` (def2, cc-pVnZ, their fitting sets); they are not
installed with the library, so point your program at that folder or at your own files.

## Examples

Each folder in [`examples/`](examples/README.md) is a small stand-alone CMake project that uses an installed
BITE. The examples README says how to build and run them and what they print.

| example | language | shows |
|---|---|---|
| `cpp_overlap` | C++ | basis from a file, overlap and kinetic matrices |
| `df_fit` | C++ | density fitting with and without charge conservation, RI-J against exact J |
| `gradient` | C++ | analytic gradient checked against finite differences |
| `c_api` | C | the C ABI: basis from a file, overlap and kinetic, error handling |
| `c_df` | C | density fitting and J/K through the C ABI |
| `fortran_overlap` | Fortran | `iso_c_binding` interface to the C ABI |
| `python_ctypes` | Python | `ctypes` against the shared library |

## Performance

Against libcint 6.1.3 (with `CINTOpt`, spherical) on a Xeon Platinum 8160 node, clang 22, AVX2, measured on 2026-12-01/02 with
commit 78931c4. Ratio = BITE time / libcint time, geometric mean of 10 to 19 rounds with its 95 % interval; below 1
means BITE is faster. Other jobs ran on the node.

| 1 thread | ratio | 8 threads | ratio |
|---|---|---|---|
| overlap, benzene def2-TZVP | 0.663 (0.658–0.669) | (ab\|P) benzene def2-TZVP, dense | 0.429 (0.423–0.435) |
| kinetic, the same | 0.409 (0.406–0.412) | (ab\|P) decane def2-SVP, packed | 0.321 (0.317–0.326) |
| nuclear attraction, the same | 0.109 (0.108–0.110) | (ab\|cd) benzene def2-SVP, dense | 0.427 (0.424–0.431) |
| (P\|Q) benzene, jkfit | 0.855 (0.845–0.865) | `contract_3c_density`, decane | 0.169 (0.167–0.171) |
| (ab\|P) benzene def2-TZVP | 0.475 (0.470–0.480) | `contract_3c_coefficients`, decane | 0.176 (0.175–0.178) |
| (ab\|cd) water cc-pVTZ | 0.412 (0.408–0.416) | `build_jk`, benzene def2-SVP | 0.675 (0.665–0.686) |
| (ab\|cd) benzene def2-SVP | 0.529 (0.524–0.534) | `build_jk`, decane def2-SVP | 0.730 (0.721–0.740) |

`build_jk` and the contracted drivers are compared with a loop over libcint's integrals. Slower than libcint were single
three-centre blocks of uncontracted shells computed one at a time, (dd|f) 1.43 and (ff|g) 1.08, and their first derivatives
(up to 1.97), and (P|Q) of decane at 32 threads (1.20). Much has been made faster since; those comparisons are between BITE
versions, not with libcint. Method, all classes and all later measurements: [docs/benchmarks.md](docs/benchmarks.md).

## Documentation

For users:
- [docs/guide.md](docs/guide.md): building, basis sets, the three levels of the API (tensors, shell blocks,
  density-contracted), operators, screening, threading, derivatives, the further integral classes, errors,
  memory, accuracy, how it works.
- [docs/conventions.md](docs/conventions.md): the exact definitions: basis functions, ordering, normalisation,
  signs, tensor layouts.
- [docs/pitfalls.md](docs/pitfalls.md): mistakes that give wrong numbers without an error. Read it before
  comparing with another program.
- [docs/migrating_from_libcint.md](docs/migrating_from_libcint.md): `atm/bas/env` and function-by-function mapping.
- [docs/robustness.md](docs/robustness.md): what happens with bad input: errors, NaN, undefined cases.
- [docs/breaking-changes.md](docs/breaking-changes.md): every interface change, newest first. There is no
  backward compatibility between versions yet: read it before updating.
- [examples/README.md](examples/README.md): the example programs.

Background:
- [docs/implementation.md](docs/implementation.md): how the library works inside, with formulas and code.
- [docs/verification.md](docs/verification.md): the test suite and the differential stress tester.
- [docs/libcint_accuracy_notes.md](docs/libcint_accuracy_notes.md): where libcint loses digits and BITE does not.
- [docs/benchmarks.md](docs/benchmarks.md), [docs/literature.md](docs/literature.md).

For developers of BITE:
- [docs/STATUS.md](docs/STATUS.md): current state, open items, tests, rules for changes, where things are.
- [docs/optimization-backlog.md](docs/optimization-backlog.md): code without a speed pass, and what was tried.
- `docs/history/`, `docs/bench-*.md`: dated records, not updated.

## Licence

BITE is licensed under the [BSD 2-Clause License](LICENSE). The vendored
[doctest header](third_party/doctest/LICENSE.txt) uses the MIT License. See the [basis data notes](data/basis/README.md)
for provenance and citation guidance.
