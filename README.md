# BITE – Basis-function Integral Engine

BITE is a C++20 library for molecular integrals over Gaussian basis functions. It is written for
quantum-chemistry and quantum-crystallography programs: SCF, density fitting, gradients, wavefunction
fitting. It has a C++ API (`#include <bite/bite.hpp>`) and a C ABI (`#include <bite/bite.h>`) for C, Fortran
and Python. Programs that call libcint today can switch function by function
([docs/migrating_from_libcint.md](docs/migrating_from_libcint.md)).

```cpp
#include <bite/bite.hpp>
const bite::Basis basis = bite::make_basis(atoms, bite::load_gaussian94("def2-svp.gbs"), bite::Angular::Spherical);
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
| one-electron | `overlap`, `kinetic`, `nuclear` (any list of point charges), `multipole` (order 0–4, any origin) |
| two-electron | `coulomb_2c` `(P\|Q)`, `coulomb_3c` `(ab\|P)`, `coulomb_4c` `(ab\|cd)`, three-centre overlap `overlap_3c`, direct AO-to-MO `mo_eri` (C++); packed and shell-pair-list forms of the three-index tensors |
| range separation | `erf(ωr)/r` and `erfc(ωr)/r` for every Coulomb class (`ExecOptions::omega`) |
| density-contracted (tensor never stored) | `contract_3c_density`, `contract_3c_coefficients`, `DensityFitter` (Coulomb or overlap metric, exact charge conservation), `coulomb_matrix_ri` (RI-J), `b_tensor_packed` / `b_tensor_pairs` (B = X (ab\|P)), integral-direct `build_jk`, stored-integral `StoredJK` |
| first derivatives | all classes above as tensors (`*_deriv`) and as density-contracted gradients (`overlap_gradient`, `kinetic_gradient`, `nuclear_gradient`, `coulomb_2c/3c/4c_gradient`) |
| grid and other integrals | semi-local ECPs and their gradient (`ecp`, `ecp_gradient`), basis functions and their derivatives on grid points (`ao_values`, `ao_shell_radii`), shell-pair bounds on grid blocks (`AOShellPairBounds`, C++), point potentials for COSX (`point_potential`, `contract_point_potential`), the X2C-1e integral `pnucp` |
| Fourier overlap (C++) | `fourier_overlap` at a batch of wave vectors, with density contraction and its adjoint for structure factors |
| your own loops | `Engine` / `DerivEngine`: one shell block at a time, one engine per thread |

Not included: second derivatives, spinor or magnetic-field integrals, F12 / Yukawa kernels, or periodic
integrals.

## Platforms

| platform | compiler, OpenMP, BLAS | tests |
|---|---|---|
| Windows 11 x64 | clang-cl 22 (MSVC STL), Intel OpenMP, static MKL | full suite, 80/80 static and 81/81 shared in the PR review |
| Windows 11 x64 | the same with OpenMP off and no BLAS; shared library | full suite |
| Windows 11 x64 | AddressSanitizer; UndefinedBehaviorSanitizer | all but the installation test; unit, property and golden tests |
| Windows 11 x64 | MSVC 19.51, portable scalar Release, OpenMP off, no BLAS | exploratory run, 24/24 unit tests |
| Linux x86-64 (Xeon cluster node) | GCC 11.5, libgomp, no BLAS (preset `linux-gcc-release`) | full suite, 80/80 in the PR review |
| Linux x86-64 | clang 22 (conda-forge, libstdc++ 15), Intel OpenMP, static MKL | full suite, 80/80 in the PR review |
| Linux x86-64 (Ubuntu WSL) | GCC 13.3, libgomp, OpenBLAS, shared library | full suite including the Fortran install example and Python ctypes |
| Linux x86-64 (Ubuntu WSL) | GCC 13.3, shared BITE in an OpenBLAS parent project | 81/81 tests, including the parent smoke test, installed Fortran and Python ctypes examples, and libcint references. The overlap benchmark also passed. |
| Linux x86-64 (Ubuntu WSL) | Clang 18.1.3, LLVM OpenMP, no BLAS (preset `linux-clang-release`) | 52/52, including the installation tests and overlap example |
| Linux x86-64 (Ubuntu WSL) | Clang 18.1.3, Intel OpenMP, static MKL from `Bootstrap.cmake` | 52/52, including the installed Fortran example (Clang builds now skip it, see `install.consumer` in the guide) |
| Linux ARM64 (QEMU user mode) | GCC 13.3, two-lane NEON, OpenMP off, no BLAS | 11/11 targeted tests, including the PySCF ECP golden case |
| Windows ARM64 | clang-cl 22.1.3, OpenMP off, no BLAS | static library cross-built from x64. Executable verification needs the ARM64 MSVC runtime libraries and an ARM64 Windows host. |
| macOS 27, Apple M2 (arm64) | Apple clang 21, Accelerate, OpenMP off (preset `macos-clang-release`) | full suite, 80/80 in the PR review |
| macOS, Apple M2 | Apple clang 21, Accelerate, Homebrew `libomp` | full suite, 80/80 in the PR review |

Homebrew GCC, macOS shared builds and Windows ARM64 execution still need verification.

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
| `BITE_ARCH` | `portable` `x86-64-v3` `native` (`x86-64-v3` on x86-64) | `x86-64-v3` needs AVX2 + FMA |
| `BITE_AVX512_DISPATCH` | `ON` | x86-64: AVX-512 copy of the `StoredJK` contraction kernels, chosen at run time (same results) |
| `BITE_BUILD_SHARED` | `OFF` | shared library (`bite.dll`, `libbite.so`) |
| `BITE_BUILD_TESTS` | `ON` (`OFF` as a subproject) | test suite |
| `BITE_WITH_LIBCINT_REF` | `ON` on Windows, `OFF` elsewhere and as a subproject | comparison tests against libcint (test only) |
| `LIBCINT_SOURCE_DIR` | a libcint checkout; if none is found, libcint 6.1.3 is downloaded | |
| `BITE_BUILD_BENCH` | `OFF` | benchmarks against libcint |
| `BITE_ENV_PREFIX` | `.mambaenv/env` (empty as a subproject) | where MKL and Intel OpenMP are found |

Details and what each choice means for your program: [docs/guide.md](docs/guide.md#1-building-and-configuration).
`bite::build_info()` tells a running program how its BITE was built, e.g. `openmp=IOMP blas=MKL arch=x86-64-v3`.

### Tests

`ctest` runs unit tests, property tests (identities, symmetries, finite differences), golden values,
comparisons with libcint (`BITE_WITH_LIBCINT_REF=ON`), a short differential stress run, and `install.consumer`,
which installs the build tree and builds and runs the examples against it; a release build takes a few minutes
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

Against libcint 6.1.3 (with `CINTOpt`, spherical) on an Intel i9-13900, clang-cl 22, AVX2. Ratio = BITE time /
libcint time; below 1 means BITE is faster.

| single thread | ratio | 8 threads (drivers) | ratio |
|---|---:|---|---:|
| overlap / kinetic / nuclear (benzene TZVP) | 0.68 / 0.43 / 0.13 | (ab\|P) benzene TZVP, decane SVP | 0.45 / 0.37 |
| (P\|Q) | 0.83–0.87 | (ab\|cd) benzene SVP, dense | 0.47 |
| (ab\|P), <abP> | 0.43–0.62 | γ / J(c) via J-engine, decane | 0.16 / 0.17 (vs libcint loop) |
| (ab\|cd) water TZVP, benzene SVP | 0.43, 0.56 | `build_jk` benzene SVP, decane | 0.73, 0.82 |

Slower than libcint: small (dd|f) blocks with one primitive (1.37) and one-off first-derivative (ff|g) blocks
(1.97). Method, all classes and caveats: [docs/benchmarks.md](docs/benchmarks.md).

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
- [docs/breaking-changes.md](docs/breaking-changes.md): every interface change, newest first. There is no
  backward compatibility between versions yet: read it before updating.
- [examples/README.md](examples/README.md): the example programs.

Background:
- [docs/implementation.md](docs/implementation.md): how the library works inside, with formulas and code.
- [docs/verification.md](docs/verification.md): the test suite and the differential stress tester.
- [docs/libcint_accuracy_notes.md](docs/libcint_accuracy_notes.md): where libcint loses digits and BITE does not.
- [docs/benchmarks.md](docs/benchmarks.md), [docs/literature.md](docs/literature.md).

Development records (state of the work, measurements, open items): `docs/STATUS.md`,
`docs/optimization-backlog.md`, `docs/bench-*.md`, `HANDOVER.md`, `REPORT.md`.

## Licence

BITE is licensed under the [BSD 2-Clause License](LICENSE). The vendored
[doctest header](third_party/doctest/LICENSE.txt) uses the MIT License. See the [basis data notes](data/basis/README.md)
for provenance and citation guidance.
