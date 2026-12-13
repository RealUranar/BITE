# bite user guide

Contents: [1 Building](#1-building-and-configuration) - [2 Using it](#2-using-bite-from-your-project) -
[3 Basis sets](#3-defining-a-basis) - [4 Computing integrals](#4-computing-integrals-three-levels) -
[5 Operators](#5-operators-and-parameters) - [6 Screening](#6-screening) - [7 Threading](#7-threading) -
[8 Derivatives](#8-derivatives) - [9 Packed / pair outputs](#9-packed-and-pair-list-outputs) -
[10 Error handling](#10-error-handling) - [11 Memory](#11-memory-and-practical-limits) - [12 Accuracy](#12-accuracy) -
[13 How it works](#13-how-it-works) - [14 Further classes](#14-further-integral-classes-c-only)

The exact definitions (basis functions, orderings, signs, layouts) are in [conventions.md](conventions.md);
coming from libcint: [migrating_from_libcint.md](migrating_from_libcint.md). Everything below was run;
the C++ snippets are lines of programs that were compiled with the toolchain of section 1 (the
complete programs are `examples/*`), printed numbers are from those runs (water, def2-SVP, spherical,
geometry of the examples: O (0, 0, 0.1173), H (0, +-0.7572, -0.4692) angstrom).

## 1. Building and configuration

Requirements: CMake >= 3.25, Ninja, a C++20 compiler. The step-by-step commands for Windows (clang-cl,
toolchain from `cmake -P cmake/Bootstrap.cmake`, `tools\build.ps1`), Linux (GCC or clang) and macOS (Apple
clang) are in the [README](../README.md#building), together with the platforms the test suite has passed on.
In short:

    cmake --preset <preset>                       # win-clang-release, linux-gcc-release, linux-clang-release, macos-clang-release
    cmake --build build/<preset>
    ctest --test-dir build/<preset>
    cmake --install build/<preset> --prefix <prefix>   # headers, the library, the CMake package

(on Windows from a Visual Studio x64 developer prompt, or all in one with `tools\build.ps1 -Preset <preset> -Test`).
The library is built **static** by default (`bite::bite`); `-DBITE_BUILD_SHARED=ON` (or `BUILD_SHARED_LIBS=ON`)
builds `bite.dll`/`libbite.so` instead (section 1.1). Tests and verification: [verification.md](verification.md).

| option (cache variable) | values, default | what it implies for you |
|---|---|---|
| `BITE_OPENMP` | `OFF` / `SYSTEM` / `LLVM` / `IOMP`; default `IOMP` on Windows, `SYSTEM` on Linux, `OFF` on macOS; as a subproject `IOMP` when the parent's MKL package found libiomp5 (`MKL_THREADING=intel_thread`) | `SYSTEM`: the compiler's own runtime (`find_package(OpenMP)`; libgomp with GCC, Homebrew `libomp` on macOS with `-DOpenMP_ROOT`). `IOMP`: Intel OpenMP (`libiomp5md`). On Windows consumers need `libiomp5md.dll` next to the executable or on `PATH`; the installed package exports its location as `bite_OPENMP_RUNTIME` (examples copy it after the build). `LLVM`: LLVM `libomp` (with MKL this forces *sequential* MKL, a warning is printed). `OFF`: drivers run serially, `nthreads` is ignored. A process must contain only one OpenMP runtime; do not mix `libiomp5md` and `libomp`/`vcomp` in one program. |
| `BITE_BLAS` | `NONE` / `MKL` / `ACCELERATE` / `OPENBLAS`; default `MKL` on Windows, `ACCELERATE` on macOS, else `NONE`; as a subproject `MKL` when the parent has a `MKL::MKL` target | Selects the backend for Cholesky, eigen-decomposition and matrix products. `MKL` links statically, and its CMake package must be available to consumers. `OPENBLAS` needs LP64 CBLAS and LAPACKE. `NONE` uses BITE's built-in routines. |
| `BITE_ARCH` | `portable` / `x86-64-v3` / `native`; default `x86-64-v3` on x86-64, else `portable` | `x86-64-v3` needs AVX2 + FMA (Haswell/Zen or newer): the binary will not run on older CPUs. `portable`: no `-march`. `native`: this machine only. No `-ffast-math`, and `-ffp-contract=off` everywhere. |
| `BITE_AVX512_DISPATCH` | `ON` | x86-64 with clang or GCC: kernels that gain from AVX-512 (`StoredJK::contract`) also get an AVX-512 copy (x86-64-v4, 256-bit vectors), chosen at run time when the CPU has AVX-512 F/CD/BW/DQ/VL; same results bit for bit. No effect when `BITE_ARCH=native` already targets AVX-512, on other CPUs and with MSVC. `OFF`: no AVX-512 code in the library. |
| `BITE_BUILD_SHARED` | `OFF` (`BUILD_SHARED_LIBS` if set) | shared library, see section 1.1. |
| `BITE_BUILD_TESTS` | `ON` (`OFF` as a subproject) | unit, property, golden and (if available) libcint-reference tests, plus the `install.consumer` test that installs the tree and builds + runs the C and C++ examples (and the Fortran one, when the C++ compiler is GCC or Intel and CMake finds a Fortran compiler; it links with the C++ compiler, so the two must share a toolchain) against it. |
| `BITE_BUILD_BENCH` | `OFF` | `bite_bench` (compares against libcint); run it with `tools\run_bench.ps1`, results in [benchmarks.md](benchmarks.md). |
| `BITE_WITH_LIBCINT_REF` / `LIBCINT_SOURCE_DIR` | `ON` on Windows, `OFF` elsewhere and as a subproject; `LIBCINT_SOURCE_DIR`: a libcint checkout | builds libcint **for the tests and benchmarks only** (`cint_ref`, the `ref.*` tests); the library never links or calls libcint. Without a checkout the configure step downloads the libcint version the tests were written against (github.com/RealUranar/libcint at a fixed commit: libcint 6.1.3 with a header that compiles with clang-cl; needs git and network). Set `OFF` to skip the reference tests. |
| `BITE_ENV_PREFIX` | `<source>/.mambaenv/env`; empty as a subproject | prefix of MKL / Intel OpenMP. Empty: both are taken from the parent project (section 2). |

`bite::build_info()` (C: `bite_build_info()`) reports the configuration of the library you are linked
against, e.g. `openmp=IOMP blas=MKL arch=x86-64-v3`; `bite::version_string()` is `major.minor.patch`.

### 1.1 Shared library

    tools\build.ps1 -Preset win-clang-release -BuildDir build\shared -CMakeArgs "-DBITE_BUILD_SHARED=ON" -Test

The C ABI is marked `BITE_API` (`bite.h`; `BITE_BUILDING_SHARED` while building, `BITE_SHARED` for
consumers: both set by CMake and by the exported `bite::bite` target). The **C++ API is exported too**
(Windows: `WINDOWS_EXPORT_ALL_SYMBOLS`; elsewhere default visibility). `cmake --install` puts `bite.dll`
in `<prefix>/bin` and the import library in `lib`; `find_package(bite)` works as for a static build
(`bite_SHARED` is `ON`). On Windows the consumer needs `<prefix>/bin` (and `libiomp5md.dll`) on `PATH` or
next to the executable. The shared build adds the ctest entry `examples.python_ctypes`, which runs
`examples/python_ctypes/bite_water.py` against the built DLL (needs Python 3, no numpy). The DLL is large
because MKL is linked statically.

## 2. Using bite from your project

CMake (the package config transports compile flags, the OpenMP runtime and MKL):

    find_package(bite CONFIG REQUIRED)                 # -DCMAKE_PREFIX_PATH=<install prefix>
    add_executable(app main.cpp)
    target_link_libraries(app PRIVATE bite::bite)
    if(bite_OPENMP_RUNTIME AND EXISTS "${bite_OPENMP_RUNTIME}")      # Windows + Intel OpenMP
      add_custom_command(TARGET app POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${bite_OPENMP_RUNTIME}" "$<TARGET_FILE_DIR:app>")
    endif()

Use the same compiler family (and CRT setting) as the installed library. Pure C programs link through
a C++ linker: enable `CXX` next to `C` in `project()` (`examples/c_api/CMakeLists.txt`).

As a subproject (git submodule), without an installation:

    find_package(MKL CONFIG REQUIRED)                  # static, lp64, intel_thread: yours, bite reuses the target
    add_subdirectory(bite EXCLUDE_FROM_ALL)
    target_link_libraries(app PRIVATE bite::bite)
    get_target_property(_omp_dll bite::bite BITE_OPENMP_RUNTIME_DLL)   # Windows + Intel OpenMP, else empty

Then only the library is built (tests, benchmarks and the libcint reference are off), with the parent's
`CMAKE_MSVC_RUNTIME_LIBRARY`, and `BITE_ENV_PREFIX` is empty: bite links the `MKL::MKL` the parent found (it
must be lp64) and the `libiomp5md` that MKL package found, so the program holds one MKL and one OpenMP
runtime. With a `MKL::MKL` of the parent these are also the defaults (`BITE_BLAS=MKL`, and `BITE_OPENMP=IOMP` with
`intel_thread`), on Linux too; nothing has to be forced. Without a `MKL::MKL` of the parent, set `BITE_ENV_PREFIX`, or choose `BITE_BLAS` / `BITE_OPENMP`
yourself. Checked on Windows with clang-cl and the static CRT (`MultiThreaded`), both ways, and on Linux with
GCC and the system OpenMP; not checked as a subproject on macOS. bite's warning flags stay on its own targets; what a consumer
inherits is C++20, the include directories and the OpenMP compile flag.

* **C++:** `#include <bite/bite.hpp>` (namespace `bite`).
* **C:** `#include <bite/bite.h>`; see section 2.1.
* **Fortran:** `iso_c_binding` interfaces to the C ABI, see `examples/fortran_overlap/main.f90`
  (built and run by `install.consumer` with GCC or Intel C++ when CMake finds a Fortran compiler). Arrays are row-major: a Fortran array
  `T(nk,nj,ni)` receives the C tensor `[i][j][k]`.
* **Python:** `ctypes` against a shared build (section 1.1), `examples/python_ctypes/bite_water.py`
  (run by ctest in the shared configuration).

### 2.1 The C API in one page

* **Status and errors.** Every function that can fail returns an `int` (`BITE_OK` = 0); the message is
  `bite_last_error()` (one thread-local channel for everything). Handles are opaque; `*_create` sets `*out`
  to NULL on failure and `*_destroy(NULL)` is fine.
* **One calling form.** Each whole-tensor driver exists once:
  `bite_<name>(handles, parameters, input arrays, double* out, int64_t nout, const bite_exec_options* opts)`.
  `opts = NULL` means the defaults (all threads, `omega = 0`, rigorous screening, threshold 1e-14); to change
  something call `bite_exec_options_init(&o)` and set `o.nthreads`, `o.omega`, `o.screening`, `o.threshold`,
  `o.buffer_bytes` (= `ExecOptions::buffer_bytes`: cap on the accumulation buffers of `bite_build_jk` and on the
  derivative pair views of `bite_coulomb_4c_hessian`, default 4 GiB, must be >= 0). Always initialise with `bite_exec_options_init`, never field by field. The same holds for the derivative, gradient, contracted and fitter functions (`bite_fit_options_init`).
  Shell-block engine functions have no options and take a plain `omega` where they have one.
* **Lengths.** Outputs carry their capacity in doubles (`nout`, `nJ`, `nc`, ...): too small gives
  `BITE_ERR_BUFFER_TOO_SMALL`, nothing is written, and `out = NULL, nout = 0` is a size query. Inputs whose
  size is a product or sum carry their exact length (`nD`, `nc`, `nexponents`, ...): a mismatch gives
  `BITE_ERR_INVALID_ARGUMENT`. Arrays indexed by an entity count (`nshell`, `natom`, `ncharge`, `npair`) have
  exactly that many entries. Size helpers: `bite_basis_nbf`, `bite_pair_blocks_size`, `bite_fitter_naux`,
  `bite_multipole_ncomp`, `*_significant_pairs` with `pairs = NULL`.
* **Types.** Counts, sizes, indices (shells, functions, atoms, pairs) and `ndens`/`nvec` are `int64_t`; `int`
  only for status, `l`, `order`, per-shell `nprim`/`ncontr`, atomic numbers, thread counts and flags/enums.
* **Handles.** Using a handle after its `*_destroy` is undefined behaviour (the library cannot detect it);
  `*_destroy(NULL)` returns 0. Immutable handles (basis, fitter, ECP set and centres, stored J/K, point-potential
  plan) may be used by several threads at once; engines are one per thread.
* **Reusable objects.** `bite_fitter_*` (`DensityFitter`), `bite_stored_jk_*` (`StoredJK`) and
  `bite_point_potential_plan_*` (`PointPotentialPlan`, section 14): create once, call many times, destroy.
  The plan has `create(&plan, basis, opts)` (only `opts->nthreads` is used), `evaluate` (as
  `bite_point_potential`), `contract` (as `bite_contract_point_potential`), `nbf`, `memory_bytes` and `destroy`;
  it copies the basis, takes `omega` and screening per call and gives the same bits as the calls with the basis.
  `bite_point_potential_plan_create_with_budget(&plan, basis, budget_bytes, opts)` caps the bytes of the pair
  data (see section 14); `create` keeps all of them. There is no gradient data (no C entry for
  `contract_point_potential_gradient`).
* **Derivative-engine screening.** `bite_coulomb_3c_deriv_bounds(orb, pairs, npair, aux, pair_q, pair_qd,
  pair_capacity, aux_q, aux_qd, aux_capacity, opts)` returns the factors of `coulomb_3c_deriv_bounds` (section 8)
  for a caller's own `bite_deriv_engine_coulomb_3c` loop: bound(k, P) = max(`pair_qd[k] aux_q[P]`,
  `pair_q[k] aux_qd[P]`). Pairs may be listed in either index order. `pair_q`/`pair_qd` need at least `npair`
  entries (capacity `pair_capacity`), `aux_q`/`aux_qd` at least `nshell(aux)` (capacity `aux_capacity`); a smaller
  capacity gives `BITE_ERR_BUFFER_TOO_SMALL`, and `NULL, 0` is a size query.

## 3. Defining a basis

A `Basis` is immutable and may be shared by any number of threads. It holds shells in the order you give
them; `Basis::nbf()`, `nshell()`, `offset(i)`, `shell(i)` (a `ShellView` for the engines) describe it.
`Angular` (cartesian or real spherical) and `Normalization` are properties of the whole basis.
Everything is defined in [conventions.md](conventions.md#2-basis-functions); the rules you need
daily: lengths in bohr, user coefficients of *normalised primitives* with the default `Unit`, spherical
p shells ordered (y, z, x), contraction index slowest.

**From arrays** (also general contractions: `ncontr` functions sharing the primitives):

```cpp
    bite::Shell p;  // p shell, 2 primitives, 2 contracted functions
    p.l = 1;
    p.center = {0.0, 0.0, 0.0};
    p.exponents = {1.2, 0.3};
    p.coefficients = {0.6, 0.5,   // contracted function 0: coefficients[0*nprim + p]
                      0.2, 0.9};  // contracted function 1: coefficients[1*nprim + p]
    p.ncontr = 2;
    // ... a second shell s ...
    const bite::Basis b({p, s}, bite::Angular::Spherical);  // Normalization::Unit
```

With `s` an s shell at z = 1.5 bohr this gives `nshell = 2`, `nbf = 7` (p: 2 x 3, s: 1), `offset(1) = 6`.
Function `k = 1`, component `x` of shell 0 has index `0 + 1*3 + 2 = 5`; its self-overlap is 1 (`Unit`),
its overlap with `x`, `k = 0` is 0.933131384419, with `y`, `k = 0` it is 0 (printed by the snippet).
C: `bite_basis_create(&h, nshell, l, centers, nprim, ncontr, exponents, nexponents, coefficients, ncoefficients,
spherical, normalization)` with flat arrays (`centers[3*i..]`, exponents of shell 0, then shell 1, ...; per shell
`ncontr*nprim` coefficients, contraction-major; the two lengths are checked against the sums) -
`examples/python_ctypes/bite_water.py` shows it.

**From Gaussian94 files** (as downloaded from the Basis Set Exchange, format "gaussian94"):

```cpp
    const bite::BasisSet set = bite::load_gaussian94(path);   // or parse_gaussian94(text)
    const bite::Basis basis = bite::make_basis(water, set, bite::Angular::Spherical);
```

`make_basis(atoms, set, angular, norm)` takes `std::span<const Atom>` (`{Z, {x,y,z}}` in bohr) and places the
element's shells on every atom, atom by atom, setting `Shell::atom` (needed by the gradient helpers). The parser
accepts `!` comments, `****` separators, `D` exponents, scale factors, shell types `S P D F G H I K L M N`
(l = 0..10) and `SP` (split into s and p); an unknown element raises `std::out_of_range`. It always produces
`ncontr = 1` shells: a generally contracted set written with zero-padded blocks (e.g. cc-pVTZ from the BSE)
stays a list of segmented shells and is correct but does not use the general-contraction speed-up; to
get true general contractions build the `Shell`s yourself. Files are looked up where *you* point
them: the bundled sets are **not installed** with the library (the examples take the repository's
`data/basis` directory).

**Bundled sets** (`data/basis/*.gbs`, from the Basis Set Exchange, elements H-Kr unless noted,
see `data/basis/README.md`): `sto-3g`, `def2-svp`, `def2-tzvp`, `cc-pvdz`, `cc-pvtz`, `cc-pvqz`,
`cc-pv6z` (H, C, N, O), and the fitting sets `def2-universal-jkfit`, `def2-svp-rifit`, `def2-tzvp-rifit`,
`cc-pv6z-rifit`. Please cite the original basis-set papers.

**Cartesian or spherical?** Choose what the basis was designed for (def2 and cc-pVnZ: spherical).
A cartesian basis with `Unit` normalises only the axis component `x^l` (mixed components like `xy`
have self-overlap 1/3 for d); a cartesian shell has more functions than a spherical one for `l >= 2`.
Engines and drivers must see one angular type: combining bases of different `Angular` in one call throws
`std::invalid_argument`. Highest angular momentum: `max_angular_momentum = 10` (derivatives: 9).

**Normalisation modes.** `Unit` (default): file coefficients, contracted functions normalised;
`Primitive`: primitives normalised, contraction as given; `Raw`: coefficients used as they are. Use `Raw`
to import coefficients from another program that already contains its normalisation
(`migrating_from_libcint.md`).

## 4. Computing integrals: three levels

### 4.1 Whole tensors (`drivers.hpp`)

```cpp
    const std::vector<double> S = bite::overlap(basis), T = bite::kinetic(basis);  // row-major nbf x nbf
```

Each driver exists in two forms: returning a `std::vector<double>`, or writing into your buffer
(`double* out`, completely overwritten; the size is in the table of [conventions.md](conventions.md#5-tensor-layouts)).
`ExecOptions` selects threads, `omega` and screening. The list: `overlap`, `overlap(bra, ket)`,
`kinetic`, `nuclear(basis, charges)`, `multipole(basis, origin, order)`, `coulomb_2c(aux)` and
`coulomb_2c(bra, ket)`, `coulomb_3c(orb, aux)`, `overlap_3c(orb, aux)`, `coulomb_4c(orb)`, packed and
pair-list three-centre tensors. The C counterparts are `bite_overlap`, `bite_kinetic`, ... (section 2.1):
buffer capacity `nout` in doubles, trailing `bite_exec_options*` (NULL = defaults).

The vector-returning overloads value-initialise their result serially; for very large tensors
use the pointer form with a buffer you allocated and touched once.

### 4.2 Shell blocks with `Engine` (`engine.hpp`)

For your own loops over shells (direct SCF, screening of your own, feeding a GPU, ...). An `Engine`
computes one shell tuple at a time into an internal buffer and returns a span onto it.

**Rules.** (1) An `Engine` is **not thread-safe**: create one per thread (cheap); any number of engines may
read the same `Basis` concurrently. (2) The returned span is valid only until the next computing call
on the same engine (or its destruction); copy what you need. Moving an engine keeps spans valid.
(3) The `ShellView`s must come from a `Basis` whose `Angular` equals the engine's; the view points into
the `Basis` it came from, so the basis must outlive it. (4) Block layouts: `[dim a][dim b]...`,
see conventions section 5; `Engine::dim(s)` is the extent of one index.

```cpp
    std::vector<double> S(n * n, 0.0);
    std::atomic<std::size_t> next{0};
    auto work = [&] {
      bite::Engine eng(orb.angular());  // per-thread engine; the Basis is shared read-only
      for (std::size_t i; (i = next.fetch_add(1)) < orb.nshell();) {
        const bite::ShellView a = orb.shell(i);
        for (std::size_t j = 0; j <= i; ++j) {
          const bite::ShellView b = orb.shell(j);
          const std::span<const double> blk = eng.overlap(a, b);  // [dim a][dim b], valid until the next call
          const int da = eng.dim(a), db = eng.dim(b);
          for (int p = 0; p < da; ++p)
            for (int q = 0; q < db; ++q) {
              S[(a.offset + p) * n + (b.offset + q)] = blk[std::size_t(p) * db + q];
              S[(b.offset + q) * n + (a.offset + p)] = blk[std::size_t(p) * db + q];
            }
        }
      }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < 4; ++t) pool.emplace_back(work);
    for (auto& t : pool) t.join();
```

The result equals the driver's `overlap(orb)` bit for bit (printed difference 0). The same pattern
with `#pragma omp parallel` works, provided each thread constructs its own engine. An engine call
throws `std::invalid_argument` for malformed shells or a wrong angular type. The C functions
(`bite_engine_create`, `bite_engine_overlap(e, basis_a, ia, basis_b, ib, out, nout, &nwritten)`, ...)
copy the block into your buffer and report the needed size in `nwritten` when `nout` is too small.

### 4.3 Density-contracted drivers (`density_fitting.hpp`, `fock.hpp`)

When you only need `gamma_P = sum D_{mu nu} (mu nu|P)`, `J = sum_P c_P (mu nu|P)`, an RI fit or `J`/`K`
matrices, do not build the tensor: these drivers never store it (memory `O(n^2 + naux)` per density). With the
Coulomb metric the three-index contractions run as a J-engine: the density of a shell pair is folded into its
Hermite expansion once, and every auxiliary shell then costs only its Hermite integrals and one contraction
(no `(mu nu|P)` block is formed); 2-3x faster than computing the packed tensor for `gamma` / `J(c)` (timings: benchmarks.md; design: section 13). Layouts and
definitions: conventions sections 4 and 5.

| function | result |
|---|---|
| `contract_3c_density(orb, aux, metric, D)` | `gamma[d][P]` |
| `contract_3c_coefficients(orb, aux, metric, c)` | `J[d][mu][nu] = sum_P c[d][P] T[mu][nu][P]` |
| `DensityFitter(aux, FitOptions)` | factorises `M` once; `fit(orb, D, &results)`, `solve(...)`, `coulomb_matrix(...)` |
| `fit_density(orb, aux, D, opt)` | one-shot fit |
| `coulomb_matrix_ri(orb, aux, D)` | RI-J with the Coulomb-metric fit |
| `build_jk(orb, D, want_j, want_k)` | `J`, `K` from four-centre integrals, integral-direct, 8-fold symmetric |
| `function_integrals(basis)` | `int chi_mu d^3r` |

`FitOptions`: `metric` (`Coulomb`: default; `Overlap`), `exec` (threads, `omega`, screening),
`conserve_charge` (exact `sum_P c_P int chi_P = Tr(D S)`), `solver` (`Auto`: Cholesky, eigen-decomposition
pseudo-inverse if Cholesky fails or the condition estimate exceeds `max_condition = 1e12`; `Cholesky`:
throws `std::runtime_error` if `M` is not numerically positive definite; `Eigen`). `info()` reports the method,
the condition estimate, dropped eigenvectors and the reason. `FitResult` (per density, on request):
`charge_target`, `charge_fit`, `lagrange`, `projection`, `metric_norm`, `residual`, and
`error_norm(exact)` = `exact - 2 projection + metric_norm`, the metric norm of the fit error, where `exact`
is `(rho|rho) = Tr(D J)` from `build_jk`.

The workflow below is `examples/df_fit/main.cpp` (core-Hamiltonian density of water with
5 doubly occupied orbitals; `N = Tr(DS) = 10`; def2-universal-jkfit, `naux = 113`):

```cpp
    const bite::JKResult jk = bite::build_jk(orb, D, /*want_j=*/true, /*want_k=*/false);
    const double rho_rho = dot(D, jk.J);  // (rho|rho) = Tr(D J[D])
    ...
      bite::FitOptions opt;  // metric Coulomb, omega 0, rigorous screening 1e-14
      opt.conserve_charge = conserve;
      const bite::DensityFitter fitter(aux, opt);
      std::vector<bite::FitResult> res;
      const std::vector<double> c = fitter.fit(orb, D, &res);  // c[P], naux values for one density
      const bite::FitResult& r = res[0];
      const double err2 = r.error_norm(rho_rho);  // ||rho - rho_fit||^2 in the Coulomb metric
    ...
    const Mat J_ri2 = bite::coulomb_matrix_ri(orb, aux, D);  // one-shot: plain Coulomb fit
```

Output (`df_fit`):

    electrons Tr(DS) = 10.0000000000          (rho|rho) = 138.3000939219
    [plain]       electrons in fit = 10.0007395326   fit error = 2.064193e-04   relative 1.492547e-06   Cholesky, condition 5.532e+07
    [constrained] electrons in fit = 10.0000000000   fit error = 2.065163e-04   relative 1.493247e-06
    trace(J direct) = 187.0386834381   trace(J RI) = 187.0388535428   max |J RI - J direct| = 9.026324e-05

The plain Coulomb fit does not conserve the electron number (10.00074); `conserve_charge` restores it
exactly at a negligible change of the fit error. The RI error of `J` (9e-5 here) is the property of the
fitting basis, not of the integrals. `examples/c_df` runs the same workflow through the C ABI
(`bite_fitter_create`, `bite_fitter_fit`, `bite_fitter_coulomb_matrix`, `bite_build_jk`) with a
diagonal model density.

## 5. Operators and parameters

All signs and definitions: [conventions.md](conventions.md#4-operators-and-sign-conventions).

```cpp
    const std::vector<bite::PointCharge> charges = {{+1.0, {0.0, 0.0, 3.0}}, {-0.5, {1.0, 0.0, -2.0}}};
    const auto V = bite::nuclear(orb, charges);  // -sum_C q_C <mu|1/|r-R_C||nu>
    const std::array<double, 3> origin = {0.0, 0.0, 0.0};
    const auto dip = bite::multipole(orb, origin, 1);  // [3][mu][nu]: x, y, z
    bite::ExecOptions opt;
    opt.omega = 0.4;
    const auto lr = bite::coulomb_2c(aux, opt);
    opt.omega = -0.4;
    const auto sr = bite::coulomb_2c(aux, opt);
```

* **Nuclear attraction** takes any list of point charges (positive = attractive, negative allowed, any
  positions, e.g. an embedding point-charge field); `charge = +Z` for nuclei. The charge list is processed
  inside the kernel (no loop over charges needed on your side).
* **Multipoles** up to order 4 about an arbitrary origin; the integrals are `<mu|(r-O)^...|nu>` without
  the electron's negative charge. Orders 0-2 are compared with libcint in the test suite, orders 3-4 with
  overlaps of shifted-power shells.
* **Range separation** `omega`: `0` -> `1/r`, `> 0` -> `erf(omega r)/r`, `< 0` -> `erfc(|omega| r)/r`;
  `erf + erfc = 1/r`: for `(P|Q)` of water/def2-universal-jkfit with `omega = +-0.4` the largest deviation of the sum
  from the full integral is 1.4e-14. `omega` is a field of `ExecOptions` (C: `bite_exec_options::omega`; the
  shell-block engine functions take a plain `omega` argument). Accepted range: finite, `|omega| <= 1e100`
  (`bite::max_abs_omega`). Tiny `0 < omega < ~1e-155`: `omega^2` underflows, so the erf integrals lose relative
  accuracy (relative error 1e-12 at 1e-156, 1e-5 at 1e-160) and are exact zeros from about 1e-162 on. Their true
  value is about `2 omega / sqrt(pi)` times the charge products, below 1e-150, so the absolute error is below
  1e-150 as well (erfc with the same tiny `|omega|` is unaffected: it equals 1/r to double precision).

## 6. Screening

The Coulomb and three-centre drivers (`coulomb_2c/3c/4c`, `overlap_3c`, the packed and pair-list variants,
the contracted drivers, `build_jk`) screen shell blocks by default through `ExecOptions::screening`:

| field | default | meaning |
|---|---|---|
| `enabled` | `true` | |
| `threshold` | `1e-14` | absolute, in the natural unit of the integral; `<= 0` disables screening |
| `mode` | `Rigorous` | `Rigorous` or `Estimate` |

**What the default guarantees.** A shell block is skipped (written as exact zeros) only if a *rigorous*
upper bound of the absolute value of every element of the block is below the threshold: Schwarz
(`|(ab|cd)| <= Q_ab Q_cd`, `|(ab|P)| <= Q_ab Q_P`, `|(P|Q)| <= Q_P Q_Q`, valid for `1/r`, erf and erfc), and a
Gaussian-envelope bound for the three-centre overlap. Hence `|screened - unscreened| < threshold` for every
element (up to rounding of the bound), and blocks that *are* computed are bit-identical to the
unscreened ones. One-electron drivers never screen. The 3c/4c derivative drivers and `coulomb_3c_gradient` screen as well (section 8).

**Density-contracted drivers** additionally skip blocks whose bound times the density block maximum
(`gamma`, `build_jk`) or the coefficient maximum (`J`) is below the threshold: each skipped block changes an
element by at most `nfunc * threshold * max(1, w)`. Measured deviations at the default threshold relative
to `max|result|` (water, benzene, decane, Fe(CO)5, water dimer at 10 A, SVP/TZVP + jkfit): Coulomb
contraction <= 3e-15, three-centre overlap <= 2.2e-14, `J`/`K` <= 1e-15; at `1e-12` / `1e-9` the absolute
error stays below 5e-12 / 6e-9 (`gamma`) and 8e-13 / 8e-10 (`J`, `K`).

**Switching off:** `opt.screening = bite::Screening::off();` (or `enabled = false` or `threshold = 0`;
C: `screening = BITE_SCREEN_OFF`). Every unique shell tuple is then computed. On the water example the
default and the unscreened `coulomb_3c` are identical (difference 0); screening only removes blocks in
larger or more extended systems.

**`Mode::Estimate`** (`coulomb_3c*` and the pair-list helpers only; the other drivers treat it like
`Rigorous`) adds a *non-rigorous* distance-dependent estimate (bra envelope charge times the far field of the
auxiliary multipole beyond the extents of both distributions; for erfc the short-range potential of a distant
`P` is taken as zero). It skips more blocks for long molecules and, above all, for erfc with large
`|omega|`; its error is not guaranteed. Measured maximum error in the tests (water dimer at 10 A, decane,
benzene; `1/r`, erf, erfc with `|omega| = 0.3`; thresholds 1e-14 .. 1e-8) <= 1.0 x threshold, the test
enforces 10 x threshold. It is least tight for very diffuse auxiliary functions and cartesian high-`l`
auxiliaries. The gain over `Rigorous` is small for `1/r` and erf. Use it only when you have checked your
system class, and keep `Rigorous` for reference results.

```cpp
    bite::ExecOptions loose;
    loose.screening.threshold = 1e-8;
    loose.screening.mode = bite::Screening::Mode::Estimate;
```

## 7. Threading

Library threads are OpenMP threads (`BITE_OPENMP` != `OFF`).

* `ExecOptions::nthreads` (C: `bite_exec_options::nthreads`): number of threads of the team;
  `<= 0` means the OpenMP default (`omp_get_max_threads()`); never more threads than tasks. At most
  `bite::max_nthreads = 4096`; a larger value throws `std::invalid_argument` (C: `BITE_ERR_INVALID_ARGUMENT`) in
  every build, instead of starting thousands of OS threads or letting libomp abort the process. The library never
  calls `omp_set_num_threads` and does not change the caller's OpenMP ICVs.
* Work is cut into tasks of about equal estimated cost (shell pair x range of kets or auxiliary shells),
  handed out dynamically, largest first; one scratch workspace per thread; pair data and Schwarz factors
  are built once per call, in parallel.
* **Determinism.** Every output element (including the zeros of screened blocks) is written exactly once by one
  kernel call that does not depend on scheduling, so **results are bit-identical for every thread count**. For
  the density-contracted drivers (`contract_3c_*`, `build_jk`, derivative gradients) the chunk boundaries and
  the order in which partial sums are folded do not depend on the thread count, so these are bit-identical
  too. `DensityFitter` factorises the metric and builds the inverse root in fixed tiles (one BLAS thread per
  tile, the tiles depend on naux only), so the B tensor and the fit coefficients are bit-identical for every
  thread count on the Cholesky path. The eigen path of an ill-conditioned metric uses MKL `dsyevd`, which
  may vary in the last bits when the MKL thread count changes. Use `DensityFitter(aux, opts, 1)` or
  `bite_fitter_create_with_metric_threads(&fitter, aux, &opts, 1)` to run it on one MKL thread while the
  integrals and B-tensor transforms use `opts.exec.nthreads`. Solves
  run one vector at a time, so batching densities gives the same coefficients.
* **Your OpenMP.** The drivers open their own `omp parallel num_threads(nt)` region. Called from inside
  one of your parallel regions they follow the ordinary OpenMP nesting rules (by default a nested region is
  executed by a single thread), so call them from serial code or pass `nthreads = 1` when you parallelise
  over geometries or densities yourself. `Engine`/`DerivEngine` do no threading: use one per thread (OpenMP or
  `std::thread`, section 4.2).
* **MKL threads** (`BITE_BLAS=MKL`) are used only by the linear algebra of the density fitter. With
  `nthreads > 0` the library sets MKL's *thread-local* thread count to `nthreads` for the duration of each
  call (and restores it); with `nthreads <= 0` MKL keeps its own default (`MKL_NUM_THREADS`/`OMP_NUM_THREADS`).
  With `BITE_OPENMP` = `LLVM` or `OFF`, MKL is the sequential variant. MKL threading is `intel_thread`,
  i.e. Intel OpenMP: the same runtime as the drivers.
* **OpenBLAS threads** follow the caller's configuration, including `OPENBLAS_NUM_THREADS` for the
  pthread build. Use one BLAS thread when BITE's OpenMP team runs many small matrix products in parallel.
  Accelerate uses its thread-local single-threaded setting on macOS 15 and later for calls that request one thread.
* **Large results.** The engines and vector-returning tensor drivers reject a single allocation above
  installed RAM or the accessible Linux cgroup memory limit at first use. Multiple allocations share the
  same budget, including the driver's work buffers and other processes in the cgroup.

## 8. Derivatives

First derivatives with respect to centre coordinates, all classes (`derivatives.hpp`). Signs and layouts are
in [conventions.md](conventions.md#6-derivative-conventions); the essentials:

* `d/dA` of a function centre (or point-charge position), **not** the electron gradient: **`d/dA = - libcint ip`**.
* Whole tensors, "ip1" form (derivative with respect to the centre of the first function index):
  `overlap_deriv`, `kinetic_deriv`, `nuclear_deriv` (function centres only), `multipole_deriv`,
  `coulomb_2c_deriv`, `coulomb_3c_deriv_orb/aux`, `overlap_3c_deriv_orb/aux`, `coulomb_4c_deriv`
  (memory `24 n^4` bytes: n = 100 needs 2.4 GB). Layout `[3][mu][nu]...`, i.e. `(x*n + mu)*n + nu`.
  The derivative with respect to the *second* index follows by symmetry (`dS_{mu nu}/dB_nu = (dS/dA)[x][nu][mu]`).
* Shell blocks `DerivEngine`: **all centres** `[centre][xyz][...]`; translational invariance is used to save one
  centre of work, so the sum over centres is zero up to rounding (zero exactly in the printed example:
  `dS/dA + dS/dB` for an O p shell and an H s shell, max |.| = 0). `nuclear_all` includes the derivative with
  respect to every charge position.
* Gradient helpers (density-contracted, no derivative tensor is formed), result `[natom][3]` = `dE/dR_atom`:
  `overlap_gradient(b, W)`, `kinetic_gradient(b, D)`, `nuclear_gradient(b, q, D, qatom)`,
  `coulomb_3c_gradient(orb, aux, D, c)` (RI-J term), `coulomb_2c_gradient(aux, c, c2)`. They need
  `Shell::atom` (set by `make_basis`; `std::invalid_argument` otherwise). `nuclear_gradient` returns the
  function-centre *and* charge-position parts (charge `k` goes to atom `qatom[k]`; empty `qatom`: atom `k`;
  `-1`: dropped, for fixed external charges).
* RI-J/K gradient in one call, any range separation: `ri_jk_gradient(orb, fit, D, cj, ck)` (`density_fitting.hpp`)
  returns `sum_t cj[t] dTr(D_t J[D_t]) + ck[t] dTr(D_t K[D_t])` at fixed densities, with `(mn|ls)` replaced by
  `(mn|P) [M^-1]_PQ (Q|ls)` of the `DensityFitter` (Coulomb metric), i.e. the RI analogue of `coulomb_4c_gradient` with
  `Da = Db`. RHF: `cj = {0.5}`, `ck = {-ax/4}`; UHF: `Dtot` with `cj = 0.5`, `Dalpha`, `Dbeta` with `ck = -ax/2`. The
  operator is the fitter's `exec.omega` (0: `1/r`, > 0: `erf(w r)/r`, < 0: `erfc(|w| r)/r`); `opt.omega` must equal it
  (`std::invalid_argument` otherwise, also for an overlap-metric or `conserve_charge` fitter). Orbital and auxiliary
  shells both carry `Shell::atom`; the result is the total derivative. The J part is exactly `coulomb_3c_gradient` plus
  `coulomb_2c_gradient`; the K part eigen-decomposes each density and holds `rank x nbf x naux` doubles. On the eigen path
  of the fitter (dropped eigenvectors, usual for `omega > 0`) the derivative is taken with the kept space fixed.
  Checked against finite differences of the RI energy (7e-11 relative, 7e-9 on the eigen path; `docs/verification.md`).
* Screening: `coulomb_3c_gradient` skips (pair, auxiliary shell) contributions whose Schwarz bound times the density and
  coefficient maxima is below `opt.screening.threshold` (default 1e-14; `Screening::off()` for exact). The whole-tensor
  drivers `coulomb_3c_deriv_*`, `overlap_3c_deriv_*` and `coulomb_4c_deriv` write a block as zeros if a rigorous bound of
  every derivative element is below the threshold. The one-electron and `coulomb_2c` derivative drivers, the engine and
  the other gradient helpers compute every block. Results are bit-identical for every thread count. A caller that
  contracts `DerivEngine::coulomb(a, b, P)` blocks itself screens them with `coulomb_3c_deriv_bounds(orb, pairs, aux)`
  (C: `bite_coulomb_3c_deriv_bounds`): every element is at most `B(k, P)`; skip the triple when
  `|weight| B(k, P) sum|Gamma| < threshold` (`derivatives.hpp`, `implementation.md` part 2 section 5.4).
* Second derivatives (`hessians.hpp`): contracted nuclear Hessians, result `[3 natom][3 natom]` row-major,
  `out[(3A+x)*3natom + 3B+y]` = `d^2 E / dR_{A,x} dR_{B,y}` at fixed weights, with the conventions of the gradient
  helpers (total derivatives with respect to atom positions through `Shell::atom`, both triangles of a weight matrix
  used as given), shells `l <= 8`. Every result is exactly symmetric, its row sums over the atoms vanish to rounding
  when every centre is on an atom, and it is bit-identical for every thread count. No screening (`opt.screening` is
  ignored). Each has a C entry point `bite_<name>_hessian` with the arguments of the matching `bite_<name>_gradient`
  and `nout >= 9 natom^2`. Costs are in units of the matching gradient (`docs/benchmarks.md`, a 5-point finite
  difference needs 12 natom gradients); each is checked against 5-point finite differences of the gradient and
  against libcint's second-derivative integrals (`docs/verification.md`).
  * `overlap_hessian(b, W)` = `sum W_{mu nu} d2S_{mu nu}/dR_{A x} dR_{B y}`, `kinetic_hessian(b, D)` the same with
    `T`. One Gauss-Hermite pass per shell pair on two atoms gives all six components; about 1.4 to 1.8 (overlap) and
    1.0 (kinetic) gradients.
  * `nuclear_hessian(b, q, D, qatom)` = `sum D_{mu nu} d2V_{mu nu}/dR_{A x} dR_{B y}` for
    `V = -sum_k q_k/|r - C_k|`, with the charge conventions of `nuclear_gradient`: charge `k` moves with atom
    `qatom[k]` (empty `qatom`: atom `k`; `-1`: fixed, its rows and columns dropped). It contains the
    function-function, function-charge and charge-charge blocks. Point charges only (no omega, no finite nucleus,
    as `nuclear_gradient`). The charge-charge block of a charge alone on its atom is `-q_k` times
    `contract_point_potential_hessian(b, C_k, D)`, contact term included. About 1.8 to 2.5 gradients.
  * `coulomb_2c_hessian(aux, c, c2)` = `sum_PQ c_P c2_Q d^2(P|Q)` (any `opt.omega`; with `c2 = c` it is
    `c^T M^xy c`, which enters the RI-J Hessian as `-1/2 c^T M^xy c`). About 1.4 gradients.
  * `coulomb_3c_hessian(orb, aux, D, c)` = `sum_mnP D_mn c_P d^2(mn|P)` (the RI-J three-index term at fixed D and
    c; D as in `coulomb_3c_gradient`: not required symmetric, every ordered pair counts; orb and aux of one Angular
    type; any `opt.omega`). The density is contracted into the second-derivative bra once per orbital shell pair and
    the coefficients into the ket per auxiliary shell; only the AA, AC and CC centre pairs are computed, the rest by
    translational invariance. No memory beyond the per-thread workspaces and the accumulator's chunk buffers. It
    screens (pair, auxiliary shell) triples by `opt.screening` as `coulomb_3c_gradient` does (rigorous Schwarz x
    density bound; each skipped triple changes each element by less than the threshold): at the default 1e-14
    about 20 % of the triples of decane and 50 % of eicosane def2-SVP / def2-universal-jkfit. About 1.7 screened
    `coulomb_3c_gradient` calls at 1 thread, 1.9 to 2.0 at 8 threads.
  * `coulomb_4c_hessian(orb, nterm, Da, Db, cj, ck)` = the exact four-centre J/K term
    `sum_t sum_{mn kl} W^t_{mnkl} d^2(mn|kl)` with the densities, weights, symmetry and omega of
    `coulomb_4c_gradient` (J only: `ck = nullptr` or zeros; K only: `cj`; RHF: one term, `Da = Db = D`,
    `cj = 1/2`, `ck = -1/4`). Per unique quartet at most 45 density-contracted components (the rest by translational
    invariance). The second-derivative views of every kept shell pair stay in memory for the call (about 4 times the
    gradient's: 451 MiB for decane def2-SVP) if they fit in `opt.buffer_bytes` (default 4 GiB); otherwise they are
    built within that cap in phases over blocks of ket pairs, the bra views once per phase (bit-identical, slower;
    see `benchmarks.md`). Screens quartets by `opt.screening` as the gradient does (rigorous: each
    skipped quartet changes each element by less than the threshold): 42 % of the quartets of decane def2-SVP at the
    default 1e-14. About 4.8 screened `coulomb_4c_gradient` calls (decane def2-SVP, 1 and 8 threads), 2.8 to 4.2 for
    water def2-TZVP.
  * `ecp_hessian(b, centers, D)` (`ecp.hpp`) = `sum D_{mu nu} d2U_{mu nu}/dR_{A x} dR_{B y}` for the semi-local
    ECP `U`, with the atom mapping of `ecp_gradient`: centre `C` moves with `EcpCenter::atom` (`-1`: fixed, its rows
    and columns dropped; `make_ecp` sets the atom), and a function on the ECP centre (same atom and position) moves
    with it. Function-function, function-centre and centre-centre blocks; the radial quadrature and its convergence
    criterion are those of `ecp`. About 2.2 `ecp_gradient` calls (iodobenzene/def2-TZVP, 1 and 8 threads). C:
    `bite_ecp_hessian` (arguments of `bite_ecp_gradient`).

* Per-atom first-derivative matrices for CPHF right-hand sides (`hessians.hpp`):
  `nuclear_deriv_atoms(b, q, qatom, atoms)` returns `out[k][x][mu][nu] = dV_{mu nu}/dR_{atoms[k], x}`
  (`[atoms.size()][3][nbf][nbf]`, `out` overwritten), with the charge conventions of `nuclear_gradient`: the
  functions of the atom and the charges on it move, so the operator-centre term is included (`nuclear_deriv` is the
  function part only). Each matrix is exactly symmetric; `sum D_{mu nu} out[k][x]` is
  `nuclear_gradient(b, q, D, qatom)[3 atoms[k] + x]` to rounding (at most 1.7e-14 relative in the tests), and the
  sum over every atom vanishes unless charges are fixed (then it is minus their charge derivative). `atoms` is any
  list of atom indices (order and repeats kept; an atom without shells and charges gives zeros); results are
  bit-identical for every thread count and do not depend on which other atoms are listed, so batches of atoms can
  bound the memory: `3 natom nbf^2` doubles for all atoms (decane/def2-SVP: 32 atoms, 250 functions, 48 MB). Point
  charges only, differentiated shells `l <= 9`. All atoms in one call cost about 2 x `nuclear_gradient`; one atom
  per call about 0.4 x each (`docs/benchmarks.md`). C: `bite_nuclear_deriv_atoms` (arguments of
  `bite_nuclear_gradient` plus `atoms[natoms_list]`, `nout >= 3 natoms_list nbf^2`).

  `ecp_deriv_atoms(b, centers, atoms)` (`ecp.hpp`) is the same for the ECP matrix: `out[k][x][mu][nu] =
  dU_{mu nu}/dR_{atoms[k], x}` with the functions and ECP centres of the atom moving (mapping of `ecp_gradient`),
  `sum D out[k][x]` = `ecp_gradient` (screening off) to rounding (at most 3.4e-15 relative in the tests), the same
  list, batching and reproducibility rules; shells `l <= 10`; no screening. All atoms in one call cost about one
  unscreened `ecp_gradient`. C: `bite_ecp_deriv_atoms` (arguments of `bite_ecp_gradient` without `D`, plus
  `atoms[natoms_list]`).

  The RI-J/K Hessians and `ri_jk_deriv` are planned (conventions.md section 6). A one-electron energy Hessian at
  frozen `D` and `W`, and a batch of CPHF right-hand-side matrices:

```cpp
    std::vector<double> H = bite::kinetic_hessian(basis, D);           // [3 natom][3 natom]
    const std::vector<double> HS = bite::overlap_hessian(basis, W);   // sum W d2S
    for (std::size_t e = 0; e < H.size(); ++e) H[e] -= HS[e];         // d2/dR2 of Tr(D T) - Tr(W S)
    const std::vector<double> HV = bite::nuclear_hessian(basis, q, D); // nuclei q[k] on atom k
    for (std::size_t e = 0; e < H.size(); ++e) H[e] += HV[e];         // ... + Tr(D V)
    const std::vector<int> batch = {0, 1, 2};                         // CPHF rhs: dV/dR of atoms 0-2
    const std::vector<double> dV = bite::nuclear_deriv_atoms(basis, q, {}, batch);  // [3][3][nbf][nbf]
```

`examples/gradient/main.cpp` checks `nuclear_gradient + overlap_gradient` for water against central finite
differences (step 1e-4 bohr) of `E(R) = Tr(D V(R)) - Tr(W S(R))` with frozen `D` and energy-weighted `W`:

```cpp
    const std::vector<double> gV = bite::nuclear_gradient(basis, q, D);  // Tr(D dV/dR_a)
    const std::vector<double> gS = bite::overlap_gradient(basis, W);     // Tr(W dS/dR_a)
    std::vector<double> g(3 * std::size_t(natom));
    for (std::size_t i = 0; i < g.size(); ++i) g[i] = gV[i] - gS[i];
```

Output: `E = -100.0211269066`, O z-gradient `2.70194434` (analytic = finite difference to all printed digits),
`max |analytic - finite difference| = 8.1e-09`, sum over atoms of every component ~1e-15 (translational
invariance), gradient norm `4.1175126987`.

## 9. Packed and pair-list outputs

For large systems the dense `[mu][nu][P]` tensor wastes half its memory (`mu <-> nu`) and most of the rest
on negligible blocks. Index formulas: [conventions.md](conventions.md#5-tensor-layouts).

```cpp
    const auto packed = bite::coulomb_3c_packed(orb, aux);
    ... packed[bite::packed_pair_index(mu, nu) * naux + P] ...   // mu >= nu; pair = mu(mu+1)/2 + nu
    const auto pairs = bite::coulomb_3c_significant_pairs(orb, aux, loose);   // std::vector<bite::ShellPair>{i, j}, i >= j
    std::vector<double> blocks(bite::pair_blocks_size(orb, aux, pairs));
    bite::coulomb_3c_pairs(orb, aux, pairs, blocks.data(), loose);
```

Water/def2-SVP + jkfit: packed size `n(n+1)/2 * naux = 33900` doubles (dense: 65088); packed values equal the dense
ones (max difference 0). With `Estimate`/1e-8 all 78 shell pairs survive here (36386 doubles in the pair-list).
`*_significant_pairs` keeps the shell pairs `i >= j` (sorted by `i`, then `j`) that have at least one auxiliary
block above the screening threshold (all pairs with screening off); `pair_blocks_size` is
`sum dim(i) dim(j) naux`. You may pass any pair list with `j <= i`. The C ABI: `bite_coulomb_3c_packed`,
`bite_coulomb_3c_significant_pairs` (size query with `pairs = NULL`), `bite_pair_blocks_size`,
`bite_coulomb_3c_pairs`, and the `*_overlap_3c_*` twins.

## 10. Error handling

**C++.** Exceptions derived from `std::exception`; nothing is swallowed.

| exception | when |
|---|---|
| `std::invalid_argument` | invalid shell (`l` outside 0..10, no exponents, exponent <= 0, non-finite or above `max_exponent(l)` = 10^(15 - l), wrong coefficient count, non-positive contraction norm: the message names the shell index); `omega` NaN, infinite or `|omega| > max_abs_omega` (1e100) in a Coulomb-class call; NaN screening threshold with screening enabled; `nthreads` (or `metric_threads`) above `max_nthreads` (4096); bases of different `Angular` in one call; null `out` for a non-empty tensor; multipole `order` outside 0..4; wrong angular type for an engine; derivative of a shell with `l > 9`; gradient helper on shells without `atom`; a hand-built `ShellView` with an exponent <= 0 or not finite, or a centre that is not finite, as a cached shell of `Engine` / `DerivEngine` (`a`, `b` of `coulomb(a,b,c[,d])` and `overlap_3c`, `a` of `Engine::coulomb(a,b)`; not `a`, `b` of `Engine::coulomb(a,b,c)` with three segmented s shells at `omega = 0`; other positions are not checked and give NaN / inf or meaningless finite blocks, no crash) |
| `std::runtime_error` | unreadable or malformed basis-set file (with the line number); `Solver::Cholesky` on a metric that is not numerically positive definite |
| `std::out_of_range` | element not in the `BasisSet` (`make_basis`), unknown `Z` in `element_symbol` |
| `std::length_error` | a size that cannot be represented: a tensor beyond the addressable size (`coulomb_4c` with nbf > 65535), a dimension or product of dimensions beyond the 32-bit BLAS integer range (`ri_jk_gradient`: nbf x naux, nbf^2, K terms x nbf; `mo_eri`; one shell pair's primitive pairs x Hermite functions), a count beyond `std::vector::max_size()`; thrown before the work starts |
| `std::bad_alloc` | tensors or workspaces too large |

A failed driver leaves its output buffer in an unspecified state. Printed examples:
`bite::Basis: shell 0: exponents must be finite and > 0`; `bite: bases combined in one call must
have the same Angular (cartesian/spherical)`; `BasisSet 'def2-svp': no basis for element Z=60`.

**C ABI.** No exception crosses it. Every function returns an `int`: `BITE_OK` (0),
`BITE_ERR_INVALID_ARGUMENT` (1: null pointer, wrong input length, bad `l`/order/index, inconsistent bases; also a count or
size too large to represent, i.e. `std::length_error` and `std::bad_array_new_length`, message prefixed `size too large:`), `BITE_ERR_BUFFER_TOO_SMALL` (2),
`BITE_ERR_IO` (3: basis, ECP or StoredJK file unreadable/malformed, element missing; a StoredJK file over the memory budget), `BITE_ERR_OUT_OF_MEMORY` (4: an allocation failed,
or a memory budget is exceeded),
`BITE_ERR_INTERNAL` (5, e.g. failed Cholesky; up to integration-w16 also a `std::length_error`, for example from an absurd
`npair` or `ncharge` such as 2^62). After a failure, `bite_last_error()` returns the message
of the **calling thread** (valid until the next bite call on that thread; never NULL). It is the only
error channel: derivative, contracted and fitter functions use it too. `*_create` sets `*out = NULL` on failure;
`*_destroy(NULL)` is fine. Capacities and lengths are checked as described in section 2.1; the engine
functions store the required size in `*nwritten` when `nout` is too small. Example (Python, `ctypes`):

    expected error: bite status 3: cannot open basis file: data/basis\no-such-basis.gbs

## 11. Memory and practical limits

Doubles written (multiply by 8 for bytes); `n` orbital functions, `naux` auxiliary functions:

| tensor | doubles | water/def2-SVP (n = 24) + jkfit (naux = 113) |
|---|---|---|
| `overlap` etc. | `n^2` | 576 |
| `multipole` | `ncomp n^2` | |
| `coulomb_3c` dense | `n^2 naux` | 65 088 (0.52 MB) |
| `coulomb_3c_packed` | `n(n+1)/2 naux` | 33 900 (measured) |
| pair list | `sum dim(i) dim(j) naux` | `pair_blocks_size(...)` |
| `coulomb_4c` | `n^4` | 331 776 (2.65 MB); n = 100: 800 MB; n = 150: 4 GB |
| `coulomb_4c_deriv` | `3 n^4` | n = 100: 2.4 GB |
| contracted drivers | `O(ndens (n^2 + naux))` | independent of the 3-index tensor |

Use `build_jk` instead of `coulomb_4c` beyond very small systems, and `contract_3c_*` / `DensityFitter` /
`coulomb_matrix_ri` instead of dense `coulomb_3c`. The driver's own workspace (per thread) is small
compared to these outputs. Size limits: C ABI counts, sizes and indices are `int64_t` (`nbf`, `nout`, shell counts,
`ndens`, `nvec`); `Basis` itself uses `std::size_t`; max `l` 10 (derivatives 9). `(10,10|10,10)` four-centre blocks
(L = 40, a 150 MB block) are tested only at eight sampled elements against 50-digit references (docs/verification.md).

### 11.1 Memory held between calls

To avoid allocating (and page-faulting) fresh memory in every call, the drivers keep some buffers alive
after a call returns:

| buffer | kept up to | notes |
|---|---|---|
| scratch workspace of every OS thread that ran a driver | 64 MiB per thread | a thread whose workspace grew beyond 64 MiB frees it at the end of the call |
| pair-data arena pool (process-wide) | 256 MiB | arenas beyond the cap are freed when returned |
| `coulomb_4c` packed scratch buffer (process-wide) | 512 MiB | one buffer; larger ones are freed after the call |

With 32 OpenMP threads this is at most about 2.8 GiB (in practice far less: the workspaces only grow to what
the largest shell tuple needed). `bite::release_memory()` (`drivers.hpp`; C: `bite_release_memory()`)
frees all of it (in MKL builds also MKL's idle per-thread work buffers, via `mkl_free_buffers()`), e.g. after the integral phase of a program; the next driver call allocates afresh. It is
thread-safe, but call it while no driver is running (a buffer that a concurrent call is using is skipped and
stays allocated). Per-call buffers (outputs, `build_jk` accumulators and `coulomb_4c_hessian` pair views capped
by `ExecOptions::buffer_bytes`, the contracted drivers' partial sums) are always freed before a driver returns.

## 12. Accuracy

Integrals are evaluated to double precision (target ~1e-14 absolute at the kernels' own accuracy, see the
tests: golden data, identities, comparison with libcint). Screening adds at most the threshold (section 6).
Independent measurements, including digit loss of libcint for high total angular momentum (three-centre
overlap `L = la+lb+lc > 7`, one-electron integrals `la+lb > 8`) where bite stays near 1e-14, are in
[libcint_accuracy_notes.md](libcint_accuracy_notes.md). Timings against libcint: [benchmarks.md](benchmarks.md).
If you compare with libcint, remember that the two programs differ in primitive and block cutoffs
(libcint: `PTR_EXPCUTOFF`, default 60) and that for cartesian shells with `l >= 2` the *normalisation* differs
unless you convert the coefficients (migration guide).

## 13. How it works

(Short version; design rationale and references: [literature.md](literature.md).)

* **McMurchie-Davidson.** Products of Gaussians on two centres are expanded in Hermite Gaussians with
  expansion coefficients `E^{ab}_t`; Coulomb-type integrals then reduce to Hermite integrals `R_{tuv}` generated
  from Boys functions `F_m(T)` (Taylor expansion around tabulated grid points, upward recursion for large `T`, vectorised across arguments; accuracy of about 1 ulp against 60-digit references). Bra and ket interact only through
  `R`, so contraction coefficients or a density can be folded in *before* the Hermite-to-cartesian step.
  One-electron, nuclear attraction, `(P|Q)`, `(ab|P)`, `(ab|cd)` share this machinery; differentiation with
  respect to a centre shifts a Hermite index.
* **Pair data.** For every shell pair (and primitive pair) the centre, exponent sum, prefactor and `E` coefficients
  are built once per call (in parallel) and reused by all tuples; negligible primitive pairs are dropped.
  Auxiliary functions are used as solid-harmonic Hermite expansions.
* **Batching.** The kernels work on batches of primitive quartets / shell tuples of the same class with
  explicit SIMD (width 4/2/1, AVX2 on x86-64) so the lanes stay full also for low contraction degrees;
  Boys functions and Hermite recursions are vectorised.
* **Gauss-Hermite one-body kernels.** Overlap, kinetic, multipoles and the three-centre overlap are evaluated with
  Gauss-Hermite quadrature of the one-dimensional factors (for the three-centre overlap this removed the
  cancellation of the textbook recurrence at high angular momentum).
* **Drivers.** Unique shell tuples only (permutational symmetry), cost-balanced tasks, Schwarz screening,
  results written once per element; contracted drivers fold partial sums in chunk order.
* **J-engine.** `contract_3c_density`, `contract_3c_coefficients`, `DensityFitter` and `coulomb_matrix_ri`
  (Coulomb metric) contract in the Hermite basis: per shell pair the density block is mapped once onto the
  pair's Hermite densities `Dh[k][h] = sum E[k][h][mu nu] D[mu nu]` (one per primitive pair `k`); for every
  auxiliary primitive only `R_{h+h'}` and `sum_h Dh R_{h+h'}` are evaluated, then the solid-harmonic
  auxiliary transformation. For `J` the transpose: the fitting coefficients are folded into the auxiliary
  Hermite kets, the Hermite potential of the pair is accumulated over all auxiliary shells and mapped to the
  AO block once.
* **Derivatives.** Hermite method for Coulomb classes and the nuclear gradient helpers, cartesian
  `l+1` / `l-1` shell combinations for the one-electron and three-centre-overlap derivatives.

## 14. Grid evaluation and further integral drivers

The C ABI in `bite.h` covers the grid values and radii, point potentials (also through a plan,
`bite_point_potential_plan_*`), ECPs, `pnucp`, B tensors, stored J/K and the four-centre gradient. The C++ headers
describe layouts, signs, screening and limits.

| header | functions | computes |
|---|---|---|
| `grid.hpp` | `ao_values`, `ao_shell_radii`, `ao_shells_in_block`, `ao_ncomp`, `ao_nbf`, `AOShellPairBounds` | basis functions and their first, second and third derivatives at points (DFT, numerical integration; `deriv = 3` for GGA XC Hessians); `out[comp][point][mu]` with 1, 4, 10 or 20 components for `deriv` 0 to 3 (value; x y z; xx xy xz yy yz zz; xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz, the component order of pyscf `eval_gto`), the output of each order a bit-identical prefix of the next; shell selection and shell-pair product bounds on each grid block. Serial and re-entrant. |
| `point_potential.hpp` | `point_potential`, `contract_point_potential` | `(mu nu \| 1/\|r - r_g\|)` for grid points `r_g`, as tensor or contracted with `F[g][nu]` (semi-numerical exchange, COSX); `omega` as for every Coulomb class |
| `point_potential.hpp` | `point_potential_hessian` | Second derivatives with respect to the point coordinates. Output is `[point][xx,xy,xz,yy,yz,zz][mu][nu]`. Contract with the electronic density matrix for the electronic electric-field gradient. For Coulomb the trace is the contact term, -4π times the density at the point, not zero; subtract a third of it from the diagonal for the traceless tensor. The derivative evaluates every shell pair and supports the same `omega` values. |
| `point_potential.hpp` | `contract_point_potential_hessian` | Electronic electric-field gradient for a single AO density. Output is `[point][xx,xy,xz,yy,yz,zz]`. Projects the density once per shell pair and contracts directly in the Hermite basis. |
| `point_potential.hpp` | `contract_point_potential_gradient` | Analytic integral contribution to the COSX gradient for two grid-by-AO factors. Returns the basis-centre response by atom and the operator response by point. |
| `point_potential.hpp` | `PointPotentialPlan` | The shell-pair data of `point_potential`, `contract_point_potential` and `contract_point_potential_gradient`, built once per basis for many calls with few points each (see below). Overloads taking the plan instead of the basis give bit-identical results. |
| `relativistic.hpp` | `pnucp` | `sum_x <d_x mu\| V_nuc \|d_x nu>` for spin-free X2C-1e (libcint's `int1e_pnucp`); `l <= 9` |
| `ecp.hpp`, `basis_io.hpp` | `ecp`, `ecp_gradient`; `load_gaussian94_ecp`, `make_ecp` | semi-local effective core potentials (Stuttgart-Cologne / def2 type, read from Gaussian94 files) and their nuclear gradient |
| `stored_jk.hpp` | `StoredJK::bytes_needed`, `create`, `contract`, `save`, `load`; `min_stream_buffer_bytes`, `open_streaming`, `create_streaming` | the unique `(ab\|cd)` stored once, then `J` / `K` for any number of densities with the semantics of `build_jk`; for small molecules with many Fock builds. The streaming forms keep the values in a file and read them back on every `contract` with at most `buffer_bytes` in memory (bit-identical results), for tensors larger than RAM |
| `density_fitting.hpp` | `DensityFitter::b_tensor_packed`, `b_tensor_pairs` | `B = X (ab\|P)` with `X` the inverse square root of the metric, for RI-MP2 / RI-K style codes |
| `derivatives.hpp` | `coulomb_4c_gradient` | gradient of `J`- and `K`-type four-centre energies from density pairs, without the derivative tensor |
| `density_fitting.hpp` | `ri_jk_gradient` | the same for RI-J/K energies of a `DensityFitter` (any omega), without the derivative tensor |
| `drivers.hpp` | `mo_eri` (C++) | four-centre MO integrals in `out[p][q][r][s]`, from up to four different `[AO][MO]` coefficient matrices, without a dense AO tensor. Pack a subset of columns in a coefficient matrix to compute a slice of the output. |
| `drivers.hpp` | `mo_eri_half` (C++) | the out-of-core form of `mo_eri`: one integral pass that hands a callback, per bra shell in order, the block transformed over the second, third and fourth indices (`a_size * nmo2 * nmo3 * nmo4` doubles, buffer reused after the call). Write the blocks to disk and finish with `out = C1^T * blocks` in row batches; `mo_eri` gives the same result to round-off but uses the bra pair symmetry, which the shell-ordered stream cannot, so it computes each integral quartet about half as often (unless nmo1 is much larger than nmo2, see the header). The header gives the working memory as a formula in the largest shell size, `nbf`, the MO dimensions and the thread count. |
| `fourier.hpp` | `fourier_overlap`, `contract_fourier_overlap`, `contract_fourier_overlap_adjoint` (C++) | products of real AOs integrated against `exp(+i k·r)`, as complex shell blocks or contracted structure factors. Pass wave vectors in inverse bohr, including any crystallographic factor of `2π`. The real adjoint maps complex weights back to a real symmetric AO matrix. |

### Combining the COSX gradient contributions

For a plain COSX contraction, let `f[g] = D * chi[g]` and `G[g] = A[g] * f[g]`, where `D` is the
symmetric density and `chi[g]` contains the AO values on the exchange grid. The energy before
its spin and exchange prefactor is `sum_g w[g] * f[g]^T * G[g]`. Use `contract_point_potential`
for `G` and pass `left[g] = w[g] * f[g]` and `right[g] = f[g]` to the gradient call.
[COSX integral and grid definitions](https://doi.org/10.1063/5.0058766)

Add the returned basis derivative by atom. For an atom-centred grid, also add the returned point
derivative to the atom that owns each point. Complete the response with
`sum_g (2*w[g] * (df[g])^T * G[g] + dw[g] * f[g]^T * G[g])`. At fixed density, `df[g]` is
`D * dchi[g]`. The AO spatial gradients from `ao_values` with `deriv = 1` contribute with a
positive sign for motion of the grid point and a negative sign for motion of the AO centre.
The grid weight response and any overlap-fitting response belong to the caller's quadrature
and choice of factors. Apply the exchange prefactor once to the complete result.

### Many point-potential calls with few points each

Each call without a plan rebuilds the shell-pair data of the basis first. For benzene / def2-SVP on one thread
that is about 0.7 ms, about half of a call with one point, 40 % at 8 points and 2 % at 512 points. A caller that
makes many small calls (COSX in small grid batches, an electrostatic potential point by point) builds a
`bite::PointPotentialPlan` once per basis and passes it instead of the basis:

```cpp
const bite::PointPotentialPlan plan(orb, /*with_gradient=*/true);    // once per basis (geometry)
for (const auto& batch : batches)                                   // any number of calls, any omega
  bite::contract_point_potential(plan, batch.points, batch.F);
```

The results are bit-identical to the calls with the basis, for every `omega`, screening threshold and thread
count, because the calls form the same pair list and chunks and only skip the rebuild. The plan copies the basis.
`omega` and screening stay per call. One plan can be used by several threads at once; it is never changed after
construction. It is move-only; a moved-from plan is empty (`valid()` and `operator bool` are false,
`has_gradient()` is false, `memory_bytes()` is 0) and every call with it, and `basis()`, throws
`std::invalid_argument`. `with_gradient = true` also keeps the derivative pair data for
`contract_point_potential_gradient` (all shells `l <= 9`). The plan holds the pair data of every shell pair,
reported by `memory_bytes()` (benzene / def2-SVP: 4.3 MB, 29 MB with the gradient data); a call without a plan
builds at most 256 MiB of them at a time. Per shell pair the Hermite-to-AO matrix `E`
(`nprim_a * nprim_b * nherm(la + lb) * nrows` doubles) dominates, with the primitive-pair arrays and 1-D tables
beside it; the memory grows with the square of the number of shells. The fourth constructor argument
`budget_bytes` (type and name as in `StoredJK::create`; default unlimited) caps the bytes of the pair data: the
plan then keeps the pair data of the first shell pairs that fit (`cached_pairs()` of `num_pairs()`, never more than
the budget, the same pairs for every thread count) and each call builds the others on the fly, like a call without
a plan. Both ways use the same builder, so the results are bit-identical to the unlimited plan for every budget
(0 keeps none, the time is then about that of the calls without a plan); only the time grows, in proportion to
the rebuilt share. `memory_bytes()` is the size actually held: the pair data (at most `budget_bytes`) plus the
pair envelopes, which are always kept. `memory_bytes()` depends on the basis, `with_gradient` and `budget_bytes`
only, not on the construction threads or their scheduling: an unlimited plan builds its pair data in fixed chunks of
consecutive pairs, one arena per chunk, the value data sized by their estimate and the gradient data by the value
data built. (Up to w19 it used one growing arena per build thread: `memory_bytes()` grew with `opt.nthreads`, e.g.
four waters / def2-SVP 3.96 MB with 1 thread, 10.5 MB with 96, and under load two plans of one basis and thread
count could differ by a whole block, i74; results were and are identical.) Set `budget_bytes` to bound it.
With `with_gradient` the budget covers both kinds of pair data. Building a plan costs about as much as three to four calls' rebuilds
(fresh memory). Build a new plan when the geometry changes. With the plan, a one-point call takes 0.52 of the time
without it, an 8-point call 0.59, a 64-point call 0.86 and a 512-point call 0.98 (benzene / def2-SVP, one
thread; `docs/benchmarks.md`, issue #29). From C: `bite_point_potential_plan_create`, `_evaluate`, `_contract`,
`_memory_bytes` and `_destroy`, and `_create_with_budget` for the cap (section 2.1; no gradient data).

Examples for water / def2-SVP with `n = 24` basis functions.

```cpp
    // basis functions and their gradients at grid points: out[comp][point][mu], comp = value, d/dx, d/dy, d/dz
    const std::vector<double> pts = {0.0, 0.0, 0.0,   0.0, 0.5, -0.5};  // x y z per point, bohr
    const std::vector<double> radius = bite::ao_shell_radii(orb, 1e-10, /*deriv=*/1);  // per shell, bohr
    const auto shells = bite::ao_shells_in_block(orb, radius, pts);
    std::vector<double> chi(bite::ao_ncomp(1) * 2 * bite::ao_nbf(orb, shells));
    bite::ao_values(orb, shells, 2, pts.data(), /*deriv=*/1, chi.data());

    // Shell-pair products on the block in packed lower-triangular shell order.
    const bite::AOShellPairBounds grid_bounds(orb);
    std::vector<double> bounds(grid_bounds.size());
    grid_bounds.evaluate(pts, bounds);

    // potential integrals (mu nu | 1/|r - r_g|) contracted with F[g][nu]: G[g][mu] (COSX)
    const std::vector<double> F(2 * n, 1.0);
    const std::vector<double> G = bite::contract_point_potential(orb, pts, F);

    // X2C-1e: W = sum_x <d_x mu| V_nuc |d_x nu>
    const std::vector<double> W = bite::pnucp(orb, nuclei);

    // a semi-local ECP on the O atom (one local term), usually from bite::load_gaussian94_ecp + bite::make_ecp
    bite::EcpCenter c;
    c.position = water[0].position;
    c.atom = 0;
    c.potential.lmax = 0;
    c.potential.local = {{/*power=*/2, /*exponent=*/1.5, /*coefficient=*/-2.0}};
    const std::vector<double> U = bite::ecp(orb, std::span(&c, 1));

    // stored four-centre integrals for many J/K builds; nullopt if they would need more than 1 GiB
    std::string why;
    const std::optional<bite::StoredJK> eri = bite::StoredJK::create(orb, {}, std::size_t(1) << 30, &why);
    std::vector<double> D(n * n, 0.0), J(n * n), K(n * n);
    for (std::size_t i = 0; i < n; ++i) D[i * n + i] = 0.1;
    if (eri) eri->contract(1, D.data(), J.data(), K.data());
```

Here the stored integrals take 429 032 bytes, and `J`, `K` from `StoredJK` agree with `build_jk` to 2.2e-16 and
1.1e-16 (largest element difference). If the tensor does not fit, `StoredJK::create_streaming(path, orb, {},
buffer_bytes)` writes it to `path` block by block and returns an object that reads it back on every `contract`,
holding at most `buffer_bytes` of stored values (at least `StoredJK::min_stream_buffer_bytes(orb)`, the largest
shell-quartet block); `open_streaming` does the same for a file written earlier by `save` or `create_streaming`.
The results are bit-identical to the in-memory object. The snippet was compiled against an installed BITE with the
toolchain of section 1 and run (0 warnings).
