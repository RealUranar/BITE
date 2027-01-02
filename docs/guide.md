# bite user guide

Contents: [1 Building](#1-building-and-configuration) - [2 Using it](#2-using-bite-from-your-project) -
[3 Basis sets](#3-defining-a-basis) - [4 Computing integrals](#4-computing-integrals-three-levels) -
[5 Operators](#5-operators-and-parameters) - [6 Screening](#6-screening) - [7 Threading](#7-threading) -
[8 Derivatives](#8-derivatives) - [9 Packed / pair outputs](#9-packed-and-pair-list-outputs) -
[10 Error handling](#10-error-handling) - [11 Memory](#11-memory-and-practical-limits) - [12 Accuracy](#12-accuracy) -
[13 How it works](#13-how-it-works) - [14 Grids and further drivers](#14-grid-evaluation-and-further-integral-drivers)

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
| `BITE_ARCH` | `portable` / `x86-64-v2` / `x86-64-v3` / `x86-64-v4` / `native`; default `portable` on every platform (changed from `x86-64-v3` by issue #52) | `portable`: no `-march`; BITE is compiled with the flags your build or parent project sets, so a parent's ISA choice is respected. `x86-64-v3` (opt-in) needs AVX2 + FMA (Haswell/Zen or newer); with clang a `portable` build gets the same kernel speed on such CPUs through `BITE_AVX2_DISPATCH` (next rows), with GCC and MSVC `portable` means SSE2 only. `x86-64-v2`: SSE4.2 + POPCNT, `x86-64-v4`: AVX-512 F/BW/CD/DQ/VL on top of v3. A library compiled for any ISA extension of `src/core/cpu_isa_table.txt` (SSE3 to SSE4.2, POPCNT, AVX, AVX2, FMA, BMI, F16C, LZCNT, MOVBE, AVX-512 and its sub-extensions, GFNI, VAES, VPCLMULQDQ, ADX, SHA, ... from this option or a parent's `-mavx2`, `-march=...`, `/arch:AVX2`) checks CPU and OS support when it is loaded, before `main` (constructor in `src/core/cpu_guard.cpp`, plain C compiled without AVX): on a mismatch it prints one line naming the missing features and the build's `BITE_ARCH`, then `abort()`s, instead of a later SIGILL; `bite::cpu_supported()` / `bite_cpu_supported()` report the result. `native`: this machine only. No `-ffast-math`, and `-ffp-contract=off` everywhere. |
| `BITE_AVX2` | `OFF` | Default portable; pass `-DBITE_AVX2=ON` for AVX2 + FMA speed (recommended for DUSK builds on modern x86); with clang the portable build already selects AVX2 kernels at run time (`BITE_AVX2_DISPATCH`, below). `ON` builds the same code as `BITE_ARCH=x86-64-v3` (the old spelling `-DBITE_ARCH=x86-64-v3` keeps working). Interaction with `BITE_ARCH`: unset or `portable` becomes `x86-64-v3`; an explicit `x86-64-v3`, `x86-64-v4` or `native` is kept; `x86-64` or `x86-64-v2` (no AVX2) is a `FATAL_ERROR`. The run-time dispatch copies are not built (the kernels are AVX2 code already). Configure-time check, only when `ON`: (a) the compiler accepts the flags (`-march=x86-64-v3`, `/arch:AVX2` with MSVC); (b) the build machine has AVX2 + FMA and OS YMM support (`try_run` of a small cpuid + xgetbv program, skipped with a STATUS message when cross-compiling): if not, a WARNING says the library will not run on this machine and configuration continues, because building for another machine is legitimate. One STATUS line sums it up (`BITE: AVX2 requested; compiler OK (...); host CPU has AVX2+FMA; BITE_ARCH=x86-64-v3`). With `OFF` there is no check. The load-time guard stays: a `BITE_AVX2` build on a CPU without AVX2 aborts at load with its message. x86 only (an ARM target is an error). |
| `BITE_AVX2_STRICT` | `OFF` | With `BITE_AVX2=ON`: a build machine without AVX2 + FMA is a `FATAL_ERROR` instead of a warning. |
| `BITE_AVX512_DISPATCH` | `ON` | x86-64 with clang or GCC: kernels that gain from AVX-512 (`StoredJK::contract`) also get an AVX-512 copy (x86-64-v4, 256-bit vectors), chosen at run time when the CPU has AVX-512 F/CD/BW/DQ/VL; same results bit for bit. No effect when `BITE_ARCH=native` already targets AVX-512, on other CPUs and with MSVC. `OFF`: no AVX-512 code in the library. |
| `BITE_AVX2_DISPATCH` | `ON` | x86-64 with clang, `BITE_ARCH=portable` and build flags without AVX2 + FMA: the hot integral kernels (Boys, Hermite recursions, two-, three- and four-centre Coulomb incl. the J engine, three-centre overlap, Coulomb derivatives, overlap / kinetic, ECP, point potentials incl. COSX, `StoredJK` contraction and, with `BITE_BLAS=NONE`, the built-in linear algebra) are compiled a second time for AVX2 + FMA and chosen at run time (CPUID and XCR0, once per process). A portable library then runs these kernels at x86-64-v3 speed on CPUs that have AVX2 + FMA (measured 0.99 of the x86-64-v3 time against 1.49 without the dispatch, docs/benchmarks.md) and still runs on older ones. On such CPUs the results are bit-identical to an `x86-64-v3` build; elsewhere, and with the environment variable `BITE_ISA=baseline` (read once, at the first kernel call; values `auto` / `avx2` / `1` / `on` = the default choice, `baseline` / `sse2` / `0` / `off` = the SSE2 kernels, case and surrounding blanks ignored, any other value prints one warning on stderr and selects the SSE2 kernels), the SSE2 kernels run, whose results differ in the last digits (more after the density-fitting solve, whose metric is ill-conditioned: `docs/implementation.md`, build section). The library grows by about 3 MB of code. No effect (and no extra code) for `x86-64-v3` / `native` or a parent's `-mavx2 -mfma`, which are AVX2 code already; not available with MSVC, clang-cl and GCC. `OFF`: SSE2 kernels only. |
| `BITE_BUILD_SHARED` | `OFF` (`BUILD_SHARED_LIBS` if set) | shared library, see section 1.1. |
| `BITE_BUILD_TESTS` | `ON` (`OFF` as a subproject) | unit, property, golden and (if available) libcint-reference tests, plus the `install.consumer` test that installs the tree and builds + runs the C and C++ examples (and the Fortran one, when the C++ compiler is GCC or Intel and CMake finds a Fortran compiler; it links with the C++ compiler, so the two must share a toolchain) against it. |
| `BITE_BUILD_BENCH` | `OFF` | `bite_bench` (compares against libcint); run it with `tools\run_bench.ps1`, results in [benchmarks.md](benchmarks.md). |
| `BITE_BUILD_FUZZ` | `OFF` | `bite_fuzz`, a libFuzzer harness of the C API (clang only; compile flags in `CMakeLists.txt`, see [robustness.md](robustness.md#6-tests-and-fuzzing)). |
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
  derivative pair views of `bite_coulomb_4c_hessian`, default 4 GiB, must be >= 0). The cap on the per-thread
  scratch of a call (section 11.2) is not a field: `bite_set_workspace_bytes_max(bytes)` sets it for the later
  calls of the calling thread (0 = none, the default; `bite_get_workspace_bytes_max(&bytes)` reads it back), so the layout of `bite_exec_options` stays fixed.
  Neither is the precision of stored integrals (section 11.3): `bite_set_stored_jk_precision(BITE_STORED_MIXED or BITE_STORED_FULL)`, per thread too.
  Always initialise with `bite_exec_options_init`, never field by field. The same holds for the derivative, gradient, contracted and fitter functions (`bite_fit_options_init`).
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
  `bite_point_potential`), `contract` (as `bite_contract_point_potential`), `contract_multi` (several densities in
  one call, as `bite_contract_point_potential_multi`, section 14), `nbf`, `memory_bytes` and `destroy`;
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
    bite::Shell s;  // s shell, 1 primitive, 1 function, at z = 1.5 bohr
    s.l = 0;
    s.center = {0.0, 0.0, 1.5};
    s.exponents = {0.8};
    s.coefficients = {1.0};
    const bite::Basis b({p, s}, bite::Angular::Spherical);  // Normalization::Unit
    const std::vector<double> S = bite::overlap(b);          // 7 x 7
    std::printf("nbf = %zu, S[x1,x0] = %.12f, S[x1,y0] = %.1f\n", b.nbf(), S[5 * 7 + 2], S[5 * 7 + 0]);
```

With `s` an s shell at z = 1.5 bohr this gives `nshell = 2`, `nbf = 7` (p: 2 x 3, s: 1), `offset(1) = 6`.
Function `k = 1`, component `x` of shell 0 has index `0 + 1*3 + 2 = 5`; its self-overlap is 1 (`Unit`),
its overlap with `x`, `k = 0` is 0.933131384419, with `y`, `k = 0` it is 0 (printed by the snippet; the snippet is compiled and run by ctest `docs.examples_compile`).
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
| `contract_3c_coefficients(orb, aux, metric, c)` | `J[d][mu][nu] = sum_P c[d][P] T[mu][nu][P]`; `ExecOptions::pair_mask`: only the shell pairs marked there |
| `DensityFitter(aux, FitOptions)` | factorises `M` once; `fit(orb, D, &results)`, `solve(...)`, `coulomb_matrix(...)` |
| `fit_density(orb, aux, D, opt)` | one-shot fit |
| `coulomb_matrix_ri(orb, aux, D)` | RI-J with the Coulomb-metric fit |
| `coulomb_energy(orb, D, aux, c)` | `1/2 (d\|d)`, `d` the density less its fit: what the fitted Coulomb energy lacks; without `aux` and `c` the whole energy |
| `build_jk(orb, D, want_j, want_k)` | `J`, `K` from four-centre integrals, integral-direct, 8-fold symmetric; many densities (e.g. CPHF right-hand sides) belong in ONE call: each quartet is computed once for all (69 densities: 0.07 of the time of 69 calls, `fock.hpp`). Optional `ShellSymmetry` (also on `StoredJK`): only symmetry-unique quartets; the result is then a skeleton that the caller averages over the group, and the density must be invariant (`fock.hpp`, SYMMETRY; C++ only) |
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
    using Mat = std::vector<double>;  // row-major n x n
    const bite::JKResult jk = bite::build_jk(orb, D, /*want_j=*/true, /*want_k=*/false);
    const double rho_rho = dot(D, jk.J);  // (rho|rho) = Tr(D J[D]); dot = sum of elementwise products
    bite::FitOptions opt;  // metric Coulomb, omega 0, rigorous screening 1e-14
    opt.conserve_charge = conserve;
    const bite::DensityFitter fitter(aux, opt);
    std::vector<bite::FitResult> res;
    const std::vector<double> c = fitter.fit(orb, D, &res);  // c[P], naux values for one density
    const bite::FitResult& r = res[0];
    const double err2 = r.error_norm(rho_rho);  // ||rho - rho_fit||^2 in the Coulomb metric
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
error stays below 5e-12 / 6e-9 (`gamma`) and 8e-13 / 8e-10 (`J`, `K`). In `build_jk` the weight of `J` and that of `K` are tested
separately: for a single density (`ndens` = 1) a quartet only `J` needs (`J` alone, or a `K` weight below the
threshold) goes through the J-engine (Hermite densities, no AO integral block; `J` equal to rounding, 1.4-1.7 times
faster `J`-only builds; with two or more densities the AO path is faster and is always used). With both requested
this happens only when such quartets are at least 30 % of the estimated work (extended molecules, e.g.
polyglycine-15: J + K 1.18 times faster; decided from the problem alone, the same on every thread count); then `K`
receives only the quartets whose `K` weight passes, so it equals a `K`-only call up to rounding (a difference inside
the bound above). Otherwise J + K runs exactly as before 2026-12-25.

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
  thread count on the Cholesky path; so are the condition estimate and with it the Auto choice of the
  solver. The eigen path of an ill-conditioned metric uses MKL `dsyevd`, which
  may vary in the last bits when the MKL thread count changes (without BLAS the built-in eigen-decomposition
  is bit-identical for every thread count). Use `DensityFitter(aux, opts, 1)` or
  `bite_fitter_create_with_metric_threads(&fitter, aux, &opts, 1)` to run it on one MKL thread while the
  integrals and B-tensor transforms use `opts.exec.nthreads`. Solves
  run one vector at a time, so batching densities gives the same coefficients. These bit-identities hold within
  one build: builds with and without hardware FMA (`BITE_ARCH`) differ in the last bits.
* **Your OpenMP.** The drivers open their own `omp parallel num_threads(nt)` region. Called from inside
  one of your parallel regions they follow the ordinary OpenMP nesting rules (by default a nested region is
  executed by a single thread), so call them from serial code or pass `nthreads = 1` when you parallelise
  over geometries or densities yourself. The bits do not depend on the team a call actually gets (nested levels,
  `omp_set_dynamic(1)` shrinking a team): no driver reads `omp_get_num_threads()`; the work split and every reduction
  order depend on the problem size only (`tests/unit/test_nested_determinism.cpp`). With `OMP_DYNAMIC=true` the *outer*
  team can be smaller than you asked for, so index per-call results by loop iteration, not by `omp_get_thread_num()`.
  `Engine`/`DerivEngine` do no threading: use one per thread (OpenMP or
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

First derivatives with respect to centre coordinates, all classes (`derivatives.hpp`), and nuclear Hessians and per-atom
derivative matrices (`hessians.hpp`, `ecp.hpp`; further down). Signs and layouts are in [conventions.md](conventions.md#6-derivative-conventions); the essentials:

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
  when every centre is on an atom (not for `multipole_hessian`, whose origin is fixed), and it is bit-identical for
  every thread count. Only the three- and four-centre
  Coulomb Hessians use `opt.screening` (below), the others ignore it. Each has a C entry point `bite_<name>_hessian` with the arguments of the matching `bite_<name>_gradient`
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
  * `multipole_hessian(b, O, order, D)` = `sum D_{mu nu} d2M^c_{mu nu}/dR_{A x} dR_{B y}` for the multipole
    integrals `M^c = <mu|(x-Ox)^i (y-Oy)^j (z-Oz)^k|nu>` of `multipole(b, O, order)` (same component order, order
    0..4; order 1 is the dipole, i.e. the electron part of a uniform electric field perturbation `F . r`). Result
    `[ncomp][3 natom][3 natom]`, one exactly symmetric Hessian per component. The origin `O` is **fixed**: only the
    function centres move with their atoms, the operator does not, so the row sums are not zero but the origin
    derivative, `sum_B H^c[A x][B y] = e_y(c) g^(c - e_y)[A x]` (`e_y(c)` the power of `y` in `c`, `g^(c - e_y)` the
    gradient of the order - 1 component with one `y` less; dipole: `delta_{c y}` times the overlap gradient of
    `D`). Its sum over all atoms is `sum D d^2M/dO dO`, zero for order <= 1. One Gauss-Hermite pass per shell pair
    gives the AA, BB and AB blocks of every component (the balanced forms of `overlap_hessian`). Order 0 equals
    `overlap_hessian` to rounding. C: `bite_multipole_hessian(basis, shell_atom, natom, origin, order, D, nD, out,
    nout, opts)`, `nout >= ncomp 9 natom^2`. For the nuclear part of a dipole perturbation (`-Z_A (R_A - O)`, linear
    in R) there is nothing to differentiate twice.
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
  * `coulomb_2c_hessian_general(aux, G)` and `coulomb_3c_hessian_general(orb, aux, Gamma)` (BITE #50) =
    `sum_PQ G_PQ d^2(P|Q)` and `sum_mnP Gamma_mn^P d^2(mn|P)` with general weights (`G[P][Q]`, `Gamma[mu][nu][P]`
    row-major, neither required symmetric: every ordered pair counts), for the RI-K terms whose weights do not
    factorise: `Gamma_mn^P = sum_ij C_mi C_nj d_ij^P` and `G = sum_ij d_ij d_ij^T` are one call each instead of
    `nocc (nocc + 1) / 2` calls of the factorised functions. `G = c c2^T` gives `coulomb_2c_hessian` bit for bit;
    `Gamma = D (x) c` gives `coulomb_3c_hessian` to rounding (at most 4.3e-15 relative in the tests). The 3c function
    also takes a `Coulomb3cWeights` callback instead of the `n^2 naux` tensor: `block(ish, jsh, buf)` fills
    `buf[x][y][P]` of one orbital shell pair over every `P` (thread-safe, called concurrently for different pairs;
    by default for both orders of a pair, correct for any `Gamma`; `symmetric = true` is an opt-in that halves the
    calls to `ish >= jsh` and that the caller must guarantee, `Gamma_mn^P = Gamma_nm^P`: a non-symmetric `Gamma` then
    gives a wrong result without an error; the dense form reads both orders and assumes nothing), e.g. as one small
    GEMM from the half-transformed
    `X[mu][j][P] = sum_i C_mi d_ij^P`; an optional `bound(ish, jsh) >= max |Gamma|` over the pair lets screening skip a
    pair without calling `block`. Screening as `coulomb_3c_hessian`, the bound taken from the triple's own weight
    block (rigorous for any `Gamma`). Per orbital shell pair the second-derivative views are built once and per
    auxiliary shell the weight block is contracted between ket and bra, so one call costs about 6.6 factorised
    calls: 70 times faster than the `nocc (nocc + 1) / 2 = 465` factorised calls of the RI-K term of
    (H2O)6 def2-SVP / def2-universal-jkfit at 8 threads (70 at 1 thread; `docs/benchmarks.md`). C (dense form):
    `bite_coulomb_2c_hessian_general(aux, shell_atom, natom, G, nG, ...)`,
    `bite_coulomb_3c_hessian_general(orb, orb_shell_atom, aux, aux_shell_atom, natom, Gamma, nGamma, ...)`; the
    callback form through a C function pointer: `bite_coulomb_3c_hessian_general_cb(..., block, bound, symmetric, user,
    ...)` with `int block(void* user, int64_t ish, int64_t jsh, double* buf)` (0 = success; any other value aborts the
    call with `BITE_ERR_INTERNAL` and "block callback returned N" in `bite_last_error()`, the result array is left
    unchanged), an optional `int bound(void* user, int64_t ish, int64_t jsh, double* bound)` and the `symmetric` flag
    of `Coulomb3cWeights`. `block` and `bound` are called concurrently from bite's threads for different pairs and
    must be thread-safe; they must not throw or longjmp across the call (undefined behaviour) nor call bite handles of
    the same call.
  * `coulomb_3c_hessian_lowrank(orb, aux, a, b, c, rank)` (BITE #50 follow-up) = the same sum for weights in factor
    form `Gamma_mn^P = sum_{t < rank} a[m][t] b[n][t] c[P][t]` (`a`, `b`: `nbf x rank`, `c`: `naux x rank`, row-major).
    The RI-K term has one `t` per pair `i <= j` of occupied orbitals (`a_t = C_i`, `b_t = C_j`, `c_t = d_ij`, doubled
    for `i < j`; the Hessian only sees `a b^T + b a^T`), rank `nocc (nocc + 1) / 2`. The route is a function of the
    rank only (never of the data or the thread count): rank 1 one `coulomb_3c_hessian` call; rank 2..9 the factorised
    driver with the rank loop inside (per auxiliary shell one kernel call shares the R evaluation of all ranks);
    rank >= 10 `coulomb_3c_hessian_general` with a callback building the pair block from the factors (no `n^2 naux`
    tensor). Equal to the dense general call to <= 1e-13 relative (screening off), bit-identical for every thread
    count; never slower than the better of the dense general call and the `rank` factorised calls (measured, below
    in `docs/benchmarks.md`). C: `bite_coulomb_3c_hessian_lowrank(..., a, na, b, nb, c, nc, rank, ...)`.
  * General against per-pair route with screening on: the RI-K three-index term from one general call and from the sum
    of the `nocc (nocc + 1) / 2` factorised calls differ by more than rounding, because each factorised call drops
    triples against its own weights. Heptane def2-SVP / def2-universal-jkfit, largest absolute difference in
    Eh/bohr^2: 2.6e-9, 2.1e-11, 2.0e-13 and 4.0e-15 at thresholds 1e-10, 1e-12, 1e-14 and 1e-16 (4.0e-15 with
    screening off). The error is mostly in the per-pair sum: at 1e-12 it is 2.1e-11 from its own unscreened result,
    the general call 1.5e-12. So do not expect the two to agree to 1e-12 at threshold 1e-12; compare them with a
    tighter threshold. The two-index term differs by at most 1.8e-14 at every threshold.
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

  `multipole_deriv_atoms(b, O, order, atoms)` is the same for the multipole integrals of `multipole(b, O, order)`:
  `out[k][x][c][mu][nu] = dM^c_{mu nu}/dR_{atoms[k], x}` (`[atoms.size()][3][ncomp][nbf][nbf]`, derivative direction
  before the component as in `multipole_deriv`), the functions of the atom moving and the origin `O` fixed. Each
  matrix is exactly symmetric; `sum D out[k][x][c]` is the gradient of `sum D M^c`, and the sum over every atom is
  the origin term `-dM^c/dO_x = e_x(c) M^(c - e_x)` (dipole: `delta_{c x} S`), to 7e-14 in the tests. The same list,
  batching and reproducibility rules; differentiated shells `l <= 9`, order 0..4. C: `bite_multipole_deriv_atoms(basis,
  shell_atom, natom, origin, order, atoms, natoms_list, out, nout, opts)`, `nout >= 3 ncomp natoms_list nbf^2`.
  With the dipole of a field perturbation the CPHF right-hand side needs `-F . out[k][x]` (sign of your
  perturbation term) next to the other derivative matrices; `multipole_hessian` is the second-derivative partner.

  `pnucp_deriv_atoms(b, q, qatom, atoms)` and `pnucp_gradient(b, q, D, qatom)` (`relativistic.hpp`, BITE #45) are the
  same two forms for the spin-free X2C-1e integral `W = sum_x <d_x mu| V |d_x nu>` of `pnucp`: the per-atom matrices
  `out[k][x][mu][nu] = dW_{mu nu}/dR_{atoms[k], x}` with the arguments, layout, symmetry, list and batching rules of
  `nuclear_deriv_atoms`, and the density-contracted `out[A][x] = sum D_{mu nu} dW_{mu nu}/dR_{A, x}` with those of
  `nuclear_gradient` (charge `k` moves with atom `qatom[k]`, so the operator-centre term is included; `-1`: fixed).
  The sign is that of every bite derivative, `dW/dA = - libcint int1e_ippnucp`. Shells `l <= 8` (the centre
  derivative needs the `l + 1` shell); point charges only. `dW/dA` comes from the fused `pnucp` kernel's primitive
  blocks of the shells `l + 1` and `l - 1`, the charge derivative from the same kernel on the Hermite table shifted
  by one index, `dW/dB` from translational invariance; `pnucp_gradient` contracts `D` into one Hermite vector per
  primitive pair and forms no block. Checked against 5-point differences of `pnucp` (5.2e-11 relative, l <= 8) and
  libcint `int1e_ippnucp` plus `int1e_ipprinvp` per charge (1.5e-12; `docs/verification.md`); bit-identical for every
  thread count. Cost (benzene/def2-TZVP, Slurm, `docs/benchmarks.md`): `pnucp_gradient` costs 3.5 `pnucp` calls
  at 1 thread and 3.1 at 8, the matrices of all 12 atoms in one call 10.2 and 10.5 (def2-SVP: 3.2 / 2.8 and
  8.5 / 8.4). Which form an X2C gradient needs: a code that differentiates the decoupling per perturbation, as
  pyscf's `x2c/sfx2c1e_grad.py` does (DUSK's planned route, its `docs/x2c.md`), takes the per-atom matrices of the
  decontracted basis (batch the atoms to bound memory, `3 natoms nbf^2` doubles); an adjoint formulation that folds
  the X2C response into one matrix `G` takes `pnucp_gradient(b, q, G)`. C: `bite_pnucp_deriv_atoms`,
  `bite_pnucp_gradient` (arguments and checks of `bite_nuclear_deriv_atoms` / `bite_nuclear_gradient`).

  Per-atom contracted RI derivatives (`derivatives.hpp`, BITE #51) replace the dense `3 n^2 naux` tensors of
  `coulomb_3c_deriv_orb/aux` and the `3 naux^2` tensor of `coulomb_2c_deriv` in RI CPHF right-hand sides and RI
  Hessians. Each is the total derivative with respect to atom `atoms[k]` (its orbital and auxiliary functions move),
  contracted over one index:
  `coulomb_3c_deriv_atoms_density(orb, aux, D, atoms)` gives `out[d][k][x][P] = sum_mn D[d]_mn d(mn|P)/dR_{atoms[k] x}`,
  `coulomb_3c_deriv_atoms_coefficients(orb, aux, c, atoms)` gives `out[v][k][x][mu][nu] = sum_P c[v]_P d(mn|P)/dR`
  (exactly symmetric matrices), and `coulomb_2c_deriv_atoms(aux, c, atoms)` gives
  `out[v][k][x][P] = sum_Q d(P|Q)/dR c[v]_Q`, that is `(M^x c)_P`. Several densities or vectors are stored one
  after another. `atoms` follows the rules of `nuclear_deriv_atoms`, and `D` need not be symmetric (every ordered pair
  counts, as in `coulomb_3c_gradient`). With `c = M^-1 gamma[D]` the first-order RI-J fit right-hand side is
  `density(D) - 2c(c)`, and the `(mn|P)^x c` part of the skeleton derivative Coulomb matrix is `coefficients(c)`.
  Contracting with the other weight gives `coulomb_3c_gradient` or `coulomb_2c_gradient`. Results are bit-identical
  for every thread count, and each density, vector and atom gives the same bits as in a call of its own. The 3c forms
  screen triples by the rigorous bound of `coulomb_3c_deriv_bounds` times the weight sum of each density or vector;
  the 2c form is exact. Against the dense tensors contracted by plain loops (decane/def2-SVP +
  def2-universal-jkfit, 8 threads, one density and one vector), the peak memory is 67 MiB against 1.7 GiB, at
  0.38 of the time. C: `bite_coulomb_3c_deriv_atoms_density`, `bite_coulomb_3c_deriv_atoms_coefficients`,
  `bite_coulomb_2c_deriv_atoms` (the arguments of `bite_coulomb_3c_gradient` / `bite_coulomb_2c_gradient` with
  `ndens`/`nvec` and `atoms[natoms_list]`).
  These three forms cover the RI-J terms. RI exchange (RI-K, also the erfc exchange of range-separated hybrids)
  contracts one orbital index with MO coefficients and needs the transformed derivatives:
  `coulomb_3c_deriv_atoms_mo(orb, aux, c1, c2, atoms)` gives
  `out[k][x][p][i][P] = sum_mn c1_mp c2_ni d(mn|P)/dR_{atoms[k] x}` and
  `coulomb_3c_deriv_atoms_half(orb, aux, c2, atoms)` gives `out[k][x][mu][i][P] = sum_n c2_ni d(mu n|P)/dR` (c1 = the
  identity), with `MOCoefficients` as for `mo_eri`. For DUSK's RI Hessian, c1 = all MOs and c2 = the occupied ones give
  `b^{pi,x}_P = (pi|P)^x` (its first `nocc` rows of p are `(ij|P)^x`); unrestricted: one call per spin. One atom's
  block is large (all MOs x occupied: 282 MB for decane def2-SVP + jkfit), so an overload streams the blocks to a
  callback, one list entry at a time and in list order, on the calling thread. `ExecOptions::buffer_bytes` caps the
  intermediate blocks and the atoms held per batch (default 4 GiB, which these functions fill; 2 GiB is the
  recommended setting: decane 0.83 of the dense route's time at 1870 MiB; the cap bounds the work buffers, not the
  RSS, and changes results at the rounding level only; `ExecOptions::workspace_bytes_max` (BITE #44, section 11.2)
  covers these functions too: under it the blocks and the pair-data phases take what the cap leaves beyond the
  estimate, so a smaller cap changes the rounding in the same way as a smaller `buffer_bytes`). Atom lists, omega, screening (rigorous: element bound times the coefficient weights of the
  shells) and the bit-identical results over thread counts follow the forms above. For all atoms of decane, the
  streamed call takes 0.78 of the time of the dense route (dense tensors, DUSK's transformations and per-atom
  assembly) at the default cap, which it fills (4.0 GiB peak against 3.6 GiB); with `buffer_bytes` = 512 MiB it takes
  0.92 of the time at 627 MiB. C: `bite_coulomb_3c_deriv_atoms_mo`, `bite_coulomb_3c_deriv_atoms_half` (pointer form;
  batch the atom list instead of a callback).
  `coulomb_4c_deriv_jk(orb, ndens, D, atoms, J, K)` (`hessians.hpp`; vector form `coulomb_4c_deriv_jk(orb, D, atoms,
  want_j, want_k)` returning a `JKResult`) differentiates `build_jk`: `J[d][k][x][mu][nu] = sum D_{la si}
  d(mu nu|la si)/dR_{atoms[k], x}` and `K[d][k][x][mu][nu] = sum D_{la si} d(mu la|nu si)/dR_{atoms[k], x}` with the
  exact four-centre integrals, all centres of the atom moving, the densities fixed and symmetrised
  (`[ndens][atoms.size()][3][nbf][nbf]`, overwritten, exactly symmetric; `J` or `K` null = not computed). This is the
  skeleton two-electron part of the derivative Fock matrices of an exact-integral Hessian or CPHF right-hand side:
  restricted `J[D] - ax/2 K[D]`; unrestricted one call with `D = {Dalpha, Dbeta}`, `J[Dtot] = J[0] + J[1]` and `K` per
  spin; a range-separated exchange part is a second call with `opt.omega` (`J = nullptr`). Contracted with a second
  density it is the gradient: `sum D'_mn J[d][k][x]_mn` = `coulomb_4c_gradient(orb, D', D[d], cj = 1)[3 atoms[k] + x]`
  (`K`: `ck = 1`; 4.4e-15 relative in the tests). Atom lists as for `nuclear_deriv_atoms`; memory `8 ndens
  atoms.size() 3 nbf^2` bytes per matrix for the output, the same again for one reduction buffer, plus accumulation
  buffers of that size per chunk in flight, at most `opt.buffer_bytes` of them (default 4 GiB; at least one, then the
  threads take turns; measured peak about window + 1.26 buffers beside the output; results bit-identical for every
  thread count and cap). Screening by `opt.screening` is rigorous per element (each skipped quartet changes each
  element of `J` and `K` by less than the threshold; bound `2 max(Qd Q, Q Qd)` times `2 (S_ab + S_cd)` for `J` and
  `c (S_ac + S_ad + S_bc + S_bd)` for `K`, `S` block sums of `|D|`, `c = 2` when the bra and ket pairs share a shell,
  else 1). Per quartet only the centre derivatives that the listed atoms need are computed
  (translational invariance: two kernel calls for four atoms, one when the bra or ket pair sits on one atom; one
  single-centre call for many quartets of a one-atom list). alanine/def2-SVP, all 13 atoms, `J` and `K` of one density:
  1.49 / 1.55 times one `coulomb_4c_gradient` call and 0.47 / 0.49 times DUSK's loop over
  `DerivEngine::coulomb` blocks at 1 / 8 threads (`benchmarks.md`). C: `bite_coulomb_4c_deriv_jk` (arguments of
  `bite_coulomb_4c_gradient` for the basis and atoms, `ndens`, `D`, `atoms[natoms_list]`, `J` / `K` or NULL with
  their capacities).

  A complete RI-J/K Hessian also needs the response of the metric; BITE has no driver that assembles it
  ([#17](https://github.com/RealUranar/BITE/issues/17)), only the integral parts above. A one-electron energy Hessian at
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

A uniform field `F` adds `F . sum D <mu|r - O|nu>` (electron part, sign of your Hamiltonian) to the energy; its
Hessian and CPHF matrices at fixed `D`:

```cpp
    const std::array<double, 3> O = {0.0, 0.0, 0.0};                  // the origin of the dipole operator
    std::vector<double> H(9 * natom * natom, 0.0);                    // [3 natom][3 natom]
    const std::vector<double> Hmu = bite::multipole_hessian(basis, O, 1, D);  // [3][3 natom][3 natom]
    const std::size_t m = 9 * std::size_t(natom) * natom;
    for (std::size_t e = 0; e < m; ++e) H[e] += F[0] * Hmu[e] + F[1] * Hmu[m + e] + F[2] * Hmu[2 * m + e];
    const std::vector<double> dmu = bite::multipole_deriv_atoms(basis, O, 1, batch);  // [3 atoms][3 x][3 c][nbf][nbf]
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
    const std::size_t mu = 5, nu = 3, P = 10;                     // mu >= nu; pair = mu(mu+1)/2 + nu
    const double value = packed[bite::packed_pair_index(mu, nu) * naux + P];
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

The full table of bad inputs with their error type, what is accepted and propagates (NaN in value arrays), and what is
undefined (destroyed handles, arrays shorter than declared) is in `docs/robustness.md`.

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

Measured per thread after a call (W(CO)6 / def2-TZVP, def2-universal-jkfit): 0.1 to 4 MB for every driver tried. The ECP
functions hold more during a call (23 to 48 MB per thread there, at most 64 MiB) and keep none of it (`bite/ecp.hpp`, MEMORY).

With 32 OpenMP threads this is at most about 2.8 GiB (in practice far less: the workspaces only grow to what
the largest shell tuple needed). `bite::release_memory()` (`drivers.hpp`; C: `bite_release_memory()`)
frees all of it (in MKL builds also MKL's idle per-thread work buffers, via `mkl_free_buffers()`), e.g. after the integral phase of a program; the next driver call allocates afresh. It is
thread-safe, but call it while no driver is running (a buffer that a concurrent call is using is skipped and
stays allocated). Per-call buffers (outputs, `build_jk` accumulators and `coulomb_4c_hessian` pair views capped
by `ExecOptions::buffer_bytes`, the contracted drivers' partial sums) are always freed before a driver returns.

### 11.2 Per-thread scratch: estimate and cap

Besides its output, every thread of a driver call holds scratch: an integral workspace arena (primitive and
recursion intermediates, kept between calls as in 11.1) and block / row buffers. It does not depend on the
system size but on the largest shells (l, primitives, contractions) and, for some drivers, on `nbf`, `naux` or the
number of MOs. Two functions in `drivers.hpp` let a program count it against its own memory limit:

* `bite::workspace_bytes(Workload, orb, opt, args)` (C: `bite_workspace_bytes`, `bite_workload`): an estimate, before
  the call, of that scratch summed over the threads of `opt` (`opt.nthreads = 1`: one thread). `Workload` names the
  entry point (`Engine`, `DerivEngine`, `BuildJK`, `ThreeCenter`, `ContractThreeCenter`, `Coulomb4cHessian`,
  `PointPotential`, `AOValues`, `MoEri`; C: `BITE_WORKLOAD_ENGINE`, `_DERIV_ENGINE`, `_BUILD_JK`, `_THREE_CENTER`,
  `_CONTRACT_THREE_CENTER`, `_COULOMB_4C_HESSIAN`, `_POINT_POTENTIAL`, `_AO_VALUES`, `_MO_ERI`); `WorkspaceArgs` carries the auxiliary basis, `ndens`, the `ao_values`
  derivative order, the MO counts and `q_slice` (C: `BITE_WORKLOAD_B_TENSOR_Q_SLICE`) for the Q-slice
  `DensityFitter::b_tensor_pairs`, whose two batch buffers per thread add 4 x (2^17 + one pair block of `naux`)
  doubles (each buffer holds up to 2^17 doubles plus one pair block and may double once). It runs the entry point
  once on one thread for a small basis made of the envelope shells of `orb` (per l the most primitives and the most
  contractions, on two centres) and records the high-water marks, then adds the parts that grow with `nbf` /
  `naux` / `nmo`. The first call per basis and options pays for that probe, then it is cached: milliseconds for d
  shells, about a second for g; with i shells (water cc-pV6Z) about 31 s for `Coulomb4cHessian`,
  4.5 s for `MoEri` and 2.2 s for `BuildJK`, single-threaded. A program that sets a cap on such bases should
  compute the estimate once, outside its timed region.
* `ExecOptions::workspace_bytes_max` (C: `bite_set_workspace_bytes_max`, thread-local): a cap on the same quantity for
  one call, summed over its threads. 0 (default) is no cap and changes nothing. With a cap, `build_jk`,
  `coulomb_3c_packed` / `_pairs`, `DensityFitter::b_tensor_*` (and the drivers built on them), `contract_3c_*`
  with the Coulomb metric, `coulomb_4c_hessian`, `point_potential`, `contract_point_potential` (+ `_gradient`),
  `mo_eri`, `mo_eri_half` and the drivers of the table below run on at most
  `floor((cap - fixed part) / one thread's estimate)` threads (results are
  bit-identical for every thread count, so only the time changes), start every thread they use from fresh
  scratch (its kept thread state from earlier calls is replaced, since it may carry doubled capacities; the kept
  states of threads the call does not use stay, see `retained_bytes()` and `release_memory()`), reserve the
  estimate in one block per thread and keep every thread within `cap / threads`. A cap below one thread's
  estimate throws `bite::workspace_limit_error` (a `std::bad_alloc`; C: `BITE_ERR_OUT_OF_MEMORY` with the
  message) before any work and before the output is touched; so does, after its task, a thread that needed more
  than its share (the estimate was too low: a bug, raise the cap), but then the output has already been cleared or
  partly written and is unspecified (docs/robustness.md section 1). It is a total, not a per-thread value, because a memory limit is a total and a total can always be met
  with fewer threads, while one thread's need cannot be cut.
* `bite::retained_bytes()` (C: `bite_retained_bytes`): what is held between calls now (11.1);
  `Engine::workspace_bytes()` / `workspace_peak_bytes()` and the `DerivEngine` ones (C: `bite_engine_workspace_bytes`,
  `bite_deriv_engine_workspace_bytes`): what an engine holds and its high-water mark.

Not counted (and not capped): the output, the per-call buffers capped by `buffer_bytes` (`build_jk` accumulators,
`coulomb_4c_hessian` pair views), shell-pair tables and the arena pool (11.1), the `PointPotentialPlan` data
(`memory_bytes()`), the potentials a `PointPotentialGrid` keeps (`memory_bytes()`, capped by its `budget_bytes`;
its construction and its calls use the `PointPotential` estimate and cap like `contract_point_potential`) and MKL's
buffers. `contract_point_potential` / `_gradient` with `ndens > 1` (#46) use the same cap and estimate; `WorkspaceArgs::ndens` adds the per-density F^T / G^T blocks (and, for the gradient, the factor maxima). Not in the estimate either: the per-call buffers of `contract_point_potential` with 2 to 47 point blocks, which keep the G rows of a block's second pair segment when it ends before the first (`ndens` x nbf x 128 doubles each, at most 64 MiB at a time; beyond that the second segment waits for the first, so the bytes never exceed that and the results do not change). The point-potential Hessians, the Overlap metric of `contract_3c_*` and the drivers not listed ignore the cap; among them are `coulomb_4c_gradient` and `StoredJK::create` / `create_streaming` (budget and buffer arguments of their own), whose per-thread scratch, the buffers of their ket batches included, no estimate covers, and the ECP functions (at most 64 MiB of tables per thread during the call, `bite/ecp.hpp`).

Drivers that honour `workspace_bytes_max` (`Workload` is the value for `bite::workspace_bytes` / `args`; `shared` is
counted once in the estimate and taken off the cap before the threads, the rest is per thread):

| entry points | `Workload` (args) | per thread | `shared` (once) | when the cap is tight |
|---|---|---|---|---|
| `build_jk`, `coulomb_3c_packed` / `_pairs`, `b_tensor_*`, `contract_3c_*` (Coulomb), `coulomb_4c_hessian`, `point_potential`, `contract_point_potential` (+ `_gradient`), `mo_eri`, `mo_eri_half` | `BuildJK`, `ThreeCenter`, ..., `MoEri` (#44) | probe + `nbf` parts | 0 | fewer threads, then `workspace_limit_error` |
| `nuclear_deriv_atoms`, `multipole_deriv_atoms`, `pnucp_deriv_atoms`, `pnucp_gradient` (#45) | `NuclearDerivAtoms` (`natoms` listed atoms, `order`; `ndens` = number of point charges for the `pnucp` ones if there are more than atoms in `orb`) | probe + the buffers that grow with `natoms` and the charges | 0 | fewer threads, error |
| `coulomb_3c_deriv_atoms_density` / `_coefficients`, `coulomb_2c_deriv_atoms` (#51) | `CoulombDerivAtoms` (`aux`, `ndens`, `natoms`; no `aux`: the 2c form on `orb`) | probe + the buffers that grow with `ndens` and `natoms` | pair weights `ndens n^2 / 2` (3c) | fewer threads; the pair-data phases (256 MiB) shrink to what is left (bit-identical); error |
| `coulomb_3c_deriv_atoms_mo` / `_half` (i51b) | `CoulombDerivAtomsMo` (`aux`, `natoms`, `nmo` = {nmo1, nmo2}, nmo1 = 0 for `_half`) | probe | one auxiliary shell of work blocks R, T1, T2, Y, W | fewer threads; blocks and phases take what is left (like a smaller `buffer_bytes`: rounding-level deviation about 1e-14), sized from the cap and the problem only (see below), so the same cap gives the same bytes at any `nthreads`, `OMP_NUM_THREADS` or core count; error |
| `coulomb_4c_deriv_jk` (#49) | `Coulomb4cDerivJK` (`ndens`, `natoms`) | probe on four centres | reduction buffer + one accumulation slot (`2 x 2 ndens natoms 3 nbf^2` doubles) + the shell-pair data of all pairs (measured per shell class, decane/def2-SVP about 215 MB) | fewer threads; the accumulation window shrinks to what is left (bit-identical: chunks are folded in order); error |
| `coulomb_3c_hessian_general` / `_lowrank`, `coulomb_2c_hessian_general` (#50) | `HessianGeneral` (`aux`, `ndens` = rank, `natoms` = natom; no `aux`: the 2c form on `orb`) | probe over every route | chunk accumulators (`<= 128` upper triangles of `3 natom`, at most 128 MiB), transposed c, rank-1 density | fewer threads; error (the chunk plan is fixed: results are bit-identical, so it cannot shrink) |
| `RiExchange::exchange` | none: `RiExchange::thread_bytes(R)` | `nbf^2` + `O(nbf (R + 512))` doubles, `R` = columns of all densities | 0 (not counted: `buffer_bytes`, `3 ndens nbf^2` doubles, 2.25 copies of `C`) | fewer threads, error |
| `RiExchange::exchange_response` | none: `RiExchange::response_thread_bytes(R)` | the larger of `nbf (max(R, 512) + 512)` and `nbf R` doubles | 0 (not counted: the shared buffer `response_buffer_bytes`) | fewer threads, error |
| `multipole_hessian` | `MultipoleHessian` (`order`, `natoms` = natom) | probe | the larger of the slot array (`<= 32 MiB`) and the chunk accumulators | fewer threads; error |

```cpp
bite::ExecOptions opt;
opt.nthreads = 4;
bite::WorkspaceArgs args;
args.natoms = natom;
args.order = 2;
const std::size_t mp = bite::workspace_bytes(bite::Workload::MultipoleHessian, orb, opt, args);
args.ndens = 1;
const std::size_t jk4 = bite::workspace_bytes(bite::Workload::Coulomb4cDerivJK, orb, opt, args);
opt.workspace_bytes_max = std::max(mp, jk4);  // the cap the two drivers can run under (fewer threads if it is tight)
std::printf("multipole_hessian %zu bytes, coulomb_4c_deriv_jk %zu bytes\n", mp, jk4);
```

The C estimate for these is `bite_workspace_bytes_atoms` (`bite_workload_atoms`). Capped results are byte-identical to
uncapped ones for every driver of the table except `coulomb_3c_deriv_atoms_mo` / `_half`, where a smaller cap shrinks
the blocks of their blocked matrix products and so changes the rounding (documented for `buffer_bytes`; the tests allow
1e-11 of the largest element, measured about 1e-14). Under a cap these drivers set the work buffers of an uncapped
call (`buffer_bytes`, the 256 MiB pair-data phases) to what the cap leaves beyond the estimate, never above the
uncapped value, and never below one unit (one auxiliary shell of blocks, one pair, one accumulation slot); the
estimate counts that minimum, so a cap equal to the estimate runs, slowly. The batch of `_mo` / `_half` (and the other
batched buffers) is the cap minus the estimate of one thread (`shared + total`), a function of the cap and the problem
only, never of the thread count, the environment or the core count; the team is then cut to what the cap holds beside
the batch (`floor((cap - shared - batch) / total)`, at least one thread, which always fits), which does not change
any bit of these drivers. A cap that cannot hold the batch's minimum and one thread is an error as before. Not counted for these drivers: the
output, the per-call weights and bound tables of the screening, and one constant: the first call after
`release_memory()` allocates about 8 to 9 MB of one-time data and pool blocks (measured 8.1 to 9.3 MB, hexane and decane,
any driver, 1 or 16 threads; not counted, so the cap of a small driver is exceeded by that on a cold start). Measured
slack over the cap (decane / hexane, cap = estimate): warm calls 1.00 to 1.06; the first call the constant above
(`coulomb_4c_deriv_jk` decane: 413 MB against 412 MB, the shell-pair data are counted now; before 2.2); the cold
`_mo` / `_half` 1.3 (decane) to 1.8 (hexane) of a 11 to 29 MB cap. `ao_values` (#48, `deriv` 0..4) is covered with the other `AOValues` calls.

How tight: estimate per thread / measured high-water mark of the busiest thread (issue #44 evaluation, Xeon 8160,
1, 8 and 16 threads, def2-universal-jkfit, 1000 points, 8 MOs; ranges over the thread counts):

| entry point | water def2-SVP (l 2) | butane def2-TZVP (l 3) | water cc-pVQZ (l 4) | MB per thread (QZ) |
|---|---|---|---|---|
| `build_jk` | 1.00 | 1.00 | 1.00-1.05 | 0.83 |
| `b_tensor_packed` | 1.9-3.4 | 1.24 | 1.24-1.29 | 0.59 |
| `contract_3c_*` | 1.00 | 1.00-1.01 | 1.00 | 0.24 |
| `coulomb_4c_hessian` | 1.50 | 1.00 | 1.27 | 1.90 |
| `point_potential` / `contract_` / `_gradient` | 1.95 / 1.25 / 1.25 | 3.95 / 1.11 / 2.03 | 1.85 / 1.16 / 1.34 | 0.84 / 0.84 / 1.08 |
| `mo_eri` | 1.13 | 1.06 | 1.09-1.27 | 1.62 |
| `ao_values` (deriv 1, 3) | 1.00 | 1.00 | 1.00 | 0.04, 0.10 |
| `Engine` / `DerivEngine` | 1.03 / 1.01 | 1.01 / 1.01 | 1.01 / 1.01 | 0.95 / 5.7 |

The estimate was never below these measurements. It is what a capped call needs, and a capped call (fresh
scratch, the arena reserved in one block, buffers sized exactly) ran within it in every case tried, including a
cap of exactly the estimate after uncapped calls and after capped calls of other drivers (until W52 q38 the
budgets of different drivers could share an id, so a capped call kept another driver's thread state and could
throw at a cap of exactly its estimate: XREV2 F1). An uncapped call grows its arena and vectors by doubling, so its
high-water mark can pass the estimate slightly (`build_jk`, water cc-pV6Z, 16 threads: ratio 0.98) and what a
thread holds can reach about twice the high-water mark. With a cap of a quarter of the uncapped estimate every
covered driver gave memcmp-identical results on a quarter of the threads, each within its share. The table shows that BITE's own
scratch is small: a few MB per thread up to g functions; the 0.28 GB DUSK saw for `coulomb_4c_hessian` at 16 threads
(butane def2-TZVP, `buffer_bytes` 64 MB) is not per-thread scratch but freed pair-view memory that glibc keeps
mapped (RSS high-water mark +398 MB, against 64 MB of views alive at a time and 19 MB of thread states; +130 MB with
`MALLOC_MMAP_THRESHOLD_=131072`). Lower `buffer_bytes` bounds the views alive at a time, not what the allocator
keeps.

### Large outputs: vector versus pointer overloads

The `std::vector<double>`-returning overloads value-initialise their result serially: one thread zero-fills and
page-faults the whole block before the (parallel) kernel starts, and a `std::vector` cannot skip that. For the dense
`coulomb_4c` at alanine / def2-TZVP size (nbf ~ 220, 19 GB) that is about three quarters of the call at 16 threads.
For large outputs (dense `coulomb_4c`, `coulomb_3c`, derivative tensors, point-potential stacks) call the pointer
overload on caller-allocated memory. `bite::make_buffer(n, nthreads)` returns a `std::unique_ptr<double[]>` that is
allocated without value-initialisation and zeroed (first touch) by the team; `bite::parallel_zero(p, n, nthreads)` does
the same for memory you allocated. The results are bit-identical to the vector overloads (memcmp-tested at 1 and 16
threads); `make_buffer` zeroes, so elements a driver does not write stay zero.

```cpp
bite::ExecOptions opt;
opt.nthreads = 2;
const std::size_t n4 = n * n * n * n;
std::unique_ptr<double[]> eri = bite::make_buffer(n4, opt.nthreads);  // zeroed by the team, first touch in parallel
bite::coulomb_4c(orb, eri.get(), opt);
std::vector<double> more(n4, 1.0);
bite::parallel_zero(more.data(), more.size(), opt.nthreads);  // the same for memory you allocated
std::printf("eri[0] = %.6f, zeroed element = %g\n", eri[0], more[n4 - 1]);
```

### 11.3 Stored integrals in mixed precision (`StoredJK`)

`StoredJK` keeps the unique `(ab|cd)` in memory or in a file. `ExecOptions::stored_precision` (C:
`bite_set_stored_jk_precision`, per thread) decides how, when the object is built:

* `StoredPrecision::Mixed` (default): a shell-quartet block whose Schwarz bound `Q_ab Q_cd` is at most
  `2^24 x screening.threshold` is kept as `float`, the rest as `double`. Rounding such a value to 24 bits changes it by at
  most the threshold, as much as the screening may drop altogether.
* `StoredPrecision::Full`: all `double`.

| 1e-12, def2-SVP, threshold for storage and contraction | Full | Mixed | ratio |
|---|---|---|---|
| 52 atoms, 566 functions | 25.61 GB | 16.30 GB | 0.636 |
| 23 atoms, 280 functions | 3.22 GB | 2.25 GB | 0.70 |
| the same at threshold 1e-14 | 3.63 GB | 2.77 GB | 0.76 |

Small compact molecules gain little or nothing (water: too few blocks qualify to pay for their index, so the object is
the Full one). `bytes_needed`, `bytes()`, `min_stream_buffer_bytes`, the memory
budget and the size of `save` / `create_streaming` files all follow the actual layout, so a spilled tensor shrinks by the
same factor. `contract` computes in double and is not slower (`docs/benchmarks.md`, W53 M5).

*Error.* With `tau` the storage threshold (contraction threshold not larger), the documented bound of the store holds
unchanged for both settings, accumulated over all terms of the sum:
`|J - J_exact|, |K - K_exact| <= nbf^2 tau max(1, max|D|)`. The rounding alone is at most `tau sum|D|`. Measured: at most
0.74 of `tau` for a single integral, 6.8e-3 of `tau sum|D|` and 1.3e-3 of the documented bound for `J` and `K`
(`properties.test_stored_jk`). On the 23-atom molecule at 1e-12 the largest error of `J` against a store at 1e-15 is
1.3e-10 with either setting, that of `K` 2.3e-11 (Full) and 2.7e-11 (Mixed).

The choice depends on the basis, `omega` and the threshold only: results are bit-identical for every thread count and for
the in-memory and streaming forms. Mixed and Full differ in the last digits that the threshold leaves open. Choose `Full`
to reproduce earlier bits, to read files written before the format changed (version 1), or to compare `StoredJK` with
`build_jk` to rounding at a loose threshold; with screening off both settings are the same.
With a `ShellSymmetry` the stored values carry the orbit weight; the bound that decides includes the size of the bra
pair's orbit, so the rounding error of the skeleton matrices keeps the bound above, and fewer blocks are floats.
The iteration count of an SCF with tight criteria can vary with the last digits in both modes (sucrose B3LYP/def2-SVP in
DUSK: 18 or 23); neither mode needs more iterations on average (`docs/benchmarks.md`, W53 M5).

```cpp
bite::ExecOptions so;
so.screening.threshold = 1e-12;
const std::size_t mixed = bite::StoredJK::bytes_needed(orb, so);
so.stored_precision = bite::StoredPrecision::Full;
std::printf("%zu bytes mixed, %zu bytes full\n", mixed, bite::StoredJK::bytes_needed(orb, so));
```

## 12. Accuracy

Integrals are evaluated to double precision (target ~1e-14 absolute at the kernels' own accuracy, see the
tests: golden data, identities, comparison with libcint). Screening adds at most the threshold (section 6).
Independent measurements, including digit loss of libcint for high total angular momentum (three-centre
overlap `L = la+lb+lc > 7`, one-electron integrals `la+lb > 8`) where bite stays near 1e-14, are in
[libcint_accuracy_notes.md](libcint_accuracy_notes.md). Timings against libcint: [benchmarks.md](benchmarks.md).
If you compare with libcint, remember that the two programs differ in primitive and block cutoffs
(libcint: `PTR_EXPCUTOFF`, default 60) and that for cartesian shells with `l >= 2` the *normalisation* differs
unless you convert the coefficients (migration guide).

**Known accuracy limitations.**

* erfc (omega-attenuated, negative omega) 2c / 3c / 4c integrals lose accuracy for a diffuse function against a tight
  one at total angular momentum ltot >= 8 (up to 3e-4 relative to the block maximum in synthetic worst cases). Real
  def2 / aug-cc / cc-pVnZ and fitting bases are not affected (<= 1.1e-13 at |omega| <= 0.5, <= 8e-13 at omega = 1).
  Details: [verification.md](verification.md#known-limitations); pinned by the LIMIT_ cases in `unit.test_erfc_accuracy`.
* coulomb_4c_hessian, quartets (ab|ab) on two atoms: the J contribution deviates by about 7.6e-13 on elements of size
  about 2e-15 (absolute about 1.5e-27); no effect on any Hessian element of relevant size.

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
`bite_point_potential_plan_*`, or a grid, `bite_point_potential_grid_*`), ECPs, `pnucp`, B tensors, RI exchange, stored J/K and
the four-centre gradient. Rows marked (C++) and the gradient of the point potentials have no C function. The C++ headers
describe layouts, signs, screening and limits.

| header | functions | computes |
|---|---|---|
| `grid.hpp` | `ao_values`, `ao_shell_radii`, `ao_shells_in_block`, `ao_ncomp`, `ao_comp`, `ao_nbf`, `AOShellPairBounds` | basis functions and their first to fourth derivatives at points (DFT, numerical integration; `deriv = 3` for GGA XC Hessians, `deriv = 4` for Hessians of Laplacian meta-GGAs); `out[comp][point][mu]` with 1, 4, 10, 20 or 35 components for `deriv` 0 to 4 (value; x y z; xx xy xz yy yz zz; xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz; xxxx xxxy xxxz xxyy xxyz xxzz xyyy xyyz xyzz xzzz yyyy yyyz yyzz yzzz zzzz, the component order of pyscf `eval_gto`; `ao_comp(nx, ny, nz)` gives the index), the output of each order a bit-identical prefix of the next; shell selection and shell-pair product bounds on each grid block. Serial and re-entrant. |
| `point_potential.hpp` | `point_potential`, `contract_point_potential` | `(mu nu \| 1/\|r - r_g\|)` for grid points `r_g`, as tensor or contracted with `F[g][nu]` (semi-numerical exchange, COSX), also with several `F_s` in one call (see below); `omega` as for every Coulomb class |
| `point_potential.hpp` | `point_potential_hessian` | Second derivatives with respect to the point coordinates. Output is `[point][xx,xy,xz,yy,yz,zz][mu][nu]`. Contract with the electronic density matrix for the electronic electric-field gradient. For Coulomb the trace is the contact term, -4π times the density at the point, not zero; subtract a third of it from the diagonal for the traceless tensor. The derivative evaluates every shell pair and supports the same `omega` values. |
| `point_potential.hpp` | `contract_point_potential_hessian` | Electronic electric-field gradient for a single AO density. Output is `[point][xx,xy,xz,yy,yz,zz]`. Projects the density once per shell pair and contracts directly in the Hermite basis. |
| `point_potential.hpp` | `contract_point_potential_gradient` | Analytic integral contribution to the COSX gradient for two grid-by-AO factors. Returns the basis-centre response by atom and the operator response by point. Screens by `opt.screening` like `contract_point_potential` (see below). |
| `point_potential.hpp` | `PointPotentialPlan` | The shell-pair data of `point_potential`, `contract_point_potential` and `contract_point_potential_gradient`, built once per basis for many calls with few points each (see below). Overloads taking the plan instead of the basis give bit-identical results. |
| `point_potential.hpp` | `PointPotentialGrid` | A fixed set of points whose potentials are kept between calls, for the same grid in every SCF iteration (see below); bit-identical to the plan call. |
| `point_potential.hpp` | `PointPotentialStore`, `ExecOptions::single_below` (C++) | Single-precision evaluation of small contributions, and potentials kept as 16-bit integers (see below); not exact. |
| `relativistic.hpp` | `pnucp` | `sum_x <d_x mu\| V_nuc \|d_x nu>` for spin-free X2C-1e (libcint's `int1e_pnucp`); `l <= 9` |
| `relativistic.hpp` | `pnucp_deriv_atoms`, `pnucp_gradient` | first derivatives of `pnucp` with respect to atom positions (functions and charges of the atom move): per-atom matrices or contracted with a density (section 8); `l <= 8` |
| `ecp.hpp`, `basis_io.hpp` | `ecp`, `ecp_gradient`, `ecp_deriv_atoms`, `ecp_hessian`; `load_gaussian94_ecp`, `make_ecp` | semi-local effective core potentials (Stuttgart-Cologne / def2 type, read from Gaussian94 files), their nuclear gradient, per-atom derivative matrices and Hessian (section 8) |
| `stored_jk.hpp` | `StoredJK::bytes_needed`, `create`, `contract`, `save`, `load`; `min_stream_buffer_bytes`, `open_streaming`, `create_streaming` | the unique `(ab\|cd)` stored once, then `J` / `K` for any number of densities with the semantics of `build_jk`; for small molecules with many Fock builds. The streaming forms keep the values in a file and read them back on every `contract` with at most `buffer_bytes` in memory (bit-identical results), for tensors larger than RAM. Small blocks are kept as float (section 11.3) |
| `density_fitting.hpp` | `DensityFitter::b_tensor_packed`, `b_tensor_pairs` | `B = X (ab\|P)` with `X` the inverse square root of the metric, for RI-MP2 / RI-K style codes |
| `derivatives.hpp` | `coulomb_4c_gradient` | gradient of `J`- and `K`-type four-centre energies from density pairs, without the derivative tensor |
| `ri_exchange.hpp` | `RiExchange` (C: `bite_ri_exchange_*`) | the RI exchange matrix `K` of several densities from a stored B tensor, with rigorous per-orbital screening; the exchange of response densities for many perturbations at once (below) |
| `density_fitting.hpp` | `ri_jk_gradient` | the same for RI-J/K energies of a `DensityFitter` (any omega), without the derivative tensor |
| `drivers.hpp` | `mo_eri` (C++) | four-centre MO integrals in `out[p][q][r][s]`, from up to four different `[AO][MO]` coefficient matrices, without a dense AO tensor. Pack a subset of columns in a coefficient matrix to compute a slice of the output. |
| `drivers.hpp` | `mo_eri_half` (C++) | the out-of-core form of `mo_eri`: one integral pass that hands a callback, per bra shell in order, the block transformed over the second, third and fourth indices (`a_size * nmo2 * nmo3 * nmo4` doubles, buffer reused after the call). Write the blocks to disk and finish with `out = C1^T * blocks` in row batches; `mo_eri` gives the same result to round-off but uses the bra pair symmetry, which the shell-ordered stream cannot, so it computes each integral quartet about half as often (unless nmo1 is much larger than nmo2, see the header). The header gives the working memory as a formula in the largest shell size, `nbf`, the MO dimensions and the thread count. |
| `fourier.hpp` | `fourier_overlap`, `contract_fourier_overlap`, `contract_fourier_overlap_adjoint` (C++) | products of real AOs integrated against `exp(+i k·r)`, as complex shell blocks or contracted structure factors. Pass wave vectors in inverse bohr, including any crystallographic factor of `2π`. The real adjoint maps complex weights back to a real symmetric AO matrix. |

### RI exchange from the B tensor (`RiExchange`)

```cpp
const std::size_t n = basis.nbf(), nocc = 5, na = 5, nb = 4;
std::vector<double> Cocc(n * nocc, 0.1), Cab(n * (na + nb), 0.1);  // orbitals, row-major nbf x columns
const bite::DensityFitter fit(aux);
const auto pairs = bite::coulomb_3c_significant_pairs(basis, aux, {});
std::vector<double> B(bite::pair_blocks_size(basis, aux, pairs));
fit.b_tensor_pairs(basis, pairs, B.data());
bite::RiExchange rik(basis, fit, pairs, B.data());  // once per geometry; B must stay alive and unchanged
std::vector<double> K(n * n), Kab(2 * n * n);
rik.exchange(1, &nocc, Cocc.data(), K.data());      // K of Cocc Cocc^T, no factor 1/2
const std::size_t no[2] = {na, nb};
rik.exchange(2, no, Cab.data(), Kab.data());        // UHF: columns [Calpha Cbeta], K alpha then K beta

const std::size_t np = 6;  // response: V[p] = K[Cocc Y[p]^T + Y[p] Cocc^T] Cocc (nbf x nocc) for np perturbations
std::vector<double> Y(np * n * nocc, 0.1), V(np * n * nocc);
std::vector<const double*> y;
std::vector<double*> v;
for (std::size_t p = 0; p < np; ++p) y.push_back(&Y[p * n * nocc]), v.push_back(&V[p * n * nocc]);
rik.exchange_response(1, &nocc, Cocc.data(), np, y.data(), v.data());
```

The columns may carry weights of any sign, so the eigenvectors and eigenvalues of a symmetric difference density work
as well. `RiExchangeOptions::threshold` (tau, default 1e-10) bounds the error of **every** element of `K[d]` against
the unscreened result by `tau * ncol[d]`; the measured errors are far smaller (`docs/benchmarks.md`). 0 switches the
screening off. The columns are localized internally (pivoted Cholesky factor of the density), so canonical orbitals can
be passed as they are. A compact molecule has nothing to screen: the unscreened path is then chosen automatically, and
`stats()` tells which one ran and how much work was left. A program with a K builder of its own for that case calls
`exchange_if_screened()` (C: `bite_ri_exchange_compute_if_screened`) instead: it returns `false` and leaves `K` untouched
when there is nothing to screen. Results are bit-identical for every thread count and exactly
symmetric. `buffer_bytes` (default 256 MiB, may change the last bits) holds the half-transformed integrals between
calls; `release_buffers()` frees them. The scratch per thread is about `nbf^2` doubles (`thread_bytes(R)`), capped in
total by `RiExchangeOptions::workspace_bytes_max` (fewer threads, then `workspace_limit_error`); in C the cap is the
one of `bite_set_workspace_bytes_max`. A NaN or infinity in the columns, weights or `B` switches the screening off for
the call and propagates.

**Response densities.** Coupled-perturbed equations (CPHF, Hessians) need the exchange of `D[p] = C Y[p]^T + Y[p] C^T`, with
the fixed occupied orbitals `C` and first-order orbitals `Y[p]`, for many perturbations at once, and of it only
`V[p] = K[D[p]] C`: `exchange_response`, end of the example. The virtual-occupied block is `Cvirt^T V[p]`. Several
densities (UHF) work as in `exchange()`; the output pointers are then ordered `V[p * ndens + d]`. The call never screens,
whatever the threshold is: a response has no natural scale, and an iterative solver needs products that are linear in `Y`.
`C` is half-transformed once per call and each row of `B` is gathered once for several perturbations: pass all perturbations
of an iteration together. With few columns (occupied orbitals) `K` itself is never formed; with more than about `nbf / 3`
per density (minimal basis sets) the call takes the way through `K`, which is then cheaper. The blocks of `V` must not
overlap each other, `C` or `Y` (`std::invalid_argument`). The result is bit-identical for every thread count. Shared memory: `response_buffer_bytes(R,
npert)`, at most `buffer_bytes` (or `16 (nbf + R) R` doubles if that is more), however large `npert` is; per thread
`response_thread_bytes(R)`, under the same cap as `exchange()` (both without the packing buffers of the matrix products). C: `bite_ri_exchange_response`,
`bite_ri_exchange_response_bytes`.

### Fourth derivatives of the basis functions (Laplacian meta-GGA Hessians)

`ao_values(..., deriv = 4, ...)` writes 35 components: the 20 of `deriv = 3` (bit for bit the same values) and then
the 15 unique fourth derivatives, ordered like every order before (axes sorted, x before y before z: xxxx xxxy xxxz
xxyy xxyz xxzz xyyy xyyz xyzz xzzz yyyy yyyz yyzz yzzz zzzz; equivalently `nx` descending, then `ny` descending).
`bite::ao_comp(nx, ny, nz)` gives the component of any derivative of order at most 4, for example
`ao_comp(2, 1, 1) = 24` (xxyz). An analytic XC Hessian of a Laplacian meta-GGA (SCAN-L, r2SCAN-L, BR89) needs the
second derivatives of the Laplacian of each function, d_i d_j lap chi = sum_k d_i d_j d_k d_k chi: three planes of
the output per pair (i, j), for example xy: `ao_comp(3,1,0) + ao_comp(1,3,0) + ao_comp(1,1,2)` (xxxy + xyyy + xyzz),
and its first-order response V_xc^x the gradient of the Laplacian from `deriv = 3`. All 15 components are written
rather than the 6 grad-grad-Laplacian sums: the angular derivatives behind the sums are nearly all of them, so the
reduced set would only save output (26 instead of 35 components) and the sums cost the caller 12 additions per
element. Pass `deriv = 4` to `ao_shell_radii` as well, so the cutoff spheres bound the fourth derivatives. Cost:
`docs/benchmarks.md` (`ao_d4 ... vs d3`); the per-thread batch buffer is `32 * 35 * nbf` bytes, and shells with l > 6
use about 100 KB of stack per call at this order. The C ABI (`bite_ao_values`, `bite_ao_values_subset`,
`bite_ao_shell_radii`) accepts `deriv` 0 to 4 with the same layout.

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

The gradient call screens with `opt.screening`, like `contract_point_potential` (default threshold 1e-14; pass the
threshold of the energy's `contract_point_potential` calls). It skips a shell pair at a point when a rigorous bound
of the pair's centre derivatives there, from Gaussian envelopes of the shell values and of their first derivatives,
times `max(L_a R_b, L_b R_a)` is below the threshold. Here `L_s` and `R_s` are the largest `|left[g][mu]|` and
`|right[g][mu]|` over the functions of shell `s` at that point. Every dropped term
`left[g][mu] right[g][nu] d(mu nu|w_g)` is then below the threshold; the header gives the resulting bounds per
gradient element. `Screening::off()` or threshold 0 evaluates every pair at every point. The result equals that of the
unscreened code before issue #42 to rounding, not bit for bit since W52 Q24 (at most 7.8e-15 relative, hexane /
def2-SVP, 512 points). Results stay bit-identical with and without a plan and for every thread count.
On a COSX gradient shaped like DUSK's (eicosane / def2-SVP, 16 threads, threshold 1e-12) the call takes
0.29 of its unscreened time (4.8 s -> 1.39 s) (`docs/benchmarks.md`, issue #42).

### Point order and screening per point block

`point_potential` and `contract_point_potential` apply their screening rule (header `point_potential.hpp`) to each
block of 128 consecutive points before they test single points (issue #47). From the block's bounding sphere and the
largest and smallest factor maxima over its points, a shell pair is skipped for the whole block or kept at all its
points when that already decides the per-point rule at every point; otherwise each point is tested as before. The
skipped (pair, point)s and the results are exactly those of the per-point rule, bit for bit, for every threshold
and every input (a block with a NaN or infinite coordinate is tested point by point).
Pass the points in spatial order, consecutive points close together (as a grid sorted into spatial blocks of a few
hundred points): then the spheres are small and most decisions are made per block. On a COSX K build shaped like
DUSK's (sucrose / def2-SVP, 97830 points in calls of 8192 with a plan, 16 threads, threshold 1e-11) the
incremental build (a difference density of 1e-5) takes 0.79 and the full-density build 0.86 of the time before
(`docs/benchmarks.md`, issue #47). What is left of the incremental build is mostly the integral work of the
(pair, point)s the rule keeps, which a block test cannot remove.

### Several densities per call

`contract_point_potential(plan, npts, points, ndens, F, G, opt)` (also with the basis) contracts `ndens` factor
matrices at once: UHF alpha and beta, the two factors `X D` and `X D^T` of a non-symmetric density, batched response
densities. `F` and `G` hold the `ndens` matrices of `npts x nbf` one after another (`[s][g][mu]`). The integrals of
a kept shell pair and point block are evaluated once and applied to every density; only the contraction with each
`F_s` is repeated (issue #46).

```cpp
const bite::PointPotentialPlan plan(orb);                            // optional, see the next subsection
const std::size_t nb = 2;                                           // points in this batch
const std::vector<double> pts = {0.0, 0.0, 0.0,   0.0, 0.5, -0.5};  // x y z per point, bohr
const bite::ExecOptions opt;
std::vector<double> F(2 * nb * n, 1.0), G(2 * nb * n);  // [alpha, beta][point][mu]: F_s = w X D_s for this batch
bite::contract_point_potential(plan, nb, pts.data(), 2, F.data(), G.data(), opt);
```

The screening rule is that of the single-density call with the factor maxima taken over all densities: a
(pair, point) is skipped only if it would be skipped for every density. Each `G_s` therefore keeps the single
call's bound `|G_s - G_s(unscreened)| < nbf * threshold`. `ndens = 1` gives the bits of the single-density call.
With more densities, `G_s` also receives the terms of the (pair, point)s that another density keeps, each below the
threshold and each bringing `G_s` closer to the unscreened result, so it can differ from a separate call with `F_s`
(sucrose bench at threshold 1e-11: at most 0.022 `nbf * threshold`). Results are bit-identical for every thread
count and with or without a plan. `contract_point_potential_gradient(plan, points, ndens, left, right,
basis_gradient, point_gradient)` does the same for `ndens` factor pairs, with `ndens` output blocks of each kind.
From C: `bite_contract_point_potential_multi` and `bite_point_potential_plan_contract_multi`. On the COSX K bench
of the previous section (sucrose / def2-SVP, 97830 points, 16 threads, threshold 1e-11) one call for UHF takes
0.59 of the time of two single calls, and one call for a non-symmetric UHF build (four densities) 0.38 of four
(`docs/benchmarks.md`, issue #46).

### Many point-potential calls with few points each

Each call without a plan rebuilds the shell-pair data of the basis first. For benzene / def2-SVP on one thread
that is about 0.7 ms, about half of a call with one point, 40 % at 8 points and 2 % at 512 points. A caller that
makes many small calls (COSX in small grid batches, an electrostatic potential point by point) builds a
`bite::PointPotentialPlan` once per basis and passes it instead of the basis:

```cpp
struct GridBatch { std::vector<double> points, F; };                // x y z per point; F[g][mu]
const std::vector<GridBatch> batches = {{{0, 0, 0, 0, 0.5, -0.5}, std::vector<double>(2 * n, 1.0)}};
const bite::PointPotentialPlan plan(orb, /*with_gradient=*/true);    // once per basis (geometry)
for (const auto& batch : batches)                                   // any number of calls, any omega
  const std::vector<double> G = bite::contract_point_potential(plan, batch.points, batch.F);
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

### The same grid in every SCF iteration

A COSX K build contracts the same grid batches with a new density in every SCF iteration: the point potentials of
a shell pair and a point block never change, only `F`. `bite::PointPotentialGrid` (W52 Q42) evaluates them once
per batch and keeps them; `contract_point_potential(grid, F, G, opt)` (and the `ndens` overload) then reads them
instead of evaluating the Boys function, the Hermite integrals and their product with the pair data again:

```cpp
const bite::PointPotentialPlan plan(orb);
const std::vector<double> pts = {0.0, 0.0, 0.0,   0.0, 0.5, -0.5};  // one batch of the grid, x y z per point
const std::size_t nb = 2;
std::vector<double> F(nb * n, 1.0), G(nb * n);       // this iteration's F = w X D of the batch
const std::vector<double> hint(nb * n, 10.0);        // e.g. 10 |F| of the first iteration
const std::size_t budget = std::size_t{1} << 30;     // bytes this batch's grid may keep (required)
const bite::PointPotentialGrid grid(plan, nb, pts.data(), budget, hint.data());  // once per batch and geometry
bite::contract_point_potential(grid, F.data(), G.data());                 // every iteration
```

The results are bit-identical to `contract_point_potential(plan, nb, pts.data(), F.data(), G.data(), opt)` for every
`F`, screening threshold, thread count and number of densities: an entry holds exactly the bits the call evaluates
(every point's column of the Hermite integrals and of their product with the pair data depends on that point only;
the test `unit.test_point_potential_grid` compares with `memcmp`), and a (pair, block) the call keeps but the grid
does not hold is evaluated as without it. The grid keeps the (pair, block)s that a call with the factors `hint`
would evaluate at one point or more (all points of such a block; `nullptr`: factor 1 everywhere, which covers
calls whose `|F| <= 1`), on the small-product path only (every def2-SVP pair of H to Ne; larger products go through the
BLAS and are always evaluated). Pass the first iteration's `F` scaled up (x 10) so that later factors stay covered;
a call with larger factors only takes longer. The fourth argument, `budget_bytes` (required: without a cap a grid
grows as `npts nbf^2`), caps the bytes kept: over the budget the entries with the most evaluation work per byte
(contracted pairs) are kept first, the rest is evaluated per call. The sixth argument `opt` sets the threads of the
construction, the threshold of the selection and `omega` (every call must use the same `omega`, else
`std::invalid_argument`). Memory: `n_a n_b` doubles per point for every
kept (pair, block) (`memory_bytes()`, `num_entries()`, `requested_entries()`); at threshold 1e-12 most pairs
survive, about `0.75 * npts * nbf^2 / 2` doubles: decane / def2-SVP (nbf 250) 1.45 GB per 8192 points, 16 GB for
D5's 89600 points. On that grid (16 threads) a K build takes 0.30 of the time with the plan (1.34 s -> 0.41 s; UHF
0.30), with a 3 GB budget 0.67; building the grids costs as much as the time saved in 2.4 iterations (16 threads;
1 thread 2.7), so the grid pays off from the third iteration on (`docs/benchmarks.md`, W52 Q42). The grid shares the
plan's state: the plan may be destroyed first. Gradient calls are not covered
(their integrals of one order higher round differently in the low orders).
From C: `bite_point_potential_grid_create`, `_contract`, `_contract_multi`, `_npts`, `_memory_bytes`, `_destroy`.

### Single precision for COSX: `single_below` and `PointPotentialStore`

`ExecOptions::single_below` > 0 lets `contract_point_potential` (one density, screening on) compute the shell
pairs whose bound of `|A| |F|` in a block of points is below it in single precision; infinity means all pairs. With a plan
that holds all pair data and `single_below` = infinity, `ExecOptions::pp_store` may point to a `bite::PointPotentialStore`,
which keeps the potentials of one set of points between calls as 16-bit integers (error up to 1.6e-5 of the largest value
in a group of 8 points). One store per batch of points; a call with other points, another basis or another operator throws
`std::invalid_argument`. Calls before `begin()` only note the size of `F`, the first one after it stores.

Both ranges of a range-separated hybrid in one call: with `omega != 0` the operator is `full_part / r` plus `omega_part` times
`erf(omega r)/r` (`erfc` for `omega < 0`; defaults 0 and 1). `erf(omega r)/r` with a Gaussian of exponent `p` is `1/r` with one
of exponent `p omega^2 / (p + omega^2)`, so the call needs the Boys functions of `1/r` only. In single precision its error is
that of `1/r` (3e-7 of the largest element at `|omega| = 0.3`); that of `erfc` alone grows with `|omega|`, where `1/r` and `erf`
cancel (3e-6 at 4). The calls that ignore `single_below` compute the two parts one after the other.

A `PointPotentialGrid` is exact to the bit, a `PointPotentialStore` is smaller and faster to read but not exact. The two are
independent: a call with a grid refuses `full_part` and `omega_part` (std::invalid_argument) and ignores `single_below` and `pp_store`. So do calls with `workspace_bytes_max`, several
densities or without screening; they compute in double precision. There is no C interface for these fields.

With `pp_left` = `L` (as large as `F`; only with `single_below` > 0) the call is for the energy `sum_g L[g]^T G[g]` alone: a pair goes when
`|L| |A| |F|` is below the threshold. `G` itself is of no use then. The energy of exchange of 100 atoms in def2-SVP at 1e-12 is
within 2e-5 Eh of the unscreened one, in two thirds of the time `G` takes at 1e-9.

### What a Coulomb fit lacks: `coulomb_energy`

For a fit with the Coulomb metric, `1/2 (rho|rho) = 1/2 c^T gamma + 1/2 (d|d)` with `d = rho - sum_P c_P chi_P`. `coulomb_energy` sums the
second term over pairs of primitive charges, each with its density in it, and leaves out those below the threshold. `d` has hardly any charge or dipole
anywhere, so `omega = -0.3` (`erfc(0.3 r)/r`) gives the same to 1e-3 of it with work that grows as the size. def2-SVP with
def2-universal-jkfit, 4 threads, threshold 1e-10: 45 atoms 1.1 s (457 uEh, 0.2 left), 100 atoms 3.6 s (835, 1.2 left), 198 atoms 8.2 s (1639, 2.5 left);
`1/r` without a fit takes 1.1, 6.3 and 24 s, J from `build_jk` 3.7 and 22 s for the first two.

### RI-J of large molecules: `far_field`

`ExecOptions::far_field` > 0 lets `contract_3c_density` and `contract_3c_coefficients` (`omega = 0`, spherical shells) take
the auxiliary shells far from a shell pair through the pair's multipoles of up to degree 16 about the nearest auxiliary
centre (as in MARI-J, doi:10.1063/1.1567253). The value is the relative accuracy per integral (below 1, otherwise `std::invalid_argument`; values below 1e-16 count as 1e-16).
With diffuse functions of high angular momentum the error can be larger: def2-QZVPPD water clusters had up to 16 times the value
at 1e-12 and about the value at 1e-9. With an orbital shell of l >= 5 (h) in the basis it has no effect. J stays the adjoint of gamma
and independent of the thread count. 198 atoms def2-SVP: a fifth of the integrals is left. There is no C interface.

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
The results are bit-identical to the in-memory object.

On a slow (network) disk writing that file can take longer than the SCF with `build_jk`. An overload of `create_streaming`
takes a `bite::StreamWrite` whose `max_seconds` limits the time spent writing (C:
`bite_stored_jk_create_streaming_limited`). As soon as the measured rate shows that the file would take longer, the
partial file is removed and the call returns `nullopt` with `limit_exceeded = true` and the rate in `reason`; use `build_jk`
then. With a limit the data are flushed to the disk while they are written, so that the page cache does not hide its
speed. The default is no limit.

`save` and `create_streaming` write to a temporary file `<path>.<pid>-<n>.tmp` next to `path` and rename it at the end. It is
removed after an error, but a killed process leaves it behind and no later run removes it: delete such files by hand.

For larger molecules part of the integrals is kept in single
precision within the same error bound (section 11.3). The snippet was compiled against an installed BITE with the
toolchain of section 1 and run (0 warnings).
