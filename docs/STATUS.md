# BITE: current state and how to work on it

Describes `main` as of 2026-12-31 (97a3c03, pull requests up to #59). Edit this file in place when something here
changes; it is not a log. What happened when is in the git history, the pull requests and `docs/history/`.

## State

- All planned integral classes, first derivatives, exact Hessians and the density-contracted drivers are on `main`; the
  list is in the [README](../README.md#what-it-computes).
- There is no release and no compatibility between versions. [breaking-changes.md](breaking-changes.md) says what a
  consumer has to change. The last commit marked there as a cut is e19d112 (#53); C++ code built against it must be
  recompiled completely, because `ExecOptions` and `FitOptions` grew.
- Consumers: DUSK and NoSpherA2, both with BITE as a git submodule.

## Continuous integration

`.github/workflows/ci.yml` builds and tests every pull request and every push to `main`:

| job | configuration | libcint comparison |
|---|---|---|
| `linux-gcc` | Ubuntu 24.04, GCC 13, libgomp, no BLAS | yes |
| `linux-clang` | Ubuntu 24.04, clang 18, OpenMP off, no BLAS; the only job that builds the run-time AVX2 kernels | no |
| `windows-clang-cl` | Windows Server 2022, clang-cl 19, LLVM OpenMP, no BLAS | yes |
| `macos-appleclang` | macOS 26, Apple clang 21, Accelerate, OpenMP off, universal binary | yes |
| `macos-intel` | macOS 26 on an Intel Mac: the unit tests of that universal binary as x86-64 | no |

CI does not cover MKL, Intel OpenMP, OpenBLAS, the shared library or the sanitizers. Run those by hand (below) before a
change that touches them. `cache-cleanup.yml` removes old build caches every night.

## Open

- [#4](https://github.com/RealUranar/BITE/issues/4): configurations that have never run. Left: Homebrew GCC, a shared
  build and a parent project on macOS, running on Windows ARM64.
- [#17](https://github.com/RealUranar/BITE/issues/17): the metric-response parts of the RI-J/K second derivatives
  (`ri_jk_hessian`, `ri_jk_deriv`). The integral Hessians they are made of exist.
- Until January 2027 the x86-64 unit tests ran under Rosetta, and in 5 of 40 runs one bit-for-bit comparison failed, each
  time another one (`unit.test_screening` twice, `unit.test_release_memory` twice, `unit.test_jk_window_stress`). Native runs
  never showed it: 0 of 42 on arm64, 0 of 52 on Linux x86-64 with clang. Probably Rosetta
  ([another project](https://github.com/kinggs/pocket-instruments/pull/268) saw equal numbers compare as unequal there), but
  not proven. A failure of this kind in `macos-intel` or any other job would speak against it: keep its log.
- Known accuracy limits: [verification.md](verification.md#known-limitations). Speed ideas and `shortcut:` places in the
  code: [optimization-backlog.md](optimization-backlog.md).

## Build, test, benchmark

Building is described in the [README](../README.md#building). On Windows:

```powershell
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -BuildDir build\v-default -Test
```

`-Target`, `-Label unit|properties|ref|golden|stress|install|docs|tools`, `-Filter <regex>` and `-CMakeArgs` narrow it
down. A test is named `<kind>.<test file without .cpp>`. This runs the default, the shared and the OpenMP-off / no-BLAS build
and the check of the code excerpts one after another:

```powershell
powershell -ExecutionPolicy Bypass -File tools\verify3.ps1
```

Benchmarks: `tools\run_bench.ps1` (one build against libcint) and `tools/bench_ab.py` (two builds against each other), see
[benchmarks.md](benchmarks.md#reproduce).

### Benchmark rules

- A claim "faster" or "slower" needs both builds in the same sitting, in alternating rounds, with the number of rounds and a
  95 % interval. An interval that contains 1 is "no difference".
- Use an idle machine or an exclusive node, and do not build on it meanwhile. State the load otherwise.
- Do not compare with a number from an earlier run or from another machine.
- Tests never compare wall time.

## Rules for changes

- Definitions that must not change silently: [conventions.md](conventions.md). Golden data, the C ABI and every consumer
  depend on them.
- Results are bit-identical for every thread count. Keep `-ffp-contract=off` and no fast-math.
- libcint is a test and benchmark dependency only and must never be linked into the library (a test checks the symbols).
- The kernels in `tests/stress/oracle` are the independent reference of the stress test: do not optimise them.
- A numerics change needs the labels `stress`, `ref` and `golden`. If golden data change, find out why before regenerating
  them with `tools\regen_golden.ps1`.
- In the same commit: an entry in [breaking-changes.md](breaking-changes.md) for a changed interface, a line in
  [verification.md](verification.md) for a new function, a row in [optimization-backlog.md](optimization-backlog.md) for code
  without a speed pass.
- [implementation.md](implementation.md) and [pitfalls.md](pitfalls.md) quote source code with line numbers. After changing
  quoted code run `py -3 tools\report\check_excerpts.py docs\implementation.md docs\pitfalls.md`.
- C++ and C examples in the documents are compiled, and complete programs run, by the test `docs.examples_compile`.

## Where things are

| path | content |
|---|---|
| `include/bite/` | public API; `bite.hpp` includes all of the C++ API, `bite.h` is the C ABI |
| `src/core` | basis, basis files, grid values, CPU detection and run-time kernel choice |
| `src/math` | Boys functions, cartesian to spherical, SIMD types |
| `src/md` | Hermite expansion coefficients and integrals, Gauss-Hermite tables |
| `src/integrals` | kernels per integral class, their derivatives, shell-pair data, ECP |
| `src/drivers` | threaded drivers, screening, J/K, density fitting, Hessians, linear algebra |
| `src/capi` | C ABI |
| `tests/unit`, `tests/properties` | need no reference program |
| `tests/ref` | comparison with libcint |
| `tests/golden`, `data/golden`, `data/pyscf` | stored reference values |
| `tests/stress`, `tests/fuzz`, `tests/alloc` | random cases against an oracle, libFuzzer harness of the C API, failing allocations |
| `bench/` | `bite_bench` and recorded results |
| `docs/bench-*.md`, `docs/history/` | dated records, not updated: benchmark nights, the project log to 2026-12-31, the handover notes to 2026-12-01, the report on the first version |
