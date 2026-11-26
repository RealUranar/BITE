# BITE – handover for the next agent

Written 2026-11-26 by the coordinating session that ran the project from the first request to tag
`speed-4`. Read this file first, then `docs/STATUS.md`. Results and findings are in `REPORT.md`.

`REPORT.md` is also published as a private artifact: https://claude.ai/artifact/9boo22hJDhbx3hUqqkPeAP
(only Daniel can open it unless he shares it). The page is generated from `REPORT.md`:
`py -3.11 tools\report\build_report.py REPORT.md tools\report\template.html <out.html>` (needs the
`mistune` module, which is installed), then publish `<out.html>` to that artifact URL. The chart
numbers at the top of the page are a list inside `build_report.py`; update them when the
benchmarks change.

## 1. State in one paragraph

`bite` (BITE, Basis-function Integral Engine; called `gtoint` until 2026-11-26) is a C++20 library for molecular integrals over contracted Gaussian
basis functions, in `D:\Claude_Integration`. All five steps of the approved plan are finished:
NoSpherA2 compiled, literature review, prototype checked against libcint, speed work, second
test/fix round. The repository is local only (`main`, 29 commits, tags `prototype-v0`, `speed-2`,
`speed-3`, `speed-4`; HEAD is one status commit after `speed-4`), the working tree is clean, no
agents or builds are running. Last full verification by the coordinator, on commit `8632ad7`:
default build 57/57 tests, shared build 58/58, OpenMP off + BLAS none 57/57, 0 warning lines.
Nothing is owed to the project owner right now. Wait for a request before starting new work.

## 2. Who you work for and how

The project owner is Daniel. His standing instructions (first message of the project, still valid):

- **You are coordinator and checker.** Subagents do the implementation and the grunt work. You
  write briefs, run the acceptance command yourself, and commit.
- **Use the cheapest model that fits the task.** Used so far: haiku for mechanical work (builds,
  log extraction, data conversion); sonnet for build system, I/O, tests, drivers, documentation;
  opus for numerics (Boys, recursions, SIMD kernels, screening, derivatives).
- **Do not read long output yourself.** Extract with scripts or `Select-String`. `tools\build.ps1`
  and `tools\run_bench.ps1` already print compact summaries and write full logs to files.
- **Budget:** at most 70 % of the weekly usage. Check usage before each wave of agents; start no
  new wave above 65 % of either weekly limit (all models, Fable). At the last check: 29 % all
  models, 16 % Fable (week resets 2026-11-29).
- **5-hour limit:** if it is nearly reached, create a one-time scheduled task at the reset time
  that resumes from `docs/STATUS.md`.
- **Ask as few questions as possible.** Blockers only Daniel can resolve go into `docs/STATUS.md`
  under "Open issues for Daniel"; continue with everything else.
- **Git:** local commits at verified milestones, nothing pushed, no remote. Commit messages end
  with the co-author line your session's instructions give.
- **NoSpherA2** (`D:\NoSpherA2_work`) may be edited freely, but the bite interface must not be
  tailored to it. libcint is a test and benchmark dependency only; it must never be linked into
  the shipped library (a ctest entry checks the symbols).
- **Platforms:** Windows first. Linux and macOS come "at a later time". On 2026-11-26 Daniel was
  offered a Linux build in WSL and answered "Not now". Do not start it unasked.

Decisions Daniel made during planning: scope extras are first derivatives, range-separated
Coulomb, and contracted drivers (no relativistic or spinor integrals); toolchain is an own
micromamba environment inside the project; interface is C++ plus a C ABI; MKL and Intel OpenMP
are allowed but must stay optional. The approved plan is at
`C:\Users\Daniel\.claude\plans\i-want-you-to-smooth-dolphin.md`. Its download approval covered:
micromamba and conda-forge packages, NoSpherA2 configure-time downloads, the doctest header, basis
sets from Basis Set Exchange, literature search. Anything else that downloads or installs needs a
new approval (this includes a newer CMake, Ninja or clang inside WSL).

What worked well in practice:

- One brief per agent with: goal, files it owns, files it must not touch, its own build directory
  (`-BuildDir build\<letter>-<name>`), one acceptance command, a report limit of 150–200 words.
- Agents in one wave own disjoint files. Two agents that edited the same header in parallel
  produced a temporarily broken tree once; let one finish, or give the shared file to one of them.
- Agent reports are claims. Re-run the acceptance command on the final tree before committing.
  One agent reported failures that came from another agent's half-edited tree.
- Agents sometimes send duplicate or late "finished" notifications. Check `git status` and running
  processes; if nothing changed, ignore them.
- Benchmarks are only comparable on an idle machine. Never benchmark while another agent builds.

## 3. Machine and toolchain

- Windows 11, i9-13900 (8 P-cores = logical CPUs 0–15, 16 E-cores = 16–31; AVX2, no AVX-512),
  128 GB RAM.
- Compiler: clang-cl 22.1.8 + lld in `.mambaenv\llvm`; MKL 2026.2 and intel-openmp in
  `.mambaenv\env` (both git-ignored; recreate with `cmake -P cmake/Bootstrap.cmake`, which
  downloads micromamba and installs `environment.yaml` and `environment-llvm-win.yaml`).
- Visual Studio 2022 Community supplies the SDK and linker environment. `tools\build.ps1` calls
  `vcvars64.bat` itself; a plain shell without it fails at `mt.exe`.
- CMake 3.26 and Ninja; doctest is vendored in `third_party/doctest`.
- `python` on PATH is Python 2.7. Use `py -3.11` (has numpy and scipy; no mpmath, no pyscf — the
  high-precision reference scripts use only the standard `decimal` module).
- The `.mambaenv\llvm` directory is deliberately not on the run-time PATH: its `libomp.dll` must
  never be loaded next to `libiomp5md.dll`.
- Compiler flags of note: `-ffp-contract=off`, no fast-math. Results are bit-identical for any
  thread count; keep it that way.
- WSL Ubuntu 22.04 exists with g++ 11.4 and cmake 3.22 (too old for the presets), no Ninja, no
  clang.
- `vctip.exe` (Visual Studio telemetry, started by the MSVC tools) can outlive a build by minutes.
  `tools\build.ps1` therefore waits only for the cmake/ctest process itself, not for its
  descendants (it used to hang; fixed 2026-11-26). If another script waits on a whole process
  tree and hangs after a build, a leftover `vctip.exe` is the likely cause.
- PowerShell tool quirk: `git commit` sometimes reports exit code 255 although the commit
  succeeded. Confirm with `git log --oneline -1`.

## 4. Commands

Build and test (the only entry point agents should use):

```powershell
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Preset win-clang-release -Test
```

Options: `-BuildDir <dir>`, `-Target <t>`, `-Label <unit|properties|ref|golden|stress|install>`,
`-Filter <regex>`, `-Clean`, `-CMakeArgs "-DBITE_OPENMP=OFF -DBITE_BLAS=NONE"`. ctest names are
`<kind>.<test file stem>`. A full default run takes about 3 minutes of test time.

The three configurations the coordinator checks before a commit that touches library code:

```powershell
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -BuildDir build\v-default -Test
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -BuildDir build\v-shared -Test -CMakeArgs "-DBITE_BUILD_SHARED=ON"
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -BuildDir build\v-noomp -Test -CMakeArgs "-DBITE_OPENMP=OFF -DBITE_BLAS=NONE"
```

Expected: 57/57, 58/58 (the shared build adds `examples.python_ctypes`), 57/57.

Benchmarks (the script switches `BITE_BUILD_BENCH` on in the build directory and builds first):

```powershell
powershell -ExecutionPolicy Bypass -File tools\run_bench.ps1 -BuildDir build\t-bench -Label mylabel -Suite all -Compare speed-4-all
```

Suites: `1e 2c 3c 4c micro batch mt deriv contracted all`; `-Pin <cpu>` pins a single-thread run;
`-Quick` shortens it. Results go to `bench/results/<label>.json`; only `baseline-prototype.json`
and `speed-*.json` are tracked. Ratio = bite time / libcint time, below 1 means bite is faster.

Other tools: `tools\regen_golden.ps1` (regenerate `data/golden` from libcint), `tools/boys_ref.py`,
`tests/stress/hp_ref.py`, `tests/stress/erfc_boys_ref.py` (high-precision references),
`tools/gen_cart2sph.py`, `tools/gen_gauss_hermite.py` (generated tables), `tools/libcint_check`
(the independent libcint accuracy scan).

NoSpherA2: `D:\NoSpherA2_work\build_win.cmd configure|build`; 32 libcint tests pass there.

The `build\` directory holds about 65 old per-agent build trees (git-ignored, many GB). They can
be deleted; ask Daniel first if disk space is not a problem he raised.

## 5. Where things are

| Path | Content |
|---|---|
| `include/bite/` | Public API: `basis.hpp`, `basis_io.hpp`, `engine.hpp` (per-thread shell blocks), `drivers.hpp` (whole tensors, `ExecOptions`, `Screening`, `release_memory`), `derivatives.hpp`, `density_fitting.hpp`, `fock.hpp`, `bite.h` (C ABI), `bite.hpp` (umbrella) |
| `src/core` | Basis, shells, normalisation, `portability.hpp` |
| `src/math` | Boys function (scalar, SIMD, erfc variant `boys_erfc.*`), cart→sph, Gauss–Hermite tables, `simd.hpp` (widths 4/2/1), `linalg.*` (MKL or fallback) |
| `src/md` | McMurchie–Davidson pieces: E coefficients, Hermite R integrals, batched/scaled variants |
| `src/integrals` | Kernels per class, `pair_data.*` (shell-pair data), `workspace.hpp`, derivative kernels |
| `src/drivers` | Threaded drivers, `screening.*`, `parallel.hpp` (cost model, task scheduling), contracted 3c (J-engine), `jk_direct.cpp`, derivative drivers |
| `src/capi` | C ABI implementation, `capi_common.hpp` |
| `tests/unit`, `tests/properties` | No libcint needed |
| `tests/ref` | Comparison with libcint through `reference/libcint_adapter.*` |
| `tests/golden`, `data/golden` | Stored libcint results; run without libcint |
| `tests/stress` | `bite_stress`: random cases against a copy of the `prototype-v0` kernels (the oracle) |
| `bench/` | `bite_bench` and tracked results |
| `examples/` | C++, C, density fitting, gradient, Python ctypes; Fortran sketch (never compiled) |
| `data/basis` | Gaussian94 basis files from Basis Set Exchange |
| `docs/` | `STATUS.md` (resume file, keep current), `guide.md`, `conventions.md`, `migrating_from_libcint.md`, `literature.md`, `verification.md`, `benchmarks.md`, `libcint_accuracy_notes.md`, `implementation.md` (how every speed-up and screening works, with formulas and verbatim code), `pitfalls.md` (usage mistakes that give wrong numbers) |
| `tools/report/` | `check_excerpts.py` (verifies that the code excerpts in `implementation.md` and `pitfalls.md` are still verbatim source; run it after changing code those documents quote, and update line numbers), page generator for the report artifact |

Build options: `BITE_OPENMP` (OFF, SYSTEM, LLVM, IOMP), `BITE_BLAS` (NONE, MKL, ACCELERATE,
OPENBLAS), `BITE_ARCH` (portable, x86-64-v3, native), `BITE_BUILD_SHARED`,
`BITE_BUILD_TESTS`, `BITE_BUILD_BENCH`, `BITE_WITH_LIBCINT_REF` (default ON on Windows,
uses `D:/NoSpherA2_work/libcint` with NoSpherA2's clang-cl patch step, see
`cmake/LibcintRef.cmake`). Presets: `win-clang-release`, `win-clang-debug`, `win-clang-asan`;
`linux-clang-release`, `linux-gcc-release`, `macos-clang-release` exist but were never configured.

## 6. Conventions that must not change silently

Full text: `docs/conventions.md`. Golden data, the C ABI and every test depend on these.

- Kernels integrate unnormalised cartesian primitives times an internal coefficient. Spherical
  functions are r^l Y_lm with orthonormal real Y_lm, m = −l … l. Cartesian order is
  lexicographic.
- Output is row-major in argument order, last index fastest; operator and derivative components
  come first; inside a shell, contraction is the slow index and the angular index the fast one.
  (ab|P) is `[mu][nu][P]`.
- Nuclear attraction is −Σ q_C / |r − R_C|.
- `omega`: 0 gives 1/r, positive gives erf(ω r)/r, negative gives erfc(|ω| r)/r (libcint's sign).
- Shell letters are `SPDFGHIKLMN` (no J; K is l = 7, L is l = 8). In a basis file, `L` with three
  columns is an SP shell, with two columns it is l = 8; `SP` is always an sp shell.
- Screening: rigorous Schwarz bound, default threshold 1e-14; `Screening::off()` is exact.
- C ABI: one thread-local `bite_last_error()`; every driver is
  `(handles, parameters, input arrays with exact lengths, double* out, int64_t nout, const bite_exec_options* opts)`;
  `opts = NULL` means defaults; `out = NULL, nout = 0` is a size query; counts, indices and sizes
  are `int64_t`; `int` only for status, l, per-shell counts, Z, threads, enums.
- The library keeps per-thread workspaces (up to 64 MiB each), a pair-data pool (256 MiB) and a
  4c scratch buffer (up to 512 MiB) between calls; `bite::release_memory()` /
  `bite_release_memory()` frees them.

## 7. Results to know (details in `REPORT.md` and `docs/benchmarks.md`)

Single thread, time relative to libcint with its optimiser: one-electron 0.13–0.89, (P|Q)
0.83–0.87, (ab|P) 0.43–0.62, three-centre overlap 0.62, (ab|cd) 0.43–0.56. Density-contracted
three-centre drivers are several times faster than a libcint loop. J+K build 0.66–0.85 of libcint.
Agreement with libcint and the oracle is 1e-10 relative or better for every class
(`docs/verification.md`).

Still slower than libcint: single uncontracted high-l blocks called through the engine,
(dd|f) 1.37 and (ff|g) 1.03; the same blocks for `int3c2e_ip1`, 1.72 and 1.97 (the derivative
pair data is set up per call; the drivers do not have this cost).

## 8. Open items, in the order I would take them if asked

None of these has been requested. Do not start them without a request from Daniel.

1. **Linux.** Install a current CMake, Ninja and clang in WSL (needs approval), configure
   `linux-gcc-release` and `linux-clang-release`, run the whole suite including the libcint
   reference tests (libcint must be built there through the FetchContent fallback in
   `cmake/LibcintRef.cmake`, which has never run). So far only a direct g++ 11 build of
   unit, properties and golden tests ran in WSL (30/30).
2. **macOS, OpenBLAS, Accelerate, ARM64.** Never run. ARM64 passed a syntax-only compile; the
   SIMD code was only executed on x86 at widths 4, 2 and 1. `BITE_BLAS=OPENBLAS` and
   `ACCELERATE` only link the library: `src/drivers/linalg.cpp` calls MKL or the built-in
   routines, so the cblas/LAPACK calls still have to be wired for them.
3. **C options struct.** A zero-initialised `bite_exec_options` is accepted and means screening
   off (`BITE_SCREEN_OFF` is 0); any positive threshold is accepted unchecked. Documented in
   `docs/pitfalls.md` (A1). A size or version field would catch it but changes the ABI; Daniel
   has not been asked.
4. **Speed.** Derivative pair-data set-up for single-block `ip1` calls; `build_jk` 8-thread
   efficiency (64–74 %, the loss is inside the chunk work, no simple fix was found); a batched
   three-centre overlap list entry like the one (ab|P) has.
5. **Numerics.** The full (10,10|10,10) block was not compared (the oracle is too slow; one l = 10
   block per class agrees to 4e-13). erfc with ω² far above the exponents at high angular momentum
   loses digits in the McMurchie–Davidson contraction itself; documented in
   `docs/verification.md`, no fix attempted.
6. **C++ API details left as they are:** `int natom` and atom indices versus `size_t`; Engine
   `overlap(a,b,c)` versus driver `overlap_3c`; argument order of `fit_density`; `ShellPair` as
   `uint32_t`; no `[[nodiscard]]`. Change only if Daniel asks; each one breaks source
   compatibility.
7. **Name.** Settled on 2026-11-26: BITE, namespace `bite`, C prefix `bite_`, CMake `bite::bite` and
   options `BITE_*` (renamed from the placeholder `gtoint` in one commit).
8. **Fortran example** in `examples/fortran_overlap` was never compiled (no Fortran compiler on
   the machine).

For Daniel's information, no action in bite: libcint's `int3c1e_sph`, which NoSpherA2 uses,
loses accuracy with angular momentum (up to about 5e-4 relative on some (6,1,7) blocks), see
`docs/libcint_accuracy_notes.md`.

## 9. Before you change code

- Run the default suite first to confirm the starting point (57/57).
- For every speed change: full tests, then a benchmark with `-Compare speed-4-all` on an idle
  machine. Keep the generic prototype kernels in `tests/stress` as the oracle; do not "optimise"
  them.
- For every numerics change: `-Label stress`, `-Label ref`, `-Label golden`. If golden data
  changes, find out why before regenerating it.
- Update `docs/STATUS.md` at every milestone: it is what a restarted session reads. Tag states
  that have a complete benchmark set (`speed-N`).
- Persistent notes of the previous coordinator are in
  `C:\Users\Daniel\.claude\projects\D--Claude-Integration\memory\` (`coordinator-workflow.md`,
  `gtoint-project.md`); the full transcript is
  `C:\Users\Daniel\.claude\projects\D--Claude-Integration\1e41a972-48b1-46e0-9f3a-306e85d6e1e7.jsonl`
  (very large; search it, do not read it).
