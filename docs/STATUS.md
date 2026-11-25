# gtoint — coordinator status

Resume file for the coordinating session. Plan: `C:\Users\Daniel\.claude\plans\i-want-you-to-smooth-dolphin.md`.
Rules: coordinator only briefs/checks/commits; subagents implement (haiku = mechanical, sonnet =
build/IO/tests/drivers, opus = numerics). Budget: stop launching above 65% of either weekly limit.
Build/test: `tools\build.ps1 -Preset win-clang-release [-BuildDir ..] -Test [-Filter ..] [-CMakeArgs ..]`
(each agent uses its own `-BuildDir build\t-<name>`; ctest entries are `<kind>.<test file stem>`).
Benchmark: `tools\run_bench.ps1 [-BuildDir ..] -Label <name> [-Suite ..] [-Pin <cpu>]` (ratio =
gtoint/libcint, compares against `bench/results/baseline-prototype.json`); table in `docs/benchmarks.md`.

## Done (all committed on `main`, tag `prototype-v0`; full suite green: unit, ref, properties, golden, install)
- Step 0: NoSpherA2 builds (`D:\NoSpherA2_work\build_win.cmd configure|build`); 32 libcint tests pass.
- Toolchain (.mambaenv: clang-cl 22.1.8, MKL 2026.2, intel-openmp), CMake skeleton, doctest.
- `docs/literature.md`; `docs/libcint_accuracy_notes.md` (independent libcint accuracy check).
- Core: `basis.hpp`, `basis_io.hpp`, `data/basis/*.gbs`, Boys, cart→sph, MD primitives.
- Kernels (generic MD prototype): S, T, V, multipoles ≤ 4, (a|b), (ab|c), ∫abc, (ab|cd), erf/erfc.
- Public API: `engine.hpp`, `drivers.hpp` (OpenMP), C ABI `gtoint.h`, install + `find_package`,
  examples (C and C++), `install.consumer` test.
- Tests: libcint reference tests, property tests, golden data (38 sets; run without libcint).
- Benchmark harness + baseline: prototype is 4–6× slower than libcint (single thread), 47× for
  contracted water/cc-pVTZ 4c (no primitive screening yet), 0.3× (faster) for nuclear attraction.

## Speed phase so far (tag `speed-2`, 35/35 tests, `bench/results/speed-2.json`)
Single-thread time relative to libcint (with CINTOpt): overlap 0.68, kinetic 0.43, nuclear 0.13,
dipole 0.89, second moment 0.78, (P|Q) 0.85–0.88, (ab|P) 0.76–0.94, ∫abP 0.64, (ab|cd) 0.63–0.75
(water/cc-pVTZ was 47× before). Means: ShellPairData + primitive screening (`pair_data.*`),
solid-harmonic Hermite kets, early contraction, batched SIMD Boys/R (`boys_simd.*`,
`hermite_batch.*`, `simd.hpp` widths 4/2/1), Gauss–Hermite quadrature for 1e and ∫abc
(`one_body_gh.cpp`, `overlap_pair.*`; also fixed the ∫abc cancellation: now ≤ 1.2e-14).
Remaining weak micro classes: (pp|pp) K=1 1.37, (pp|d)/(dd|f) K=1 ~1.4 (per-call overhead).

## Running
- opus: screened + multithreaded drivers (`src/drivers/screening.*`, `drivers.cpp`), packed 3c
  output, `mt` benchmark suite vs libcint OpenMP loop. Build dir `build\t-drv`, bench pin 6.
- opus: first derivatives, all classes (`include/gtoint/derivatives.hpp`, `src/integrals/deriv_*`,
  `src/drivers/deriv_*`, `reference/libcint_adapter_deriv.*`). Build dir `build\t-deriv`.

## Next
- Contracted drivers on top of the screening infrastructure: γ_P = Σ D_ab (ab|P), J_ab = Σ c_P
  (ab|P), RI density fit (solve (P|Q) c = γ; Coulomb or overlap metric), direct J/K build from
  4c with density screening; MKL (dpotrf/dgemm) with fallback. New files
  `include/gtoint/density_fitting.hpp`, `src/drivers/contracted*.cpp`.
- Fix round: items below, ASan preset run, width-1/2 SIMD builds, `GTOINT_OPENMP=OFF` build,
  aarch64 syntax check, Linux/mac presets, user guide (`docs/guide.md`), final benchmark table in
  `docs/benchmarks.md`, re-generate golden data check, code-review pass over public headers.

## Conventions fixed
- Kernels integrate unnormalised cartesian primitives × internal coefficient; cart→sph matrix maps
  to r^l Y_lm (orthonormal real Y_lm, m = −l…l). Cartesian order lexicographic.
- Output row-major in argument order, last index fastest; operator components first; inside a
  shell contraction slowest, angular fastest. (ab|P) is [mu][nu][P].
- Nuclear = −Σ q_C/|r−R_C|; omega: 0 → 1/r, >0 → erf, <0 → erfc (libcint sign).

## Technical follow-ups (for the fix round)
- (10,10|10,10) 4c block (L=40) untested (150 MB block).
- SIMD code tested at widths 4/2/1 on x86 only; no real ARM64/NEON build yet.
- `docs/benchmarks.md` still shows only the prototype baseline table — refresh at the end.

## Open issues for Daniel
- FYI (no action needed for gtoint): NoSpherA2 uses libcint `int3c1e_sph`; its accuracy degrades
  with angular momentum (up to ~5e-4 relative on some (6,1,7) blocks in a random scan) — see
  `docs/libcint_accuracy_notes.md`.
