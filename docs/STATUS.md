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

## Running (speed phase)
- opus: `src/integrals/pair_data.*` (ShellPairData, primitive screening) + fast (a|b), (ab|c)
  kernels + 2c/3c drivers. Build dir `build\t-fast3c`, bench pin 6. Target ratio ≤ 1.0.
- opus: `src/math/simd.hpp`, `boys_simd.*`, `src/md/hermite_batch.*`, batched nuclear attraction.
  Build dir `build\t-simd`, bench pin 10.

## Next
- Fast 4c kernel on ShellPairData (bra × ket pair data, primitive screening, early contraction).
- Batched + screened drivers: (ab| pair × all aux primitives of one l (SIMD batch), Schwarz +
  distance (SQV_l) screening with on/off error tests; 1e overlap/kinetic and ∫abc speed-ups.
- Contracted drivers: J build, RI fitting vector (no 3-index storage); MKL where it pays.
- First derivatives (all classes) vs libcint `*_ip*` + finite differences.
- Fix round: items below, ASan preset, full matrix, aarch64 syntax check, Linux/mac presets,
  user guide in `docs/`, final benchmark table.

## Conventions fixed
- Kernels integrate unnormalised cartesian primitives × internal coefficient; cart→sph matrix maps
  to r^l Y_lm (orthonormal real Y_lm, m = −l…l). Cartesian order lexicographic.
- Output row-major in argument order, last index fastest; operator components first; inside a
  shell contraction slowest, angular fastest. (ab|P) is [mu][nu][P].
- Nuclear = −Σ q_C/|r−R_C|; omega: 0 → 1/r, >0 → erf, <0 → erfc (libcint sign).

## Technical follow-ups (for the fix round)
- Correct the wording about libcint `int3c1e` in `tests/ref/test_overlap_3c.cpp` (error grows
  smoothly with L, hard-coded EXPCUTOFF=60; not a cliff at L=7) — see the accuracy notes.
- gtoint `overlap_3c` reached 2.6e-10 relative on an extreme random (7,7,0) case and 2.2e-9
  absolute on (6,6,6) — investigate cancellation (scripts in `tools/libcint_check`).
- (10,10|10,10) 4c block (L=40) untested (150 MB block).
- Multipole orders 3–4 only checked by identities, not against libcint `int1e_rrr/rrrr`.

## Open issues for Daniel
- FYI (no action needed for gtoint): NoSpherA2 uses libcint `int3c1e_sph`; its accuracy degrades
  with angular momentum (up to ~5e-4 relative on some (6,1,7) blocks in a random scan) — see
  `docs/libcint_accuracy_notes.md`.
