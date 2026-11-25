# gtoint — coordinator status

Resume file for the coordinating session. Plan: `C:\Users\Daniel\.claude\plans\i-want-you-to-smooth-dolphin.md`.
Rules: coordinator only briefs/checks/commits; subagents implement (haiku = mechanical, sonnet =
build/IO/tests/drivers, opus = numerics). Budget: stop launching above 65% of either weekly limit.
Build/test entry point: `tools\build.ps1 -Preset win-clang-release [-BuildDir ..] -Test [-Filter ..]`
(each agent uses its own `-BuildDir build\t-<name>`; ctest entries are `<kind>.<test file stem>`).

## Done (all committed on `main`, suite green)
- Step 0: NoSpherA2 builds (`D:\NoSpherA2_work\build_win.cmd configure|build`, preset
  `release-windows-tests`, needs `RUNNER_TEMP`); 32 libcint tests pass.
- Toolchain (.mambaenv: clang-cl 22.1.8, MKL 2026.2, intel-openmp), CMake skeleton, doctest.
- `docs/literature.md` (64 verified references).
- `include/gtoint/basis.hpp` (Shell/Basis/ShellView, conventions), `basis_io.hpp` (g94 reader,
  `make_basis`), `data/basis/*.gbs` (11 sets), `tests/common/molecules.hpp`.
- `src/math/boys.*` (max rel. err 1.4e-15), `src/math/cart2sph.*` (matches libcint tables).
- `cmake/LibcintRef.cmake` (`cint_ref`, test-only), `reference/libcint_adapter.*` (reference
  integrals in gtoint layout), `tests/common/{compare,random_shells}.hpp`.
- `src/md/hermite.*` (E, R incl. erf/erfc), `src/integrals/kernels.hpp` (final kernel interface),
  `one_electron.cpp` (S, T, V, multipoles ≤ 4) — within 1e-12 of libcint; libcint itself loses
  digits for la+lb > 8 (tests use a looser bound there, plus a double-double reference).

## Running
- `src/integrals/coulomb_2c3c.cpp`, `overlap_3c.cpp` (+ ref tests) — opus agent.
- `src/integrals/coulomb_4c.cpp` (+ ref test) — opus agent.

## Next
- Wave 6 (parallel): (a) public Engine + whole-tensor drivers with OpenMP + C ABI (`gtoint.h`) +
  install/find_package example; (b) property tests (rotation/translation invariance, symmetry,
  finite differences) for all classes; (c) golden data generator + tests; (d) benchmark harness vs
  libcint (`bench/`, JSON + `tools/compare_bench.py`), baseline numbers into `docs/benchmarks.md`.
- Speed phase (from the literature review): keep McMurchie–Davidson everywhere; shell-pair data
  in SoA layout; batch shell sets per angular-momentum class with SIMD; Schwarz + SQV_l distance
  estimator for 3c; primitive screening; table Boys for scalar, table-free form for SIMD/NEON;
  Ahlrichs-OS for explicit (ab|P) only if benchmarks demand.
- Then: J-build / RI-fit drivers, first derivatives; second test/fix round (ASan, full matrix,
  aarch64 syntax check, Linux/mac presets).

## Conventions fixed
- Kernels integrate unnormalised cartesian primitives × internal coefficient; cart→sph matrix maps
  to r^l Y_lm (orthonormal real Y_lm, m = −l…l). Cartesian order lexicographic.
- Output row-major in argument order, last index fastest; operator components first; inside a
  shell contraction slowest, angular fastest. (ab|P) is [mu][nu][P].
- Nuclear = −Σ q_C/|r−R_C|; omega: 0 → 1/r, >0 → erf, <0 → erfc (libcint sign).

## Technical follow-ups (for the fix round)
- `docs/libcint_accuracy_notes.md`: independent check found libcint `int3c1e` loses accuracy
  smoothly with L (up to 5e-4 relative on non-negligible (6,1,7) blocks; hard-coded EXPCUTOFF=60
  in `cint3c1e.c`), not a cliff at L=7 — correct the wording in `tests/ref/test_overlap_3c.cpp`.
- Same check: gtoint `overlap_3c` itself reached 2.6e-10 relative on an extreme random (7,7,0)
  case and 2.2e-9 absolute on (6,6,6) — investigate cancellation (scripts in `tools/libcint_check`).
- (10,10|10,10) 4c block (L=40) untested (150 MB block).

## Open issues for Daniel
- FYI (no action needed for gtoint): NoSpherA2 uses libcint `int3c1e_sph`; see the accuracy
  note above if high-l auxiliary functions are used with it.
