# gtoint — coordinator status

Resume file for the coordinating session. Plan: `C:\Users\Daniel\.claude\plans\i-want-you-to-smooth-dolphin.md`.
Rules: coordinator only briefs/checks/commits; subagents implement (haiku = mechanical, sonnet =
build/IO/tests/drivers, opus = numerics). Budget: stop launching above 65% of either weekly limit.
Build/test entry point: `tools\build.ps1 -Preset win-clang-release [-BuildDir ..] -Test [-Filter ..]`.

## Done
- Wave 1: toolchain (.mambaenv: clang-cl 22.1.8, MKL 2026.2, intel-openmp), CMake skeleton,
  doctest, `tools/build.ps1`; literature review `docs/literature.md`.
- CMake: one ctest entry per test file (`<kind>.<stem>`), tests see `src/`, `tests/`, `reference/`.

## Running
- Step 0: NoSpherA2 build (agent, in `D:\NoSpherA2_work`).
- Wave 2: `cmake/LibcintRef.cmake` + `tests/ref` smoke; `include/gtoint/basis.hpp` + `src/core`;
  `src/math/boys.*`; `src/math/cart2sph.*`.

## Next
- Wave 3: basis readers (CSV/g94 → `data/basis`), libcint adapter in `reference/`, MD kernels
  (Hermite E, R) in `src/md`.
- Wave 4: 1e integrals (S, T, V, multipoles) + property tests. Wave 5: 2c/3c, 4c.
- Wave 6: Engine/drivers/C ABI, golden data, benchmark harness.
- Speed phase (decisions from the literature review): keep McMurchie–Davidson everywhere, batch
  shell sets per angular-momentum class with SoA pair data and SIMD; Ahlrichs-OS for explicit
  (ab|P) only if benchmarks demand; SQV_l distance estimator + Schwarz for 3c screening;
  table Boys for scalar, table-free form for SIMD/NEON.

## Conventions fixed
- Kernels integrate unnormalised cartesian primitives × internal coefficient; cart→sph matrix maps
  to r^l Y_lm (orthonormal real Y_lm, m = −l…l). Internal coefficient = user × N_rad (sph) or
  N_cart (x^l-normalised) × contraction renormalisation. Cartesian order lexicographic.
- Native output row-major; inside a shell contraction slowest, angular fastest.

## Open issues for Daniel
- none
