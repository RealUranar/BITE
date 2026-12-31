# bite — coordinator status

> **History, not updated.** Log of the project from 2026-11-25 to 2026-12-31. File names, branches and "open" items are those
> of their date. Current state: [../STATUS.md](../STATUS.md).

**Open items are GitHub issues since 2026-11-30:** https://github.com/RealUranar/BITE/issues (#1-#31, labels
`performance`, `platform`, `consumer-request`). New open points go there; this file keeps the history.

Resume file for the coordinating session. Plan: `C:\Users\Daniel\.claude\plans\i-want-you-to-smooth-dolphin.md`.
Rules: coordinator only briefs/checks/commits; subagents implement (haiku = mechanical, sonnet =
build/IO/tests/drivers, opus = numerics). Budget: stop launching above 65% of either weekly limit.
Build/test: `tools\build.ps1 -Preset win-clang-release [-BuildDir ..] -Test [-Filter ..] [-CMakeArgs ..]`
(each agent uses its own `-BuildDir build\t-<name>`; ctest entries are `<kind>.<test file stem>`).
Benchmark: `tools\run_bench.ps1 [-BuildDir ..] -Label <name> [-Suite ..] [-Pin <cpu>]` (ratio =
bite/libcint, compares against `bench/results/baseline-prototype.json`); table in `docs/benchmarks.md`.

## Done (all committed on `main`, tag `prototype-v0`; full suite green: unit, ref, properties, golden, install)
- Step 0: NoSpherA2 builds (`D:\NoSpherA2_work\build_win.cmd configure|build`); 32 libcint tests pass.
- Toolchain (.mambaenv: clang-cl 22.1.8, MKL 2026.2, intel-openmp), CMake skeleton, doctest.
- `docs/literature.md`; `docs/libcint_accuracy_notes.md` (independent libcint accuracy check).
- Core: `basis.hpp`, `basis_io.hpp`, `data/basis/*.gbs`, Boys, cart→sph, MD primitives.
- Kernels (generic MD prototype): S, T, V, multipoles ≤ 4, (a|b), (ab|c), ∫abc, (ab|cd), erf/erfc.
- Public API: `engine.hpp`, `drivers.hpp` (OpenMP), C ABI `bite.h`, install + `find_package`,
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

## Feature/speed work after `speed-2` (tag `speed-3`, 49/49 tests, `bench/results/speed-3.json`)
- Screened multithreaded drivers (`src/drivers/screening.*`, `parallel.hpp`): rigorous Schwarz,
  default threshold 1e-14, `Screening::off()` exact, optional Estimate mode; packed and pair-list
  3c outputs; bit-identical for any thread count. `mt` benchmark suite.
- First derivatives, all classes (`include/bite/derivatives.hpp`): DerivEngine, ip1-style
  drivers, per-atom gradient helpers, C ABI; then sped up (aux-centre derivative as Hermite
  shift, translational invariance, contracted RI-J gradient). `deriv` benchmark suite.
- Density-contracted drivers (`density_fitting.hpp`, `fock.hpp`): `contract_3c_density`,
  `contract_3c_coefficients`, `DensityFitter` (Coulomb/overlap metric, charge constraint,
  pseudo-inverse fallback), `coulomb_matrix_ri`, `build_jk`; `linalg.*` (MKL or fallback).
- Kernel pass 2: batched (ab|P) list entry (`coulomb_3c_batch.cpp`), low-L paths,
  `coulomb_4c_diag`. Single-thread vs libcint now: (ab|P) 0.45–0.68, (ab|cd) 0.44–0.55,
  (P|Q) 0.83–0.86, 1e 0.13–0.89, ∫abP 0.64; still > 1: micro (dd|f) K=1 1.33, (ff|g) K=1 1.03.

## Second test/fix round, part 1 (commits 5a86244 docs, 53267a2 fixes; 53/53 tests)
- Docs: `README.md`, `docs/guide.md`, `docs/conventions.md`, `docs/migrating_from_libcint.md`,
  examples `df_fit`, `gradient`, `c_df` (in the install test), Fortran/ctypes sketches.
- Stress tool `tests/stress` (`bite_stress`, oracle = `prototype-v0` kernels, `stress.smoke`),
  `docs/verification.md`; 5 defects fixed (coincident-centre parity, deriv plan cache OOB at
  l=10, three size overflows).
- Configuration matrix (debug, ASan, UBSan, OpenMP off/LLVM, BLAS none, arch, SIMD width 1/2,
  no libcint, tests off), GCC 11 fixes (WSL: unit/properties/golden 30/30 with plain g++),
  ARM64 syntax check, Linux/macOS presets (untested), `src/core/portability.hpp`.

## Second test/fix round, part 2 (commit e5a71f2; default 55/55, `-DBITE_OPENMP=OFF` 55/55,
## `-DBITE_BUILD_SHARED=ON` 56/56, all run by the coordinator)
- C ABI clean-up: single `bite_last_error`, one driver form with trailing nullable
  `const bite_exec_options*`, checked lengths + size queries (`out=NULL,nout=0`), int64 sizes,
  `fit_info.note`; `_ex` variants removed; `src/capi/capi_common.hpp`.
- `BITE_BUILD_SHARED` (C and C++ exported), `examples.python_ctypes` ctest entry.
- Direct erfc: `src/math/boys_erfc.*` in all R builders (1.8e-14 relative to G_m itself; erfc
  costs 1.3–1.6× erf); `ExecOptions::buffer_bytes` cap for `build_jk`; l=10 aux shells work;
  `ref.test_contracted_fit` tolerance = condition × u; stress class `lmax`.
- Clean benchmark of that state: `bench/results/fix-2-{all,mt,deriv,contracted}.json`.

## Speed pass 3 (commits c745dc1 driver scaling, 8632ad7 J-engine; tag `speed-4`;
## default 57/57, shared 58/58, OpenMP-off/BLAS-none 57/57, run by the coordinator)
- Driver scaling: refitted task cost model, per-thread workspaces/arenas kept between calls
  (`bite::release_memory()` frees them), dense (ab|cd) via packed buffer + streaming stores,
  overlap derivative as one Gauss–Hermite pass, screening in 3c/4c derivative drivers,
  `buffer_bytes` in the C options.
- J-engine (Hermite density / Hermite potential per shell pair) for `contract_3c_density`,
  `contract_3c_coefficients`, `DensityFitter`, `coulomb_matrix_ri`.
- Final numbers (`bench/results/speed-4-{all,mt,deriv,contracted}.json`, idle machine):
  single thread vs libcint: 1e 0.13–0.89, (P|Q) 0.83–0.87, (ab|P) 0.43–0.62, ∫abP 0.62,
  (ab|cd) 0.43–0.56; 8 threads: (ab|P) dense 82 % efficiency, (ab|cd) dense 70 %, ∫abP 76 %
  (all-core clock is lower than single-core; 8 independent jobs ran at about 78 % each, an
  indication, not a ceiling); 32 threads always faster than 8;
  contracted 3c 2–3× faster than dense route, 3.8–6.3× faster than a libcint loop;
  J+K 0.66–0.85 of libcint (1.02 for benzene at 32 threads).
- Still slower than libcint: micro K=1 (dd|f) 1.37 / (ff|g) 1.03; `int3c2e_ip1` K=1 (dd|f)
  1.72 / (ff|g) 1.97 (derivative pair-data set-up per call; drivers unaffected);
  (P|Q) decane single thread 1.18 in the mt suite (ms-scale).

## Next (plan steps 0–4 finished; nothing running; wait for Daniel)
- A new session starts with `HANDOVER.md` (project root); results are collected in `REPORT.md`.
- Linux build in WSL: offered on 2026-11-26, Daniel answered "Not now". Do not start it unasked.
  It would need a newer CMake, Ninja and clang inside WSL (downloads not yet approved).
- Open ideas, none started: derivative pair-data set-up for single-block ip1 calls; `build_jk`
  8-thread efficiency (64–74 %, loss is in the chunk work, no simple fix found); batched ∫abP
  list; real Linux/macOS/ARM64 runs (Daniel: "at a later time").
- Debatable C++ API items left as is (decide only if Daniel asks): `int natom`/atom indices vs
  `size_t`, Engine `overlap(a,b,c)` vs driver `overlap_3c`, `fit_density` argument order,
  `ShellPair` as `uint32_t`, no `[[nodiscard]]`.

## Second machine (Lukas, 2026-11-26)

- Work continues on a second Windows machine; `HANDOVER.md` section 3 describes the first one.
- Toolchain recreated with `cmake -P cmake/Bootstrap.cmake`: clang-cl 22.1.8, MKL 2026.2.1, intel-openmp 2026.2.0.
- Differences: Visual Studio 18 Community (`tools\build.ps1` finds it with vswhere); CMake 4.3.3; libcint
  reference from `%USERPROFILE%\source\repos\NoSpherA2\libcint` (fallback in `cmake/Options.cmake`, commit bffd551;
  not checked to be the same libcint revision as on the first machine); no `D:\NoSpherA2_work`;
  Python is `py -3.12` (no `mistune`, so the report page generator does not run yet), not `py -3.11`.
- Verified here (commit 624ff75): default build 57/57, 0 warning lines (`build\v-default`). Shared and
  OpenMP-off builds not run here.
- Benchmark numbers in this file and in `REPORT.md` are from the first machine; do not compare runs made here with them.

## Name and remote (Lukas, 2026-11-26)

- The library is called BITE (Basis-function Integral Engine). Full rename from the placeholder `gtoint`
  done on 2026-11-26 in one commit (Lukas: "Full rename"): namespace `bite`, headers `include/bite/`
  (`bite/bite.hpp`, `bite/bite.h`), C prefix `bite_`, macros and CMake options `BITE_*`, CMake target and
  package `bite` / `bite::bite`, executables `bite_bench`, `bite_tests_*`, `bite_stress`. Old build
  directories carry `GTOINT_*` cache entries and stale generated headers: build with `-Clean` once. StoredJK
  files written before the rename are rejected (new magic). Older commit messages, tags and the first
  machine's notes still say gtoint. The SCF library has to switch its includes, namespace and CMake package.
- **No backward compatibility (Lukas, 2026-11-28):** the library is young; do not add deprecated aliases,
  transition headers or old option names. An interface is simply changed, and the change is recorded in
  `docs/breaking-changes.md` in the same commit, with what a consumer has to do. That note is what the other
  developers (Johannes builds DUSK against BITE on his own machine; Florian and Johannes have write access
  to this repository since 2026-11-26/27) use to fix their side. Fetch before every merge into `main`.
- GitHub: `https://github.com/RealUranar/BITE.git` (private), remote `origin`. `main` and the tags
  `prototype-v0`, `speed-2`, `speed-3`, `speed-4` were pushed on 2026-11-26 at commit 9ae8fb1. The agent
  worktree branches (`worktree-agent-*`, under `.claude/worktrees/`) are local only. Push only when Lukas asks.
  This replaces the handover's "nothing pushed, no remote".

## Timing run of 2026-11-26 (second machine, idle, commit eb8e903)

- `tools\overnight_bench.ps1` ran 26 rounds of all suites from 20:03 to 22:26 (stopped early by Lukas once the
  spread was small; then the machine went to the DUSK run until 02:16). Results: `docs/benchmarks.md` section
  "Second machine", full tables `docs/bench-2026-11-26-second-machine.md`, consequences per backlog entry at the
  top of `docs/optimization-backlog.md`. This is the first complete baseline for this machine; it reproduces the
  first machine's `speed-4` ratios within a few per cent.
- Confirmed: `ao_values` 4 / 2.5 / 2 times faster than the scalar version; triangular B-tensor transformation 0.74
  of the previous build; `StoredJK` contraction 5–9 times faster than `build_jk`; `dtrtri` set-up.
- Not measured: ECP (no benchmark case), `build_jk` on molecules larger than decane.
- The shared lock file `D:\bench_running.lock` cannot be deleted from the Claude tools (drive root); both
  sessions treat a file whose first word is RELEASED as no lock.
- After the run: commits since the push to GitHub (9ae8fb1) are local only, including the rename.

## Requests from the SCF library (D:\Claude_SCF, session "Quantum Chemistry SCF library", 2026-11-26)

Lukas decided that integrals the SCF library needs are implemented here. Agreed order: 1, 3, 2, 5, 4, 6.

1. AO values on grid points: DONE. `include/bite/grid.hpp`, `src/core/ao_grid.cpp`,
   `tests/properties/test_ao_grid.cpp` (grid quadrature reproduces `overlap`/`kinetic` to 1e-11/1e-10, finite
   differences, subsets, radii). Default 58/58, shared 59/59 on the second machine; OpenMP-off build not run.
   Scalar code, no SIMD yet.
2. B tensor for RI-JK: DONE. `DensityFitter::b_tensor_packed` (`[packed_pair_index][Q]`),
   `b_tensor_pairs` (shell-pair list, layout of `coulomb_3c_pairs`), `inverse_root`, `apply_inverse_root` in
   `include/bite/density_fitting.hpp` / `src/drivers/density_fit.cpp`; test in
   `tests/properties/test_contracted_identities.cpp`. Dropped columns are zero on the eigen path; the
   long-range metric (omega > 0) takes that path by nature (water/def2-svp-rifit, omega 0.3: 11 dropped).
   Transformation is a general gemm with the full X (a trmm would halve it on the Cholesky path).
3. K of a non-symmetric density in `build_jk`: DONE. `ExecOptions::nonsymmetric_k`
   (antisymmetric parts carried as extra K densities in `src/drivers/jk_direct.cpp`); test in
   `tests/properties/test_contracted_identities.cpp`; `docs/implementation.md` and `docs/pitfalls.md` updated.
   Default 58/58, shared 59/59, OpenMP-off/BLAS-none 58/58 with items 1 and 3. Not in the C ABI.
4. Scope confirmed by Lukas on 2026-11-26 ("implement the other necessary integrals").
   - pnucp for X2C: DONE. `include/bite/relativistic.hpp`, `src/drivers/pnucp.cpp`; `ref.test_pnucp`
     (libcint `int1e_pnucp`, worst 9.7e-12 relative), `properties.test_pnucp`. l <= 9; l = 7..9 untested.
   - ECP integrals with nuclear gradient and a Gaussian94 ECP reader: DONE. `include/bite/ecp.hpp`
     (`EcpTerm`, `EcpPotential`, `EcpCenter`, `ecp`, `ecp_gradient`), `src/integrals/ecp_kernel.*`,
     `src/drivers/ecp.cpp`, reader in `basis_io` (`parse_gaussian94_ecp`, `load_gaussian94_ecp`, `make_ecp`;
     `parse_gaussian94` now skips ECP sections instead of throwing). Semi-numerical method (adaptive radial
     Gauss-Legendre, angular integrals in a frame along each Gaussian's direction); the Bessel expansion about
     the ECP centre was tried first and abandoned (the agent reported O(1) errors for tight high-l functions
     away from the centre). Basis l <= 10, projectors l <= 4, powers 0/1/2. `properties.test_ecp` (exact
     local check 8e-14, quadrature oracle 5e-15, gradient vs finite differences 1.3e-11; takes about 76 s),
     `unit.test_ecp_io` (test file holds the real def2 Rb parameters from occ; its iodine entry is made up).
     Default 64/64, shared 65/65, OpenMP-off/BLAS-none 64/64 (coordinator run). No screening, not benchmarked.
     NOT yet validated against an external ECP code. Planned: libecpint as a test-only reference, vendored in
     `%USERPROFILE%\source\repos\NoSpherA2\occ\src\3rdparty\libecpint` (no external dependencies); the SCF
     session will also compare total energies against occ (HI, AgH, RbH, def2-SVP, 1e-7 Eh). Real def2
     parameters: `%USERPROFILE%\source\repos\NoSpherA2_TEST\occ\share\basis` (JSON, read-only); no ECP data
     files are bundled.
5. Batched point potentials for COSX: DONE. `include/bite/point_potential.hpp`,
   `src/drivers/point_potential.cpp`, `properties.test_point_potential`. Positive sign, omega, rigorous
   envelope screening. Found on the way: `nuclear()` ignores `ExecOptions::omega` (it is never range separated).
6. Density-contracted four-centre J/K gradient: DONE. `coulomb_4c_gradient` in `include/bite/derivatives.hpp`,
   `src/drivers/jk_gradient.cpp`, `properties.test_jk_gradient` (dense tensor 2.5e-13, finite differences
   1.3e-11). Screening is an estimate for the summed gradient. Tested up to l = 3 only.

   - libecpint comparison (agent branch `worktree-agent-a26a3232bd72d66c4`, commit 0709961; NOT merged):
     `cmake/LibecpintRef.cmake`, `reference/libecpint_adapter.*`, `tests/ref/test_ecp_libecpint.cpp`.
     Agent's result: agreement 7e-14 for one-centre and local-only cases; 2e-6 to 3e-6 relative for
     off-centre s, p functions (attributed to 6-digit constants in the vendored generated code); 1e-3 up to
     several hartree for off-centre d, f, g functions, where bite matches the exact local identity and an
     independent quadrature to 2e-13. The adapter calls libecpint as occ does (checked by the coordinator by
     reading both). RESOLVED end to end by the SCF session (its `tests\ref\ecp_threeway.json`): RHF/def2-SVP
     total energies with bite's ECP agree with ORCA 6.1.1 to <= 7.9e-9 Eh for HI, AgH, RbH, AuH, I2, CH3I,
     ICl, RbCl, and with occ to <= 7e-8 Eh. So bite's ECP values are right for real potentials, and occ's
     libecpint is too; the large deviations of the agent's comparison belong to its synthetic cases (random
     potentials, tight high-l functions) or to its adapter, not to libecpint in real use. The branch stays
     unmerged (a reference limited to 2e-6 by its constants adds little next to the ORCA check).
   - DEFECT FIXED (reported by the SCF session 2026-11-26): `ecp` threw "radial quadrature did not converge
     with 1024 points" for many ordinary geometries with real def2 parameters (I-H, I-C, I-I, two HI 10 A
     apart, iodobenzene). Cause: integrals of a tight function on another atom with a function on the ECP
     atom have a Gaussian prefactor around 1e-316, and the relative-only convergence test compared rounding
     noise with itself. Fix: convergence 1e-13 relative + 1e-15 absolute in the final element per primitive
     pair and radial function; integrals with a rigorous bound below 1e-17 return exact zeros. Regression
     tests with real def2-SVP / def2-ECP data for I and Rb (`tests/unit/data/def2_svp_ecp_I_Rb.gbs`, from
     occ's JSON). Long scan run once by the agent (887 s, skipped in the suite): 0.5-30 bohr in 0.1 steps
     for I-H, I-C, I-I, Rb-Cl, no exception, worst neighbour jump 3e-16, oracle deviation 2.9e-15 at 60
     points on a reduced basis. NOT verified: the formerly failing tight-function pairs against the oracle
     (it cannot resolve them). `properties.test_ecp` now takes about 92 s. Default 65/65, shared 66/66,
     OpenMP-off/BLAS-none 65/65. Indicative timing (busy machine, RbH,
     30 functions): bite 186 ms single thread, libecpint 47 ms.
7. Stored-integral J/K: DONE. `include/bite/stored_jk.hpp` (`StoredJK::bytes_needed`, `create` returning
   `std::optional` with a reason when over budget, `contract` with `build_jk` semantics, `save`, `load`),
   `src/drivers/stored_jk.cpp`, `properties.test_stored_jk` (agreement with `build_jk` 2.2e-15 to 4.5e-15
   relative; file rejection cases), bench cases in the `scf` suite. Default 65/65, shared 66/66,
   OpenMP-off/BLAS-none 65/65. Storage about nbf^4 bytes (benzene def2-SVP 174 MB). Original request: Object built
   once from basis + memory budget + ExecOptions (omega fixed at build); contraction for several densities,
   J-only/K-only, nonsymmetric K; static bytes-needed estimate and a clean "does not fit" signal; save/load to a
   file whose header rejects a stale file (basis, geometry, threshold, omega); difference-density skipping on by
   default. The SCF library has its own `StoredJK` on Engine quartets and deletes it when this exists. Model:
   NoSpherA2 `stored_eri` (see `docs/optimization-backlog.md`, X5).
   Streaming (issue 37, for DUSK's memory limit): `open_streaming` / `create_streaming` keep the values in the
   file and read them per `contract` in windows of whole quartet blocks, at most `buffer_bytes` in memory
   (counter `peak_buffer_bytes`, tested); bit-identical to the in-memory form; `create_streaming` writes
   `save`'s file byte for byte. Not measured against integral-direct `build_jk`: DUSK decides that per run.

pnucp, COSX and the J/K gradient together: default 62/62, shared 63/63, OpenMP-off/BLAS-none 62/62, 0 warning
lines (second machine, coordinator run). None of the three has been benchmarked.

Lukas, 2026-11-26: every piece of code that is not optimised or not benchmarked is tracked in
`docs/optimization-backlog.md` (one entry per place, added in the same change as the code; the source carries
a `shortcut:` comment). Items 1–3 were written without a speed pass and have never been benchmarked.

## Speed wave of 2026-11-28 (second machine, all local, nothing pushed)

- Merged and verified by the coordinator (default 68/68, shared 69/69, OpenMP-off/BLAS-none 68/68, 0 warning
  lines, 0 excerpt problems): `build_jk` screening hoist (K3), `pnucp` per shell pair with threading, tests for
  `pnucp` l = 7..9 and `coulomb_4c_gradient` l = 4, 5, ECP angular cache and screening, `ao_values` stores,
  `StoredJK` J contraction and symmetric shortcut, B tensor in batches plus `b_tensor_pairs` with a Q range and
  `half_transform_pairs`.
- What each did, the indicative numbers and what is left: `docs/optimization-backlog.md`, section "Speed wave of
  2026-11-28" and entries 9, 10, K3. Interface: `docs/breaking-changes.md`, "Not yet released".
- NOT a speed-up: the batched B tensor (no difference under load). Open findings F1–F3 in the backlog
  (memory not freed by `release_memory`, B tensor not bit-identical across thread counts with MKL, one
  unreproduced SIGSEGV in `ref.test_one_electron_fast`).
- (Done on 2026-11-29, see the next section.) All timings of the wave were taken on a busy machine. Every changed function keeps its old path as
  `drv::<name>_v0`; the quiet timing run (`bite_bench --suite scf`, cases in `bench/scf_cases_*.hpp` and
  "build_jk scaling") has to repeat every A/B before a number goes into `docs/benchmarks.md` and before the
  `_v0` copies are deleted. The verification builds do not compile `bite_bench`.

## Quiet timing run of the wave and clean-up (night of 2026-11-28, morning of 2026-11-29; pushed 2026-11-29 09:50, `origin/main` = 808ff6a)

- The run: 22:00–01:22 six rounds of the `scf` suite (every old/new comparison of the wave in one binary, built
  at 0f12df1), 01:22–06:28 84 rounds of suite `all`, binary of eb8e903 and the new one alternating. No failed
  job, load 4–7 %. Numbers with n and 95 % intervals: `docs/benchmarks.md`, section "Second machine, night of
  2026-11-28"; full tables `docs/bench-2026-11-28-second-machine.md`; per backlog entry at the top of
  `docs/optimization-backlog.md`.
- Confirmed faster: `build_jk` screening hoist 0.83–0.90 at 1–32 threads; `ao_values` 0.86 / 0.78 / 0.73
  (values / gradients / second derivatives); `pnucp` 0.91 at 1 thread and 0.32–0.42 at 8; ECP 0.61–0.81;
  `StoredJK::contract` 0.78–0.91 where J matters and 0.58–0.64 for `nonsymmetric_k` with symmetric densities,
  otherwise no difference. Their old paths (`drv::*_v0`) are deleted.
- NOT faster: the batched B tensor (1 thread 4–8 % slower on benzene, decane and eicosane; 8 and 16 threads
  slower on benzene, faster on decane, no difference on eicosane, which was timed in an extra sitting on
  2026-11-29). `b_tensor_packed` and `b_tensor_pairs(orb, pairs, out)` therefore use the two-pass path again;
  the batched path serves the Q-range overload and `half_transform_pairs` only.
- No kernel regression: eb8e903 against 0f12df1, 49 single-thread cases, all within 0.979–1.037; against the
  final tree of 2026-11-29 (18 pairs) all within 0.976–1.023.
- Verified on the final tree by the coordinator: default 71/71, shared 72/72, OpenMP-off/BLAS-none 71/71, 0
  warning lines, 0 excerpt problems; quick `scf` benchmark 105 cases, 0 failed.
- Findings: F1 fixed for ECP (`release_memory()` frees its scratch), `ao_values` buffers left (fixed later
  that day, see the next section); F2 documented as
  the one exception to bit-identical results across thread counts; F3 not reproduced under AddressSanitizer
  (21 runs).
- NOT timed: the full `scf` suite on the final tree, ECP screening on a large molecule, the B tensor on sucrose.
  NOT run: the Linux builds after the clean-up (last Linux run: dde336b).

## Phase A of 2026-11-29 (fifth coordinating session; local commits on top of `origin/main` = 808ff6a, not pushed)

- **A1, Linux run of the pushed tree 808ff6a** (AKL007, full `git archive` into a fresh `src/`, both trees
  rebuilt from it, 0 warning lines; Slurm job 1947503 on AKL008, Xeon Platinum 8160, 16 threads, one run):
  clang 22 + MKL 71/71, GCC 11.5 71/71. On the node 70/71 and 69/71 as before (`ref.no_cint_symbols`, and
  `install.consumer` in the GCC tree, need tools the node image lacks); those passed on the login node. Suite
  time 224 s (clang) and 269 s (GCC), one run each, no comparison. Logs:
  `/work/akkleemiss/lukas/agent-work/bite-linux/2026-11-29_808ff6a/`. The commits after 808ff6a (A2) have NOT
  run on Linux.
- **A2, rest of F1** (22aff74): the two batch buffers of `ao_values` live in the calling thread's kept
  `ThreadState` (`ThreadState::ao`, next to `ThreadState::ecp`), so `release_memory()` frees them;
  `drv::retained_bytes()` counts both kinds of scratch; `unit.test_release_memory` has the case. Verified by
  the coordinator: default 71/71, shared 72/72, OpenMP-off/BLAS-none 71/71, 0 warning lines, 0 excerpt
  problems. No interface change. NOT timed: `ao_values` takes one lease (one atomic exchange) per call; its
  `scf` case belongs in the next night run. Weak point of the test: after `ecp` the count is above 0 also
  without the ECP scratch (the driver keeps a block buffer), so only the `ao_values` half proves the counting.

## Speed wave of 2026-11-29 (phase B and reserve items R1, R2, R5; all local, nothing pushed)

Five agents in worktrees from 10:25, all merged by 11:15, one commit each. Verified by the coordinator on the
merged tree: default 72/72, shared 73/73, OpenMP-off/BLAS-none 72/72, 0 warning lines, 0 excerpt problems;
`bite_bench` quick: `scf` 133 cases, `deriv` gradient cases 8, 0 failed (every old/new pair inside its tolerance).
No interface change in any of them. EVERY TIMING BELOW IS INDICATIVE (five agents built at once); the quiet
A/B is the night run of 2026-11-29, and every old path (`drv::<name>_v0`) stays until then (deleted 2026-11-30, except `b_tensor_packed_v0` / `_v1`). Per entry, with
profiles and what is left: `docs/optimization-backlog.md`, "Open" table (rows 4, 7, 8, 9, 10, 13).

| Item | Commit | Change | Indicative new / old |
|---|---|---|---|
| B1 B tensor | 232a8e4 | `apply_inverse_root` skips rows that are all zeros (screened pairs; 51 % of the packed rows on eicosane, none in a significant-pairs list) | packed eicosane about 0.45–0.55, packed decane 0.80–0.81; benzene and the pairs form no difference |
| B2 `pnucp` | caba185 | fused kernel `src/integrals/pnucp_kernel.*`: one E and one Hermite R table per primitive pair | 0.54–0.73 (1 thread), 0.50–0.56 (8 threads); 2.1–2.5 times `nuclear` (was 3.6–5.2) |
| B3 `point_potential` | c99a4cf | one `gemm` per (pair, block of points), contraction with F along the points; first benchmark cases (`bench/scf_cases_pointpot.hpp`) | `contract_point_potential` 0.41–0.61; dense form 0.52–0.70 |
| R1 `coulomb_4c_gradient` | adc4c05 | kernel calls chosen by atom coincidence; first libcint comparison (`bench/deriv_cases_jkgrad.hpp`, `deriv` suite) | water cc-pVTZ 0.53–0.72; benzene def2-SVP no difference. Old code / libcint 0.27–0.45 (N = 1) |
| R2 `StoredJK::contract` | 2ee94b9 | quartet screening from tables (bit-identical). A blocked K kernel was 1.1–2.3 times SLOWER and was removed | benzene K 0.76–0.85, water K 0.85–0.89 |
| R5 backlog | c83992c | "Open" table: one current row per entry | - |
| R6 `ao_values` | second wave, 11:25–11:45 | hard-coded cart->sph for spherical l <= 3 (bit-identical); `ao_shell_radii(basis, threshold, deriv = 0)` bounds derivatives too (addition, `docs/breaking-changes.md`) | values no difference, gradients 0.79–0.89, second derivatives 0.73–0.90 |
| R3 ECP kernel | nothing committed | NEGATIVE: one radial grid for all semi-local channels was slower in all 8 cases (1.12–1.57); cached angular points of the local part no difference (0.96–1.03). Both removed; profile in the backlog, row 11 | - |
| N1 night cases | 5292bda | `bench/scf_cases_night.hpp`: ECP screening on 12 CH3I (660 functions), B tensor on sucrose at 1/8/16/32 threads, eicosane at 32 threads | - |

Second wave verified by the coordinator (tree with R6): default 72/72, shared 73/73, OpenMP-off/BLAS-none
72/72, 0 warning lines, 0 excerpt problems.

Third wave (11:50–12:25; second steps on functions of the first wave, chosen by the coordinator from the
agents' open points; the code of the morning is kept as `drv::<name>_v1` next to `_v0`, bench sides "v1" and
"old"; deleted 2026-11-30, except `b_tensor_packed_v1`). Indicative timings again:

| Item | Change | Indicative new / v1 |
|---|---|---|
| R7 B tensor | `la::trmm_right_upper_tiled`: `dtrmm` on diagonal tiles of 256, `dgemm` on the rest, in place | eicosane 0.87–0.88 (1 thread), pairs 0.81 (8 threads), no difference at 16; decane pairs at 8 threads 1.18 (SLOWER, to be settled by the quiet run) |
| R8 `point_potential` | `md::hermite_r_point_box`: R written straight into the `gemm` layout (not for `omega` != 0) | median 0.51–0.57 at 1 and 8 threads |
| R9 `coulomb_4c_gradient` | NEGATIVE, not merged: a fused kernel with one R evaluation was slower (1.12–1.31; 8 threads on water no difference). Branch `worktree-agent-ad4132eaa4bf9d3c1` keeps it | - |

Verified by the coordinator (tree with R7 and R8): default 72/72, shared 73/73, OpenMP-off/BLAS-none 72/72,
0 warning lines, 0 excerpt problems. `bite_bench` of that tree, quick: `scf` 182 cases, `deriv` gradient
cases 8, 0 failed.

Linux run of that tree (archive of 881c581 = code of f09b13c; AKL007 build, 0 warning lines in both trees;
Slurm job 1947945 on AKL027, 16 threads, one run): clang 22 + MKL 72/72, GCC 11.5 72/72 (on the node 71/72
and 70/72 as always, the remaining tests passed on the login node). Suite time 340 s and 476 s; this morning
224 s and 269 s on another node with fewer tests: one run each, not a comparison. Logs:
`/work/akkleemiss/lukas/agent-work/bite-linux/2026-11-29_881c581/`.

The night run (22:00–06:30, `bench\results\overnight-2026-11-29`) was started at 12:28 and waits for its
window; what it has to answer and what follows is in `HANDOVER.md`, section 0.

Afternoon: `DensityFitter::half_transform_pairs` is REMOVED on Lukas's word (interface change, see
`docs/breaking-changes.md`). The DUSK session measured it about 6 times slower than `b_tensor_pairs` plus its
own `dgemm` (cluster node, sucrose, 23 threads: 105.2 s against 16.6 s per run) and does not use it. The
batched code now serves the Q-range `b_tensor_pairs` only.

Afternoon, cross-validation (Lukas: "add more Cross validation tests to libcint (or other integrators). Make
Sure all important functions are coverd by tests"): a survey of every public function showed that the contracted
drivers were checked only against BITE itself. Five new files in `tests/ref` (five agents, tests only, no
library change) compare them with libcint integrals contracted in plain loops inside the test:
`ref.test_ref_jk` (`build_jk`, `StoredJK`), `ref.test_ref_gradients` (all six gradient drivers),
`ref.test_ref_fitting` (fit, RI Coulomb matrix, inverse root, B tensor), `ref.test_ref_point_potential`
(`point_potential`, `contract_point_potential`, `multipole` order 3 and 4), `ref.test_ref_ao_values`
(`ao_values`, `ao_shell_radii`). NO DISAGREEMENT in any of them; deviations 1e-14 to 4e-12, for the fit
coefficients 1.3e-9 at a metric condition of 5.5e7. The table per function is in `docs/verification.md`,
"Independent references per public function". Verified by the coordinator: default 77/77, shared 78/78,
OpenMP-off/BLAS-none 77/77, 0 warning lines, 0 excerpt problems; the five tests take 0.3 to 12 s each.
Still without a second integral package: `ecp` / `ecp_gradient` (quadrature oracle only), `multipole_deriv`
order 3-4, `overlap_3c_deriv_aux`.
Linux run of that tree (archive of 4a58824; AKL007 build, 0 warning lines in both trees; Slurm job 1948954 on
AKL005, 16 threads, one run): clang 22 + MKL 77/77, GCC 11.5 77/77 (on the node 76/77 and 75/77 as always, the
remaining tests passed on the login node). Logs: `/work/akkleemiss/lukas/agent-work/bite-linux/2026-11-29_4a58824/`.

Evening, ECP against PySCF (Lukas: yes to installing PySCF on the cluster): `golden.test_golden_pyscf_ecp`
compares `ecp` and `ecp_gradient` with values stored from PySCF 2.15.1 (`data/pyscf/pyscf_ecp.txt`, generator
`tools/pyscf_ecp_ref.py`, run with `~/source/bite-linux/pyscf-venv` on AKL007). NO DISAGREEMENT that is BITE's:
matrix 1.4e-14 to 2.3e-14, gradient up to 1.5e-13 of the largest element, off-centre d, f, g functions
included. For AuHCl PySCF returns exactly 0 for three small blocks (BITE about 1e-10, confirmed by the
quadrature oracle to 7 digits), which shows as 7.4e-10 in the gradient; details in `docs/verification.md`.
Verified by the coordinator: default 78/78, shared 79/79, OpenMP-off/BLAS-none 78/78, 0 warning lines,
0 excerpt problems. Linux run of 38a2474 (AKL007 build, 0 warning lines; Slurm job 1949482 on AKL006, one run): clang 22 + MKL 78/78, GCC 11.5 78/78 (two system-tool tests on the login node, as always).
Still without a second integral package: `multipole_deriv` order 3-4 and `overlap_3c_deriv_aux`.

Night, end-to-end timing through DUSK (Lukas: "You and the scf Session please do a new Performance Test
using all the new Features from today"): the DUSK session ran its SCF against BITE 808ff6a and against 38a2474
on one exclusive cluster node (job 1950057, 23 threads, def2-SVP, interleaved, n = 6, gly15 n = 4). With
today's BITE the SCF is 2.3 to 3.8 % faster for sucrose in core, 12.0 +- 0.6 % in the direct RI-K path, 4.7 +-
0.4 % with stored integrals, 3.9 +- 0.6 % (HF) and 15.8 +- 0.4 % (PBE) for gly15; alanine PBE no difference.
Energies agree to 1.7e-10 Eh, iteration counts are equal, no BITE section is slower. The B tensor carries most
of it (gly15 11.35 -> 7.56 s). Open: DUSK's own `dgemm` after `b_tensor_pairs` rose from 2.06 to 2.31 s
(backlog row 15). `ao_shell_radii(…, 1)` makes DUSK 2.0 to 4.8 % slower and is not used there. Table:
`docs/benchmarks.md`, last section. The library-level half is the night run on the Windows machine.

NOT done: the line numbers that `docs/implementation.md` quotes for the five changed source files were not
refreshed (the excerpt check passes; refresh them when the `_v0` paths are deleted; they were deleted 2026-11-30, the line numbers are not refreshed by this note). Nothing of the wave ran
on Linux. R4 (F3 under memory pressure) is not started.

## Night run of 2026-11-29 and clean-up (2026-11-30)

Quiet run, i9-13900, 22:00 to 06:30, load 4 to 9 %, 63 jobs, 0 failed. Tables with n and 95 % intervals:
`docs/benchmarks.md` ("Windows machine, night of 2026-11-29"), `docs/bench-2026-11-29-night.md`, backlog rows.
- Confirmed (today against old, n = 15): `pnucp` 0.546 to 0.626; `point_potential` 0.225 to 0.385; `StoredJK::contract`
  0.793 to 0.935; `coulomb_4c_gradient` 0.610 (water), 0.892 and 0.895 (benzene); B tensor faster on decane,
  eicosane, sucrose up to 32 threads (packed 0.413 to 0.832, pairs 0.787 to 0.973); tile against v1 faster or no
  difference (decane pairs at 8 threads 0.796 [0.751, 0.843], not the indicative 1.18); ECP screening 0.868 to 0.892.
- Against 808ff6a: `ao_values` faster in 26 of 28 cases (n = 32 pairs), whole library 49 cases, none slower (n = 30).
- OPEN: `b_tensor_packed`, benzene, 16 threads, against old 1.080 [1.044, 1.117], n = 15 (9.34 ms against 8.68 ms),
  the only regression of the night (backlog row 16). Lukas was shown it and decided on 2026-11-30 to push with it
  open ("Yes, push").
- PUSHED 2026-11-30 as 0265d29 (`origin/main`). Verified: Windows default 77/77, shared 78/78, OpenMP-off/BLAS-none
  77/77, 0 warning lines; Linux on the head node AKL007, clang 22 + MKL 77/77 (262 s) and GCC 11.5 77/77 (307 s).
  28 agent worktrees and branches removed afterwards; two kept (libecpint reference, fused gradient kernel).
- Deleted 2026-11-30 with their benchmark sides and new-against-old tests: `drv::ao_values_v0`, `pnucp_v0`,
  `coulomb_4c_gradient_v0`, `StoredJK` `contract_v0`, `point_potential_v0` / `_v1`, `contract_point_potential_v0` /
  `_v1`, `b_tensor_pairs_v0` / `_v1`. KEPT: `b_tensor_packed_v0` / `_v1` with bench sides and test, until row 16 is settled. Deleted 2026-12-10 (row 16 settled).

## Linux and macOS, as reported by the DUSK session (2026-11-28; nothing of this was run in this repository)

- DUSK builds on Linux against BITE eb8e903 unchanged (github.com/RealUranar/DUSK pull request 2, branch
  `portable-build`; DUSK tests 14/14 on an AKL cluster node, Xeon 8160, 8 threads). BITE's own tests were NOT
  built or run on Linux (`-DBITE_BUILD_TESTS=OFF -DBITE_WITH_LIBCINT_REF=OFF`).
- Toolchain that worked: conda-forge clang 22 (`clang_linux-64`, `clangxx_linux-64`, `llvm-openmp` for `omp.h`)
  in one prefix, our `environment.yaml` (static MKL, intel-openmp) in a second one; BITE configured with
  `-DBITE_OPENMP=IOMP -DBITE_BLAS=MKL -DBITE_ENV_PREFIX=<second prefix>`. Two prefixes are needed as on Windows:
  `llvm-openmp` installs its own `libiomp5.so`, which collides with intel-openmp's.
- DUSK's `tools/build.sh` reads `environment.yaml` and `environment-llvm-win.yaml` from the BITE checkout:
  renaming or moving either file breaks it and is a breaking change to record.
- Open in BITE, not started: (1) `cmake/Bootstrap.cmake` has only a placeholder for the non-Windows compiler
  prefix; (2) `-DBITE_BLAS=OPENBLAS` fails at generate time with conda-forge's OpenBLAS (`cmake/Options.cmake`
  line 118 expects a target `OpenBLAS::OpenBLAS`; that package defines only `OpenBLAS_LIBRARIES` /
  `OpenBLAS_INCLUDE_DIRS`), so DUSK builds BITE with `BITE_BLAS=NONE` and `BITE_OPENMP=SYSTEM` there;
  (3) trap, should BITE ever call it: `openblas_set_num_threads_local` is global and not thread-safe (called
  from every thread of a parallel team it corrupted the heap in DUSK), unlike `mkl_set_num_threads_local`.
- Decided by Lukas (relayed): macOS will use `-DBITE_BLAS=ACCELERATE -DBITE_OPENMP=SYSTEM`, never built so far
  (in BITE, ACCELERATE and OPENBLAS only link the library; `linalg` calls MKL or the built-in routines).
  DUSK's GitHub CI (Windows, Linux, macOS; BITE fetched at a pinned commit through a read-only deploy key) is
  planned for Monday 2026-11-30: expect the first macOS/Accelerate questions about BITE from then on.

## Linux: BITE's own test suite on the AKL cluster (2026-11-28)

Where and how: cluster knowledge base `Claude-Notes/Cluster/software/bite.md` (`~/source/bite-linux` on AKL007,
Slurm jobs 1941575 and 1941747, Xeon Platinum 8160, 16 threads, one run each). Reference tests ON, libcint from
the NoSpherA2 checkout there. Not built on Linux: shared library, OpenMP off, `bite_bench`.

First run, state 3d4f2b8 + fixes 1 to 3:

| Configuration | Build | Tests (68) | Time |
|---|---|---|---|
| conda-forge clang 22 (libstdc++ 15.2) + static MKL + Intel OpenMP | ok after fix 1; 69 warning lines, all `<ciso646>` from `third_party/doctest` | 59 passed, 9 failed | 297 s |
| system GCC 11.5 + libgomp, no BLAS (`linux-gcc-release`) | ok, 0 warning lines | 61 passed, 7 failed | 1250 s |

Fixed (test code only; Windows: see the commit):
1. `tests/properties/test_ao_grid.cpp`, `tests/ref/test_deriv_fast_coulomb.cpp` lacked `#include <stdexcept>`
   (compile error with clang + libstdc++ 15).
2. `examples/run_install_test.cmake` expected `lib/cmake/bite`; GNUInstallDirs installs to `lib64` there.
3. Same script: the C compiler of the consumers was derived only from names that start with `clang++` / `g++`;
   conda's `x86_64-conda-linux-gnu-clang++` fell through to the system `cc`, which rejects `-fopenmp=libiomp5`.
   After 2 and 3 `install.consumer` passes in both trees (run on AKL007).

Failures that are the environment, not BITE: `ref.no_cint_symbols` (both trees) and `install.consumer` (GCC tree)
call `/usr/bin/llvm-nm` / `/usr/bin/cmake`, which the compute-node image lacks; both pass on AKL007.

The five findings of that first run, all worked on the same evening (state after them: Windows default 71/71, shared 72/72, OpenMP-off 71/71; Linux clang 22 + MKL 71/71 in 278 s, GCC 11.5 71/71 in 357 s, job 1941830, where the tests that need `llvm-nm` / `cmake` were run on AKL007; 0 warning lines everywhere):
- **L1, random cases differed per compiler; six comparisons with libcint failed with clang.** Cause: not the
  standard library (libstdc++ 11 and 15 and the MSVC library give the same integer draws and the same real draws
  up to the last digits) but the evaluation order of call arguments: `random_shell(rng, l, unp(rng), unc(rng))`
  draws in the compiler's order, and GCC, clang and clang-cl choose differently. Fix: the drawn spec goes in
  braces, `random_shell(rng, {l, unp(rng), unc(rng)})` (91 calls in 19 test files, plus one sum in
  `test_boys.cpp`); braces are ordered left to right. Every platform now tests the same cases, which are the
  ones clang on Linux drew before, so the six failures appeared on Windows too and were then judged:
  - `test_one_electron`, `test_nuclear_batch`, `test_coulomb_2c3c`: when libcint is outside its tolerance, the
    frozen prototype kernels (`tests/stress/oracle`, now also linked into `bite_tests_ref`) are asked
    (`tests/ref/oracle_arbiter.hpp`): the deviation counts as libcint's if ours agrees with them ten times
    better than with libcint and to 1e-12 + 1e-11 max. Five cases are decided that way, each printed as a
    MESSAGE: ours and the prototype agree to 1e-15 .. 1e-18 absolute, libcint is 1.7e-12 (dipole 3,4) to 1.2e-5
    (nuclear 8,8, 17 charges) away. Limit of this evidence: the prototype is the same mathematics in an older,
    generic implementation (validated against 50-digit Decimal values in the stress campaign), not a
    higher-precision recomputation of the failing case.
  - `test_overlap_3c`: ours is compared with the exact double-double block first; the comparison with libcint
    is now skipped where libcint itself is outside the tolerance of that exact block.
  - `test_deriv_blocks`: the cap on libcint's kinetic-derivative error is 1e-4 instead of 1e-6 (kinetic (5,4):
    libcint 3.9e-5 S away, ours within 2.3e-10 S of the finite difference of our energy kernel).
  - `test_pnucp`: bound 1e-8 instead of 1e-10 for la + lb > 8. NOT arbitrated (the prototype has no pnucp): it
    rests on the documented libcint error of nuclear integrals at la = lb = 7 (1.8e-9 against 70-digit values);
    measured deviation 5.7e-10 at la = lb = 6. Open: a second opinion for pnucp.
  Tests: `tools/check_rng_order.py` (ctest `tools.rng_order`, `tools.rng_order_selftest`) finds statements
  whose draws depend on the evaluation order (limit: only draws that pass the engine variable directly; draws
  hidden in a lambda are not seen); `tests/unit/test_random_order.cpp` checks the braced order and pins engine
  and distribution values.
- **L2, the 197 GB block was not refused on Linux.** `Engine` now refuses a block larger than the installed
  memory (`detail::physical_memory_bytes`, `src/core/portability.cpp`) with `std::bad_alloc` before allocating.
  The test asks for 3.1 TB instead of 197 GB: a cluster node has 192 GiB, so 197 GB was not "impossible" there.
  Limits (shortcut comments in the source): only the Engine's block buffer is guarded, not the drivers' vector
  overloads; a job memory limit below the installed memory is not seen.
- **L3, Boys table with libstdc++ 11.** `std::from_chars` reports the table's subnormal entries as out of
  range there; both readers fall back to `strtod` for exactly that case (and require the value to be below
  1e-300). Covered by `unit.test_boys` and `unit.test_boys_simd` in the GCC tree.
- **L4, GCC slow.** GCC 11 vectorises only from `-O3`; `cmake/Options.cmake` adds `-O3` for GCC in Release and
  RelWithDebInfo. `unit.test_pair_data` on one node, one run each: 122 s at `-O2`, 12.8 s at `-O3`, clang 6.7 s;
  whole suite 1250 s before, 388 s after. Covered by `stress.smoke` (60 s limit, timed out before); there is
  no timing test, tests do not compare wall time. GCC is still about twice as slow as clang on that test; not
  looked at further.
- **L5, doctest warning.** clang shows `#warning` even from system headers, so `-isystem` did not help; the
  test targets get `-Wno-#warnings` under clang (not clang-cl). Both Linux builds: 0 warning lines.

## macOS: first run on the AKL Mac (2026-11-30, asked by Lukas; one run per tree)

Machine: Apple M2, 8 GB, macOS 27.2.1, Apple clang 21, Homebrew cmake 4.4.0 (`ssh AKL_MAC`, Florian's account;
folder `~/agent-work/bite`). Tree: an archive of bafaf5b plus the `cmake/LibcintRef.cmake` fix below. Recipe,
machine facts and disk use: notes vault, `Setup/AKL-Mac-Access-and-BITE-Build.md`.

| tree | configuration | build | tests |
|---|---|---|---|
| `accel` | preset `macos-clang-release` (Accelerate, OpenMP off) + libcint reference | 0 warning lines | 71 / 77 |
| `omp` | the same + `-DBITE_OPENMP=SYSTEM -DOpenMP_ROOT=/opt/homebrew/opt/libomp`, 4 threads | 0 warning lines | 70 / 77 |

- **M1, fixed.** `cmake/LibcintRef.cmake` gave the C++ compiler to CMake as the C compiler when none was set.
  That is right for clang-cl only; with `clang++` the configure failed. Now `if(MSVC AND NOT CMAKE_C_COMPILER)`.
  Checked on Windows by a fresh configure (`build\t-cfgcheck`: C compiler is clang-cl, target `cint` builds,
  0 warning lines); the three-configuration run was NOT repeated for it.
- **M2, open.** `unit.test_random_order` fails: libc++'s `std::uniform_int_distribution` and
  `uniform_real_distribution` draw other numbers than libstdc++ and the MSVC library (first draw 8, not 2). The
  random test cases are therefore other cases on macOS. A fix means own distributions over `mt19937_64` bits,
  which changes the cases on every platform.
- **M3, open, most likely a consequence of M2 (not shown).** `properties.test_pnucp` (4 checks),
  `ref.test_deriv_blocks` (1), `ref.test_deriv_fast_misc` (1), `ref.test_one_electron_fast` (1): random cases
  just outside a tolerance. pnucp: finite differences on blocks of size 1e-33 to 1e-47 (no absolute floor) and
  one block at 1.27e-5 against 1e-5; `<abc>` (3,1,4) cart at 9 times the loose bound against libcint while the
  test's arbiter has BITE at 1.5e-12 from finite differences; multipole order 2 (la=1, lb=4) 2.0e-10 of S;
  multipole order 3 (la=3, lb=0) 1.125 times the strict bound. Golden, stress and driver tests all pass.
- **M4, open.** `unit.test_boys_erfc`: `istream >> double` fails on `tests/unit/data/boys_erfc_ref.txt` with
  libc++ (the file holds values in subnormal territory; which value was not looked up). A reader problem of
  the test, the two cases that do not read the file pass.
- **M5, open.** `install.consumer` fails in the `omp` tree: the installed `biteConfig.cmake` looks for OpenMP
  and the consumer is configured without `OpenMP_ROOT`.
- **M6, open.** `ref.no_cint_symbols` is not registered (no `llvm-nm` on the PATH), hence 77 tests, not 78.
- **Fixed the same day (M2–M6 and one more, M7); second run: 78 / 78 in both trees, 0 warning lines.**
  - M2: the tests draw from `tests/common/portable_random.hpp` (`bite::testing::uniform_int_distribution`,
    `uniform_real_distribution`, `normal_distribution`), which reproduce libstdc++'s algorithms for
    `std::mt19937_64`: Linux keeps its cases bit for bit, macOS gets the same cases, Windows reals can move in
    the last digit. `unit.test_random_order` pins the draws on every platform. The two Boys batch tests
    use the portable Fisher-Yates shuffle and the 64-bit engine for their permutations and real draws.
  - M3: three of the four tests pass with the shared cases (`properties.test_pnucp`, `ref.test_deriv_blocks`,
    `ref.test_one_electron_fast`), so those failures came from the other draws.
  - M7 (the fourth, `ref.test_deriv_fast_misc`, multipole order 2, la = 1, lb = 4, 2.03e-10 of S against 1e-10):
    libcint was compiled with fused multiply-add (baseline on arm64, clang contracts by default). With
    `-ffp-contract=off` for the `cint` target (now set for every non-MSVC compiler) all 27 reference tests pass.
    BITE itself was always built with that flag.
  - M4: the reader of `unit.test_boys_erfc` uses `strtod`. M5: `install.consumer` passes `OpenMP_ROOT` on to the
    consumer project. M6: on macOS the symbol check falls back to Xcode's `nm` (it is llvm-nm), so the suite has
    78 tests there.
  - Verified with these changes: Windows default 77/77, shared 78/78, OpenMP-off/BLAS-none 77/77 (before the
    `cint` flag, which the MSVC branch does not get); Linux on the head node clang 22 + MKL 77/77 and GCC 11.5
    77/77 (with the flag); macOS `accel` 78/78 and `omp` 78/78.
- Not run: OpenBLAS, Homebrew GCC, the shared build, the benchmarks, more than 4 threads.

## BITE as a CMake subproject (2026-11-30, asked by the NoSpherA2 session)

NoSpherA2 takes BITE and DUSK in as git submodules in place of libcint and occ. `add_subdirectory(bite)` now
builds only the library, with the parent's CRT setting, MKL and Intel OpenMP runtime; how to use it is in
`docs/guide.md`, section 2. Before, `BITE_ENV_PREFIX` pointed into the parent's source directory, the tests and
the libcint reference were on, and an MKL found by BITE was not visible where the parent linked `bite::bite`.

- Checked with a stand-in parent project that builds and runs two of the examples. Windows, clang-cl, static
  CRT (`MultiThreaded`): with the parent's `MKL::MKL` and with `BITE_ENV_PREFIX` given, 0 warning lines, every
  compile line `-MT`, runs without the Intel runtime on `PATH`. Linux, GCC 11.5, system OpenMP, no BLAS: builds
  and runs, 0 warning lines.
- The suites after the change: Windows default 77/77, shared 78/78, OpenMP-off/BLAS-none 77/77, 0 warning lines;
  Linux head node clang 22 + MKL 77/77, GCC 11.5 77/77.
- Not checked: macOS, a parent with OpenBLAS (`BITE_BLAS=OPENBLAS` looks for its own `OpenBLAS` package), the
  real MSVC compiler (never supported), tests or benchmarks switched on under a parent, and NoSpherA2 itself.

## Symmetry-unique shell quartets in build_jk and StoredJK (2026-12-30, stage 5 of DUSK's symmetry work)

- Optional `ShellSymmetry{order, image}` on `build_jk` and the `StoredJK` builders / loaders (C++ only, no C ABI).
  Only the bra rows that are the last pair of their orbit run; J and K come back as skeletons that the caller
  averages over the group (`fock.hpp`, SYMMETRY). Without a symmetry: same code path, same file bytes.
- The geometry check compares Schwarz factors within an orbit for pairs of two s shells only: with l > 0 the
  largest (ab|ab) depends on the orientation (28-40 % spread within an orbit for C3v, Td, Oh with s and p).
  A centre without an s shell is not checked.
- `tests/properties/test_symmetry_jk.cpp`.
- build_jk J + K, benzene def2-SVP, 8 threads, interleaved, n = 12, loaded workstation: D2h / none 0.310
  [95 % 0.290, 0.333], D6h / none 0.137 [0.129, 0.146]. No symmetry (alanine def2-SVP) against e19d112, n = 20:
  0.965 [0.925, 1.006], no difference.
- Merged with W53 (2026-12-31): the orbit weight is in the scale of the ket batches; `StoredPrecision::Mixed` bounds the
  weighted block (`Q_P Q_Q |O(P)| <= 2^24 tau`), so fewer blocks are floats than without a symmetry. The timings above are
  from before that merge.

## Conventions fixed
- Kernels integrate unnormalised cartesian primitives × internal coefficient; cart→sph matrix maps
  to r^l Y_lm (orthonormal real Y_lm, m = −l…l). Cartesian order lexicographic.
- Output row-major in argument order, last index fastest; operator components first; inside a
  shell contraction slowest, angular fastest. (ab|P) is [mu][nu][P].
- Nuclear = −Σ q_C/|r−R_C|; omega: 0 → 1/r, >0 → erf, <0 → erfc (libcint sign).

## Documentation added after `speed-4`
- `REPORT.md` (findings), `HANDOVER.md` (start here), `docs/implementation.md` (every speed-up, screening and
  special technique with formulas and verbatim code; check with `py -3.11 tools\report\check_excerpts.py <doc>`),
  `docs/pitfalls.md` (usage mistakes; numeric claims confirmed by runs against a shared build).
- Found while writing them, not fixed (design decisions): a zero-initialised `bite_exec_options` is accepted and
  means screening off (`BITE_SCREEN_OFF = 0`), any positive threshold is accepted unchecked;
  `BITE_BLAS=OPENBLAS|ACCELERATE` linked the library but `src/drivers/linalg.cpp` used only MKL or the built-in
  code (fixed in PR 32: `linalg.cpp` now has OpenBLAS and Accelerate paths).
- Stale comments fixed (derivative screening in `bite.h`/`guide.md`, J-engine in `density_fitting.hpp`, others).

## Technical follow-ups (for the fix round)
- One l=10 block per class agrees with the oracle (4e-13); the full (10,10|10,10) 4c block
  (L=40, 150 MB) was not run (oracle too slow).
- erfc with omega² ≫ exponents at high L: the MD contraction itself cancels (documented in
  `docs/verification.md`).
- SIMD code tested at widths 4/2/1 on x86 only; ARM64 passes a syntax-only check, never run.
- Linux: only a direct g++ 11 build in WSL (cmake there is 3.22, too old for the presets);
  libcint reference tests never run off Windows; macOS, OpenBLAS, Accelerate untested.

## Open issues for Daniel
- FYI (no action needed for bite): NoSpherA2 uses libcint `int3c1e_sph`; its accuracy degrades
  with angular momentum (up to ~5e-4 relative on some (6,1,7) blocks in a random scan) — see
  `docs/libcint_accuracy_notes.md`.
