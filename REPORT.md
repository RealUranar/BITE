# gtoint – findings and results

Final report on `gtoint` (working name). State: all plan steps finished; git tag `speed-4` plus documentation commits; local repository only. Work period: 2026-11-25 to 2026-11-26. Every fact and number comes from the project documents named at the end of each section.

## 1. Summary

`gtoint` is a C++20 library for molecular integrals over generally contracted Cartesian or real-spherical Gaussians up to l = 10. It covers overlap, kinetic, nuclear attraction for arbitrary point charges, multipoles (order 0–4), two-, three- and four-centre Coulomb integrals, three-centre overlap, erf/erfc range separation, first derivatives of all classes, and density-fitting and J/K drivers. It has a C++ API and a C ABI (application binary interface). It was built and tested on Windows x64 only (clang-cl 22, AVX2).

Against libcint 6.1.3 (with its optimiser `CINTOpt`, spherical, one thread, i9-13900) gtoint takes 0.13–0.89 of the libcint time for one-electron integrals, 0.83–0.87 for (P|Q), 0.43–0.62 for (ab|P), 0.62 for the three-centre overlap, and 0.43–0.56 for (ab|cd). The first prototype was 4–6 times slower than libcint, and 47 times slower for contracted water/cc-pVTZ four-centre integrals. In the thread-scaling suite gtoint is faster than a libcint OpenMP loop in every case except (P|Q) for decane at one thread (1.18; 0.71 at 8 threads). The density-contracted three-index drivers take 0.16–0.26 of the time of a libcint loop. gtoint is still slower for three-centre micro blocks with one primitive per shell, (dd|f) at 1.37 and (ff|g) at 1.03, and for their single-use first derivatives, 1.72 and 1.97.

Accuracy was checked against libcint, against the prototype kernels as an oracle, against a 50-digit reference, and with property tests. In the final stress run the worst error against the best oracle was at most 6e-11 relative to a defined scale in every class and L band. libcint itself is less accurate in places: small elements of its Coulomb blocks are off by up to 47 % (its primitive cut-offs), and its `int3c1e` reaches 5e-4 relative error on some random (6,1,7) blocks. Eight defects were found and fixed. Not tested: any platform other than Windows x64, ARM64 (NEON) execution, OpenBLAS and Accelerate, and the full (10,10|10,10) four-centre block against an oracle. The library does not provide relativistic, ECP, F12/Yukawa or second-derivative integrals.

Source: [docs/STATUS.md](docs/STATUS.md), [docs/benchmarks.md](docs/benchmarks.md), [docs/verification.md](docs/verification.md), [README.md](README.md).

## 2. What was built

### 2.1 Integral classes and features

| Area | Content |
|---|---|
| Basis functions | generally contracted shells, Cartesian or real-spherical (orthonormal real Y_lm), l <= 10; unit, primitive or raw normalisation; Gaussian94 reader; bundled Basis Set Exchange sets (not installed with the library) |
| One-electron | overlap, kinetic, nuclear attraction for arbitrary point charges (-sum q_C/\|r-R_C\|), multipoles of order 0–4 about any origin |
| Coulomb | (P\|Q), (ab\|P), (ab\|cd) |
| Three-centre overlap | ⟨abc⟩ |
| Range separation | erf(wr)/r and erfc(wr)/r for every Coulomb class (omega 0: 1/r, > 0: erf, < 0: erfc, libcint sign) |
| Derivatives | first derivatives with respect to centre coordinates for all classes (differentiated shell l <= 9); per-atom gradient helpers |
| Drivers | whole-tensor OpenMP drivers with Schwarz screening (default 1e-14, `Screening::off()` exact, optional Estimate mode); dense, packed and shell-pair-list 3c outputs; bit-identical for any thread count |
| Density fitting, J/K | `contract_3c_density`, `contract_3c_coefficients`, `DensityFitter` (Coulomb or overlap metric, charge constraint, pseudo-inverse fallback), `coulomb_matrix_ri`, `build_jk` (integral-direct J+K), contracted RI-J gradient |
| Shell-block API | `Engine`, `DerivEngine` |
| Interfaces | C++ API (`gtoint/gtoint.hpp`); C ABI (`gtoint/gtoint.h`: one `gtoint_last_error`, checked lengths, size queries, int64 sizes, trailing nullable options struct) |
| Packaging | static library by default, `GTOINT_BUILD_SHARED`, install and `find_package(gtoint)`, Fortran and ctypes sketches |
| Not provided | relativistic, spinor, spin-orbit, magnetic-field integrals; F12/Yukawa; ECPs; grid integrals; complex integrals; derivatives above first order |

### 2.2 Build options (`cmake/Options.cmake`)

| Option | Values |
|---|---|
| `GTOINT_OPENMP` | OFF, SYSTEM (the compiler's own), LLVM, IOMP (Intel runtime) |
| `GTOINT_BLAS` | NONE, MKL (static), ACCELERATE, OPENBLAS (density fitter only) |
| `GTOINT_ARCH` | portable, x86-64-v3 (AVX2 + FMA, default on x86-64), native |
| `GTOINT_BUILD_SHARED` | default OFF |
| `GTOINT_BUILD_TESTS` / `GTOINT_BUILD_BENCH` | tests default ON, benchmark default OFF |
| `GTOINT_WITH_LIBCINT_REF` | libcint is built for tests and benchmarks only; the library never calls it |

No `-ffast-math`; `-ffp-contract=off` everywhere.

### 2.3 Tests and tools

| Item | Content |
|---|---|
| Test suite | 57 ctest entries (default build; also 57 with OpenMP off and BLAS none; 58 with the shared library). Kinds: unit, properties, ref (vs libcint), golden, install, stress |
| Golden data | 38 sets (libcint values plus self-consistency); run without libcint |
| Property tests | libcint-independent: invariance, symmetry, cross-class identities, bounds, edge cases |
| `gtoint_stress` | seeded differential tester (section 4) |
| `gtoint_bench` | benchmark harness vs libcint, run by `tools\run_bench.ps1` |
| `tools\build.ps1` | configure, build, test wrapper |
| Examples | `cpp_overlap`, `c_api`, `df_fit`, `gradient`, `c_df` (run against the installed tree by `install.consumer`), `python_ctypes`, `fortran_overlap` (not compiled here) |
| Documents | README, guide, conventions, libcint migration guide, literature, verification, benchmarks, libcint accuracy notes |

### 2.4 Timeline

| Phase | Tag / commits | Content |
|---|---|---|
| Set-up | `c6a6868`, `86c023c` | build skeleton, literature review |
| Prototype | `prototype-v0` | basis types, Boys function, McMurchie–Davidson primitives, generic kernels for all classes, API, C ABI, tests, golden data, benchmark harness |
| Speed pass 1 | `speed-2` | shell-pair data, primitive screening, solid-harmonic Hermite kets, SIMD Boys, Gauss–Hermite 1e kernels |
| Features, speed pass 2 | `speed-3` | screened multithreaded drivers, first derivatives, density-contracted drivers, kernel pass 2 |
| Test and fix round | `5a86244`, `53267a2`, `e5a71f2` | docs, stress tool, configuration matrix, C ABI clean-up, direct erfc |
| Speed pass 3 | `c745dc1`, `8632ad7`, `speed-4` | driver scaling, J-engine, final benchmarks |

Source: [README.md](README.md), [docs/STATUS.md](docs/STATUS.md), [docs/guide.md](docs/guide.md), [docs/conventions.md](docs/conventions.md).

## 3. Literature findings and design decisions

The review has 64 references, each checked against a publisher, Crossref, arXiv or repository record in November 2026; unchecked ones were left out. Conclusions and what the project did:

| Topic | Literature finding | Decision in gtoint | Reason given in the docs |
|---|---|---|---|
| Base algorithm | The best scheme depends on contraction degree K and angular momentum L (PRISM). Contraction-level transfer wins for low L, high K; high L, low K is limited by per-integral cost and memory traffic. | McMurchie–Davidson (MD) for every class, contraction moved to shell-pair level | MD shares pair data, Boys seed, erf/erfc policy and derivative mechanism across classes; bra and ket meet only in the Hermite integrals R, so either side can be contracted first; code size stays manageable at l = 6 and 8 |
| 4c integrals | A CPU study on AVX2 and NEON reaches up to 50 % of FP64 peak with batched MD. Rys needs 11–14 roots at the target L, and libcint warns of instability above 10 roots. | Batched SIMD MD with Hermite contraction on both pairs; Rys not the primary engine | as left; HGP (Head-Gordon–Pople) low-L kernels listed as optional, benchmark-gated |
| Auxiliary shells | Solid-harmonic Gaussians equal Hermite Gaussians up to a transform; differentiation increments Hermite indices | Solid-harmonic Hermite kets | fewer components; derivative as Hermite shift |
| Boys function | Taylor table with downward recursion and asymptotic branch (Weiss–Ochsenfeld); table-free closed forms (Laikov, minimax) suit SIMD because NEON has no gathers | Table plus Taylor as reference and scalar path (1.4e-15 max relative error); batched SIMD Boys/R (`boys_simd`, `hermite_batch`), widths 4, 2, 1 | the SIMD path uses the same table as the scalar path (`src/math/boys_simd.hpp`); a table-free form was not built |
| 1e integrals | not a literature topic beyond MD E coefficients | Gauss–Hermite quadrature for 1e classes and the three-centre overlap | the quadrature is exact for a polynomial times a Gaussian; it was faster than the E-coefficient route and removed the ⟨abc⟩ cancellation (now 1.2e-14 or less) |
| Density-contracted drivers | J-engine: fold density or fitting coefficients into a Hermite density per shell pair; (ab\|P) is never stored | J-engine (Hermite density and potential per pair) for `contract_3c_density`, `contract_3c_coefficients`, `DensityFitter`, `coulomb_matrix_ri` | 2–3x faster than the packed tensor, no storage (section 5) |
| Screening | primitive-pair cut-off; Schwarz (rigorous); distance-dependent 3c estimators | primitive-pair screening in pair data; rigorous Schwarz default 1e-14; optional non-rigorous Estimate mode for (ab\|P), a distance-dependent estimate after Hollman, Schaefer and Valeev (`src/drivers/screening.hpp`; measured error at most 10x threshold) | rigorous default keeps control; Estimate documented as non-rigorous |
| Range separation | compute erfc directly; 1/r minus erf cancels | direct short-range Boys function G_m(T,u) in all R builders; 1.8e-14 relative vs a 40-digit reference, m <= 40; erfc costs 1.3–1.6x erf | defect D6: first version used 1/r minus erf, as libcint does |
| Derivatives | translational invariance removes one centre; contract gradients to avoid storing derivative integrals | Hermite shift for the auxiliary-centre derivative; invariance in drivers; contracted RI-J gradient | as left |
| Hardware | batch shell sets; cost-ordered dynamic scheduling; deterministic reductions; no fast-math | SIMD batching; refitted task cost model; per-thread workspaces kept between calls; bit-identical thread results; `-ffp-contract=off` | as left |

Ideas from the review that were not implemented:
- An Ahlrichs-type simplified Obara–Saika kernel for explicit (ab|P). The review recommended it; only MD kernels with low-L paths and batched (ab|P) list entries were built.
- Generated HGP kernels for low-L, high-K 4c classes (optional in the review).
- Far-field multipole methods, local DF, Cholesky, tensor hypercontraction: treated as layers above the integral library.
- Grid (semi-numerical exchange) kernels: listed as not provided.

Source: [docs/literature.md](docs/literature.md), [docs/STATUS.md](docs/STATUS.md), [docs/verification.md](docs/verification.md).

## 4. Accuracy and verification

### 4.1 Methods

| Method | What it checks |
|---|---|
| libcint reference tests (`ref.*`) | every class vs libcint 6.1.3 (NoSpherA2 fork) |
| Property tests | symmetry, invariance, cross-class identities, Schwarz bounds, edge cases; no libcint |
| Golden data | 38 stored sets, run without libcint |
| `gtoint_stress` | seeded random, deliberately nasty shell tuples; each case computed by every route of the library and compared with the other routes and oracles; `stress.smoke` takes about 10 s |
| Oracle 1 | generic MD kernels of `prototype-v0`, compiled as `gtoint::oracle` |
| Oracle 2 | independent three-centre overlap (`ovl3_ref.hpp`: centre differences, polynomial moments), since the prototype's cancels |
| Oracle 3 | derivatives by the auxiliary-shell formula; four-point finite differences |
| High-precision references | `hp_ref.py`: 50-digit Decimal MD reference (all energy classes, omega, derivatives); `erfc_boys_ref.py`: erfc Boys function, at least 40 digits, 1618 points, m <= 40, T in [0, 1e9] |
| Identities | erf + erfc = 1/r, translational invariance, linearity in charges, multipole origin shift, Schwarz diagonals |
| libcint in the stress tool | l <= 3, exponents 1e-2 to 1e5, omega >= 0 only |
| Configuration matrix | debug, ASan, UBSan, OpenMP off/LLVM/IOMP, BLAS none, arch portable/native, SIMD width 1/2, no libcint, tests off, shared library; GCC 11 in WSL |
| Sanitizers | Windows clang-cl ASan (unit, properties, golden, ref) and UBSan (unit, properties, golden; no reports); Linux g++ 11.4 `-fsanitize=address,undefined` (unit, properties, golden; no reports) |

Routes compared in the stress tool include the ShellView kernel, pair-data kernel (with and without primitive screening), batched `(ab|c_i)` lists, `Engine`/`DerivEngine`, all drivers, the C ABI (bit-identical to C++), spherical vs Cartesian-to-spherical, all argument permutations, screening off/rigorous/estimate at 1e-14, 1e-10, 1e-8, 1/3/8/32 threads (bit-identical), the J-engine kernels, `DensityFitter` residuals and gradient helpers.

Parameter space: l 0–10 (derivatives 0–9); 1–12 primitives; 1–6 general contractions (including identical and near-linearly-dependent); exponents 1e-3 to 1e7; coincident, nearly coincident, collinear and distant (±250 bohr) centres; omega from -1e4 to 1e3; up to 3000 point charges.

Error metric: max absolute difference divided by the larger of a natural scale (Cauchy–Schwarz bound) and the maximum of the reference block. Tolerance 1e-11 x max(1, (L/6)^2), with documented floors where arithmetic cannot do better (oracle's transformation rounding, cancelling contractions, coordinate conditioning 1.1e-14 |R|max sqrt(alpha_max)).

### 4.2 Measured agreement

Worst error against the best oracle, final broad run (seed 31), by total angular momentum L. The numbers bound oracle error plus library error.

| class | L <= 4 | 5–8 | 9–12 | 13–16 | > 16 |
|---|---|---|---|---|---|
| overlap | 7e-12 | 5e-12 | 6e-13 | 3e-13 | 5e-12 |
| kinetic | 6e-12 | 1e-11 | 6e-13 | 6e-13 | 6e-13 |
| multipole (order <= 4, far origins) | 9e-14 | 5e-14 | 6e-13 | 1e-13 | 6e-14 |
| nuclear (up to 3000 charges) | 3e-13 | 1e-13 | 2e-13 | 9e-15 | - |
| (a\|b), omega in {0, ±1e-3, ±0.3, 5, 1e3} | 6e-13 | 4e-13 | 4e-14 | 5e-13 | 2e-12 |
| (ab\|c) | 1e-13 | 1e-13 | 8e-14 | 1e-15 | 2e-14 |
| (ab\|cd) | 7e-13 | 3e-13 | 1e-13 | 1e-13 | 3e-14 |
| three-centre overlap | 2e-13 | 8e-15 | 1e-14 | 5e-15 | 9e-15 |
| erfc, omega <= -5, own Schwarz scale (2c / 3c / 4c) | 6e-14 / 4e-14 / 4e-14 | 3e-14 / 3e-14 / 4e-14 | 4e-13 / 3e-13 / 1e-13 | 2e-13 / 4e-15 / 7e-16 | 6e-11 / 1e-17 / - |
| erfc, omega -0.3 to -1e4, chains to 60 bohr (non-delta routes) | 2e-13 | 2e-14 | 3e-14 | 3e-14 | - |
| first derivatives, one-electron | 2e-12 | 5e-12 | 3e-12 | 3e-13 | 2e-11 |
| first derivatives, Coulomb and ⟨abc⟩ | 2e-13 | 2e-13 | 1e-11 | 9e-15 | 1e-14 |

Further results:
- erfc (s|s) closed form, relative to its own value (including exponentially small values): 6e-13.
- One l = 10 block per class (`lmax`): 4e-13.
- Direct erfc Boys function: at most 1.8e-14 relative to G_m over the 40-digit scan. The old 1/r minus erf was unbounded in relative terms (1e-266 computed for an exact 1e-300).
- Driver routes (dense, packed, pair list, C ABI, threads) are bit-identical to each other and agree with `Engine` blocks to rounding. Screening errors stayed below the documented bounds.
- Against libcint (l <= 3): one-electron integrals agree to 2e-11. libcint Coulomb blocks deviate by up to 47 % for small elements (its primitive cut-offs); `hp_ref.py` confirms gtoint (at most 1e-12).
- Result of the final run: no unexplained failure. Flagged cases: libcint-4c (15 cases, libcint is off), two erfc cases in the delta-like regime (library and oracle equally off), one screened-gradient check whose tolerance ignored the screening threshold (check fixed).

### 4.3 Defects found and fixed

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| D1 | coincident centres, small-omega erf: elements that vanish by parity wrong by up to 3e-5 of the Schwarz scale | product centre formed as (aA + bB)/p - A; rounding feeds odd Hermite terms | P-A, P-B, P-C from centre differences |
| D2 | derivatives of (ab\|c), (ab\|cd) with an l = 10 partner of the differentiated shell: wrong blocks or heap corruption | derivative plan cache sized for the wrong maximum l | table sized by maximum angular momentum |
| D3 | workspace requests of 2^61 doubles or more wrapped to a tiny block | size arithmetic overflow | `std::bad_alloc` above 2^58 doubles |
| D4 | huge general contractions overflowed int sizes silently | unchecked products in `Basis` and shell-pair rows | `invalid_argument`, `length_error` |
| D5 | `coulomb_4c` with nbf above 65535 (derivatives 40000): wrapped size, writes past buffer | nbf^4 unchecked | `std::length_error` |
| D6 | erfc blocks with absolute error about 1e-16 of the 1/r integral: up to 3e-7 of own Schwarz scale for omega^2 >> exponent; no relative accuracy where erfc is exponentially small | erfc formed as 1/r minus erf in every R builder (as in libcint) | direct short-range Boys function in all 2c/3c/4c and derivative kernels |
| D7 | `coulomb_3c_deriv` threw for an l = 10 auxiliary shell even if not differentiated | over-strict check | check only when the auxiliary centre is differentiated |
| D8 | `build_jk`: chunk buffers unbounded in number (up to 512) | ordered fold without back-pressure | chunk window from `ExecOptions::buffer_bytes` (default 4 GiB); results bit-identical |

Reviewed without code change (covered by `unit.test_stress_regressions`): lazily built tables first used from 32 threads, exceptions in OpenMP loops, concurrent const `DensityFitter`, NaN inputs (no hang), argument validation, (10,10|10,10) at the Boys limit. A flagged erfc case (`drv_3c` case 528, 2.2e-11 against an allowed 1e-13) was rounding noise of the 1/r minus erf reference, not an estimator defect; it passes with direct erfc.

### 4.4 Known numerical limitations
- **erfc in the delta-like regime** (omega^2 much larger than exponents, high L): the kernel approaches a delta function, the seeds hardly depend on order, and the MD contraction cancels by up to about (omega^2/rho)^(L/2), in the library and the prototype oracle alike. Example: a d x tight-s | l = 6 diffuse block has 3e-7 and 1.6e-5 of its Schwarz scale at omega = -1e3 and -1e4, and 3e-14 at omega = -30. Typical range-separated functionals (|omega| about 1 or less, valence exponents) are outside this regime; very diffuse high-l functions can reach it. A cure would need a different recursion.
- **Derived centres and cancelling transforms**: centres from translational invariance, and blocks far below their Cartesian or Hermite intermediates (nearly coincident centres, small-omega erf), carry an absolute error at the natural scale. Elements far below it lack relative accuracy (example: a (ss|f) derivative at 1e-6 bohr separation is 8 % off relative to itself, 3e-21 of the natural scale). Same for 1/r blocks with near-linearly-dependent contractions and for tight functions far from the origin (about eps |R| sqrt(alpha), also in the prototype).
- The three- and four-centre derivative drivers and the gradient helpers apply `ExecOptions::screening` with a rigorous derivative bound (documented in `derivatives.hpp`).
- `build_jk` with `buffer_bytes` below threads x buffer size leaves threads idle (by design).
- Not exercised by the stress tool: random 4c tuples above l = 7 and 3c above l = 8 against the oracle (cost); the full (10,10|10,10) block (L = 40, 150 MB, oracle about 6e13 flops); NEON builds; sanitizer runs of the stress tool.

Source: [docs/verification.md](docs/verification.md), [README.md](README.md), [docs/STATUS.md](docs/STATUS.md).

## 5. Performance

### 5.1 Machine and method
- i9-13900 (8 P-cores with hyper-threading, 16 E-cores), idle; clang-cl 22.1.8, `win-clang-release` (RelWithDebInfo, `x86-64-v3`, `-ffp-contract=off`); libcint 6.1.3 with `CINTOpt`; Intel OpenMP. 8 threads run on P-cores, 32 on all cores.
- Same shell tuples and order on both sides, both spherical. gtoint calls `gtoint::kernel::*` with one warm workspace; libcint calls `*_sph` with optimiser and preallocated cache. Each case is checked before timing (sums agree to 1e-8; 1e-5 for micro classes with an i shell). Times are minima over at least 5 interleaved repeats and at least 0.3 s per side.
- Multi-thread drivers use screening 1e-14 and are compared with a PySCF-style libcint OpenMP loop (dynamic schedule, per-thread cache, `CINTOpt`, same symmetry and layout).
- **Ratio = gtoint time / libcint time; below 1 means gtoint is faster.**
- Each speed-4 file is one run. Single-thread suites are pinned to a P-core; multi-thread suites are unpinned.

### 5.2 Development history, single thread, per class

| case | gtoint ms | libcint ms | prototype | speed-2 | speed-3 | speed-4 |
|---|---:|---:|---:|---:|---:|---:|
| 1e: benzene/def2-TZVP overlap | 0.643 | 0.943 | 2.47 | 0.68 | 0.69 | 0.68 |
| 1e: kinetic | 0.797 | 1.87 | 1.93 | 0.43 | 0.43 | 0.43 |
| 1e: nuclear | 7.13 | 56.0 | 0.30 | 0.13 | 0.13 | 0.13 |
| 1e: dipole | 1.32 | 1.47 | - | 0.89 | 0.89 | 0.89 |
| 1e: second moment | 2.23 | 2.86 | - | 0.78 | 0.80 | 0.78 |
| 2c: benzene/def2-universal-jkfit (P\|Q) | 3.60 | 4.12 | 4.65 | 0.88 | 0.86 | 0.87 |
| 2c: water/cc-pv6z-rifit (P\|Q) | 3.56 | 4.27 | 3.94 | 0.85 | 0.83 | 0.83 |
| 3c: water/def2-svp+jkfit (ab\|P) | 0.805 | 1.31 | 4.76 | 0.94 | 0.68 | 0.62 |
| 3c: benzene/def2-svp+jkfit (ab\|P) | 63.0 | 146 | 4.87 | 0.76 | 0.45 | 0.43 |
| 3c: benzene/def2-tzvp+jkfit (ab\|P) a>=b | 106 | 215 | 5.19 | 0.77 | 0.51 | 0.49 |
| 3c: benzene/def2-svp+jkfit ⟨abP⟩ | 69.9 | 113 | 3.84 | 0.64 | 0.64 | 0.62 |
| 4c: water/def2-SVP (ab\|cd) | 0.937 | 1.82 | 5.42 | 0.74 | 0.51 | 0.51 |
| 4c: water/cc-pVTZ (ab\|cd) | 26.0 | 60.1 | 47.35 | 0.63 | 0.44 | 0.43 |
| 4c: benzene/def2-SVP (ab\|cd) | 373 | 669 | 6.41 | 0.75 | 0.55 | 0.56 |

(gtoint ms and libcint ms are the speed-4 times; `-` = case not in that file.) Drivers of the changes: prototype to speed-2 was shell-pair data with primitive screening (removed the 47x penalty), solid-harmonic Hermite kets, early contraction, SIMD Boys/R, and Gauss–Hermite for 1e and ⟨abc⟩. Speed-2 to speed-3 was kernel pass 2 (batched (ab|P) list entry, low-L paths), taking (ab|P) from 0.76–0.94 to 0.45–0.68 and (ab|cd) from 0.63–0.75 to 0.44–0.55. Speed-3 to speed-4 changed the drivers (cost model, workspaces, J-engine); single-thread kernel ratios are essentially unchanged.

### 5.3 Micro benchmarks (time per shell tuple; K = primitives per shell)

| class | K | gtoint us | libcint us | prototype | speed-2 | speed-3 | speed-4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| (ss\|ss) | 1 | 0.0212 | 0.0583 | 3.97 | 0.36 | 0.36 | 0.36 |
| (pp\|pp) | 1 | 0.302 | 0.351 | 4.58 | 1.37 | 0.87 | 0.86 |
| (dd\|dd) | 1 | 2.68 | 3.36 | 5.56 | 0.95 | 0.79 | 0.80 |
| (ff\|ff) | 1 | 20.8 | 29.5 | 5.72 | 0.75 | 0.71 | 0.70 |
| (gg\|gg) | 1 | 113 | 180 | 6.35 | 0.64 | 0.62 | 0.63 |
| (ii\|ii) | 1 | 1550 | 4710 | 4.80 | 0.32 | 0.31 | 0.33 |
| (ss\|s) | 1 | 0.0251 | 0.0556 | 3.43 | 0.44 | 0.44 | 0.45 |
| (pp\|d) | 1 | 0.189 | 0.245 | 4.24 | 1.36 | 0.77 | 0.77 |
| (dd\|f) | 1 | 1.11 | 0.808 | 6.83 | 1.47 | 1.33 | 1.37 |
| (ff\|g) | 1 | 5.57 | 5.40 | 5.26 | 1.05 | 1.03 | 1.03 |
| (gg\|i) | 1 | 25.8 | 30.0 | 5.66 | 0.85 | 0.85 | 0.86 |
| (ss\|ss) | 3 | 0.483 | 1.24 | 5.32 | 0.39 | 0.39 | 0.39 |
| (pp\|pp) | 3 | 4.94 | 16.6 | 4.65 | 0.37 | 0.30 | 0.30 |
| (dd\|dd) | 3 | 110 | 192 | 6.47 | 0.60 | 0.58 | 0.57 |
| (ff\|ff) | 3 | 998 | 1810 | 6.81 | 0.55 | 0.55 | 0.55 |
| (gg\|gg) | 3 | 5790 | 12000 | 7.28 | 0.48 | 0.48 | 0.48 |
| (ii\|ii) | 3 | 98000 | 218000 | 8.53 | 0.45 | 0.46 | 0.45 |
| (ss\|s) | 3 | 0.297 | 0.457 | 4.41 | 0.66 | 0.66 | 0.65 |
| (pp\|d) | 3 | 2.16 | 4.16 | 3.10 | 0.63 | 0.51 | 0.52 |
| (dd\|f) | 3 | 9.57 | 17.2 | 3.63 | 0.59 | 0.54 | 0.56 |
| (ff\|g) | 3 | 51.7 | 129 | 2.34 | 0.40 | 0.40 | 0.40 |
| (gg\|i) | 3 | 217 | 445 | 3.87 | 0.49 | 0.49 | 0.49 |

Differences of 0.01–0.03 between speed-3 and speed-4 here are within the noise level of the suite.

### 5.4 Thread scaling (suite `mt`)
Wall time of the public tensor drivers; eff = t(1) / (N t(N)). Systems: benzene/def2-TZVP+jkfit dense (27.5 M integrals), decane/def2-SVP+jkfit packed, benzene/def2-SVP (ab|cd) dense, decane/jkfit (P|Q).

| case | threads | gtoint s | libcint s | ratio | eff gtoint | eff libcint |
|---|---:|---:|---:|---:|---:|---:|
| (ab\|P) benzene TZVP dense | 1 | 0.0972 | 0.245 | 0.40 | 100% | 100% |
| | 8 | 0.0148 | 0.0329 | 0.45 | 82% | 93% |
| | 32 | 0.00973 | 0.0198 | 0.49 | 31% | 39% |
| (ab\|P) decane SVP packed | 1 | 0.197 | 0.653 | 0.30 | 100% | 100% |
| | 8 | 0.0413 | 0.112 | 0.37 | 60% | 73% |
| | 32 | 0.0193 | 0.0461 | 0.42 | 32% | 44% |
| (ab\|cd) benzene SVP dense | 1 | 0.522 | 1.02 | 0.51 | 100% | 100% |
| | 8 | 0.0925 | 0.197 | 0.47 | 70% | 65% |
| | 32 | 0.0556 | 0.135 | 0.41 | 29% | 24% |
| (P\|Q) decane/jkfit | 1 | 0.0117 | 0.00988 | 1.18 | 100% | 100% |
| | 8 | 0.00224 | 0.00317 | 0.71 | 65% | 39% |
| | 32 | 0.000901 | 0.00430 | 0.21 | 41% | 7% |
| ⟨abP⟩ decane SVP packed | 1 | 0.262 | 0.484 | 0.54 | 100% | 100% |
| | 8 | 0.0432 | 0.0773 | 0.56 | 76% | 78% |
| | 32 | 0.0223 | 0.0365 | 0.61 | 37% | 41% |

- gtoint is faster at every thread count except (P|Q) at one thread (11.7 ms against 9.9 ms).
- 8-thread efficiency: 60–82 % for gtoint, 39–93 % for libcint. Dense (ab|cd) is limited by the scatter into a large tensor (65–70 % for both). 32 threads give 1.5–2.5x the speed of 8 for gtoint. (P|Q) takes 0.9–12 ms, too short for stable scaling figures.
- On this hybrid CPU the all-core clock is lower than the single-core clock. One measurement with 8 independent single-thread jobs gave about 78 % of single-thread speed per job. That is one indication, not a ceiling: dense (ab|P) was repeatedly measured at 82–84 % (gtoint) and 87–93 % (libcint loop).

### 5.5 First derivatives (suite `deriv`)
libcint ip = -d/dA; gtoint negates inside the timed loop. d/E = derivative time / energy time of the same library.

| case | gtoint ms | libcint ms | ratio | gtoint d/E | libcint d/E |
|---|---:|---:|---:|---:|---:|
| benzene/def2-SVP int1e_ipovlp | 0.338 | 0.561 | 0.60 | 1.7 | 1.7 |
| int1e_ipkin | 0.883 | 1.37 | 0.64 | 3.8 | 1.9 |
| int1e_ipnuc | 9.66 | 29.5 | 0.33 | 3.9 | 2.2 |
| benzene/jkfit int2c2e_ip1 | 8.22 | 8.59 | 0.96 | 2.3 | 2.1 |
| SVP+jkfit int3c2e_ip1 | 199 | 319 | 0.62 | 1.8 | 2.2 |
| SVP+jkfit int3c2e_ip2 | 215 | 326 | 0.66 | 1.9 | 2.2 |
| water/cc-pVTZ int2e_ip1 | 51.7 | 135 | 0.38 | 2.0 | 2.2 |

Micro classes (ratios; ip1/ip2 = derivative on orbital/auxiliary side; 3c ip1 uses the single-use ShellView entry that builds pair data per call):

| class | K | E | ip1 | ip2 |
|---|---:|---:|---:|---:|
| (pp\|pp) | 1 | 0.93 | 0.95 | - |
| (dd\|dd) | 1 | 0.81 | 0.69 | - |
| (ff\|ff) | 1 | 0.77 | 0.67 | - |
| (dd\|f) | 1 | 1.20 | 1.72 | 0.74 |
| (ff\|g) | 1 | 1.08 | 1.97 | 0.69 |
| (dp\|h) | 1 | 0.39 | 0.43 | 0.25 |
| (pp\|pp) | 3 | 0.32 | 0.34 | - |
| (dd\|dd) | 3 | 0.56 | 0.39 | - |
| (ff\|ff) | 3 | 0.54 | 0.39 | - |
| (dd\|f) | 3 | 0.56 | 0.78 | 0.32 |
| (ff\|g) | 3 | 0.41 | 0.97 | 0.32 |
| (dp\|h) | 3 | 0.33 | 0.41 | 0.23 |

Derivative drivers, 8 threads (RI-J gradient compared with the energy `coulomb_3c` driver):

| driver | gtoint ms | libcint ms | ratio | gtoint d/E | libcint d/E |
|---|---:|---:|---:|---:|---:|
| overlap_deriv | 0.0887 | 0.256 | 0.35 | 1.5 | 4.5 |
| kinetic_deriv | 0.161 | 0.390 | 0.41 | 3.4 | 3.3 |
| nuclear_deriv | 0.928 | 4.79 | 0.19 | 4.6 | 4.4 |
| coulomb_2c_deriv | 0.834 | 2.10 | 0.40 | 2.1 | 1.6 |
| coulomb_3c_deriv_orb | 28.5 | 51.5 | 0.55 | 5.9 | 4.0 |
| coulomb_3c_deriv_aux | 24.1 | 30.2 | 0.80 | 5.0 | 2.4 |
| coulomb_3c_gradient (RI-J) | 11.3 | 87.9 | 0.13 | 2.3 | 6.8 |
| water/cc-pVTZ coulomb_4c_deriv | 44.3 | 91.0 | 0.49 | 5.2 | 7.0 |

### 5.6 Density-contracted drivers (suite `contracted`)
`gamma` = `contract_3c_density`, `J(c)` = `contract_3c_coefficients`, RI fit = `DensityFitter::fit`, plus `build_jk`. "dense" = tensor driver then MKL contraction; "libcint" = OpenMP loop over `int3c2e_sph`/`int2e_sph` blocks contracted on the fly. Sizes: decane/def2-SVP nbf 250, naux 1146; benzene/def2-TZVP nbf 222, naux 558; benzene/def2-SVP nbf 114.

| case | thr | gtoint s | dense s | libcint s | gt/dense | gt/libcint |
|---|---:|---:|---:|---:|---:|---:|
| gamma decane SVP+jkfit | 1 | 0.0995 | 0.204 | 0.641 | 0.49 | 0.16 |
| | 8 | 0.0154 | 0.0375 | 0.0959 | 0.41 | 0.16 |
| | 32 | 0.0101 | 0.0256 | 0.0459 | 0.40 | 0.22 |
| J(c) decane | 1 | 0.102 | 0.207 | 0.633 | 0.49 | 0.16 |
| | 8 | 0.0167 | 0.0490 | 0.100 | 0.34 | 0.17 |
| | 32 | 0.00953 | 0.0257 | 0.0440 | 0.37 | 0.22 |
| RI fit decane | 1 | 0.122 | 0.229 | 0.671 | 0.53 | 0.18 |
| | 8 | 0.0271 | 0.0479 | 0.111 | 0.57 | 0.24 |
| | 32 | 0.0224 | 0.0334 | 0.0572 | 0.67 | 0.39 |
| gamma benzene TZVP+jkfit | 1 | 0.0545 | 0.100 | 0.228 | 0.54 | 0.24 |
| | 8 | 0.00624 | 0.0174 | 0.0323 | 0.36 | 0.19 |
| | 32 | 0.00480 | 0.0114 | 0.0182 | 0.42 | 0.26 |
| J(c) benzene TZVP+jkfit | 1 | 0.0409 | 0.0968 | 0.224 | 0.42 | 0.18 |
| | 8 | 0.00639 | 0.0187 | 0.0309 | 0.34 | 0.21 |
| | 32 | 0.00382 | 0.0111 | 0.0172 | 0.34 | 0.22 |
| J+K benzene SVP | 1 | 0.483 | 0.607 | 0.727 | 0.80 | 0.66 |
| | 8 | 0.0851 | 0.202 | 0.116 | 0.42 | 0.73 |
| | 32 | 0.0518 | 0.109 | 0.0507 | 0.47 | 1.02 |
| J+K decane SVP | 1 | 5.74 | - | 7.41 | - | 0.78 |
| | 8 | 1.03 | - | 1.26 | - | 0.82 |
| | 32 | 0.683 | - | 0.804 | - | 0.85 |

- The three-index drivers (density folded into each pair's Hermite expansion) are 2–3x faster than building the packed tensor (gt/dense 0.34–0.54) and 3.8–6.3x faster than the libcint loop (0.16–0.26), without storing the tensor.
- The full RI fit takes 0.53–0.67 of the dense route and 0.18–0.39 of libcint (metric and Cholesky are shared work).
- J+K is faster than libcint at 1 and 8 threads (0.66–0.82) and on par at 32 (benzene 1.02, decane 0.85).
- Not run: RI fit for benzene/def2-TZVP; J+K decane against dense (31 GB tensor).

### 5.7 Where gtoint is still slower than libcint
Every case with ratio above 1.0 in the speed-4 files:

| case | ratio | note |
|---|---:|---|
| micro (dd\|f), K=1 | 1.37 | 1.1 vs 0.81 us per tuple; derivatives: energy 1.20, ip1 1.72 |
| micro (ff\|g), K=1 | 1.03 | derivatives: energy 1.08, ip1 1.97 |
| (P\|Q) decane/jkfit, 1 thread | 1.18 | 0.71 at 8, 0.21 at 32 threads; milliseconds only |
| `overlap` driver, benzene SVP, 8 threads | 1.03 | 58 vs 56 us |
| `build_jk` benzene SVP, 32 threads | 1.02 | 51.8 vs 50.7 ms |

- The micro ip1 slowness is the single-use `ShellView` entry (pair-data set-up per call). ip2 is 0.69–0.74 and the drivers, which reuse pair data, are below 1. (ff|g) K=3 ip1 is 0.97.
- Near 1 but not above: `int2c2e_ip1` 0.96; (pp|pp) K=1 derivatives 0.93 and 0.95.
- gtoint's d/E is higher than libcint's for `ipkin` (3.8 vs 1.9), `ipnuc` (3.9 vs 2.2), `coulomb_3c_deriv_orb` (5.9 vs 4.0) and `coulomb_3c_deriv_aux` (5.0 vs 2.4); absolute times are still lower.

### 5.8 Measurement caveats
- Multi-thread suites are unpinned; single runs vary by 10–30 %. Ratios within about 0.1 of each other at 8 and 32 threads are not distinguishable.
- (P|Q) cases take milliseconds or less and are dominated by timer, scheduling and cache state; benzene/def2-SVP cases at 8 threads take 0.05–0.9 ms.
- The same micro class in two suites differs by the noise level ((dd|f) K=1: 1.37 in `all`, 1.20 in `deriv`).
- One machine, one compiler, one libcint build.

Source: [docs/benchmarks.md](docs/benchmarks.md), [docs/STATUS.md](docs/STATUS.md).

## 6. Finding about libcint

gtoint's own tests suggested that libcint 6.1.3 (NoSpherA2 fork, `PYPZPX=ON`, `WITH_RANGE_COULOMB=ON`) is inaccurate for `int3c1e` and for high-l one-electron integrals. An independent check (2026-11-25) used a stand-alone C driver, with no gtoint code on the libcint side, against exact references (Fractions, 60-digit Decimal). Low L agrees to 2e-15, so the conventions are right. Four-centre integrals were not checked.

**`int3c1e` accuracy degrades smoothly with L = la+lb+lc** (worst of four geometries, relative to the block maximum):

| (la,lb,lc) | L | libcint | gtoint |
|---|---:|---:|---:|
| (2,2,2) | 6 | 2.3e-15 | 1.1e-15 |
| (3,2,2) | 7 | 2.8e-14 | 6.8e-16 |
| (3,3,3) | 9 | 6.7e-13 | 1.3e-15 |
| (4,4,2) | 10 | 1.5e-12 | 1.6e-15 |
| (4,4,4) | 12 | 1.3e-11 | 1.4e-15 |
| (4,0,8) | 12 | 2.0e-10 | 3.0e-15 |
| (6,1,7) | 14 | 2.0e-09 | 2.7e-15 |
| (5,5,5) | 15 | 8.4e-11 | 7.1e-15 |
| (6,6,6) | 18 | 5.9e-09 | 3.3e-15 |

- There is no cliff at L = 7. The error grows about 10x per unit L at generic geometry, and with exponent and distance spread. Non-negligible blocks lose 1e-12 (L = 8–10) to 1e-9 (L = 14–18) typically.
- Random scan (exponents 0.08–60, centres in [-2,2]^3), worst relative errors: (4,4,4) 2.1e-9; (5,5,5) 3.8e-9; (6,6,6) 5.9e-8; (4,0,8) 5.2e-5; (0,0,12) 1.1e-5; (6,1,7) 5.1e-4 (250 samples: 5.3e-4; absolute 6e-7). gtoint on the same scan is at most 1e-13 relative, except (7,7,0) 2.6e-10 and (6,6,6) 7.9e-13 (not investigated).
- The O(1) relative errors claimed earlier are a different effect: all 58 such blocks have an exponent factor above 60 and a block maximum below 1e-25; libcint drops the primitive and returns 0. This is harmless in absolute terms but flagged by a test relative to the block maximum.
- `env[PTR_EXPCUTOFF]` has no effect on `int3c1e` (identical results for 0 and 100).

**Suspected causes** (from reading the source, not patched, not proven by instrumentation):
1. `src/cint3c1e.c` (lines 164, 312) compares with the compile-time macro (60), not the cut-off from `env`; the same in upstream v6.1.3.
2. In `CINTg3c1e_ovlp` (`src/g3c1e.c`, lines 124–190) the moments are built by recurrence and shifted to the i and k centres by horizontal recurrence with centre differences. Intermediates scale as |R|^L while results can be much smaller, so digits are lost with L and distance.

**One-electron integrals** (`int1e_ovlp_cart`, `int1e_kin_cart`, one primitive pair, worst of three geometries): digit loss growing with L is confirmed, kinetic is worse than overlap, and the asymmetry |(a,b) - (b,a)^T| equals the error. The maximum seen was 1.4e-10 (kinetic asymmetry at (8,8)) at exponents 0.5–3. The larger values quoted earlier (1e-8, 1.8e-6) were not reproduced.

| (la,lb) | overlap error | kinetic error |
|---|---:|---:|
| (4,4) | 1.3e-14 | 1.6e-13 |
| (6,6) | 6.7e-13 | 7.0e-12 |
| (8,8) | 4.6e-12 | 5.8e-11 |

**The adapter is not to blame:** a hand-written driver with default settings gives the same numbers, and two independent library builds are bit-identical.

**Relevance for NoSpherA2.** NoSpherA2 uses libcint `int3c1e_sph`. The error of that call grows with angular momentum and reaches about 5e-4 relative on some (6,1,7) blocks in the random scan. The sources do not say how large the effect is for NoSpherA2's actual basis sets and structures, or whether any NoSpherA2 quantity is sensitive to it. In the ladder test the libcint error is 2.8e-14 or less up to L = 7. Whether a check on real inputs is needed is the project owner's decision. gtoint itself needs no change.

Source: [docs/libcint_accuracy_notes.md](docs/libcint_accuracy_notes.md), [docs/STATUS.md](docs/STATUS.md), [docs/verification.md](docs/verification.md).

## 7. Not done / not tested

### 7.1 Platforms and configurations

| Item | Status |
|---|---|
| Windows x64, clang-cl 22 | only platform with the full suite (including libcint reference tests and stress tool) |
| Linux x86-64 | g++ 11.4 built by a direct command line in WSL; unit, properties, golden run, also with ASan and UBSan; libcint reference tests never run off Windows |
| Linux CMake presets (`linux-gcc-release`, `linux-clang-release`) | untested (WSL has CMake 3.22 and no clang); a WSL build was offered on 2026-11-26 and the project owner answered "Not now"; it would need newer CMake, Ninja and clang (downloads not yet approved) |
| macOS (AppleClang, Accelerate, libomp) | untested |
| ARM64 (and the NEON width-2 SIMD path) | every library source compiles with `clang-cl --target=aarch64-pc-windows-msvc -fsyntax-only`; nothing linked or run |
| BLAS | `NONE` and `MKL` tested. `OPENBLAS` and `ACCELERATE` are untested and not yet used: the option links the library, but the linear algebra (`src/drivers/linalg.cpp`) calls only MKL or the built-in routines |
| SIMD | widths 4, 2, 1 tested on x86 only |
| Shared library | built and tested on Windows only (58 of 58 entries) |

"Untested" means no machine was available, not that the code is known to fail.

### 7.2 Accuracy and range
- The full (10,10|10,10) block (L = 40, 150 MB) was not compared with an oracle (about 6e13 flops); only the Schwarz and symmetry unit test covers it. Random 4c tuples above l = 7 and 3c above l = 8 were not run against the oracle.
- libcint was a stress reference only for l <= 3; its four-centre accuracy at high L was not checked independently.
- No sanitizer runs of the stress tool.
- erfc in the delta-like regime has no accuracy guarantee (section 4.4).
- Limits: l <= 10 (derivatives l <= 9); first derivatives only; no relativistic, spinor, spin-orbit, magnetic-field, F12, Yukawa, ECP, grid or complex integrals.

### 7.3 API items left as they are
Decide only if asked: `int natom` and atom indices vs `size_t`; Engine `overlap(a,b,c)` vs driver `overlap_3c`; `fit_density` argument order; `ShellPair` as `uint32_t`; no `[[nodiscard]]`. The licence is undecided (the owner's choice). Bundled basis sets are not installed. The name `gtoint` is a placeholder.

### 7.4 Open speed ideas (none started)
- Derivative pair-data set-up for single-block ip1 calls (relevant to micro (dd|f) 1.72 and (ff|g) 1.97).
- `build_jk` 8-thread efficiency (64–74 %); the loss is in the chunk work and no simple fix was found.
- A batched ⟨abP⟩ list entry.
- The review's optional ideas: an Ahlrichs-type kernel for explicit (ab|P); HGP kernels for low-L, high-K 4c classes.

Source: [README.md](README.md), [docs/STATUS.md](docs/STATUS.md), [docs/verification.md](docs/verification.md), [docs/benchmarks.md](docs/benchmarks.md).

## 8. How to reproduce

```
cmake -P cmake/Bootstrap.cmake                       # once: clang, MKL, Intel OpenMP, ninja in .mambaenv
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Preset win-clang-release -Test
tools\build.ps1 -Preset win-clang-release -BuildDir build\t-x -Test -Filter <regex>    # subset of the tests
tools\build.ps1 -Preset win-clang-release -CMakeArgs '-DGTOINT_OPENMP=OFF' -Test       # another configuration
tools\run_bench.ps1 -Label <name> -Suite all         # also -Suite mt|deriv|contracted, -Pin <cpu>, -Quick
py -3.11 tools\compare_bench.py new.json old.json    # compare stored runs in bench\results\
build\win-clang-release\gtoint_stress.exe --class coulomb_4c --seed 7 --count 5000 --maxl 6   # stress tool
cmake --install build\win-clang-release --prefix D:\gtoint
```

libcint is needed only for the reference tests and benchmarks (`GTOINT_WITH_LIBCINT_REF`, source tree `D:/NoSpherA2_work/libcint`). The libcint accuracy check is reproduced from `tools\libcint_check\` (see `docs/libcint_accuracy_notes.md`).

Source: [README.md](README.md), [docs/STATUS.md](docs/STATUS.md), [docs/benchmarks.md](docs/benchmarks.md), [docs/verification.md](docs/verification.md), [docs/libcint_accuracy_notes.md](docs/libcint_accuracy_notes.md).
