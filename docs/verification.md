# Verification: differential stress testing

`tests/stress/` builds `gtoint_stress`, a seeded differential tester: for random, deliberately nasty shell
tuples it computes the same integrals by every route of the library and compares them with each other and with
independent oracles. `stress.smoke` (ctest, label `stress`, ~10 s) runs a short fixed configuration.

## Coverage
Classes (`--class list`): `overlap kinetic nuclear multipole coulomb_2c coulomb_3c coulomb_4c overlap_3c deriv_1e
deriv_coulomb drv_1e drv_3c drv_4c drv_contracted drv_deriv` (+ `libcint` with the libcint reference target).
- **Routes**: ShellView kernel, pair-data kernel (with/without primitive screening, one-centre data with and
  without Hermite tables), batched `(ab|c_i)` list (random partner shells, list lengths 1-9, 15, 16, 17, 33,
  random column offsets / row stride, untouched gaps checked, single-entry list bit-identical), three-centre
  overlap list, `Engine`/`DerivEngine` (incl. pair caches), whole-tensor drivers (dense, packed, pair list,
  significant pairs), C ABI (bit-identical to C++), spherical vs cart->sph of the cartesian kernel (raw
  normalisation), all argument permutations ((ab|cd) 8, (ab|c) a<->b, int abc 6, two-index transposes),
  screening off / rigorous / estimate at 1e-14, 1e-10, 1e-8 (every element bit-equal or the unscreened value
  below the allowed error), 1/3/8/32 threads (bit-identical), derivative centre masks and pair-need bits,
  `deriv_ref`, density-contracted drivers (gamma, J, build_jk vs the dense tensors), DensityFitter residual,
  gradient helpers vs contractions of the ip1 derivative tensors.
- **Oracles**: the `prototype-v0` generic McMurchie-Davidson kernels compiled under `gtoint::oracle`
  (`tests/stress/oracle/`, verbatim copies; `md/hermite.*` and `math/cart2sph.*` are unchanged since the tag,
  `math/boys.*` only gained the SIMD table view); an independent three-centre overlap (`oracle/ovl3_ref.hpp`,
  centre differences, polynomial moments; the prototype's int abc cancels); derivatives by the auxiliary-shell
  formula on the oracle kernels (d/dA s = 2a s+ - i s-); identities (erf + erfc = 1/r, translational
  invariance, linearity in the charges, multipole origin shift, Schwarz diagonals); 4-point finite
  differences; libcint (l <= 3, exponents 1e-2..1e5, omega >= 0). Triage uses `hp_ref.py`: a 50-digit
  Decimal McMurchie-Davidson reference (all energy classes, omega, derivatives by high-precision differences)
  fed by `--dump`.
- **Parameter space**: l 0-10 (derivatives 0-9; extra weight on l <= 2), 1-12 primitives, 1-6 general
  contractions (scattered zeros, padding primitives, identical and near-linearly-dependent contractions),
  exponents log-uniform 1e-3..1e7 incl. pairs equal to 1e-10, centre patterns random / all coincident / some
  coincident / 1e-8 apart / collinear / axis-aligned / distant (+-250 bohr) / one far, omega in
  {0, +-1e-3, +-0.3, +-5, +-1e3}, repeated shells, unit / primitive / raw normalisation, 0 to 3000 point
  charges (on centres, 1e-9 off, far, zero, duplicated), multipole orders 0-4 with far origins, driver bases
  with near-coincident atoms and far fragments, zero / non-symmetric densities.

## Running
    gtoint_stress --class coulomb_4c --seed 7 --count 5000 --maxl 6 [--first K] [--max-print N]
    gtoint_stress --class coulomb_4c --seed 7 --case 1234 --maxl 6 --dump case.txt && py -3.11 tests/stress/hp_ref.py case.txt
Each case depends only on (seed, class, case, maxl); failures print a one-line reproduction; the summary lists
per route the failures and the worst error per total-L band.

## Error metric
Errors are max|difference| / scale with scale = max(natural scale, max|reference block|): Cauchy-Schwarz
(sqrt of the diagonal maxima of the positive operator: S, T, sum |q|/r, (ab|ab)(c|c) ...; overlap times
(distance + extent)^order for multipoles; sup-norm bound for int abc; Schwarz of the l+-1 shells for
derivatives). Tolerance 1e-11 (x max(1, (L/6)^2)); additional floors where the arithmetic itself cannot do
better, all measured with `hp_ref.py`: the oracle's own cart->sph rounding, 1e-4 of the |coefficient| block
(cancelling contractions), the coordinate conditioning 1.1e-14 |R|max sqrt(alpha_max), and for erfc 1e-4 of
the full-range (1/r) block (see limitations). Library-vs-library routes are bit-identical where documented.

## Runs and accuracy
Two broad runs (seeds 11 and 23; maxl 6 and 10 for the cheap classes, 3-9 for the expensive ones) and many
targeted ones: per run overlap/kinetic 500k, multipole/coulomb_2c 360k, overlap_3c/deriv_1e 120k, nuclear 18k,
coulomb_3c 6.6k, coulomb_4c 5.4k, deriv_coulomb 4.8k, drivers 1.5k-4k each, libcint 50k. Final run (seed 23,
final metrics): 0 failures except the three listed below. Worst error versus the best oracle (prototype
kernels; ovl3_ref for int abc; auxiliary-shell oracle for derivatives), relative to the scale defined above,
by total angular momentum band (these bound oracle + library error; every outlier checked with hp_ref.py had
the library at or below the oracle):

| class (route) | L<=4 | 5-8 | 9-12 | 13-16 | >16 |
|---|---|---|---|---|---|
| overlap | 9e-12 | 2e-11 | 7e-12 | 2e-11 | 5e-13 |
| kinetic | 2e-11 | 9e-12 | 2e-11 | 4e-11 | 2e-12 |
| multipole (order <= 4, far origins) | 1e-10 | 3e-11 | 2e-12 | 1e-11 | 3e-13 |
| nuclear (up to 3000 charges) | 4e-13 | 1e-13 | 3e-13 | 1e-13 | 4e-15 |
| (a\|b), omega in {0, +-1e-3, +-0.3, 5, 1e3} | 2e-11 | 1e-11 | 6e-12 | 9e-14 | 4e-12 |
| (ab\|c) | 9e-13 | 3e-12 | 7e-12 | - | - |
| (ab\|cd) | 2e-12 | 3e-12 | 2e-12 | 2e-13 | 1e-14 |
| int abc | 2e-14 | 5e-12 | 8e-13 | 3e-14 | 5e-15 |
| erfc, omega <= -5 (2c / 3c / 4c) | 6e-10 / 2e-12 / 1e-12 | 4e-10 / 6e-12 / 5e-12 | 2e-9 / 4e-12 / 9e-12 | 7e-11 / - / 6e-13 | 9e-11 / - / 1e-13 |
| first derivatives, one-electron | 6e-11 | 1e-10 | 1e-11 | 1e-12 | 1e-11 |
| first derivatives, Coulomb + int abc | 2e-13 | 3e-12 | 1e-13 | 7e-16 | 3e-15 |

The 1e-10 entries are cancellation / conditioning limited in both codes; erfc rows are relative to
max(erfc scale, 1e-4 x 1/r scale), see the limitations. Driver routes (dense, packed, pair list, C ABI, threads) are bit-identical to each other and agree
with the Engine blocks to rounding; screening errors stayed below the documented bounds. libcint (l <= 3):
one-electron agree to 2e-11; its Coulomb blocks deviate up to 8 % for small elements (its primitive cut-offs;
hp_ref.py confirms gtoint), so that route only flags > 1e-5.

Open items of the final run: `coulomb_4c` diag routes (2 cases, raw normalisation, 1.6e-10: cancellation in
the contraction, gtoint 4.6e-11 vs hp_ref, now covered by the |c| scale); `multipole` (1 case, origin at a
tight shell 160 bohr from the origin: oracle noise, now covered by the conditioning floor); `drv_3c` case 528
(Estimate screening, erfc omega = -1000, raw auxiliary: a skipped block holds 2.2e-11 against an allowed
1e-13; Estimate mode is documented as non-rigorous, but this exceeds its measured 10 x threshold).

## Defects found and fixed
| # | symptom | root cause | fix | regression test |
|---|---|---|---|---|
| D1 | coincident centres, erf with small omega: elements that vanish by parity up to 3e-5 of the Schwarz scale ((ab\|c), (ab\|cd), nuclear) | Gaussian-product centre formed as (aA + bB)/p - A: ulp(|A|) offsets feed odd Hermite terms; for erf(0.001 r) the block scale is ~omega^2 below the term size | P - A, P - B, P - C from centre differences (pair_data.cpp, coulomb_2c3c.cpp single-pair and (ss\|s) paths, nuclear_batch.cpp; the reference copy in ref.test_nuclear_batch follows) | unit.test_stress_regressions "D1" |
| D2 | kernel-level (ab\|c)/(ab\|cd) derivatives with an l = 10 partner of the differentiated shell: wrong blocks (another class's plan) or heap corruption | derivative-bra plan cache sized [deriv_max_l+1]^2 although only the differentiated shell is limited to l <= 9 | table sized by max_angular_momentum (deriv_fast_bra.cpp) | "D2" |
| D3 | Workspace requests >= 2^61 doubles (e.g. a negative int cast to size_t) wrapped to a tiny block | (n + 7) & ~7 and n * sizeof(double) overflow | throw std::bad_alloc above 2^58 doubles (workspace.hpp) | "size computations do not overflow" |
| D4 | huge general contractions overflowed int sizes silently | ncontr * ncart(l) (Basis) and the shell-pair row count (int) unchecked | invalid_argument in Basis, length_error in make_shell_pair_data | same |
| D5 | coulomb_4c / coulomb_4c_deriv with nbf > 65535 / 40000: wrapped tensor size, writes past the buffer | nbf^4 in size_t | std::length_error (drivers.cpp, deriv_drivers.cpp) | same |

Reviewed without code change (covered by unit.test_stress_regressions): first use of every lazily built table
from 32 threads, exceptions in the OpenMP task loops (rethrown), concurrent const DensityFitter use, NaN inputs
(no hang), C ABI / C++ argument validation, (10,10\|10,10) at the Boys limit.

## Known limitations
- **erfc** is evaluated as 1/r minus erf (as in libcint). Its absolute error is ~1e-16 of the full-range
  integral, which can exceed the erfc block and even its Schwarz bound by orders of magnitude: |omega|^2 >> alpha
  (e.g. omega = -1000, or omega = -5 with alpha ~ 1e-3: up to ~3e-7 of the erfc Schwarz scale), and distant
  centres where erfc is exponentially small (hp_ref: exact 1e-300, computed 1e-266 both by gtoint and the
  prototype). A cancellation-free fix needs the erfc Boys function int_s^1 t^2n e^(-T t^2) dt in every R builder.
- **Derived centres and cancelling transforms**: centres obtained by translational invariance (B = -(A+C),
  D = -(A+B+C)) and blocks whose spherical values are far below their cartesian / Hermite intermediates
  (nearly coincident centres, erf with small omega) carry an absolute error at the natural (Schwarz) scale of
  the derivative; elements far below it have no relative accuracy (example: a (ss|f) derivative at 1e-6 bohr
  separation, 17 orders below its cartesian components, is 8 % off relative to itself, 3e-21 relative to the
  natural scale). The same holds for 1/r blocks with near-linearly-dependent contractions (rounding relative to
  the |coefficient| block) and for tight functions far from the origin (relative error ~ eps |R| sqrt(alpha),
  inherent in absolute input coordinates; both gtoint and the prototype show it).
- Internal coulomb_3c_deriv (one-centre data) throws for an l = 10 auxiliary even when C is not differentiated.
- The gradient helpers (coulomb_3c_gradient, ...) apply ExecOptions::screening (rigorous derivative Schwarz
  bound) although derivatives.hpp says "the derivative drivers do not screen" (documentation inconsistency).
- build_jk folds chunk buffers in order without back-pressure (worst case one 2 ndens nbf^2 buffer per chunk).
- Not exercised by the stress tool: random 4c tuples above l = 7 / 3c above l = 8 against the oracle (cost; the
  (10,10|10,10) block is a unit test), ARM/NEON and OpenMP-off builds, sanitizer runs of the stress tool.
  libcint is used only for l <= 3, exponents 1e-2..1e5, omega >= 0.
