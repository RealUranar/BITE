# Verification: differential stress testing

`tests/stress/` builds `bite_stress`, a seeded differential tester: for random, deliberately nasty shell
tuples it computes the same integrals by every route of the library and compares them with each other and with
independent oracles. `stress.smoke` (ctest, label `stress`, ~10 s) runs a short fixed configuration.

## Coverage
Classes (`--class list`): `overlap kinetic nuclear multipole coulomb_2c coulomb_3c coulomb_4c overlap_3c deriv_1e
deriv_coulomb drv_1e drv_3c drv_4c drv_contracted drv_deriv erfc lmax` (+ `libcint` with the libcint reference
target). `erfc`: short-range Coulomb (2c/3c/4c) at omega in {-0.3, -5, -30, -1e3, -1e4} with centre chains
0.5-60 bohr apart, own-Schwarz scale, erf + erfc = 1/r, and a closed form for one primitive (s|s) checked
RELATIVE TO ITS OWN VALUE (std::erfc; exponentially small integrals included); `--omega W` overrides omega for
triage. `lmax`: one l = 10 block per class (overlap, kinetic, nuclear, (10|10), (10 10|10), (10 10|10 0) with
1/r, erf, erfc, int abc) against the oracle. The erfc Boys function itself is checked in unit.test_boys_erfc
against `erfc_boys_ref.py` (>= 40 digits, 1618 points, m <= 40, T in [0, 1e9], u from 1e-300 to 1 - 2^-52).
- **Routes**: ShellView kernel, pair-data kernel (with/without primitive screening, one-centre data with and
  without Hermite tables), batched `(ab|c_i)` list (random partner shells, list lengths 1-9, 15, 16, 17, 33,
  random column offsets / row stride, untouched gaps checked, single-entry list bit-identical), three-centre
  overlap list, `Engine`/`DerivEngine` (incl. pair caches), whole-tensor drivers (dense, packed, pair list,
  significant pairs), C ABI (bit-identical to C++), spherical vs cart->sph of the cartesian kernel (raw
  normalisation), all argument permutations ((ab|cd) 8, (ab|c) a<->b, int abc 6, two-index transposes),
  screening off / rigorous / estimate at 1e-14, 1e-10, 1e-8 (every element bit-equal or the unscreened value
  below the allowed error), 1/3/8/32 threads (bit-identical), derivative centre masks and pair-need bits,
  `deriv_ref`, density-contracted drivers (gamma, J, build_jk vs the dense tensors; the J-engine kernels
  directly, routes `jengine-gamma` / `jengine-J`, auxiliary l up to min(maxl, 8), per orbital shell pair
  vs the Engine's `(ab|c)` blocks), DensityFitter residual,
  gradient helpers vs contractions of the ip1 derivative tensors.
- **Oracles**: the `prototype-v0` generic McMurchie-Davidson kernels compiled under `bite::oracle`
  (`tests/stress/oracle/`, verbatim copies; `md/hermite.*` and `math/cart2sph.*` are unchanged since the tag
  except that the erfc seeds of `md::hermite_r_seeds` are now the direct `math::boys_erfc` values, so the
  oracle's erfc shares the seeds but not the contraction; `math/boys.*` only gained the SIMD table view); an independent three-centre overlap (`oracle/ovl3_ref.hpp`,
  centre differences, polynomial moments; the prototype's int abc cancels); derivatives by the auxiliary-shell
  formula on the oracle kernels (d/dA s = 2a s+ - i s-); identities (erf + erfc = 1/r, translational
  invariance, linearity in the charges, multipole origin shift, Schwarz diagonals); 4-point finite
  differences; libcint (l <= 3, exponents 1e-2..1e5, omega >= 0). Triage uses `hp_ref.py`: a 50-digit
  Decimal McMurchie-Davidson reference (all energy classes, omega, derivatives by high-precision differences)
  fed by `--dump`; its erfc seeds come from the direct erfc Boys function of `erfc_boys_ref.py` (formerly
  1/r - erf at 50 digits, which lost the exponentially small erfc integrals).
- **Parameter space**: l 0-10 (derivatives 0-9; extra weight on l <= 2), 1-12 primitives, 1-6 general
  contractions (scattered zeros, padding primitives, identical and near-linearly-dependent contractions),
  exponents log-uniform 1e-3..1e7 incl. pairs equal to 1e-10, centre patterns random / all coincident / some
  coincident / 1e-8 apart / collinear / axis-aligned / distant (+-250 bohr) / one far, omega in
  {0, +-1e-3, +-0.3, +-5, -30, +-1e3}, repeated shells, unit / primitive / raw normalisation, 0 to 3000 point
  charges (on centres, 1e-9 off, far, zero, duplicated), multipole orders 0-4 with far origins, driver bases
  with near-coincident atoms and far fragments, zero / non-symmetric densities.

## Running
    bite_stress --class coulomb_4c --seed 7 --count 5000 --maxl 6 [--first K] [--max-print N]
    bite_stress --class coulomb_4c --seed 7 --case 1234 --maxl 6 --dump case.txt && py -3.11 tests/stress/hp_ref.py case.txt
Each case depends only on (seed, class, case, maxl); failures print a one-line reproduction; the summary lists
per route the failures and the worst error per total-L band.

## Error metric
Errors are max|difference| / scale with scale = max(natural scale, max|reference block|): Cauchy-Schwarz
(sqrt of the diagonal maxima of the positive operator: S, T, sum |q|/r, (ab|ab)(c|c) ...; overlap times
(distance + extent)^order for multipoles; sup-norm bound for int abc; Schwarz of the l+-1 shells for
derivatives). Tolerance 1e-11 (x max(1, (L/6)^2)); additional floors where the arithmetic itself cannot do
better, all measured with `hp_ref.py`: the oracle's own cart->sph rounding, 1e-4 of the |coefficient| block
(cancelling contractions) and the coordinate conditioning 1.1e-14 |R|max sqrt(alpha_max). erfc blocks are
measured against their OWN Schwarz scale (direct evaluation, no 1/r floor) with the default tolerance, except
the "delta-like" routes `@erfc-delta` ((omega^2 / smallest exponent)^(Ltot/2) > 1e5, see limitations),
which flag only errors above max(1e-4, 1e-16 x that factor). Library-vs-library routes are bit-identical where documented.

## Runs and accuracy
First round: two broad runs (seeds 11 and 23; maxl 6 and 10 for the cheap classes, 3-9 for the expensive ones)
and many targeted ones (per run overlap/kinetic 500k, multipole/coulomb_2c 360k, overlap_3c/deriv_1e 120k,
nuclear 18k, coulomb_3c 6.6k, coulomb_4c 5.4k, deriv_coulomb 4.8k, drivers 1.5k-4k each, libcint 50k).
Numerics round (direct erfc, this table): broad run seed 31 with the final metrics -- overlap / kinetic 100k
(maxl 10), multipole 60k, coulomb_2c 60k (maxl 10), overlap_3c 40k (8), deriv_1e 40k (9), nuclear 6k,
coulomb_3c 1.5k (6), coulomb_4c 1.5k (5), deriv_coulomb 1.5k (5), erfc 5k (6), lmax 9 (10), drivers
400-1000 each, libcint 20k -- plus targeted erfc runs (seeds 101, 202). Result: no unexplained failure; the
failures of the run, all triaged with hp_ref.py, were: libcint-4c (15 cases, libcint off by up to 47 % for
small elements, bite <= 1e-12: its primitive cut-offs), two erfc cases in the delta-like regime (library and
oracle equally off, see limitations; the regime criterion was widened accordingly) and one screened
3c-gradient check whose tolerance ignored the screening threshold (check fixed). Worst error versus the best
oracle (prototype kernels; ovl3_ref for int abc; auxiliary-shell oracle for derivatives), relative to the
scale defined above, by total angular momentum band (these bound oracle + library error):

| class (route) | L<=4 | 5-8 | 9-12 | 13-16 | >16 |
|---|---|---|---|---|---|
| overlap | 7e-12 | 5e-12 | 6e-13 | 3e-13 | 5e-12 |
| kinetic | 6e-12 | 1e-11 | 6e-13 | 6e-13 | 6e-13 |
| multipole (order <= 4, far origins) | 9e-14 | 5e-14 | 6e-13 | 1e-13 | 6e-14 |
| nuclear (up to 3000 charges) | 3e-13 | 1e-13 | 2e-13 | 9e-15 | - |
| (a\|b), omega in {0, +-1e-3, +-0.3, 5, 1e3} | 6e-13 | 4e-13 | 4e-14 | 5e-13 | 2e-12 |
| (ab\|c) | 1e-13 | 1e-13 | 8e-14 | 1e-15 | 2e-14 |
| (ab\|cd) | 7e-13 | 3e-13 | 1e-13 | 1e-13 | 3e-14 |
| int abc | 2e-13 | 8e-15 | 1e-14 | 5e-15 | 9e-15 |
| erfc, omega <= -5, own Schwarz scale (2c / 3c / 4c) | 6e-14 / 4e-14 / 4e-14 | 3e-14 / 3e-14 / 4e-14 | 4e-13 / 3e-13 / 1e-13 | 2e-13 / 4e-15 / 7e-16 | 6e-11 / 1e-17 / - |
| erfc class (omega -0.3 .. -1e4, chains to 60 bohr; non-delta routes) | 2e-13 | 2e-14 | 3e-14 | 3e-14 | - |
| erfc (s\|s) closed form, relative to the value itself | 6e-13 | | | | |
| l = 10 blocks, every class (`lmax`) | | | | | 4e-13 |
| first derivatives, one-electron | 2e-12 | 5e-12 | 3e-12 | 3e-13 | 2e-11 |
| first derivatives, Coulomb + int abc | 2e-13 | 2e-13 | 1e-11 | 9e-15 | 1e-14 |

erfc rows are now relative to the erfc block's own Schwarz scale (first round: max(erfc scale, 1e-4 x 1/r
scale), with up to 2e-9 even then). The direct erfc Boys function itself: <= 1.8e-14 relative to G_m over the
40-digit scan (1/r - erf on the same scan: unbounded, e.g. 1e-266 for an exact 1e-300). Driver routes (dense,
packed, pair list, C ABI, threads) are bit-identical to each other and agree with the Engine blocks to
rounding; screening errors stayed below the documented bounds. libcint (l <= 3): one-electron agree to 2e-11;
its Coulomb blocks deviate up to 47 % for small elements (its primitive cut-offs; hp_ref.py confirms bite), so
that route only flags > 1e-5 and its failures are expected.

Open items of that run, resolved since: `coulomb_4c` diag routes (raw normalisation, cancellation in the
contraction, covered by the |c| scale); `multipole` (oracle noise, covered by the conditioning floor);
`drv_3c` case 528 (Estimate screening, erfc omega = -1000, raw auxiliary: a skipped block "held" 2.2e-11
against an allowed 1e-13). The latter was NOT an estimator defect: re-run with the direct erfc evaluation the
same case (old omega list, seed 23) passes with a screening error of 7.8e-8 of the allowed 1e-13 (8e-21):
the 2.2e-11 was the 1/r - erf rounding noise of the unscreened reference (the raw diffuse auxiliary makes
the 1/r integrals > 1e3). The Estimate guarantee stays as documented (non-rigorous; measured error
<= 10 x threshold); regression: unit.test_numerics_fixes "Estimate screening of erfc".

## Defects found and fixed
| # | symptom | root cause | fix | regression test |
|---|---|---|---|---|
| D1 | coincident centres, erf with small omega: elements that vanish by parity up to 3e-5 of the Schwarz scale ((ab\|c), (ab\|cd), nuclear) | Gaussian-product centre formed as (aA + bB)/p - A: ulp(|A|) offsets feed odd Hermite terms; for erf(0.001 r) the block scale is ~omega^2 below the term size | P - A, P - B, P - C from centre differences (pair_data.cpp, coulomb_2c3c.cpp single-pair and (ss\|s) paths, nuclear_batch.cpp; the reference copy in ref.test_nuclear_batch follows) | unit.test_stress_regressions "D1" |
| D2 | kernel-level (ab\|c)/(ab\|cd) derivatives with an l = 10 partner of the differentiated shell: wrong blocks (another class's plan) or heap corruption | derivative-bra plan cache sized [deriv_max_l+1]^2 although only the differentiated shell is limited to l <= 9 | table sized by max_angular_momentum (deriv_fast_bra.cpp) | "D2" |
| D3 | Workspace requests >= 2^61 doubles (e.g. a negative int cast to size_t) wrapped to a tiny block | (n + 7) & ~7 and n * sizeof(double) overflow | throw std::bad_alloc above 2^58 doubles (workspace.hpp) | "size computations do not overflow" |
| D4 | huge general contractions overflowed int sizes silently | ncontr * ncart(l) (Basis) and the shell-pair row count (int) unchecked | invalid_argument in Basis, length_error in make_shell_pair_data | same |
| D5 | coulomb_4c / coulomb_4c_deriv with nbf > 65535 / 40000: wrapped tensor size, writes past the buffer | nbf^4 in size_t | std::length_error (drivers.cpp, deriv_drivers.cpp) | same |
| D6 | erfc (omega < 0) blocks with an absolute error of ~1e-16 of the 1/r integral: up to 3e-7 of their own Schwarz scale for omega^2 >> alpha, and no relative accuracy where erfc is exponentially small (exact 1e-300, computed 1e-266) | erfc formed as 1/r minus erf in every R builder (as libcint) | direct short-range Boys function G_m(T,u) = int_sqrt(u)^1 t^2m e^(-T t^2) dt (math/boys_erfc.*: tails with erfcx, Boys difference, Gauss-Legendre; relative error <= 1.8e-14 vs a 40-digit reference, m <= 40), used by md::hermite_r_seeds, the SIMD block seeds of hermite_r_batch and hermite_seeds_scaled (all 2c/3c/4c, Schwarz diagonals and derivative kernels; batched across primitive pairs in the 2c/3c/derivative kernels); bit-identical between scalar and batched routes | unit.test_boys_erfc, unit.test_numerics_fixes "erfc (s\|s)" |
| D7 | coulomb_3c_deriv (one-centre data) threw for an l = 10 auxiliary shell even when C was not differentiated | over-strict check (the C derivative is a Hermite shift of the bra index and needs no l + 1 auxiliary) | check only when C is differentiated (deriv_fast_coulomb.cpp); documented limits unchanged: l <= 10, differentiated shells l <= 9 | unit.test_numerics_fixes "l = 10 auxiliary" |
| D8 | build_jk: chunk buffers (8 ndens nbf^2 bytes per J / K) unbounded in number (one per chunk in flight, up to 512) | ordered fold without back-pressure | a chunk starts only when the chunk `window` places earlier is folded, window = max(1, ExecOptions::buffer_bytes / buffer size), default 4 GiB; results bit-identical | unit.test_numerics_fixes "build_jk: capped" |

Test-side corrections of this round (no library change): `ref.test_contracted_fit` compared MKL and fallback
Cholesky solves with a fixed 1e-8 (Fe(CO)5 metric condition 1.3e10, sequential MKL 1.009e-8); now the
first-order forward-error bound kappa u of two backward-stable solves. `unit.test_stress_regressions`: the
two checks that provoke real multi-terabyte allocations are skipped under ASan (which aborts instead of
throwing). `unit.test_hermite`: erf + erfc = 1/r now holds to the sum of the three tables' rounding (erfc is
no longer defined as the difference). The `stress.smoke` findings reported for `-DBITE_OPENMP=OFF` builds
came from a mid-edit tree: both OpenMP-off configurations pass on HEAD and on this tree.

Reviewed without code change (covered by unit.test_stress_regressions): first use of every lazily built table
from 32 threads, exceptions in the OpenMP task loops (rethrown), concurrent const DensityFitter use, NaN inputs
(no hang), C ABI / C++ argument validation, (10,10\|10,10) at the Boys limit.

## Independent references per public function (2026-11-29)

What each public function is compared with that does not come from BITE itself. "libcint, contracted in the
test" means: the integrals come from libcint and every contraction, solve or transformation of the reference
is a plain loop in the test file. Largest deviation as seen on Windows (clang, MKL), relative to the largest
element unless said otherwise.

| Functions | Independent reference | Test | Largest deviation |
|---|---|---|---|
| `overlap`, `kinetic`, `nuclear`, `multipole` 0-2, `coulomb_2c`/`3c`/`4c` (1/r, erf, erfc), `overlap_3c`, packed and pair-list forms | libcint | `ref.test_drivers`, `ref.test_drivers_screened`, `ref.test_coulomb_*`, `ref.test_overlap_3c*`, `ref.test_one_electron*` | see those files |
| `multipole` order 3 and 4 (driver) | libcint `int1e_rrr`, `int1e_rrrr` | `ref.test_ref_point_potential` | 1.3e-13 |
| derivative tensors (`*_deriv_orb`, `coulomb_3c_deriv_aux`, `nuclear_charge_deriv`, `multipole_deriv` 1-2), `DerivEngine` | libcint ip integrals | `ref.test_deriv_drivers`, `ref.test_deriv_blocks`, `ref.test_deriv_fast_*` | see those files |
| `overlap_gradient`, `kinetic_gradient`, `nuclear_gradient`, `coulomb_2c_gradient`, `coulomb_3c_gradient`, `coulomb_4c_gradient` (J, K, omega 0 / erf / erfc) | libcint ip integrals, contracted in the test | `ref.test_ref_gradients` | 1e: 1.3e-12, 2c: 4.0e-12, 3c: 9.3e-13, 4c: 4.9e-13 |
| `ri_jk_gradient` (RI-J/K gradient, omega 0 / erf / erfc, spherical and Cartesian, Cholesky and eigen path) | central finite differences (4 points, Richardson) of the RI energy from `DensityFitter::coulomb_matrix` and `b_tensor_packed` at displaced geometries; plain-loop contraction of the dense derivative tensors (`coulomb_3c_deriv_orb/aux`, `coulomb_2c_deriv`, themselves checked against libcint); J only at omega 0 against `coulomb_3c_gradient` / `coulomb_2c_gradient` | `properties.test_ri_jk_gradient` | FD: 7.4e-11 relative (Cholesky), 7.0e-9 (eigen path, omega 0.3); dense: 2.9e-12 / 2.0e-8; J only: 0 (bit-identical) |
| `overlap_hessian`, `kinetic_hessian` | 5-point central differences (h = 1e-3 bohr) of `overlap_gradient` / `kinetic_gradient` and of gradients contracted from libcint `int1e_ipovlp` / `int1e_ipkin`; libcint `int1e_ipipovlp`, `ipovlpip`, `ipipkin`, `ipkinip`, every block directly; see the section below | `properties.test_hessian_1e`, `ref.test_ref_hessian_1e` | FD: 4.8e-11; libcint overlap 5.5e-14, kinetic and l <= 8: 4.0e-9 (libcint's digit loss, below) |
| `nuclear_hessian` | 5-point central differences (h = 1e-3 bohr) of `nuclear_gradient`, shells and charges moved with their atom; libcint `int1e_ipipnuc`, `ipnucip` (function blocks) and `int1e_ipiprinv`, `iprinvip` per charge (charge blocks by invariance of each term); charge-charge blocks against `-q contract_point_potential_hessian`; see the section below | `properties.test_hessian_nuclear`, `ref.test_ref_hessian_nuclear` | FD: 3.2e-11; libcint molecules 1.4e-13, l <= 8: 1.8e-9; point potential 1.2e-15 |
| `coulomb_2c_hessian` (omega 0 / erf / erfc, spherical and Cartesian, contracted, l = 0..8) | libcint `int2c2e_ipip1` (both centres) and `int2c2e_ip1ip2`, every ordered shell pair, contracted in the test; 5-point central differences (h = 1e-3 bohr) of `coulomb_2c_gradient` | `ref.test_ref_hessian_2c`, `properties.test_hessian_coulomb_2c` | libcint 1.6e-12, FD 1.1e-11 (below) |
| `coulomb_3c_hessian` (omega 0 / erf / erfc, spherical and Cartesian, contracted, orbital s-g, aux to l = 8, coincident atoms) and its (ab\|c) second-derivative blocks (internal) | libcint `int3c2e_ipip1` / `ipvip1` / `ip1ip2` / `ipip2`, every ordered pair and aux shell, contracted in the test; 5-point central differences of `coulomb_3c_gradient`; blocks: libcint per block (l <= 4/4/5) and 5-point FD of `DerivEngine::coulomb` (l = 5..8) | `ref.test_ref_hessian_3c`, `ref.test_ref_hess_3c_blocks`, `properties.test_hessian_coulomb_3c`, `properties.test_hess_3c_blocks_fd` | libcint 1.7e-13, FD 1.4e-11; blocks 1.1e-12 / 2.2e-10 (below) |
| `coulomb_3c_hessian` screening (default 1e-14, 1e-10, 1e-7, 1e-4; off) | the unscreened result of the same driver; screening off also against the code before screening (3b5a79f), bit for bit | `properties.test_hessian_3c_screening` | <= skipped triples x threshold per element (measured 0.002 to 1.9 threshold); off: identical bits |
| `coulomb_4c_hessian` (J, K, J+K, omega 0 / erf / erfc, spherical and Cartesian, contracted, coincident atoms; screening 1e-14 .. 1e-4, off) and its (ab\|cd) second-derivative blocks (internal) | 5-point central differences (h = 1e-3 bohr) of `coulomb_4c_gradient`; plain-loop contraction of the 78-component blocks over every ordered quartet; blocks: libcint `int2e_ipip1` / `ipvip1` / `ip1ip2` per block (l <= 3), 5-point FD of `DerivEngine::coulomb` (l = 4..8); screening: the unscreened driver | `properties.test_hessian_coulomb_4c`, `ref.test_ref_hess_4c_blocks`, `properties.test_hess_4c_blocks_fd` | FD 6.7e-12, blocks contraction 1.1e-14; blocks libcint 1.4e-12 / FD 8.2e-11; screening <= skipped quartets x threshold (below) |
| `nuclear_deriv_atoms` | 5-point central differences (h = 1e-3 bohr) of `nuclear()`, shells and charges moved with their atom; `sum D out` against `nuclear_gradient`; sum over atoms against 0 or `-DerivEngine::nuclear_all` of the fixed charges; all charges fixed against `nuclear_deriv` (ip1) + transpose; see the section below | `properties.test_deriv_atoms_nuclear` | FD: 2.4e-11; gradient 1.7e-14; invariance 2.5e-15; `nuclear_deriv` 1.6e-15 |
| `build_jk` (both overloads, several densities, non-symmetric density, J only / K only, erf, erfc, screening off / 1e-14 / 1e-9), `StoredJK` | libcint `int2e`, contracted in the test | `ref.test_ref_jk` | about 1e-13 |
| `contract_3c_density`, `contract_3c_coefficients`, `DensityFitter::fit` / `solve`, `fit_density`, `coulomb_matrix`, `coulomb_matrix_ri` (Coulomb and overlap metric; solver Auto, Cholesky, Eigen) | libcint `int3c2e`, `int2c2e`, overlaps; long-double Gauss-Jordan in the test | `ref.test_ref_fitting` | contractions 2e-14; c 1.3e-9 (metric condition 5.5e7); J 1.8e-11 |
| `inverse_root`, `apply_inverse_root`, `b_tensor_packed`, `b_tensor_pairs` (also a Q range) | the same; compared are X X^T with V^-1 and B B^T with (ab\|P) V^-1 (Q\|cd), since B is unique only up to a rotation | `ref.test_ref_fitting` | X X^T 2.4e-10; B B^T 3.2e-11 |
| `point_potential`, `contract_point_potential` (omega 0, erf, erfc; points on, 1e-6 bohr off and 50 bohr from nuclei) | libcint `int1e_rinv` with the origin on each point; erf through `PTR_RINV_ZETA` = omega^2 | `ref.test_ref_point_potential` | 1.5e-13 |
| `point_potential_hessian` (Coulomb, erf, erfc; Cartesian and spherical) | libcint `int1e_ipiprinv` and `int1e_iprinvip` combined by translational invariance; erf via `PTR_RINV_ZETA` | `ref.test_ref_point_potential` | 1e-11 absolute + 1e-10 relative per element |
| `contract_point_potential_hessian` (same operators and bases) | Plain contraction with an AO density after assembling the Hessian from the same libcint integrals | `ref.test_ref_point_potential` | 1e-11 absolute + 1e-10 relative per component |
| `contract_point_potential_gradient` (Coulomb, erf, erfc; Cartesian and spherical) | libcint `int1e_iprinv` and translational invariance. A moving-grid COSX assembly also checks AO-value and weight response against finite differences. | `ref.test_ref_point_potential`, `properties.test_point_potential` | 1e-11 absolute + 1e-10 relative against libcint, 3e-10 absolute against finite differences |
| `pnucp` | libcint `int1e_pnucp` and 50-digit nuclear-attraction differences | `ref.test_pnucp`, `properties.test_pnucp_high_l` | sampled Cartesian elements of the (6,6) and (9,8) blocks agree to 1e-11 relative |
| `ao_values` (derivative order 0-3, spherical and Cartesian, l up to 7, general contraction), `ao_shell_radii` (order 0-3), `ao_shells_in_block` | plain-loop evaluation from the libcint environment arrays with libcint's cart->sph (`CINTc2s_ket_sph`); order 3 also 5-point differences of order 2 and closed forms (see below) | `ref.test_ref_ao_values`, `properties.test_ao_grid` | 3.9e-14 (orders 0-2) and 1.0e-13 (order 3) of the column maximum. Values and derivatives of skipped shells are below the cutoff. |
| Fourier shell blocks, density contraction and real adjoint | Closed form for 100,000 Gaussian reflections, real-space quadrature at nonzero wave vectors, libcint overlap at zero frequency | `properties.test_fourier`, `ref.test_ref_mo_fourier` | up to 2e-15 absolute per reflection in the large-batch test |
| `ecp`, `ecp_gradient` | PySCF 2.15.1 (stored values, `data/pyscf/pyscf_ecp.txt`, written on the cluster by `tools/pyscf_ecp_ref.py`): HI, RbSr, AuHCl, channels s to f plus the local part, orbital functions up to g on and off the ECP centre, spherical and Cartesian. Also a brute-force quadrature written for the test and finite differences (`properties.test_ecp`). libcint has no ECP integrals; a comparison with libecpint (agent branch, not merged) showed deviations of 1e-3 and more for off-centre d, f, g functions, where BITE matches the quadrature to 2e-13 (`docs/STATUS.md`) | `golden.test_golden_pyscf_ecp`, `properties.test_ecp` | matrix 1.4e-14 to 2.3e-14, gradient up to 1.5e-13; AuHCl 5.9e-13 and up to 7.4e-10 because PySCF returns exactly 0 for three small blocks (see below), without them 1.0e-14 and 1.55e-11 |
| `ecp`, `ecp_gradient` kernel blocks for functions near and on the ECP centre (distance 0 and 1e-16 to 1e-3 bohr, exponents 1e3 to 1e5, l up to 4, def2 iodine ECP and a synthetic potential with powers 0 and 1, partners on the same point, on the centre and on another atom) | power series about the centre in quad precision with exact angular and closed-form radial integrals (`tools/ecp_nearcentre_ref.cpp`, stored in `tests/unit/data/ecp_nearcentre_ref.txt`) | `unit.test_ecp_nearcentre` | 3.4e-16 (test set), 2.6e-15 (3700 blocks, see below), relative to sqrt(max\|U_ii\| max\|U_jj\|) of the block's two shells |
| `ecp`, `ecp_gradient` with tight s / p primitives (exponents 1e7 and 3e7) 2 to 20 bohr from the ECP centre (formerly "radial quadrature did not converge", see below) | the same quadrature with fixed 2048- and 4096-point radial rules and no convergence test (scratch build, AKL007) | `properties.test_ecp` (no exception in 192 cases, one stored diagonal) | 3e-14 of max\|U\|, 1.4e-12 of the primitive's own diagonal element (formerly converged cases of the same exponents: 1.8e-14, 1.1e-11) |
| `multipole_deriv` order 3-4, `overlap_3c_deriv_aux` | no direct libcint integral: finite differences, and translational invariance from the libcint-checked orbital derivatives | `ref.test_deriv_fast_misc`, `ref.test_deriv_blocks` | - |
| Local power-2 ECP matrix and gradient | libcint three-centre overlap and centre derivatives on Cartesian water/def2-SVP | `ref.test_deriv_drivers` | checked elementwise |
| basis and ECP file readers, C ABI | not integrals: unit tests; the C ABI is bit-identical to the C++ calls | `unit.test_basis_io`, `unit.test_ecp_io`, `unit.test_capi` | - |

Not covered by an independent reference inside `ref.test_ref_fitting`: `conserve_charge` and the `charges`
argument of `solve`, the eigen path with dropped eigenvectors, a range-separated metric, Cartesian orbital
bases. `ao_shell_radii` is tight, not generous: the largest reference value outside a reported radius was
0.999998 of the threshold for values, 0.997 for first, 0.90-0.97 for second and 0.77-0.89 for third derivatives.

### `ao_values` third derivatives (AKL007, 2026-12-12)

Order 3 appends the ten unique third derivatives (xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz) after the ten components of
order 2. Checks (`properties.test_ao_grid`, `ref.test_ref_ao_values`, `unit.test_capi`):

- libcint-convention reference (product of closed-form 1D derivatives of x^i exp(-a x^2) up to order 3, libcint
  cart->sph), water def2-SVP / cc-pVTZ / cc-pVQZ, ammonia def2-TZVP, methane cc-pVDZ, random shells l = 0..7 (l = 7:
  runtime-l path), spherical and Cartesian, full and shell-list form: at most 1.0e-13 of the column maximum
  (criterion 1e-12).
- 5-point central differences of order 2 (h = 5e-4, 2.5e-4, 1e-4), random shells l = 0..8, 1-3 primitives, general
  contraction: every (second-derivative component, direction) pair, so each mixed component is compared with the
  difference of each of its parents (symmetry of the third-derivative tensor; xyz from d_z xy, d_y xz and d_x yz).
  Criterion 1e-8 of the largest analytic value of the component; measured 5.6e-10 (h = 5e-4), 3.5e-11 (2.5e-4),
  6.4e-12 (1e-4). At h = 1e-3 the h^4 truncation error reached 9.0e-9 (exponents up to 60), so that step is not used.
- Closed forms for single s, p and d primitives (Raw normalisation; monomials, and the solid harmonics y z x and
  xy, yz, 2z^2-x^2-y^2, xz, x^2-y^2 with the normalisation fitted from the values), all 20 components: 1.5e-15 of the
  component maximum (criterion 1e-13); the s function also against d_xxx, d_xxy, d_xyz of exp(-a r^2) written out.
- Orders 0-2 are bit-identical prefixes of order 3 (memcmp), also in the shell-list form. Order 3 is evaluated in its
  own translation unit (`src/core/ao_grid_d3.cpp`); every d0-d2 function of `ao_grid.cpp` has the instructions of
  2c29e4f (disassembly diff empty). Blocks evaluated from 1 and from 8 OpenMP threads equal the serial result bit
  for bit (memcmp, orders 0-3, 29-point blocks with tail batches). Orders 0-2 against the library before the change (2c29e4f, `claude/integration-w12`), through the C API
  of both shared builds: benzene def2-TZVP and cc-pVQZ, water cc-pV6Z, random shells l = 0..10, spherical and
  Cartesian, 517 points, full and shell-list form and `ao_shell_radii` (1e-6, 1e-12): 277,783,896 bytes identical
  (`cmp`).
- `ao_shell_radii(deriv = 3)` (Hermite bound q_3 = 8 a^3 r^3 + 12 a^2 r): largest reference value outside the
  radius 0.77-0.89 of the threshold; radii for orders 0-2 unchanged.

PySCF's ECP code drops small blocks: in AuHCl it returns exactly 0 for three shell-pair blocks (H f with Cl p,
H g with Cl s and with Cl p, about 6.8 bohr from Au) where BITE gives 5.6e-11 to 1.4e-10 and gradient
contributions up to 9.9e-10. For these blocks BITE's analytic derivative, a 4-point difference of BITE's matrix
and a 4-point difference of the quadrature oracle agree to 7 digits. PySCF's own gradient satisfies the
translational sum rule to 3.4e-14, so it is consistent with its truncated matrix. BITE takes the derivative with
respect to the ECP centre from that sum rule, so the rule is no check of BITE. One more pair (H s with Cl d)
differs by 8.6e-11 on a contribution of 3e-4 and was not arbitrated.

### ECP integrals near the ECP centre (AKL007, 2026-12-11)

A review had seen about 1e-10 relative error for gradient blocks of tight functions 1e-10 to 1e-4 bohr off an ECP
centre. Against the quad-precision reference of `tools/ecp_nearcentre_ref.cpp` (3700 kernel blocks: def2 iodine ECP
and a synthetic potential, exponents 1e3 to 1e5, l 0 to 4 plus the l+1 / l-1 gradient shells, partners on the same
point, on the centre (tight, and diffuse with exponent 0.15) and 0.6 to 2.2 bohr away) the largest error per distance is:

| d (bohr) | 0 | 1e-16 | 1e-14 | 1e-12 | 1e-10 | 1e-8 | 1e-6 | 1e-5 | 1e-4 | 1e-3 |
|---|---|---|---|---|---|---|---|---|---|---|
| of sqrt(max\|U_ii\| max\|U_jj\|) | 2.6e-15 | 1.3e-15 | 1.5e-15 | 2.0e-15 | 1.9e-15 | 1.7e-15 | 1.9e-15 | 1.9e-15 | 1.9e-15 | 1.9e-15 |
| of the block's largest element | (zero blocks) | 12 | 0.16 | 5.5e-5 | 4.5e-7 | 5.2e-9 | 4.4e-11 | 1.8e-10 | 1.1e-11 | 9.2e-14 |

Elements of at least a tenth of that scale are correct to <= 3.0e-15 of their own value at every d. The second row is
large only for blocks that are exactly zero at d = 0 (s with p near the centre, the gradient blocks of s with s): they
are O(sqrt(alpha) d) of the scale, while the angular sums that give them have O(1) terms, so their relative error is
about 1e-15 / (sqrt(alpha) d). That is the rounding floor of the method at any distance (at d = 0 these blocks are
noise of the same absolute size instead of exact zeros), and a gradient contracted with a density inherits only the
absolute error. Removing it would need the small parts computed separately (the on-centre part analytically, the
rest with expm1 and a binomial expansion of the polynomial), a second projection path for no change at the 1e-15 level
of the matrix or gradient; it was not done (`bite/ecp.hpp`, ACCURACY).

### ECP radial quadrature at its rounding floor (I52, AKL007, 2026-12-11)

`ecp` and `ecp_gradient` threw "radial quadrature did not converge with 1024 points" for tight s / p primitives a few
bohr from an ECP centre: 41 of the 480 cases of the scan probe (ECP exponents 0.1 to 100, s / p shells of exponent 1e4
to 3e7 at 2 to 20 bohr), 68 of 336 in a wider one (exponents 1e6 to 1e9, s to f, skewed geometry). The rules had
converged: a radial node r carries the rounding error eps r, and the integrand amplifies it by r times its logarithmic
derivative, about r sqrt(2 p) for an envelope exp(-p (r - r0)^2), so successive rules differ by 1e-13 to 1.3e-12 of the
absolute contributions at any number of points, against the tolerance 1e-13. The kernel now estimates that floor per
rule (`ecp_kernel.cpp`, `kRadRound`) and, at the last level (1024 points, one term) only, accepts a result whose last
two changes are both below it; everything that converged before is unchanged bit for bit (both probes), and a rule
whose changes stay above the floor still throws. Measured over 2460 changes between rules of 256 to 1024 points: every
change is <= 0.125 of eps times the condition number, the floor is 0.5 of it.

Errors against the fixed 4096-point rules (largest per group; reference noise = 2048 against 4096 points):

| probe, exponent | formerly throwing: of max\|U\| / of own diagonal | formerly converged: of max\|U\| / of own diagonal | reference noise (max\|U\|) |
|---|---|---|---|
| scan, 1e7 | 9.3e-15 / 1.3e-12 (16 cases) | 1.0e-14 / 4.3e-12 (80) | 4.5e-15 |
| scan, 3e7 | 2.8e-14 / 1.4e-12 (25) | 1.8e-14 / 1.1e-11 (71) | 7.2e-15 |
| wide, 1e7 | 2.7e-14 (9) | 1.4e-13 (75) | 5.4e-14 |
| wide, 1e8 | 1.7e-13 (24) | 3.2e-13 (60) | 1.0e-13 |
| wide, 1e9 | 3.5e-12 (35) | 1.0e-14 (49) | 6.6e-13 |

Gradients (D = 0.01 everywhere) agree with the reference to 1.1e-9 / 2.8e-9 (scan, 1e7 / 3e7) of max\|g\| against
4.8e-10 / 1.3e-9 for converged cases and a reference noise of 6e-10 / 1.5e-9: max\|g\| is small against the
terms it sums. The 1e9 cases of the wide probe sit at 1e-12 of the largest element, the size of their own floor;
removing that floor would need the nodes as offsets from the envelope centre (r - r0 and r - d formed without
cancellation) in the projections, not done. `properties.test_ecp` ("tight s and p functions far from the ECP centre")
runs the 192 cases of exponent 1e7 and 3e7 and checks one formerly failing diagonal against the reference to 2e-12.

### ECP radial rules that agreed by chance (I54, AKL007, 2026-12-11)

Review of I52 with fixed 16384 / 32768-point references (the p52 harness: random ECPs with one or two centres, up to
8 mixed-sign terms per channel, shells of exponent up to 1e9, families A to C) found converged results off by more
than the reference noise. Diagnosis: a build that recomputes every accepted radial integral with a fixed 4096-point
rule per term (same evaluation) and compares per segment. Over 600 cases (A to C, 200 each), 1144 accepted integrals
had errors of 1 to 100 times their tolerance (1e-13 of the absolute contributions + 1e-15 absolute), 3945 between
0.1 and 1 times it, all of them below the rounding floor of I52 (eps r times the condition number r sqrt(2 p) of the
integrand). The Gauss-Legendre rules are not nested and the test is on the block scale; the rules themselves were
noisy: a node's offsets r - r0 (envelope) and r - |P - C| (projections) were formed by cancellation, so every rule
carried rounding noise of up to 1e-12 of the absolute contributions for tight primitives a few bohr from the ECP centre,
and two noisy rules could agree within 1e-13 by chance at 64 to 256 points. Forcing the last level to 4096 points (the
author's trial) could not help: these integrals never reached it. The offsets are now formed from the rule's midpoint,
(mid - c) + h (`ecp_kernel.cpp`, `Node`); the convergence test itself is unchanged. After the change none of the
integrals of the 600 cases has an error above its tolerance (104 between 0.1 and 1 times it), and the I52 rounding
floor is no longer needed by any case (families A to C, 3000 cases, and `properties.test_ecp` converge without it;
628 throws of these families before I52).

Errors against fixed 32768-point rules of the new evaluation (metric of the harness: of max|U|, of sqrt(U_ii U_jj),
of max|g|; noise = 8192 against 32768 points):

| case | metric | before | after | reference noise | remaining |
|---|---|---:|---:|---:|---|
| A91 | gradient | 1.0e-7 | 1.0e-7 | 5.2e-9 | rounding (see below) |
| B490 | diagonal | 1.6e-12 | 1.1e-13 | 9.8e-14 | |
| C442 | diagonal / gradient | 9.1e-11 / 6.7e-10 | 5.1e-11 / 4.2e-12 | 3.6e-14 / 4.8e-12 | absolute 1e-15 |
| B884 | max\|U\| | 1.4e-11 | 4.0e-13 | 5.6e-13 | |

Sample (families A to C, cases 0 to 199 each, against fixed 8192-point rules; cases more than 10x the reference noise
(4096 against 8192 points), before / after): max|U| 1 / 0, 21 / 1, 81 / 1; diagonal 8 / 1, 52 / 3, 144 / 5; gradient
22 / 11, 57 / 16, 100 / 14. Medians after: 4.2e-15 / 5.7e-15 / 4.9e-15 (max|U|), 9.1e-15 / 1.8e-14 / 8.0e-15
(diagonal), at the noise of the references (3.8e-15 ... 2.1e-14). The cases still above the noise are unchanged by
the fix and do not move with the tolerances (kRadTol 1e-14 or 1e-15, kAbsTol 1e-25 or 1e-30 in a diagnostic build):
either the absolute 1e-15 of the contract (A67, B92, B124 and C442 matrices: elements far below 1e-15, down to
1e-25, or a whole matrix of 9e-24 in B124, with absolute errors far below 1e-15; with kAbsTol = 1e-30 all reach the
noise) or rounding of the per-node evaluation (about eps of the absolute contributions) in elements or gradients that
cancel by many orders of magnitude (A91: a gradient of 2.8 from contributions of about 1e10; A67 gradient, max|g|
3.6e-5; C98, A117, B126, C143). Fixed rules of 4096 or more points average that noise down,
adaptive rules of 64 to 256 points do not; not a convergence error.

Ordinary benches (`bench/scf_cases_ecp.hpp` molecules, 1 thread, default options): the change moves the `ecp`
matrices by at most 8e-17 of max|U| (RbH; 1.9e-17 AuCl(PH3), 8.9e-18 iodobenzene) and the gradients by at most 2.3e-15
of max|g| (CH3I; 1.6e-15 AuCl(PH3), 3.0e-16 iodobenzene). `properties.test_ecp` "no chance agreement of noisy radial
rules" checks case B884 against the 32768-point reference (gradient to 2e-11 of max|g|: formerly 1.4e-10, now 2.4e-12).

### `ri_jk_gradient` against finite differences (AKL007, 2026-12-10)

def2-SVP / def2-universal-jkfit, spherical, two terms (rank-4 PSD density with cj 0.5, ck -0.25; random non-symmetric
density with cj 0.3, ck -0.5), step 2e-3 bohr, Richardson; max |analytic - FD| over all coordinates (a.u.), in
brackets max |g|; every |sum over atoms| <= 7.5e-15. omega 0.3 takes the eigen path of the fitter (dropped
eigenvectors in brackets) for water and ammonia, where the analytic result holds the kept space fixed.

| Molecule | omega 0 | omega 0.3 (erf) | omega -0.3 (erfc) |
|---|---|---|---|
| H2 | 2.9e-12 (0.52) | 1.1e-11 (0.15, Cholesky) | 1.8e-12 (0.37) |
| water | 8.6e-11 (3.25) | 6.7e-9 (1.25, 19 dropped) | 4.7e-11 (2.21) |
| ammonia | 6.2e-11 (3.19) | 1.1e-8 (1.53, 18 dropped) | 2.9e-11 (1.66) |

### `overlap_hessian` and `kinetic_hessian` (AKL007, 2026-12-11)

Random non-symmetric weight matrices; max |H - reference| relative to max |H|. FD: 5-point central difference of the
gradient in every atom coordinate, h = 1e-3 bohr (criterion 1e-9). "libcint 2nd" contracts `int1e_ipipovlp` /
`int1e_ipovlpip` (overlap) or `int1e_ipipkin` / `int1e_ipkinip` (kinetic) for every ordered shell pair, pairs on one
atom included. Synthetic: three atoms with 3 to 4 shells each, general contractions, l = 0..8 (exponents 0.2 to 5 for
FD, 0.1 to 30 for libcint).

| System | FD of BITE gradient, S / T | FD of libcint gradient, S / T | libcint 2nd, S / T |
|---|---|---|---|
| water/cc-pVQZ sph | 1.0e-11 / 2.1e-11 | 5.4e-12 / 1.1e-11 | 1.5e-14 / 7.2e-10 |
| water/cc-pVQZ cart | 2.8e-12 / 1.3e-11 | 8.3e-12 / 2.2e-11 | 2.6e-14 / 4.8e-10 |
| COFNH2/cc-pVTZ sph | | 2.1e-12 / 1.8e-11 | 1.3e-14 / 8.9e-10 |
| COFNH2/cc-pVTZ cart | | 4.2e-12 / 1.8e-11 | 5.4e-14 / 1.1e-9 |
| synthetic l <= 8 sph | 1.2e-11 / 4.8e-11 | (not usable, see below) | 1.0e-9 / 4.0e-9 |
| synthetic l <= 8 cart | 7.7e-12 / 2.0e-11 | | 1.3e-10 / 2.5e-9 |

The kinetic Hessian from libcint's second-derivative integrals is 5e-10 to 1e-9 away from BITE for the molecules, while
the derivative of libcint's own kinetic gradient (FD of `int1e_ipkin`) agrees with BITE to 2e-11: the gap is digit
loss in `int1e_ipipkin` / `int1e_ipkinip` (both forms deviate alike), of the kind described in
[libcint_accuracy_notes.md](libcint_accuracy_notes.md). For l = 8 the FD of libcint's gradient is off by 5e-7 (the
difference quotient amplifies the digit loss of its l = 8, 9 gradient integrals by 1/h), so there FD uses BITE's
gradient only. The test therefore holds libcint's second-derivative integrals to 1e-10 for the overlap of the
molecules and to 1e-8 otherwise. In libcint's sum, the pairs on one atom (which BITE skips) cancel to 1.2e-15 of the
magnitude of their terms. Row sums sum_B H[A x][B y] are at most 1.0e-16 max |H|, the matrix is exactly symmetric,
and 1, 3 and 8 threads give bit-identical results (benzene/def2-TZVP). The C entry points `bite_overlap_hessian` /
`bite_kinetic_hessian` return the C++ result bit for bit (water/def2-SVP, 3 threads against 1).

### `nuclear_hessian` (AKL007, 2026-12-11)

Random non-symmetric densities; max |H - reference| relative to max |H|. FD: 5-point central difference of
`nuclear_gradient` in every atom coordinate (shells and charges of the atom moved), h = 1e-3 bohr (criterion 1e-9).
libcint: `int1e_ipipnuc` / `int1e_ipnucip` with the charges as libcint atoms for the function-function blocks, and per
charge `int1e_ipiprinv` / `int1e_iprinvip` (rinv origin at the charge) for the function-charge and charge-charge
blocks, which follow from `AC = -(AA + AB)`, `CC = AA + AB + BA + BB` of each term; every ordered shell pair, pairs on
one atom included. libcint takes `-|Z|` for its atoms, so the libcint cases use positive integer charges; the FD cases
also have fractional, negative and zero charges.

| System (charges) | FD of `nuclear_gradient` | libcint |
|---|---|---|
| water/cc-pVQZ sph / cart (nuclei) | 1.2e-11 / 2.9e-12 | 1.5e-14 / 4.3e-14 |
| COFNH2/def2-SVP sph / cart (nuclei, one on a shell-less atom, one fixed) | 8.7e-13 / 1.5e-12 | |
| COFNH2/cc-pVTZ sph / cart (nuclei, one on a shell-less atom, one fixed) | | 8.5e-14 / 1.4e-13 |
| synthetic l <= 8 sph / cart (5 charges: two on one atom, one on a shell-less atom at a function centre, one zero) | 3.2e-11 / 1.1e-11 | 1.8e-9 / 1.5e-10 (3 charges) |

For the synthetic shells libcint's own two families differ by 1.6e-11 (sum over charges of `ipiprinv` against
`ipipnuc`), and its second-derivative integrals lose digits at high l as described for `ipipkin` above; tolerance
1e-8 there, 1e-10 for the molecules. A charge exactly at a tight core function of another atom (def2-SVP carbon 1s,
exponent 1.2e3) is beyond the 5-point FD at h = 1e-3: its truncation error reaches 3e-7 max |H|, uniformly on the
diagonal d2/dC2 elements; the analytic block agrees there with `-q contract_point_potential_hessian` (charges on
shell-less atoms at an O and an H centre and off-centre, water/def2-TZVP: 8.7e-16 / 1.2e-15 of the block, sph / cart),
so the FD case puts that charge 0.9 bohr away. Row sums are at most 9.5e-16 max |H| when every charge is on an atom,
the matrix is exactly symmetric, and 1, 3 and 8 threads give bit-identical results (benzene/def2-TZVP).
`bite_nuclear_hessian` returns the C++ result bit for bit, with and without `charge_atom` (water/def2-SVP).

### `coulomb_2c_hessian` against finite differences and libcint (AKL007, 2026-12-11)

`sum_PQ c_P c2_Q d^2(P|Q) / dR_A dR_B` with random c, c2 (not equal). FD: 5-point central difference of
`coulomb_2c_gradient` over whole-atom displacements, h = 1e-3 bohr (`tests/common/fd_hessian.hpp`); libcint: every
ordered shell pair, the diagonal and one-atom pairs included, `int2c2e_ipip1` for both centres and `int2c2e_ip1ip2`,
no translational invariance on the reference side. Largest |H - reference| / max|H| over omega 0, 0.3 (erf), -0.3
(erfc); "synthetic" is the contracted l = 0..8 basis of `fd_hessian.hpp` (four atoms, two or three shells each, general
contractions). Translational invariance: max |sum_B H[Ax][By]| <= 2.9e-16 max|H| in every FD case; H is exactly symmetric;
1, 3 and 8 threads give bit-identical results (benzene / def2-universal-jkfit).

| Aux basis | FD, spherical | FD, Cartesian | libcint, spherical | libcint, Cartesian |
|---|---|---|---|---|
| water / def2-universal-jkfit (s-g, contracted) | 3.2e-12 | 1.5e-12 | 7.1e-14 | 6.7e-14 |
| HNCO / def2-universal-jkfit | - | - | 1.5e-13 | 1.2e-13 |
| synthetic, l = 0..8 | 1.1e-11 | 3.7e-12 | 1.6e-12 | 7.6e-14 |

The FD column is the truncation and rounding error of the stencil (the design probe found 1.6e-12 for (P|Q) with
libcint's own first derivatives); the acceptance bounds are 1e-9 (FD) and 1e-10 (libcint).

### `coulomb_3c_hessian` and the (ab|c) second-derivative blocks (AKL007, 2026-12-11)

`sum_mnP D_mn c_P d^2(mn|P) / dR_A dR_B` with a random non-symmetric D and random c. FD: 5-point central difference
of `coulomb_3c_gradient` (screening off), h = 1e-3 bohr, whole-atom displacements; libcint: every ordered orbital
shell pair and every auxiliary shell, all 45 components direct (`int3c2e_ipip1` for AA and, from the swapped pair,
BB; `ipvip1` AB; `ip1ip2` AC and BC; `ipip2` CC), no translational invariance on the reference side. Largest
|H - reference| / max|H| over omega 0, 0.3 (erf), -0.3 (erfc). "synthetic": a contracted orbital basis l = 0..4
(general contractions) on five atoms, atom 4 at the position of atom 0, with the synthetic aux basis l = 0..8 of
`fd_hessian.hpp`. Every case: exactly symmetric, row sums <= 3.3e-15 max|H|; 1, 3 and 8 threads bit-identical
(benzene def2-SVP / def2-universal-jkfit, row sums <= 7.2e-15); D and D^T give the same H to 1e-13.

| Orbital / aux basis | FD, spherical | FD, Cartesian | libcint, spherical | libcint, Cartesian |
|---|---|---|---|---|
| water def2-SVP (s-d) / def2-universal-jkfit | 1.4e-12 | 1.7e-12 | 5.7e-14 | 2.4e-14 |
| water cc-pVQZ (s-g) / def2-universal-jkfit | 8.8e-12 | 5.8e-12 (erfc only) | - | - |
| HNCO def2-SVP / def2-universal-jkfit | - | - | 1.7e-13 | 5.0e-14 |
| synthetic, orbital l <= 4, aux l <= 8 | 1.4e-11 | 5.7e-12 | - | - |

The driver also equals the plain-loop contraction of the piece-3 blocks (every centre pair direct) on the synthetic
system to 1.0e-14 max|H|. The blocks themselves (45 components of d^2(ab|c), random contracted shells with exponents
0.08..60, separate, A = B and A = C centres): against libcint for la, lb <= 4, lc <= 5, 1.1e-12 of the block scale on
the 325 of 450 blocks where libcint is self-consistent. On the other 125 (high total l, tight primitives, mostly erf)
libcint's own blocks violate translational invariance by up to 2.5e-6 of the block scale and the difference to bite
follows that residual, while bite's blocks satisfy it to 1e-13 absolute + 1e-11 relative (the test allows the
libcint residual). For l = 5..8 (on every centre, exponents 0.25..4) against 5-point FD of `DerivEngine::coulomb`:
2.2e-10 of the block scale, invariance 1.1e-13. Acceptance bounds: 1e-9 (FD), 1e-10 (libcint, driver).

### `coulomb_3c_hessian` screening (S6-8, AKL007, 2026-12-12)

Rigorous Schwarz x density screening of the (orbital shell pair, auxiliary shell) triples (implementation.md part 2,
section 5.5): each skipped triple changes each element by less than the threshold, so the Hessian deviates from the
unscreened one by at most (skipped triples) x threshold. `properties.test_hessian_3c_screening`:

* Screening off: `Screening::off()`, `enabled = false` with threshold 1e-3, threshold 0, -1, NaN and infinity give
  identical bits and compute every visited triple (butane def2-SVP + def2-universal-jkfit, core-Hamiltonian
  density, omega 0 / -0.3). Against the code before screening (3b5a79f): the `hess3c ... screening off` bench case
  prints a hash of the result bits on both sides of the `ab.sh` run (decane, 1 and 8 threads, 10 rounds): one
  value in all 40 runs (`bench/20261212-004909-s68-hess3c`).
* Butane, spherical and Cartesian, omega 0 / -0.3, thresholds 1e-14 / 1e-10 / 1e-7 / 1e-4: 0.5 / 1.1 / 3.1 / 8.5 % of
  the 235 140 triples skipped, max|H - H_off| = 0.002 to 0.13 threshold at 1e-14 .. 1e-7 and 0.4 to 1.9 threshold at
  1e-4 (the error sums over many skipped triples there), always <= skipped x threshold (+ 1e-13 max|H| for the
  summation order); 1, 3 and 8 threads bit-identical, exactly symmetric.
* Single triples (48 random contracted shells, orbital l <= 4, auxiliary l <= 6, three atoms or the pair on one atom,
  spherical / Cartesian, omega 0 / 0.3 / -0.3): with the density in one off-diagonal block the Hessian holds one
  triple; at threshold = its max|H| the triple is always computed, i.e. the bound is never below the largest element.
  The bound found by bisection is loose for separated tight shells: max|H| / bound between 5e-21 and 1.9e-5.
* Larger systems at the default 1e-14 (skipped test case "measure:", Slurm, core density and its Coulomb-metric fit
  coefficients): decane 19.8 % of 3.05 M triples skipped, max|H - H_off| = 1.4e-14 (max|H| 73); eicosane (62 atoms)
  49.5 % of 22.8 M triples, 4.1e-13 (max|H| 97), of which the summation order alone (threshold 1e-300, which only cuts
  the chunks differently) gives 4.2e-13; decane with random D and c: 14.2 %, 1.4e-14.

### `coulomb_4c_hessian` and the (ab|cd) second-derivative blocks (S6-15/16, AKL007, 2026-12-12)

`sum_t sum_mnkl W^t_mnkl d^2(mn|kl) / dR_A dR_B` with the weights of `coulomb_4c_gradient` (two terms, Da != Db,
random non-symmetric densities; J only: `ck` zero, K only: `cj` zero). `properties.test_hessian_coulomb_4c`, largest
|H - reference| / max|H| over omega 0, 0.3 (erf), -0.3 (erfc):

| Case | FD, spherical | FD, Cartesian |
|---|---|---|
| water def2-SVP, J / K / J+K | 2.2e-12 / 2.7e-12 / 1.8e-12 | 1.6e-12 / 2.9e-12 / 2.9e-12 |
| synthetic, l <= 3 (general contractions), four atoms, atom 3 on atom 0, J+K | 6.4e-12 | 6.7e-12 |
| water cc-pVTZ (s-f), J / K / J+K ("long:") | 4.5e-12 / 1.0e-11 / 6.9e-12 | 4.2e-12 / 7.7e-12 / 3.6e-12 |
| synthetic, l <= 4, J+K ("long:") | 3.3e-12 | 1.4e-11 |

FD: 5-point central difference of `coulomb_4c_gradient` (screening off), h = 1e-3 bohr, whole-atom displacements;
acceptance 1e-9. The regular run takes the synthetic l <= 3 system at omega 0 and -0.3 (spherical) and 0.3
(Cartesian); the table gives all three for both (measured once). Every case exactly symmetric, row sums <= 4.0e-15
max|H|. Against the plain-loop contraction of `kernel::coulomb_4c_hess` (all 78 components direct, every ordered
quartet, no symmetry or invariance) on a synthetic l <= 2 system: <= 1.1e-14 (acceptance 1e-11).
Ammonia def2-SVP: 1, 3 and 8 threads bit-identical, pointer and vector overloads identical, D and D^T give the same
H, row sums <= 1.5e-15 max|H|; C ABI identical to the C++ call.
`ExecOptions::buffer_bytes` (S6-15b): with the views capped below their total (streamed mode: per chunk and ket tile,
bra views of oversize chunks rebuilt per tile) the Hessian is bit-identical to the resident one, the same quartets
are computed and the planned view sizes equal the built ones: water dimer def2-SVP default screening (caps 0.999,
0.5, 0.25, 0.05 and 0 of the views; 1, 3, 8 threads), screening off (0.25, 0; 1, 8 threads), synthetic Cartesian
l <= 3 with coincident atoms, erfc, threshold 1e-10 (cap 0, 3 threads); the views held at a time stay within
max(cap, one ket tile + one bra pair). Against 5bbcf91 (before the cap) on decane def2-SVP and water def2-TZVP, 1
and 8 threads, default and 32 MiB: identical result hashes (`benchmarks.md`).

Blocks (78 components of d^2(ab|cd), random contracted shells, four centres / A = B / C = D / A = C (half also
B = D), omega cycling over 0 / 0.3 / -0.3). Against libcint for every class la, lb, lc, ld <= 3, spherical and
Cartesian (`ref.test_ref_hess_4c_blocks`, all ten centre pairs direct: `int2e_ipip1` AA, BB, CC, DD from permuted
shells, `ipvip1` AB, CD, `ip1ip2` AC, AD, BC, BD): 1.4e-12 of the block scale on the 417 of 510 blocks where libcint
is self-consistent (translational invariance of its own blocks within 1e-12); on 93 blocks libcint's blocks violate
invariance by more and the difference follows that residual (the test allows it), while bite's satisfy it to 3.7e-12
of the block scale; 2 blocks are exactly zero in libcint (all primitive pairs below its exponential cutoff; bite
<= 2e-64). Classes with one shell of l = 4..8 (`properties.test_hess_4c_blocks_fd`) against 5-point FD of
`DerivEngine::coulomb`: 8.2e-11 of the block scale, invariance 5.4e-13. Acceptance: 1e-10 (libcint), 1e-9 (FD).

Screening (`opt.screening`, rigorous, implementation.md part 2, section 5.6): every element of a screened Hessian
deviates from the unscreened one by at most (skipped quartets) x threshold.

* Screening off: `Screening::off()`, `enabled = false` with threshold 1e-3, threshold 0, -1 and infinity give
  identical bits and compute every visited quartet; NaN is rejected as for the gradient.
* Water dimer (10 A) def2-SVP, core density, RHF weights, spherical / Cartesian, omega 0 / -0.3, thresholds 1e-14 /
  1e-10 / 1e-7 / 1e-4: 73.8 to 73.9 % of the 44 604 quartets skipped (every intermolecular pair), max|H - H_off| =
  0.5 to 2.8 threshold at 1e-14 (the summation order; acceptance adds 1e-13 max|H|), 0.005 to 0.02 threshold at 1e-4;
  1, 3 and 8 threads bit-identical, exactly symmetric.
* Single quartets (8 random contracted shell quartets, l <= 3, four atoms or two shells on one atom, omega 0 /
  0.3 / -0.3, J only with Da and Db in one off-diagonal block each, so the Hessian holds one quartet): at threshold =
  max|H| the quartet is always computed; the bound found by bisection is loose (max|H| / bound 5e-17 to 8e-7; 20
  quartets: down to 1e-23, far and tight shells).
* Larger systems at the default 1e-14 (skipped test case "measure:", Slurm, core density, RHF weights): decane
  def2-SVP 41.9 % of 32.0 M quartets skipped, max|H - H_off| = 4.7e-13 (max|H| 49), the same at 1 and 8 threads;
  water def2-TZVP none of 15 824 skipped, identical bits.

### `nuclear_deriv_atoms` (AKL007, 2026-12-11)

`out[A][x]` for every atom of the case against the 5-point central difference of the matrix `nuclear()` when every
shell and charge of atom `A` moves along `x` (h = 1e-3 bohr, criterion 1e-9 max |out|); `sum_mn D_mn out[A x]` against
`nuclear_gradient` with a random non-symmetric `D` (criterion 1e-12 max |g|); `sum_A out[A x]` against zero when every
charge is on an atom, otherwise against minus the summed charge derivative of the fixed charges from
`DerivEngine::nuclear_all` (l+-1 method, independent of the Hermite kernel; criterion 1e-12 max |out|).

| System (charges) | FD of `nuclear()` | gradient | sum over atoms |
|---|---|---|---|
| water/cc-pVQZ sph / cart (nuclei) | 1.3e-11 / 3.3e-12 | 2.4e-15 / 3.4e-15 | 1.9e-15 / 2.5e-15 |
| COFNH2/def2-SVP sph / cart (nuclei, one on a shell-less atom, one fixed) | 2.4e-12 / 1.4e-12 | 3.3e-15 / 2.2e-15 | 1.4e-15 / 1.1e-15 (fixed charge) |
| synthetic l <= 9 sph / cart (5 charges: two on one atom, one on a shell-less atom at a function centre, one zero) | 2.4e-11 / 9.9e-12 | 6.8e-15 / 1.7e-14 | 9.7e-16 / 2.1e-15 |
| benzene/def2-TZVP sph (nuclei) | | 5.1e-15 | 4.3e-16 |

With every charge fixed (`qatom = -1`), `out[A]` is the function part alone and matches `nuclear_deriv` (ip1 form)
plus its transpose restricted to the functions of `A` to 1.6e-15 / 9.2e-16 (COFNH2/def2-TZVP sph / cart). Every
matrix is exactly symmetric; 1, 3 and 8 threads give bit-identical results, and so does a subset of the atoms in
another order with repeats (benzene/def2-TZVP). `bite_nuclear_deriv_atoms` returns the C++ result bit for bit, with
and without `charge_atom` (water/def2-SVP).

### `ecp_hessian` and `ecp_deriv_atoms` (AKL007, 2026-12-11)

`tests/properties/test_ecp_hessian.cpp`. `ecp_hessian` against the 5-point central difference of `ecp_gradient`
(screening off) and `ecp_deriv_atoms` against the 5-point central difference of the matrix `ecp()` (screening off),
every shell and ECP centre of atom `A` moved along `x`, h = 1e-3 bohr, criterion 1e-9 max |H| / max |out|; random
non-symmetric `D`. `sum_mn D_mn out[A x]` against `ecp_gradient` (screening off, criterion 1e-12 max |g|). Row sums of
`H` and `sum_A out[A x]` against zero when every centre is on an atom (criterion 1e-12). The def2 cases have functions
on the ECP atom (moving with the centre) and off it; the synthetic case has s-g shells (general contractions, one tight
s), a made-up potential with powers 0, 1, 2 in every part on an atom with functions (numerical local part, per-call
fallback), Gaussian (def2-type) potentials on a shell-less atom and on an atom with functions but 0.3 bohr away from
them (projectors up to g, the fused one-pass kernel), and, in the "+ fixed" case, a fixed centre (`atom = -1`) exactly
at the functions of another atom.

| System | `ecp_hessian` vs FD (sph / cart) | `ecp_deriv_atoms` vs FD | gradient | invariance, max over sph / cart (H rows, sum over atoms) |
|---|---|---|---|---|
| CH3I/def2-SVP + ECP28MWB (I) | 2.4e-12 / 4.0e-12 | 1.9e-12 / 2.1e-12 | 1.7e-15 / 1.8e-15 | 6.5e-16, 1.3e-18 |
| AuClH/def2-SVP + ECP60MWB (Au) | 3.8e-13 / 5.3e-13 | 1.4e-12 / 2.0e-12 | 3.4e-15 / 1.3e-15 | 2.1e-16, 4.9e-19 |
| synthetic s-g, three centres | 1.1e-11 / 3.5e-12 | 4.0e-12 / 2.7e-12 | 2.5e-15 / 1.9e-15 | 5.2e-16, 1.5e-16 |
| synthetic s-g, + fixed centre at a function centre | 3.0e-10 / 2.9e-10 | 3.5e-11 / 2.4e-11 | 9.9e-16 / 2.8e-15 | (fixed centre) |

The table is the skipped "long:" run (`--no-skip`; 11 min without OpenMP). The default ctest run (55 s without OpenMP)
has two-atom cases with the same coverage, HI sph and AuH cart (def2), and two synthetic s-g sets on two atoms (sph;
cart with a fixed centre at a function centre): `ecp_hessian` within 7.7e-12 (6.0e-11 with the fixed centre),
`ecp_deriv_atoms` within 4.1e-12 (1.6e-11), gradient 1.5e-15. The fixed centre sits exactly at the functions of
another atom at the reference geometry; the finite difference then
straddles d = 0 of a potential with r^-2 and r^-1 terms, whose integrals are not smooth enough in d for the 5-point rule
to reach the 1e-12 of the other cases. `H` is exactly symmetric, `out` exactly symmetric in mu, nu; 1, 3 and 8 threads
give bit-identical results for both (HI, AuH), default options equal `Screening::off()` bit for bit (neither
screens), `H(D)` = `H((D + D^T)/2)` to 1e-13, a subset of the atoms in another order with repeats gives the same doubles
as the full list, and everything on one atom gives exact zeros. `bite_ecp_hessian` / `bite_ecp_deriv_atoms` return the
C++ results bit for bit (IRb/def2-SVP, both atoms with ECPs). libcint reference: the design names
`ECPscalar_ipipnuc` / `ECPscalar_ipnucip`; these belong to PySCF's libnp ECP code, not to libcint, and the libcint used
by configuration A (`tools/libcint` at bffd551) has no ECP integrals, so there is no libcint comparison (as for
`ecp` and `ecp_gradient`, which are checked against stored PySCF values and the quadrature oracle).

## Known limitations
- **erfc in the delta-like regime** (|omega|^2 >> exponents, high L): the kernel is nearly (pi/omega^2)
  delta(r), the seeds G_n are nearly independent of n, and the McMurchie-Davidson contraction cancels by up to
  ~(omega^2/rho)^(L/2) -- in the library and in the prototype oracle alike (hp_ref.py: a d x tight-s | l = 6
  diffuse block has 3e-7 / 1.6e-5 of its Schwarz scale at omega = -1e3 / -1e4, 3e-14 at omega = -30; a 4c
  block with Ltot = 10, rho ~ 0.16 at omega = -5 has 1.4e-9): the ~1e-14 relative rounding of the seeds is
  amplified by the cancellation (a cure would need a different recursion for this regime, e.g. an expansion
  in 1/omega^2). The stress routes `@erfc-delta` (P = (omega^2/gamma_min)^(Ltot/2) > 1e5) flag only errors > max(1e-4,
  1e-16 P); e.g. omega = -1e3 with l = 5, 5, 3, 1 shells down to gamma = 0.006 (coulomb_4c seed 31 case 882)
  gives library and oracle 3 % apart at a scale of 2e-228 (P ~ 1e60: no digit is guaranteed).
  Typical range-separated functionals (|omega| <= ~1 with valence exponents) are outside this regime, but
  very diffuse high-l functions reach it.
  A `cc-pV6Z` benzene probe compared 12 Cartesian elements per quartet with the 50-digit Decimal reference
  in `hp_ref.py`: (ii|ii) on one carbon, (ii|ii) on two adjacent carbons, (ii|ii) on four consecutive carbons,
  and (hh|hh) on four consecutive carbons using the least tight h shell. The worst absolute error divided
  by the largest sampled reference value in each quartet was 1.1e-13 at −0.3, 1.2e-13 at −1, 5.0e-13 at −5,
  3.6e-13 at −20 and 1.8e-13 at −100. Across elements at least 1e-8 of their quartet's sampled scale, the
  largest elementwise relative error was 2.1e-12. These measurements cover the sampled valence basis
  and geometries.
- **Derived centres and cancelling transforms**: centres obtained by translational invariance (B = -(A+C),
  D = -(A+B+C)) and blocks whose spherical values are far below their cartesian / Hermite intermediates
  (nearly coincident centres, erf with small omega) carry an absolute error at the natural (Schwarz) scale of
  the derivative; elements far below it have no relative accuracy (example: a (ss|f) derivative at 1e-6 bohr
  separation, 17 orders below its cartesian components, is 8 % off relative to itself, 3e-21 relative to the
  natural scale). The same holds for 1/r blocks with near-linearly-dependent contractions (rounding relative to
  the |coefficient| block) and for tight functions far from the origin (relative error ~ eps |R| sqrt(alpha),
  inherent in absolute input coordinates; both bite and the prototype show it).
- The 3c/4c derivative drivers and the gradient helpers (coulomb_3c_gradient, ...) apply
  ExecOptions::screening with a rigorous derivative Schwarz bound, as documented in derivatives.hpp.
- build_jk with ExecOptions::buffer_bytes below (threads x buffer size) leaves threads idle (by design).
- The stress oracle covers random 4c tuples through l = 7 and 3c through l = 8. The `lmax` class covers
  selected l = 10 blocks. The unit test computes the full Cartesian (10,10|10,10) block and checks eight
  sampled elements against 50-digit references. ARM/NEON and stress-tool sanitizer runs remain open.
