# bite – pitfalls when using the library

Mistakes a calling program can make with bite, above all those that give *slightly* wrong numbers and no error.
Each pitfall gives what goes wrong, what the library does (`file:line`), what to do and a quick check. Marks:
**Confirmed by run** (bite 0.1.0, shared `win-clang-release` build, `openmp=IOMP blas=MKL arch=x86-64-v3`, C ABI;
all quoted numbers are from these runs) or **From source** (read, not executed). Every `python` and `c` example was
run against that build (Python helper: [last section](#python-helper-used-by-the-examples)). Full definitions: [conventions.md](conventions.md).

## Checklist

| # | Pitfall | Typical symptom | Size of the error | Section |
|---|---|---|---|---|
| 1 | Coefficients that already contain primitive normalisation (libcint/PySCF `env`) passed with `Unit` | diagonal of S is still 1; energies and off-diagonal S are off | 0.15–0.29 in overlaps (test) | [N1](#n1-pre-normalised-coefficients-with-unit) |
| 2 | `Primitive` mode with basis-file coefficients | S diagonal not 1 | up to factor 0.35 (def2-SVP H 1s) | [N2](#n2-primitive-mode-with-file-coefficients) |
| 3 | Cartesian shells: mixed components not normalised | S_xy,xy = 1/3, S_xyz,xyz = 1/15 | factor | [N3](#n3-cartesian-mixed-components) |
| 4 | `Raw` spherical versus `Raw` cartesian | spherical s is 4π smaller | factor 4π (s), 4π/3 (p) | [N4](#n4-raw-mode-means-different-functions-for-spherical-and-cartesian) |
| 5 | Cartesian libcint coefficients reused unchanged | xx self-overlap 2.513 | factor `fac_sp`, 4π/5 | [N5](#n5-converting-cartesian-shells-from-and-to-libcint) |
| 6 | General contraction: functions of a shell assumed orthogonal | S between contractions ≠ 0 | O(1) | [N6](#n6-generally-contracted-shells) |
| 7 | Spherical p order taken as x, y, z | wrong dipoles, gradients, mixed blocks | permutation | [O1](#o1-spherical-component-order) |
| 8 | Spherical d/f order or signs assumed from another code | wrong mixed blocks | permutation, sign | [O1](#o1-spherical-component-order) |
| 9 | Cartesian component order | wrong mixed blocks | permutation | [O2](#o2-cartesian-component-order) |
| 10 | Contraction index versus component index in a shell | wrong blocks for `ncontr > 1` | permutation | [O3](#o3-index-of-a-basis-function) |
| 11 | Shell order from `make_basis` differs from your AO order | wrong matrix elements | permutation | [O3](#o3-index-of-a-basis-function) |
| 12 | Row-major read as column-major (libcint, Fortran) | transposed blocks | permutation | [O4](#o4-row-major-output-component-first) |
| 13 | Multipole / derivative component index not first; 6 not 9 components | wrong components | permutation | [O4](#o4-row-major-output-component-first) |
| 14 | Packed `mu ≥ nu` and pair-list layouts | garbage for `mu < nu` | permutation | [O5](#o5-three-centre-layouts) |
| 15 | Derivative sign versus libcint `ip` | gradients with the wrong sign | sign | [S1](#s1-derivatives-are-centre-derivatives) |
| 16 | `nuclear_deriv` taken as the full derivative | gradient misses charge terms | missing terms | [S2](#s2-nuclear-attraction-derivatives) |
| 17 | Sign of point charges | repulsive nuclei | sign | [S3](#s3-nuclear-attraction-sign) |
| 18 | Multipoles have no electron charge | dipole moment sign | sign | [S4](#s4-multipoles) |
| 19 | `omega` sign | erf/erfc swapped | O(1) | [S5](#s5-range-separation-omega) |
| 20 | J, K definitions, density matrix convention | wrong Fock matrix | factor 2 or 1/2 | [S6](#s6-j-k-and-the-density-matrix) |
| 21 | `overlap_gradient` sign, `charge_target` | gradient sign, zero diagnostics | sign | [S7](#s7-gradient-helpers-and-fit-diagnostics) |
| 22 | Ångström instead of bohr | everything off | O(1) | [U1](#u1-units) |
| 23 | Default screening compared against an unscreened code | differences below 1e-14 | ≤ 1e-14 absolute | [C1](#c1-default-screening) |
| 24 | 3c/4c derivative drivers assumed unscreened | same | ≤ 1e-14 absolute | [C2](#c2-derivative-drivers-are-screened-too) |
| 25 | `Estimate` mode or loose thresholds | small errors | ≤ 10 × threshold | [C3](#c3-estimate-mode-and-density-weighted-screening) |
| 26 | Options struct not initialised with `*_init` | screening silently off, or garbage | none, or arbitrary | [A1](#a1-options-structs) |
| 27 | `bite_last_error` read too early or on another thread | wrong message | – | [A2](#a2-error-channel-sizes-and-types) |
| 28 | `int` passed where `int64_t` is expected (ctypes, Fortran) | wrong lengths | arbitrary | [A2](#a2-error-channel-sizes-and-types) |
| 29 | Plain Coulomb fit assumed charge conserving | electron count off | 3.5e-4 relative (test) | [D1](#d1-charge-conservation-of-the-fit) |
| 30 | Ill-conditioned metric, silent pseudo-inverse | fit quality degrades | basis dependent | [D2](#d2-ill-conditioned-metric) |
| 31 | Tight functions far from the origin | digits lost | 1.3e-11 (test) | [L1](#l1-tight-functions-far-from-the-origin) |
| 32 | erfc with ω² far above the exponents; tiny elements | digits lost | up to all digits | [L2](#l2-other-numerical-limits) |
| 33 | Bit-identical results expected across builds | bit-exact regression tests fail | last digits (not measured) | [R1](#r1-reproducibility) |
| 34 | Engines shared between threads; spans kept | wrong blocks | arbitrary | [R2](#r2-threads-and-engines) |
| 35 | Gaussian94 letters `L`, `J`, `K` | wrong l | l = 8 instead of SP | [B1](#b1-gaussian94-reader) |
| 36 | Differences that come from libcint | apparent bite errors | 1e-12 … 5e-4 | [B2](#b2-comparing-with-libcint) |

## 1. Normalisation

The contract is in one header comment:

Source: `include/bite/basis.hpp` lines 41–49
```cpp
//   Normalization modes:
//     Unit      (default) user coefficients refer to normalised primitives (as in
//               basis-set files). N_contr,k additionally rescales every contracted
//               function to unit self-overlap:
//                 N_contr,k = 1/sqrt( sum_pq d_kp d_kq (2 sqrt(a_p a_q)/(a_p+a_q))^(l+3/2) )
//               (valid for both angular types; for cartesian it refers to x^l).
//     Primitive N_prim applied, N_contr = 1.
//     Raw       coefs = d unchanged (spherical: multiplies r^l Y_lm exp(-a r^2);
//               cartesian: multiplies the bare monomial Gaussian).
```

The internal coefficient is $c_{kp} = d_{kp}\,N_\mathrm{prim}(l,a_p)\,N_{\mathrm{contr},k}$ (`basis.hpp:30-31`, code
`src/core/basis.cpp:73-95`), with $N_\mathrm{rad}(l,a)=\sqrt{2(2a)^{l+3/2}/\Gamma(l+3/2)}$ for spherical shells (equal to
libcint's `CINTgto_norm`) and $N_\mathrm{cart}(l,a)=(2a/\pi)^{3/4}(4a)^{l/2}/\sqrt{(2l-1)!!}$ for cartesian shells
(`basis.hpp:33-37`).

### N1. Pre-normalised coefficients with `Unit`
**Confirmed by run.**
- **What goes wrong.** You pass coefficients that already contain $N_\mathrm{prim}$ (a libcint/PySCF `env`, or a code
  that stores "normalised" contraction coefficients) and keep the default `Unit`. bite multiplies by $N_\mathrm{prim}$
  again and then rescales the contraction to norm 1. The diagonal of S is still exactly 1, so the usual check passes,
  but the relative weights of the primitives are wrong. Test (3 primitives, exponents 5.0/1.2/0.3): the overlap with
  a neighbouring s function changed from 0.537 to 0.384 (l = 0), 0.521 to 0.234 (l = 1), 0.291 to 0.073 (l = 2).
  A single-primitive shell is not affected, so the error appears only for contracted shells.
- **What the library does.** `Unit` and `Primitive` always apply $N_\mathrm{prim}$; only `Raw` uses the numbers as given
  (`basis.hpp:41-49`, `src/core/basis.cpp:75-78`).
- **Do this.** Basis-set-file coefficients → `Unit`. Coefficients that already contain all normalisation (libcint
  `env`) → `Raw`. Test: libcint-style `env` coefficients $d\,N_\mathrm{rad}N_c$ with `Raw` reproduce the `Unit` overlap
  from the file coefficients to 2.2e-16 (spherical, l = 0, 1, 2).
- **Quick check.** The S diagonal does not detect this. Compare an overlap between a *contracted* shell and a
  function on another centre (or a small-molecule total energy) with an independent value.

### N2. `Primitive` mode with file coefficients
**Confirmed by run.**
- **What goes wrong.** `Primitive` normalises the primitives but not the contraction. Basis-set files do not promise
  normalised contractions: water/def2-SVP (Basis Set Exchange file) gives S diagonal values down to 0.345 (H 1s,
  coefficients 0.0197/0.138/0.478) and 0.480; STO-3G is normalised to 1e-10.
- **What the library does.** $N_{\mathrm{contr}}=1$ in `Primitive` (`basis.hpp:47`).
- **Do this.** Use `Unit` unless you need the unrenormalised functions on purpose. **Quick check.** `max |S_ii − 1| < 1e-14` for a spherical `Unit` basis (measured 5.6e-16 for def2-SVP).

### N3. Cartesian mixed components
**Confirmed by run.**
- **What goes wrong.** In a cartesian basis only the axis components ($x^l$, $y^l$, $z^l$) have norm 1. A program that
  assumes every cartesian function is normalised (for example to build a density from orbital coefficients of
  another code) is off by a factor for every mixed component.
- **What the library does.** One constant per shell, normalising $x^l$ (`basis.hpp:36-40`). Self-overlap of
  $x^iy^jz^k$ from one normalised primitive: $(2i-1)!!\,(2j-1)!!\,(2k-1)!!/(2l-1)!!$ (`docs/conventions.md:53`).
  Measured (`Unit`, 2 primitives): d: xx 1, xy 1/3, xz 1/3, yy 1, yz 1/3, zz 1; f: xxy 0.2, xyz 0.0666666667;
  s and p: 1. Water/def2-SVP cartesian: diagonal values {1/3, 1}.
- **Do this.** Use spherical bases for basis sets designed for them (def2, cc-pVnZ). If your code expects normalised
  cartesian components, divide function $\mu$ by $\sqrt{S_{\mu\mu}}$ yourself.
- **Quick check.** Compare the diagonal with the formula above:

```python
from math import prod
def dfact(n): return prod(range(n, 0, -2)) if n > 0 else 1   # (2i-1)!! via dfact(2i-1)
S = overlap(basis([(3, (0, 0, 0), [3.0, 0.6], [0.4, 0.7])], spherical=0))
expect = [dfact(2*i-1)*dfact(2*j-1)*dfact(2*(3-i-j)-1)/dfact(5) for i in range(3, -1, -1) for j in range(3-i, -1, -1)]
print(np.abs(np.diag(S) - expect).max())   # 1.0e-15 in the test run
```

### N4. `Raw` mode means different functions for spherical and cartesian
**Confirmed by run.**
- **What goes wrong.** With `Raw` a spherical coefficient multiplies $r^lY_{lm}e^{-ar^2}$ with orthonormal $Y_{lm}$, a
  cartesian coefficient multiplies $x^iy^jz^ke^{-ar^2}$. For l = 0, 1 the two differ by $\sqrt{1/4\pi}$ and
  $\sqrt{3/4\pi}$. Test, one s primitive, a = 0.8, coefficient 1: spherical $S=0.218945=(\pi/2a)^{3/2}/4\pi$,
  cartesian $S=2.751344=(\pi/2a)^{3/2}$.
- **What the library does.** `basis.hpp:48-49`; libcint behaves the same way for spherical shells and adds the factor
  internally for cartesian s, p (`reference/libcint_adapter.cpp:28-33`).
- **Do this.** Use `Raw` only for coefficients of a program whose function definition you know exactly.
  **Quick check.** For a `Raw` import, compare S with the S of the source program.

### N5. Converting cartesian shells from and to libcint
**Confirmed by run** (bite side) and **From source** (adapter).
- **What goes wrong.** For spherical shells bite `Unit` equals libcint with the PySCF recipe
  $d\,N_\mathrm{rad}N_c$. For cartesian shells it does not: with `CINTgto_norm` coefficients a libcint cartesian d shell
  has self-overlaps xx = 4π/5 = 2.513274, xy = 0.837758 (reproduced with bite `Raw`); bite `Unit` has 1 and 1/3.
- **What the library does.** The test adapter maps bite to libcint with libcint `env` coefficient = bite internal
  coefficient / `fac_sp(l)`, `fac_sp` = $\sqrt{1/4\pi}$ (l = 0), $\sqrt{3/4\pi}$ (l = 1), 1 (l ≥ 2)
  (`reference/libcint_adapter.cpp:28-33`, `:77-78`).
- **Do this.** To evaluate exactly libcint's functions, use the `basis_from_libcint` routine of
  `docs/migrating_from_libcint.md` section 1 (`Raw`, cartesian s/p coefficients multiplied by `fac_sp`). **Quick check.** Overlap diagonal of both programs for one cartesian d shell.

### N6. Generally contracted shells
**Confirmed by run.**
- **What goes wrong.** Each contracted function of a shell with `ncontr > 1` is normalised separately; they are not
  orthogonal. Test (p, 2 primitives, 2 contractions): $S(k{=}0,k{=}1)=0.915$ for the same component.
- **What the library does.** $N_{\mathrm{contr},k}$ per contraction (`basis.hpp:42-45`). `parse_gaussian94` never
  creates `ncontr > 1`: zero-padded general contractions in a file stay separate shells (`docs/conventions.md:76-78`).
  `SP` shells become an s shell and a p shell, each normalised on its own (`basis_io.hpp:52-55`).
- **Do this.** Orthogonalise yourself if your method needs it. **Quick check.** Off-diagonal elements of the
  diagonal shell blocks of S.

## 2. Ordering and layouts

Source: `include/bite/basis.hpp` lines 9–22
```cpp
// Order of basis functions
//   * Shells are numbered in the order given to Basis; shell i starts at
//     basis-function index offset(i); offsets are the running sum of nfunc.
//   * Inside a shell: contraction index k is the SLOWEST index, the angular
//     component the FASTEST: function index = offset + k*nfunc_per_contr + c.
//
// Cartesian component order (lexicographic, x^i y^j z^k with i+j+k = l)
//   i runs from l down to 0, then j from l-i down to 0, k = l-i-j.
//   l=1: x y z;  l=2: xx xy xz yy yz zz;  l=3: xxx xxy xxz xyy xyz xzz yyy ...
//   cart_index(i,j,k) / cart_powers(l,idx,i,j,k) implement this order.
//   Number of components: ncart(l) = (l+1)(l+2)/2.
//
// Spherical component order: m = -l ... +l of REAL solid harmonics
//   (p shell: y, z, x).  nsph(l) = 2l+1.
```

### O1. Spherical component order
**Confirmed by run.**
- **What goes wrong.** A spherical p shell is (y, z, x), not (x, y, z). libcint without `PYPZPX` uses (x, y, z).
  Codes that use other real-harmonic conventions (other order, other signs, e.g. a Condon–Shortley phase on the
  real combinations) get permuted or sign-flipped d, f, … blocks.
- **What the library does.** m = −l … +l of the real solid harmonics of Helgaker et al., same tables as libcint
  (`docs/conventions.md:96-112`). Test: a very tight s function at R = (1, 2, 3) probes the value of each component
  at R. d shell, normalised to the largest: [0.333, 1, 0.625, 0.5, −0.25] = $xy$, $yz$, $3z^2-r^2$, $xz$, $x^2-y^2$ with
  the prefactors of `docs/conventions.md:108` (all positive). p shell: [0.667, 1, 0.333] = (y, z, x).
- **Do this.** Permute when you map to another program; from libcint without `PYPZPX`: bite component c = libcint
  component (c + 1) mod 3 (`docs/migrating_from_libcint.md:120-122`).
- **Quick check.** The probe below (also for cartesian shells, section O2):

```python
b = basis([(2, (0, 0, 0), [0.05], [1.0]), (0, (1.0, 2.0, 3.0), [1e4], [1.0])], spherical=1, norm=2)
v = overlap(b)[:5, 5]
print(np.round(v / np.abs(v).max(), 3))   # [ 0.333  1.  0.625  0.5  -0.25 ]: xy, yz, 3z2-r2, xz, x2-y2
```

### O2. Cartesian component order
**Confirmed by run.**
- **What goes wrong.** Codes that order cartesian functions differently (e.g. xx yy zz xy xz yz) get permuted blocks.
- **What the library does.** `basis.hpp:15-19`. The probe above with `spherical=0` gives for d
  [0.111, 0.222, 0.333, 0.444, 0.667, 1] = values of xx, xy, xz, yy, yz, zz at (1, 2, 3), i.e. 1, 2, 3, 4, 6, 9.
- **Do this.** Map with `cart_index(i, j, k)` / `cart_powers` (`basis.hpp:101-104`). **Quick check.** The probe.

### O3. Index of a basis function
**Confirmed by run.**
- **What goes wrong.** (a) For `ncontr > 1` the index is `offset + k*nfunc_per_contr + c`, not `offset + c*ncontr + k`.
  Test (p, 2 contractions, s on the x axis): non-zero elements at local indices 2 and 5 (x of k = 0 and k = 1).
  (b) `make_basis` / `bite_basis_from_gaussian94` put all shells of atom 0 first, in file order, then atom 1, …
  (`basis_io.hpp:65`); an `SP` shell becomes s then p. STO-3G water: shell l = [0, 0, 1, 0, 0]. Codes that group by
  angular momentum, or put 2p before 2s, have another order.
- **What the library does.** `basis.hpp:9-13`. **Do this.** Build your AO map from `bite_basis_shell_offset`,
  `_shell_size`, `_shell_l`, never from assumptions. For a basis built with
  `bite_basis_create` the shell order is the order of your arrays. **Quick check.** Sum of `shell_size` = `nbf`; for each shell, `offset` equals the running sum.

### O4. Row-major output, component first
**Confirmed by run** (layouts) and **From source** (libcint side).
- **What goes wrong.** bite writes `[comp][i][j][k]`, last index fastest. libcint writes `[comp][k][j][i]` (first shell
  index fastest, `reference/libcint_adapter.cpp:118`); Fortran sees the bite array transposed (`bite.h:12-14`).
  For symmetric matrices the error is invisible, for (ab|P), mixed overlaps and derivatives it is not. Multipoles
  have the 6 (10, 15) unique components, libcint `int1e_rr` has 9 (27, 81).
- **What the library does.** `include/bite/drivers.hpp:3-17`; `overlap(bra, ket)` is `[mu in bra][nu in ket]`
  (test: shape 3 × 1 for p bra, s ket); multipole `[comp][mu][nu]` with components xx xy xz yy yz zz (test: tight s at
  (1, 2, 3) gives 1, 2, 3, 4, 6, 9); derivatives `[xyz][mu][nu]…` (`derivatives.hpp:17-41`).
- **Do this.** Use the flat-index formulas of `docs/conventions.md` section 5. **Quick check.** Probe a non-symmetric block (mixed overlap p × s on the x axis: only row 2 non-zero).

### O5. Three-centre layouts
**Confirmed by run.**
- **What goes wrong.** Packed tensors hold only `mu ≥ nu` at `mu(mu+1)/2 + nu`; indexing with `mu < nu` reads another
  pair. Pair lists hold one block `[mu in i][nu in j][P]` per listed shell pair, in list order, with `j ≤ i`.
- **What the library does.** `drivers.hpp:125-127`, `:147-165`. Test (water/def2-SVP + universal-jkfit): packed and
  pair-list blocks equal the dense `[mu][nu][P]` tensor exactly (difference 0); a pair (1, 3) is rejected with
  status 1, "pair list entry needs 0 <= j <= i < nshell".
- **Do this.** `p = max(mu,nu)*(max(mu,nu)+1)/2 + min(mu,nu)`; size pair-list buffers with `bite_pair_blocks_size`. **Quick check.** For a small system compare packed and pair-list elements with the dense tensor.

## 3. Signs and definitions

Source: `include/bite/engine.hpp` lines 26–29
```cpp
// Conventions of the integrals: kinetic = <a|-1/2 nabla^2|b>; nuclear = <a| -sum_C q_C/|r-R_C| |b>
// (q_C = +Z_C gives the usual attractive potential; an empty charge list gives zeros); multipole
// = <a|(x-Ox)^i (y-Oy)^j (z-Oz)^k|b>, 0 <= order <= 4; coulomb is 1/r12 for omega = 0,
// erf(omega r12)/r12 for omega > 0 and erfc(|omega| r12)/r12 for omega < 0.
```

### S1. Derivatives are centre derivatives
**Confirmed by run.**
- **What goes wrong.** libcint `ip` integrals are electron-coordinate gradients, $= -\partial/\partial A$. Code ported
  from libcint gets gradients with the wrong sign.

Source: `include/bite/derivatives.hpp` lines 6–12
```cpp
// Every function here returns derivatives with respect to CENTRE coordinates, d/dA_x, d/dA_y, d/dA_z,
// where A is the centre of a basis function (or the position of a point charge). libcint's "ip"
// integrals (int1e_ipovlp, int2e_ip1, int3c2e_ip1, ...) instead apply the ELECTRON-coordinate gradient
// nabla_r to the first function, which is MINUS the centre derivative:
//     bite d/dA  =  - libcint ip.
// (Verified against libcint in tests/ref/test_deriv_*.cpp.) The nuclear gradient of an energy
// E = sum D_mn X_mn is  dE/dR_atom = sum_mn D_mn dX_mn/dR_atom  with these derivatives directly.
```
- **What the library does.** Whole-tensor drivers are "ip1": derivative with respect to the centre of the *first*
  index only; the second follows by transposition, $\partial S_{\mu\nu}/\partial B = (\partial S/\partial A)[x][\nu][\mu]$
  (`derivatives.hpp:31-45`). Test: `overlap_deriv` equals a central finite difference of S when the centre of μ moves
  (agreement to all 8 printed digits).
- **Do this.** Flip the sign when you replace libcint `ip` results. For atom R:
  $\partial S_{\mu\nu}/\partial R_x = [\mu\in R]\,dS[x][\mu][\nu] + [\nu\in R]\,dS[x][\nu][\mu]$ ($dS$ = `overlap_deriv`).
- **Quick check.** Finite difference of one element (step 1e-5 bohr, screening off):

```python
def pair(x): return basis([(1, (x, 0.1, -0.2), [0.9], [1.0]), (0, (0.3, 0.0, 1.1), [0.6], [1.0])])
b, h = pair(0.0), 1e-5
dS = np.zeros(3 * 16); check(lib.bite_overlap_deriv(b, P(dS), i64(dS.size), None))
fd = (overlap(pair(h)) - overlap(pair(-h))) / (2 * h)
print(dS.reshape(3, 4, 4)[0, :3, 3], fd[:3, 3])   # equal: d/dA_x of <p|s>, A = centre of p
```

### S2. Nuclear-attraction derivatives
**Confirmed by run** (`nuclear_deriv`) and **From source** (gradient helper).
- **What goes wrong.** `nuclear_deriv` contains only the function-centre part (charges fixed). Used as the full
  derivative of V for a nucleus that carries basis functions, it misses the charge-position term.
- **What the library does.** `derivatives.hpp:34` and `:52-54`. Test: `nuclear_deriv` equals the finite difference with
  only the basis function moved (−0.2016558022 both). `nuclear_gradient` adds the charge-position part; charge k goes
  to atom `charge_atom[k]`, −1 drops it, empty/NULL: charge k → atom k (`bite.h:265-268`).
- **Do this.** For molecular gradients use `nuclear_gradient` (or `nuclear_deriv` + `nuclear_charge_deriv`). With
  external point charges pass −1 for them, and check that charge k really is atom k when you rely on the default. **Quick check.** Sum of the gradient over all atoms (with every charge assigned) is zero.

### S3. Nuclear-attraction sign
**Confirmed by run.** $V_{\mu\nu}=-\sum_C q_C\langle\mu|1/|r-R_C||\nu\rangle$ (`drivers.hpp:133`); pass $q_C=+Z_C$. Test: q = +1
gives $V_{00}=-1.5958$ for a normalised s (a = 1) at the charge; an empty list gives 0. A negative q is repulsive
(libcint `int1e_rinv` = `nuclear` with q = −1). No range separation, no finite nuclei. **Quick check:** $V_{\mu\mu}<0$
for nuclei; $\mathrm{Tr}(DV)<0$.

### S4. Multipoles
**Confirmed by run.** $\langle\mu|(x-O_x)^i(y-O_y)^j(z-O_z)^k|\nu\rangle$, no electron charge (`drivers.hpp:135`). Test: s at
x = +1.5, origin 0: +1.5. The electronic dipole moment is $-\sum D_{\mu\nu}M_{\mu\nu}$; the origin is in bohr and matters
for charged systems. Components are cartesian monomials also for spherical bases; `order 0` equals S exactly.
**Quick check:** for a neutral molecule the total dipole does not depend on the origin.

### S5. Range separation `omega`
**Confirmed by run.** `omega = 0`: 1/r; `> 0`: erf(ω r)/r (long range); `< 0`: erfc(|ω| r)/r (short range), as libcint
`PTR_RANGE_OMEGA` (`drivers.hpp:112`). It applies to the Coulomb classes, `build_jk` and the Coulomb-metric fit only;
overlap, kinetic, nuclear, multipole and three-centre overlap ignore it (`docs/conventions.md:129-131`). Test
(water, universal-jkfit, |ω| = 0.4): max |(P|Q)_erf + (P|Q)_erfc − (P|Q)| = 1.4e-14; $(P|Q)_{00}$: 0.0207 (erf) versus
0.239 (full). **Quick check:** erf + erfc = full for one block.

### S6. J, K and the density matrix
**Confirmed by run.**

Source: `include/bite/fock.hpp` lines 3–9
```cpp
//   J[d][mu][nu] = sum_{la si} (mu nu|la si) D[d][la][si]
//   K[d][mu][nu] = sum_{la si} (mu la|nu si) D[d][la][si]
// for d < ndens symmetric densities (row-major nbf x nbf, stored one after another). The operator is
// that of ExecOptions::omega (0: 1/r; > 0: erf(w r)/r, long-range; < 0: erfc(|w| r)/r, short-range),
// so range-separated exchange is build_jk(orb, D, nullptr, K, {.omega = w}). No integral is stored.
//
// NON-SYMMETRIC D: the routines use (D + D^T)/2 (J depends only on it anyway; for K this is a
```
- **What goes wrong.** K has no factor 1/2 and no sign; D is whatever you pass. With the total closed-shell density
  ($D=2C_\mathrm{occ}C_\mathrm{occ}^T$, so that $\mathrm{Tr}(DS)=N$, `docs/conventions.md:135`) the Fock matrix is
  $h+J-\tfrac12K$; with $D=C_\mathrm{occ}C_\mathrm{occ}^T$ it is $h+2J-K$. A non-symmetric D (e.g. a transition density) is
  symmetrised: test, K of a non-symmetric D differs from $\sum(\mu\lambda|\nu\sigma)D_{\lambda\sigma}$ by 0.218 and equals
  K of $(D+D^T)/2$ to 2.7e-15. The integrals are in chemists' notation: test, (0 5|1 6) = (5 0|1 6) = (1 6|0 5).
- **Do this.** Check your factor of 2 once against `coulomb_4c` for a tiny basis. For the K of a non-symmetric density (response or trial
  densities) set `ExecOptions::nonsymmetric_k = true`; the default symmetrises. **Quick check.** STO-3G water: J and K agree with `einsum("ijkl,kl")` / `einsum("ikjl,kl")` over `coulomb_4c` to
  1.8e-15 / 8.9e-16.

### S7. Gradient helpers and fit diagnostics
**From source** (`overlap_gradient`) and **Confirmed by run** (`charge_target`).
- `overlap_gradient(b, W)` returns $\sum W_{\mu\nu}\,\partial S_{\mu\nu}/\partial R$ and nothing else: the energy term is
  usually $-\mathrm{Tr}(W\,\partial S)$, so subtract it (`docs/conventions.md:248-249`; `examples/gradient` does `gV − gS`).
- The gradient helpers need the atom of every shell. `bite_basis_create` sets none: test, status 1, "shell 0 has no
  atom (Shell::atom < 0)". Pass `shell_atom` (`bite.h:269-271`).
- `FitResult::charge_target` is filled only with `conserve_charge` (`density_fitting.hpp:117`): test, 0.0 without it.
  Compute $\mathrm{Tr}(DS)$ yourself for the plain fit.

## 4. Units

### U1. Units
**Confirmed by run** (the effect) and **From source** (the rule). All lengths are bohr, exponents bohr⁻²: centres,
`Atom::position`, the `xyz` of `bite_basis_from_gaussian94`, point charges, multipole origins (`basis.hpp:7`,
`bite.h:12`, `basis_io.hpp:21`). The library never converts; ångström numbers are accepted silently (test: S of water
changes by up to 0.43). `bite::bohr_per_angstrom = 1.8897261246257702` (`basis_io.hpp:17`). **Quick check:** nuclear
repulsion energy, or $\mathrm{Tr}(DS)=N$ together with a known total energy.

## 5. Screening

Source: `include/bite/drivers.hpp` lines 78–81
```cpp
/// Rigorous mode therefore GUARANTEES
///     |screened - unscreened| < threshold   for every element
/// (up to the rounding of the bound itself, ~1e-16 relative). With the default threshold 1e-14 the
/// screened tensors are indistinguishable from the unscreened ones at the kernels' own accuracy.
```

### C1. Default screening
**Confirmed by run.**
- **What goes wrong.** Coulomb, three-centre, packed/pair-list, contracted drivers and `build_jk` screen by default
  (threshold 1e-14, absolute, in the natural unit of the integral). Skipped blocks are exact zeros. A comparison with
  an unscreened code at the 1e-15 level, or a finite-difference test with a tiny step, sees these differences.
  Test (two water molecules 12 Å apart, def2-SVP + universal-jkfit): `coulomb_3c` max |screened − unscreened| = 8.9e-16
  over 121 402 elements; `overlap_3c` 2.5e-17; `coulomb_4c` (STO-3G) 2.7e-21. One-electron drivers never screen.
- **What the library does.** `drivers.hpp:64-96`. The threshold is absolute: if your coefficients make integrals much
  larger or smaller than for normalised functions (`Raw`), its meaning changes with them.
- **Do this.** `Screening::off()` (C: `screening = BITE_SCREEN_OFF`) for reference values and finite differences.
  **Quick check.** Run one geometry with screening off and compare.

### C2. Derivative drivers are screened too
**Confirmed by run.** `coulomb_3c_deriv_orb/_aux`, `overlap_3c_deriv_orb/_aux` and `coulomb_4c_deriv` apply the
screening of `ExecOptions` (bound: rigorous, `derivatives.hpp:76-86`). Test (same system): max differences to
`Screening::off()` 3.6e-16 (`coulomb_3c_deriv_orb`), 6.1e-17 (`overlap_3c_deriv_orb`), 1.0e-20 (`coulomb_4c_deriv`,
STO-3G). `coulomb_3c_gradient` screens per contribution (bound × density × coefficients). The one-electron and
`coulomb_2c` derivative drivers and the other gradient helpers compute every block (`bite.h:263-264`).
Use `Screening::off()` when you need exact derivative tensors, for example in finite-difference tests.

### C3. `Estimate` mode and density-weighted screening
**From source.** `Mode::Estimate` adds a non-rigorous estimate for `coulomb_3c*`; documented limit 10 × threshold
(`drivers.hpp:83-93`). The contracted drivers and `build_jk` also skip blocks whose bound times the density or
coefficient maximum is below the threshold; each skipped block changes an element by at most
`nfunc · threshold · max(1, w)` (`density_fitting.hpp:21-28`, `fock.hpp:16-20`). Keep `Rigorous` for reference results.

## 6. C ABI

### A1. Options structs
**Confirmed by run.**
- **What goes wrong.** A zero-initialised `bite_exec_options` (C `= {0}`, `memset`, a fresh ctypes `Structure`) means
  `screening = 0 = BITE_SCREEN_OFF`, `threshold = 0`, `buffer_bytes = 0`: no error, screening silently off (test:
  `coulomb_3c` bit-identical to the unscreened tensor), `build_jk` limited to one accumulation buffer at a time
  (`drivers.hpp:114-117`). An uninitialised C struct can hold any threshold; any positive value is accepted
  without a check (`src/capi/capi_common.hpp:128-136`, **From source**).
- **What the library does.**

Source: `include/bite/bite.h` lines 26–31
```cpp
 *   - bite_exec_options. Every whole-tensor / derivative / contracted driver takes a trailing
 *     `const bite_exec_options* opts`; NULL means the defaults (all threads, omega = 0, rigorous
 *     screening, threshold 1e-14). Fill an options struct with bite_exec_options_init, then change
 *     fields. omega = 0 -> 1/r, > 0 -> erf(omega r)/r, < 0 -> erfc(|omega| r)/r (Coulomb classes only,
 *     ignored by the others). Results do not depend on nthreads (bit-identical). The shell-block engine
 *     functions have no options; they take a plain `omega` where they have one.
```
  Same for `bite_fit_options_init`. Nothing in the headers promises a stable struct layout between versions; a
  Fortran or ctypes mirror must match `bite.h` of the library you load (check `bite_version`).
- **Do this.** See the C example below. **Quick check.** Print the struct after `*_init`.

### A2. Error channel, sizes and types
**Confirmed by run** (status codes) and **From source** (types).
- Every function returns a status; check it. `bite_last_error()` is per thread and valid until the next bite call
  on that thread (`bite.h:104-106`). Read it *after* the failing call in a separate statement: in
  `printf("%d %s", f(), bite_last_error())` the evaluation order is unspecified (this happened while writing the
  example below and printed garbage).
- `out = NULL, nout = 0` is a size query: status 2, "output buffer too small: 576 doubles required, capacity is 0".
  Input lengths must match exactly: a wrong `nexponents` gives status 1, "exponents has the wrong length".
  Mixing cartesian and spherical bases gives status 1 (`bite.h:18-25`).
- Counts, sizes and indices are `int64_t`; `l`, `order`, per-shell `nprim`/`ncontr`, `Z`, flags are `int`
  (`bite.h:15-17`). From ctypes set `argtypes` or wrap values in `c_int64`; from Fortran use `c_int64_t`.
  Shell counts, `ndens` and `nvec` are `int64_t` too.

```c
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <bite/bite.h>

int main(void) {
  /* p shell (2 primitives) at the origin + s shell 1.4 bohr along z; file coefficients, BITE_NORM_UNIT */
  const int l[2] = {1, 0}, nprim[2] = {2, 1}, ncontr[2] = {1, 1};
  const double centers[6] = {0, 0, 0, 0, 0, 1.4};
  const double exps[3] = {3.0, 0.6, 0.5}, coefs[3] = {0.4, 0.7, 1.0};
  bite_basis* b = NULL;
  if (bite_basis_create(&b, 2, l, centers, nprim, ncontr, exps, 3, coefs, 3, /*spherical=*/1, BITE_NORM_UNIT)) {
    fprintf(stderr, "%s\n", bite_last_error());
    return 1;
  }
  int64_t n = 0;
  bite_basis_nbf(b, &n);
  /* size query: out = NULL, nout = 0 -> BITE_ERR_BUFFER_TOO_SMALL, nothing written */
  const int st = bite_overlap(b, NULL, 0, NULL);
  printf("size query status = %d (%s)\n", st, bite_last_error());

  bite_exec_options o;
  bite_exec_options_init(&o); /* never fill the struct field by field */
  o.screening = BITE_SCREEN_OFF; /* exact reference, e.g. for finite differences */
  double* S = malloc(sizeof(double) * (size_t)(n * n));
  if (bite_overlap(b, S, n * n, &o)) { fprintf(stderr, "%s\n", bite_last_error()); return 1; }
  double dmax = 0, amax = 0;
  for (int64_t i = 0; i < n; ++i)
    for (int64_t j = 0; j < n; ++j) {
      if (i == j) dmax = fmax(dmax, fabs(S[i * n + i] - 1.0));
      amax = fmax(amax, fabs(S[i * n + j] - S[j * n + i]));
    }
  /* spherical p order is (y, z, x): only index 1 (z) overlaps the s function on the z axis */
  printf("max|S_ii - 1| = %.1e, max|S - S^T| = %.1e, S[p_y,s] = %.3f, S[p_z,s] = %.6f, S[p_x,s] = %.3f\n", dmax, amax,
         S[0 * n + 3], S[1 * n + 3], S[2 * n + 3]);
  free(S);
  bite_basis_destroy(b);
  return 0;
}
```
Output: `size query status = 2 (output buffer too small: 16 doubles required, capacity is 0)` and
`max|S_ii - 1| = 3.3e-16, max|S - S^T| = 0.0e+00, S[p_y,s] = 0.000, S[p_z,s] = 0.492354, S[p_x,s] = 0.000`.

## 7. Density fitting

### D1. Charge conservation of the fit
**Confirmed by run.** The plain fit $c=M^{-1}\gamma$ minimises the metric norm of the error; it does not conserve the
electron count. Test (water/def2-SVP, universal-jkfit, model density with $\mathrm{Tr}(DS)=10$): fitted charge 10.003542;
with `conserve_charge` 10.000000 (to 4e-15).

Source: `include/bite/density_fitting.hpp` lines 90–92
```cpp
  /// Exact charge conservation: minimise the fit functional subject to sum_P c_P int chi_P = Tr(D S)
  /// (Lagrange multiplier; the number of electrons of the density, S = orbital overlap).
  bool conserve_charge = false;
```
**Quick check:** `FitResult::charge_fit` against your $\mathrm{Tr}(DS)$. Orbital and auxiliary bases are independent
objects with no notion of a molecule (**From source**): use the same geometry for both, nothing detects a mismatch.

### D2. Ill-conditioned metric
**Confirmed by run.** With `Solver::Auto` a failed Cholesky or a condition estimate above `max_condition` (1e12) switches
silently to an eigen-decomposition pseudo-inverse (`density_fitting.hpp:93-101`). Test: the jkfit basis duplicated on
atoms displaced by 1e-7 bohr: `method = EigenPseudoInverse`, condition inf, 113 eigenvectors dropped, note "metric not
positive definite: Cholesky failed at column 116 of 226". Normal water/jkfit: Cholesky, condition 5.5e7.
**Quick check:** read `info()` / `bite_fitter_info` once per auxiliary basis and log `method`, `condition`, `ndropped`.
With MKL the factorisation is not bit-identical across thread counts; $c$ agrees to ~1e-16 × condition
(`density_fitting.hpp:133-137`, **From source**). RI-J (`coulomb_matrix`) uses Coulomb three-index integrals whatever
the fit metric (`density_fitting.hpp:167-169`).

## 8. Numerical limits

### L1. Tight functions far from the origin
**Confirmed by run.** Absolute coordinates cost relative accuracy ~ $\varepsilon\,|R|\sqrt{a}$ (`docs/verification.md:149-156`).
Test: two d shells, a = 1e6, 5e-4 bohr apart: the same overlap matrix computed at x = 0 and at x = 1000 bohr differs by
1.3e-11; with a = 1 by 2.2e-14. **Do this:** place the molecule near the origin when it has very tight functions
(core-property basis sets, heavy elements). **Quick check:** translate the molecule and compare S.

### L2. Other numerical limits
**From source** (`docs/verification.md:137-156`, `basis.hpp:62`, `derivatives.hpp:60-61`). l ≤ 10, differentiated
shells l ≤ 9 (an exception, not silent).
- erfc with $\omega^2$ far above the exponents and high total l ("delta-like" regime): cancellation up to
  $(\omega^2/\rho)^{L/2}$; e.g. 1.4e-9 of the block scale for a 4c block with L = 10, ρ ≈ 0.16, ω = −5; no digit is
  guaranteed in extreme cases. Typical |ω| ≤ 1 with valence exponents is outside this regime.
- Elements far below their block's natural (Schwarz) scale have absolute, not relative, accuracy: nearly coincident
  centres, derivatives from translational invariance, near-linearly-dependent contractions (example in
  `docs/verification.md`: an (ss|f) derivative at 1e-6 bohr is 8 % off relative to itself, 3e-21 of the scale).
  Do not test such elements with a relative tolerance.

## 9. Reproducibility, threads, memory

### R1. Reproducibility
**Confirmed by run** (thread counts) and **From source** (builds). Driver results are bit-identical for every thread
count (test: `coulomb_3c` and `build_jk` with 1 and 7 threads). One exception: with MKL, everything behind the
`DensityFitter` factorisation (fit coefficients, `inverse_root`, `b_tensor_packed`, `b_tensor_pairs`,
`half_transform_pairs`) agrees between thread counts to rounding only (`properties.test_b_tensor` allows 1e-9
relative); compare `B B^T` or J/K, not `B` element by element. Identical results between different builds (compiler,
`BITE_ARCH`, SIMD width, OpenMP on/off, BLAS back-end) are not claimed (`docs/guide.md:370-378`). Regression tests
across machines or builds need a tolerance, not bit equality.

### R2. Threads and engines
**From source.**
- `Engine`/`DerivEngine` and `bite_engine` are not thread-safe: one per thread. The returned span is valid only until
  the next computing call on the same engine (`engine.hpp:8-13`); keeping it shows the *next* block's numbers.
- Drivers open their own OpenMP region; called inside your parallel region they run on one thread by default
  (`docs/guide.md:379-383`). One OpenMP runtime per process: do not mix `libiomp5md` with `libomp`/`vcomp`
  (`docs/guide.md:34`).
- Memory: per-thread workspaces (≤ 64 MiB each), a pair-data pool (≤ 256 MiB) and the `coulomb_4c` buffer (≤ 512 MiB)
  stay allocated between calls; `release_memory()` frees them (`drivers.hpp:186-192`). Dense sizes: `coulomb_4c` n⁴,
  `coulomb_4c_deriv` 3n⁴ doubles (n = 100: 0.8 / 2.4 GB). Use `build_jk` and the contracted drivers instead.

## 10. Basis input and comparisons

### B1. Gaussian94 reader
**Confirmed by run.**
Source: `include/bite/basis_io.hpp` lines 52–58
```cpp
/// scale^2). The letter L is decided by the primitive lines of its shell, not by the letter alone:
///   * "SP n" (what the Basis Set Exchange writes for an s+p shell) and "L n" whose primitive lines have
///     THREE columns (exponent, s coefficient, p coefficient: the original Gaussian meaning of L) both give an
///     s shell and a p shell sharing the exponents;
///   * "L n" with TWO columns is the single shell l = 8: the letters follow the Basis Set Exchange sequence
///     S P D F G H I K L M N (J is skipped), in which L = 8. The BSE writes s+p shells as "SP", never as L,
///     so the two readings cannot clash in a BSE file.
```
Test: shells `L` (3 columns), `L` (2 columns), `SP` gave l = [0, 1, 8, 0, 1]; a `J` shell is rejected (status 3,
"unknown shell type"). `K` is l = 7. A scale factor multiplies the exponents by scale² (`src/core/basis_io.cpp:158`).
File coefficients are taken as coefficients of normalised primitives (`basis_io.hpp:25`), so use `Unit`.
The bundled `data/basis` files are not installed with the library (`docs/guide.md:147-149`); point the reader at a
file you control and record its source.

### B2. Comparing with libcint
**From source** (`docs/libcint_accuracy_notes.md`, `docs/migrating_from_libcint.md:230-241`).
Differences that come from libcint, not bite: `int3c1e` loses digits with total l (≈1e-12 at L = 8–10, ≈1e-9 at
L = 14–18, up to 5e-4 for the worst (6,1,7) blocks); `int1e_ovlp/kin_cart` lose digits for la + lb > 8; libcint drops
primitive pairs by its cut-off (`PTR_EXPCUTOFF`, default 60; ignored by `int3c1e`), bite by its own bounds and the
screening above. Before you suspect either library, apply the full conversion: coefficients (N1, N5), p order (O1),
column-major → row-major (O4), sign of derivatives (S1), unique multipole components (O4).

## Self-tests worth adding to a calling code

| Test | Expected | Detects |
|---|---|---|
| `max |S_ii − 1|` (spherical, `Unit`) | < 1e-14 | N2, wrong mode |
| cartesian diagonal versus $(2i-1)!!(2j-1)!!(2k-1)!!/(2l-1)!!$ | < 1e-14 | N3 |
| one off-diagonal overlap of a contracted shell versus your old code | equal | N1 (not caught by the diagonal) |
| `max |S − Sᵀ|`, `|T − Tᵀ|`, `|V − Vᵀ|` | 0 exactly | reading the wrong layout |
| tight-s probe at (1, 2, 3) per shell type | patterns of O1/O2 | component order |
| mixed overlap p × s on the x axis | only the x row non-zero | p order, row/column major |
| `Tr(D S)` | electron count | density convention, units, normalisation |
| J, K of a tiny basis versus `coulomb_4c` contractions | ~1e-15 | factor 2 in J/K, notation |
| central finite difference (screening off) of S, V, one ERI | agrees to ~1e-8 | derivative sign, ip1 meaning |
| sum of a gradient over all atoms | ~1e-14 | missing charge or second-index terms |
| erf + erfc versus ω = 0 | ~1e-14 | `omega` sign |
| one geometry with `Screening::off()` | differences ≤ threshold | screening, options struct |
| `fitter_info`: method, condition, `ndropped` | Cholesky, moderate condition | silent pseudo-inverse |
| `charge_fit` versus `Tr(D S)` | equal with `conserve_charge` | D1 |
| translate the molecule | unchanged within the L1 estimate | units, L1 |
| nuclear repulsion and total energy of a reference molecule | known values | ångström/bohr, everything above |

## Python helper used by the examples

```python
import ctypes as C, os, numpy as np
B = r"D:\Claude_Integration\build\p-pitfalls"      # your directory with bite.dll and libiomp5md.dll (shared build)
os.add_dll_directory(B)
lib = C.CDLL(B + r"\bite.dll")
lib.bite_last_error.restype = C.c_char_p
i64, dp = C.c_int64, C.POINTER(C.c_double)

def check(st):
    if st != 0: raise RuntimeError(lib.bite_last_error().decode())

def P(a): return a.ctypes.data_as(dp)

def basis(shells, spherical=1, norm=0):  # shells: (l, centre, exponents, coefficients); norm 0 Unit, 1 Primitive, 2 Raw
    l = (C.c_int * len(shells))(*[s[0] for s in shells])
    cen = np.array([x for s in shells for x in s[1]], float)
    npr = (C.c_int * len(shells))(*[len(s[2]) for s in shells]); nco = (C.c_int * len(shells))(*[1] * len(shells))
    ex = np.array([e for s in shells for e in s[2]], float); co = np.array([c for s in shells for c in s[3]], float)
    h = C.c_void_p()
    check(lib.bite_basis_create(C.byref(h), i64(len(shells)), l, P(cen), npr, nco, P(ex), i64(ex.size),
                                  P(co), i64(co.size), C.c_int(spherical), C.c_int(norm)))
    return h

def overlap(b):
    n = i64(); check(lib.bite_basis_nbf(b, C.byref(n))); n = n.value
    S = np.zeros(n * n); check(lib.bite_overlap(b, P(S), i64(n * n), None)); return S.reshape(n, n)
```
