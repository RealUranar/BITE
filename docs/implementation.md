# bite – implementation notes

Speed-ups, screening and special techniques, explained with the formulas and the code that implements them.

This document describes the library at tag `speed-4`. It has two parts. Part 1 covers the integral
kernels: Boys function, McMurchie–Davidson recursions, shell-pair data, vectorised (SIMD) evaluation,
quadrature for one-electron integrals, derivative kernels. Part 2 covers what sits above the kernels:
the threaded drivers, Schwarz screening, task scheduling, memory handling, the J-engine for density
fitting, the J/K build and the derivative drivers. For how to call the library see `docs/guide.md`;
for mistakes to avoid when calling it see `docs/pitfalls.md`; for measured accuracy and speed see
`docs/verification.md` and `docs/benchmarks.md`.

## How to read this document

Every technique is described in the same order:

1. **Problem** – the cost or inaccuracy it removes.
2. **Mathematics** – the formulas the code evaluates, with every symbol defined.
3. **Code** – excerpts from the source, followed by an explanation of data layout and loop order.
4. **Error** – whether the technique is exact, exact up to rounding, or cuts off at a threshold, and
   what was measured.
5. **Effect** – the measured speed effect, where the benchmark files record one. Most milestones
   combined several techniques, so the share of a single technique is usually not known.

Code excerpts are verbatim. The line before each excerpt names the file and the line range at tag
`speed-4`; a line `// ...` marks omitted lines. The excerpts can be re-checked against the source at
any time (run from the project root):

```text
py -3 tools\report\check_excerpts.py docs\implementation.md
```

Section numbers restart in each part. "Section 7.4" inside part 2 means section 7.4 of part 2.

## What is approximate

Most techniques only reorder exact arithmetic. The places where a number is cut off or approximated
are listed here, because they decide how far a result can differ from an unscreened, straightforward
evaluation.

| What | Where it acts | Kind of error | Size | Control |
|---|---|---|---|---|
| Boys function $F_m(T)$ | every Coulomb-type integral | rounding level | at most 1.4e-15 relative | none needed |
| Short-range function $G_m(T,u)$ (erfc) | all erfc integrals | rounding level | at most 1.8e-14 relative to $G_m$ itself | none needed |
| Primitive-pair screening | shell-pair data, all classes that use it | threshold relative to the largest primitive pair of the same shell pair | threshold 1e-20; measured at most 4e-21 of the Schwarz scale of a block | internal constant `kPairThreshold`; not changed by `Screening::off()` |
| Primitive-triple threshold | three-centre overlap ⟨abc⟩ | relative threshold | 1e-20 | internal constant |
| Rigorous Schwarz screening | `coulomb_2c`, `coulomb_3c*`, `overlap_3c*`, `coulomb_4c` and the 3c/4c derivative drivers | absolute threshold per output element, with a proven bound | default 1e-14; every element differs from the unscreened one by less than the threshold | `Screening::threshold`, `Screening::off()` |
| Estimate mode | `coulomb_3c*` only, and only if requested | distance-dependent estimate, not a bound | measured at most 1 × threshold; the test allows 10 × threshold | off by default (`Screening::Mode::Estimate`) |
| Density-weighted screening | `contract_3c_*`, `DensityFitter`, `coulomb_matrix_ri`, `build_jk`, `coulomb_3c_gradient`, `ri_jk_gradient`, `coulomb_3c_hessian` (section 5.5), `coulomb_4c_hessian` (section 5.6); opt-in for a caller's `DerivEngine::coulomb` loop: `coulomb_3c_deriv_bounds` (section 5.4) | absolute threshold on integral bound × density weight | each skipped block changes a result element by at most (functions in the block) × threshold × max(1, density weight); for `build_jk` the factor is (functions)² (part 2, section 5) | same `Screening` options |
| Fast Boys variant in batched kernels | batched 1/r Coulomb kernels with total angular momentum of 6 or more | rounding level | within the Boys accuracy above; not bit-identical to the scalar route | none needed |
| Pseudo-inverse fallback | `DensityFitter`, when the Cholesky factorisation of the metric fails or its condition estimate exceeds `max_condition` (default 1e12) | discards small eigenvalues of the metric | method, condition and dropped vectors are reported in `FitInfo` | `Solver` option (part 2, section 9) |

Everything else in this document is exact up to floating-point rounding. Two numerical limitations
that are not caused by a speed-up are described in `docs/verification.md`: erfc integrals with
$\omega^2$ far above the exponents at high angular momentum, and elements far below the natural scale
of their block when a centre is obtained from translational invariance.

Results are bit-identical for any number of threads within one build. They are not bit-identical
between builds with a different compiler, `BITE_ARCH`, vector width or BLAS library.

## Contents

- **Part 1 – integral kernels**
  - 1. Basis data as the kernels see it
  - 2. Boys function $F_m(T)$
  - 3. Short-range (erfc) Boys-type function $G_m(T, u)$
  - 4. McMurchie–Davidson as implemented
  - 5. Shell-pair data (`pair_data.*`)
  - 6. Solid-harmonic Hermite kets for auxiliary shells
  - 7. Order of operations: early contraction
  - 8. SIMD
  - 9. Special paths
  - 10. One-electron integrals
  - 11. First-derivative kernels
  - 12. Workspaces and memory layout inside the kernels
- **Part 2 – drivers, screening and contracted routines**
  - 1. Driver structure
  - 2. Rigorous Schwarz screening
  - 3. Estimate mode for $(ab|P)$
  - 4. Screening in the derivative drivers
  - 5. Density-weighted screening
  - 6. Task scheduling and bit-identical results
  - 7. Memory handling
  - 8. J-engine for the density-contracted three-index drivers
  - 9. `DensityFitter` and `coulomb_matrix_ri`
  - 10. `build_jk`: integral-direct J and K
  - 11. Derivative drivers and gradient helpers
  - 12. Range separation in the drivers
  - 13. Compiler and build settings

## Part 1 – integral kernels

### 1. Basis data as the kernels see it

**Problem.** Every kernel needs the same meaning for a "coefficient". If normalisation were applied inside the kernels, each kernel would repeat it, and spherical and cartesian output would need different code paths. bite folds all normalisation into one stored coefficient when the basis is built. The kernels then integrate plain polynomials times Gaussians.

**Mathematics.** A cartesian primitive on centre $\mathbf A$ with exponent $a$ is

$$g_{ijk}(\mathbf r; a, \mathbf A) = x_A^i\, y_A^j\, z_A^k\, e^{-a r_A^2}, \qquad \mathbf r_A = \mathbf r - \mathbf A,\quad i+j+k = l .$$

A contracted function $\kappa$ of a shell is $\phi_\kappa = \sum_p d_{\kappa p}\, g(\mathbf r; a_p, \mathbf A)$ with the internal coefficient

$$d_{\kappa p} = c_{\kappa p}\, N(l, a_p)\, n_\kappa ,$$

where $c_{\kappa p}$ is the coefficient from the basis file. $N$ is the primitive normalisation: for spherical bases the radial factor $N_\mathrm{rad} = \sqrt{2 (2a)^{l+3/2} / \Gamma(l+3/2)}$, for cartesian bases $N_\mathrm{cart} = (2a/\pi)^{3/4} (4a)^{l/2} / \sqrt{(2l-1)!!}$ (the norm of $x^l e^{-ar^2}$). With `Normalization::Unit` the contraction factor is

$$n_\kappa = \Big[\sum_{p,q} c_{\kappa p} c_{\kappa q} \Big(\tfrac{2\sqrt{a_p a_q}}{a_p + a_q}\Big)^{l+3/2}\Big]^{-1/2},$$

the inverse norm of the contraction of normalised primitives. `Normalization::Raw` sets $N = n_\kappa = 1$.

Source: `src/core/basis.cpp` lines 77–99
```cpp
    // primitive normalisation
    std::vector<double> nprm(nprim, 1.0);
    if (norm != Normalization::Raw)
      for (std::size_t p = 0; p < nprim; ++p)
        nprm[p] = (angular == Angular::Spherical) ? detail::n_rad(sh.l, sh.exponents[p])
                                                  : detail::n_cart(sh.l, sh.exponents[p]);
// ...
      for (std::size_t p = 0; p < nprim; ++p) coefs_.push_back(d[p] * nprm[p] * nc);
```

The kernels receive a `ShellView` (centre, exponents, coefficients `coefs[k*nprim + p]`) and never see $c_{\kappa p}$ or a normalisation flag. Spherical functions are the real solid harmonics $S_{lm} = r^l Y_{lm}$ with orthonormal $Y_{lm}$, $m = -l..l$, written as $S_{lm} = \sum_c C^{(l)}_{mc}\, x^i y^j z^k$ (`math/cart2sph.hpp`, matrix $C^{(l)}$ of shape $(2l+1)\times\binom{l+2}{2}$, generated table for $l \le 10$). $C^{(l)}$ includes $\sqrt{1/4\pi}$ for $l=0$ and $\sqrt{3/4\pi}$ for $l=1$. Together with $N_\mathrm{rad}$ this gives normalised spherical functions.

**Shell layout.** An output block is row-major in argument order, last index fastest. One shell index has extent `ncontr * nang` (`nang` $=2l+1$ or $(l+1)(l+2)/2$), contraction index slowest, angular component fastest (`kernels.hpp`). Cartesian components are ordered lexicographically ($l=2$: xx, xy, xz, yy, yz, zz); $l=1$ spherical is ordered (y, z, x).

**Where cart→sph enters.** (1) Coulomb pair data: $C^{(l_a)}$, $C^{(l_b)}$ folded into the Hermite→function matrix $E$ (section 5). (2) Auxiliary shells: $C^{(l)}$ is the ket table of the solid-harmonic Hermite ket (section 6). (3) Gauss–Hermite one-electron kernels: $l \le 1$ folded into the prefactor, $l \ge 2$ transformed once per contracted block (section 10). (4) Nuclear attraction and the auxiliary-shell derivatives: contracted cartesian block, then `cart_to_sph` index by index (sparse rows). Only (3) for $l \ge 2$ and (4) are separate transformation steps.

**Error.** Exact up to rounding. The header of `cart2sph.hpp` states agreement with libcint's table to about 5e-16 relative.

### 2. Boys function $F_m(T)$

#### Scalar algorithm

**Problem.** Every Coulomb-type integral needs $F_m(T)$ for $m = 0..L$, where $L$ is the total angular momentum of the class. A per-order evaluation with `exp` and a recursion chain is slow and, depending on the direction, unstable. bite uses a table with a Taylor step for small and moderate $T$ and an asymptotic form plus upward recursion for large $T$.

**Mathematics.** $F_m(T) = \int_0^1 t^{2m} e^{-T t^2}\,dt$, with $dF_m/dT = -F_{m+1}$. Grid branch, $T < T_\mathrm{sw}$: the nearest grid point is $T_0 = i h$ with $h = 1/8$, $i = \lfloor T/h + 1/2 \rfloor$, and $d = T - T_0$, $|d| \le 1/16$ (computed exactly). Then

$$F_m(T) = \sum_{k=0}^{9} F_{m+k}(T_0)\, \frac{(-d)^k}{k!} .$$

Because $F_{m+1} \le F_m$, the truncation error is at most $(1/16)^{10}/10! < 3\times10^{-19}$ relative, and each term $k \ge 1$ is at most $1/16$ of the leading one. Every order is computed independently, with no recursion and no `exp`. The table holds $F_0..F_{49}(T_0)$ for 434 grid points. It is built once in double-double arithmetic: $F_{49}$ from the series $F_M(T_0) = e^{-T_0}\sum_k (2T_0)^k / [(2M+1)(2M+3)\cdots(2M+2k+1)]$ (positive terms), then the stable downward recursion $F_m = (2T_0 F_{m+1} + e^{-T_0})/(2m+1)$.

Large-$T$ branch, $T \ge T_\mathrm{sw}(m_\mathrm{max}) = \max(36,\ 1.25\, m_\mathrm{max} + 4)$:

$$F_0 = \sqrt{\pi/(4T)}\ \ (\mathrm{erf}\sqrt T = 1 \text{ to } <0.1\text{ ulp for } T \ge 36), \qquad F_{m+1} = \frac{(2m+1)F_m - e^{-T}}{2T} .$$

The switch point depends on $m_\mathrm{max}$, the highest order of the call, so all orders of one call use the same branch. According to the `boys.cpp` comment, the error amplification of the upward recursion is $\prod_k [1 - e^{-T}/((2k+1)F_k)]^{-1} \le 1.05$ for $T \ge 1.15\, m_\mathrm{max} + 6$ (measured against a 60-digit reference).

Source: `src/math/boys.cpp` lines 144–169
```cpp
  if (T < kSwitch.t[mmax] && T >= 0.0) {  // T < 0 (invalid input): the branch below, NaN (no negative row)
    const int i = static_cast<int>(T * kInvH + 0.5);
    const double md = i * kH - T;  // -d, exact (Sterbenz / T0 = 0)
    // p_k = (-d)^k / k!
    const double p1 = md;
// ...
    const double* r = tab.v[i];
    for (int m = 0; m <= mmax; ++m) {
      double a = p9 * r[m + 9];  // smallest terms first
      a = fmadd(p8, r[m + 8], a);
      a = fmadd(p7, r[m + 7], a);
      a = fmadd(p6, r[m + 6], a);
      a = fmadd(p5, r[m + 5], a);
      a = fmadd(p4, r[m + 4], a);
      a = fmadd(p3, r[m + 3], a);
      a = fmadd(p2, r[m + 2], a);
      a = fmadd(p1, r[m + 1], a);
      F[m * stride] = r[m] + a;
    }
```

The powers $p_k = (-d)^k/k!$ are formed once per argument. The loop over $m$ reads one table row `r` and adds the small terms first, so the result is the correctly rounded table entry plus a small correction. `fmadd` is a fused multiply–add (FMA, one rounding) where the hardware has it.

Source: `src/math/boys.cpp` lines 172–186
```cpp
  double f = std::sqrt(kPiOver4 / T);
  F[0] = f;
// ...
  const double e = T > 700.0 ? (T > 745.13321910194110842 ? 0.0 : 2.2250738585072014e-308) : std::exp(-T);
  const double rhi = 0.5 / T;                       // 1/(2T) rounded
  const double rlo = std::fma(-rhi, T, 0.5) / T;    // its residual: 1/(2T) = rhi + rlo
  for (int m = 0; m < mmax; ++m) {
    const double x = fmadd(2.0 * m + 1.0, f, -e);
    f = fmadd(x, rhi, x * rlo);
    F[(m + 1) * stride] = f;
  }
```

The division by $2T$ uses a double-double reciprocal $1/(2T) = r_\mathrm{hi} + r_\mathrm{lo}$. For $T > 700$, $e^{-T}$ is replaced by `DBL_MIN` (or 0 beyond $1075 \ln 2$). Only whether $e^{-T}$ is non-zero matters there (it can decide the rounding of exact ties), and the stand-in keeps the result independent of how a C runtime treats subnormal results.

**Error.** `boys.hpp` states about 1 ulp (unit in the last place) relative on the grid branch and a few ulp on the large-$T$ branch, for $m \le m_\mathrm{max} \le 40$ and every finite $T \ge 0$ (`tests/unit/test_boys.cpp`, 60-digit reference). $F_m(0) = 1/(2m+1)$ is correctly rounded.

#### SIMD batch over arguments (`boys_simd.*`)

**Problem.** The kernels need $F_m$ for many arguments at once (one per primitive pair or quartet). The two branches would need a branch per argument, which defeats SIMD (single instruction, multiple data) execution when small and large $T$ are mixed in one vector.

**Mathematics.** The same two branches. In addition, the default variant `boys_batch_simd` uses Taylor steps only at "anchor" orders $m = m_\mathrm{max}$ and the multiples of 8 below it, and fills the orders in between by the downward recursion $F_m = (2T F_{m+1} + e^{-T})/(2m+1)$. Between anchors there are at most 7 steps, so errors cannot accumulate. For $m_\mathrm{max} < 6$ it uses Taylor at every order. The variant `boys_batch_simd_exact` uses Taylor at every order in the scalar operation sequence and is bit-identical to `boys()` on the grid branch.

Source: `src/math/boys_simd.cpp` lines 318–334
```cpp
  if (all_grid) {
    grid_vec<Fast, NV>(tab, mmin, mmax, T, F, ldf);
  } else if (!any_grid) {
    asym_vec<Fast, false, NV>(mmin, mmax, T, F, ldf, g);
  } else {
    // Large-T branch first (its long dependency chains then overlap with the independent grid
    // work), the grid results are blended in.
    vd Tg[NV], Ta[NV];
    vmask a[NV];
    for (int j = 0; j < NV; ++j) {
      Tg[j] = simd::select(g[j], T[j], set1(0.0));  // harmless stand-ins for the other branch
      Ta[j] = simd::select(g[j], set1(tsw), T[j]);
      a[j] = simd::mask_not(g[j]);
    }
    asym_vec<Fast, false, NV>(mmin, mmax, Ta, F, ldf, nullptr);
    grid_vec<Fast, NV, true>(tab, mmin, mmax, Tg, F, ldf, a);
  }
```

The batch is processed in groups of 4 vectors (`kGroup`; independent dependency chains are interleaved). A group whose lanes are all on one side of $T_\mathrm{sw}$ evaluates only that branch. A mixed group evaluates both on all lanes: grid lanes get $T_\mathrm{sw}$ as a stand-in for the large-$T$ pass, large-$T$ lanes get $T = 0$ for the grid pass, and the grid pass keeps (blends) the stored large-$T$ values in the lanes where `a[j]` is set. There is no per-lane branch. Table rows are read with two-column 16-byte loads and an in-register transpose (`simd::load2_transpose`), not a gather instruction. For $m_\mathrm{max} + 10 \le 16$ a copy of the first 16 columns with 64-byte aligned rows is used. The anchor variant (`grid_anchors`) needs $e^{-T}$; it and the large-$T$ branch use a vector `exp_neg` (Cody–Waite reduction, degree-13 polynomial) with the same stand-in for $T > 700$. When every lane of a large-$T$ vector has $T > 100$ and $m_\mathrm{max} \le 12$, `exp_neg_far` returns that stand-in without the polynomial: $e^{-T}$ then lies more than $10^9$ times below the distance of every recursion product $(2m+1) F_m$ to the nearest rounding boundary, so the bits are those of `exp_neg` (proof at the code; W52 Q24).

**Layout and padding.** Input `T[0..n)` has no alignment requirement. The output is structure of arrays (SoA), `F[m*ldf + i]`; the 4-argument form uses `ldf` = $n$ rounded up to a multiple of 8 (one 64-byte line). A final partial vector is padded with $T = 0$ internally and only its valid lanes are copied out (lines 348–357). No heap allocation.

**Error.** `boys_simd.hpp` states a maximum relative error of 1.43e-15 for both variants against a 30-digit reference ($T \in [0, 10^4]$ shuffled so that every vector mixes branches, every $m \le m_\mathrm{max} \le 40$). The exact variant was bit-identical to `boys()` in all tested cases. Above $T_\mathrm{sw}$ a 1-ulp difference of the vector `exp` from `std::exp` could change one rounding of the recursion.

### 3. Short-range (erfc) Boys-type function $G_m(T, u)$

#### Why a separate function (defect D6)

**Problem.** For the attenuated operator $\mathrm{erfc}(\omega r)/r$, the library (like libcint) used to form every Hermite integral as "$1/r$ minus erf". That subtraction leaves an absolute error of about $10^{-16}$ of the $1/r$ integral. `verification.md` (D6) records up to 3e-7 of the block's own Schwarz scale for $\omega^2 \gg \alpha$, and no relative accuracy where erfc is exponentially small (exact $10^{-300}$, computed $10^{-266}$). bite now evaluates the erfc seeds directly.

**Mathematics.** Write $\alpha$ for the reduced exponent of the class ($\alpha = pq/(p+q)$), $R$ for the centre distance, $T = \alpha R^2$. With $1/r = (2/\sqrt\pi)\int_0^\infty e^{-s^2 r^2}ds$ and the substitution $\tau^2 = s^2/(\alpha + s^2)$, the erf operator gives the attenuated seeds (standard result, `md/hermite.hpp`)

$$s^{\mathrm{erf}}_n = \theta\,(-2\alpha')^n F_n(\alpha' R^2), \qquad \theta^2 = u = \frac{\omega^2}{\alpha + \omega^2},\quad \alpha' = \alpha u .$$

Since $\theta(-2\alpha')^n = (-2\alpha)^n u^{n+1/2}$ and $\alpha' R^2 = uT$, the erfc seeds are

$$s^{\mathrm{erfc}}_n = (-2\alpha)^n F_n(T) - s^{\mathrm{erf}}_n = (-2\alpha)^n G_n(T, u), \qquad G_n(T,u) = F_n(T) - u^{n+1/2}F_n(uT) = \int_{\sqrt u}^{1} t^{2n} e^{-T t^2}\,dt .$$

The last form has a positive integrand. The code passes $w = 1 - u = \alpha/(\alpha + \omega^2)$ separately, so neither $u$ nor $w$ is formed by cancellation. The erf case ($\omega > 0$) uses $s^{\mathrm{erf}}_n$ with the ordinary Boys function; it has no cancellation.

Source: `src/md/hermite.cpp` lines 91–106
```cpp
  const double w2 = omega * omega;
  const double theta2 = w2 / (alpha + w2);
  const double theta = std::sqrt(theta2);
  const double alpha_s = alpha * theta2;
  if (omega > 0.0) {
    add(alpha_s, theta, true);
  } else {  // erfc: direct short-range Boys function (no 1/r - erf cancellation)
    const double wc = alpha / (alpha + w2);
    math::boys_erfc(L, alpha * R2, theta2, wc, F);
    double f = 1.0;
    const double m2a = -2.0 * alpha;
    for (int n = 0; n <= L; ++n) {
      seeds[n] = f * F[n];
      f *= m2a;
    }
  }
```

#### Three evaluation forms and the choice between them

**Mathematics.** For each argument and each order $m$ the code has up to three candidates (`boys_erfc.hpp`):

- **(A) Boys difference** $F_m(T) - u^{m+1/2}F_m(uT)$. Its error amplification is $(1+r)/(1-r)$ with $r = u^{m+1/2}F_m(uT)/F_m(T)$, the mass fraction of $[0,\sqrt u]$ (decreasing in $m$).
- **(B) Tails**, only for $T \ge 1$: $\Psi_m(a) = \int_a^\infty t^{2m}e^{-Tt^2}dt = e^{-a^2T}\psi_m(a)$ with
  $$\psi_0(a) = \frac{\sqrt\pi}{2\sqrt T}\,\mathrm{erfcx}(a\sqrt T), \qquad \psi_{m+1}(a) = \frac{(2m+1)\psi_m(a) + a^{2m+1}}{2T}$$
  (positive terms), and $G_m = e^{-uT}\big(\psi_m(\sqrt u) - e^{-wT}\psi_m(1)\big)$. Its amplification is $(1+f)/(1-f)$ with $f = e^{-wT}\psi_m(1)/\psi_m(\sqrt u)$, the mass fraction of $[1,\infty)$ within $[\sqrt u, \infty)$ (increasing in $m$). $\mathrm{erfcx}(x) = e^{x^2}\mathrm{erfc}(x)$ comes from a 13-term Taylor table (step 1/8, $x < 12$) or a depth-10 continued fraction.
- **(C) Quadrature**: 8-point Gauss–Legendre on $[\sqrt u, 1]$ with the factor $e^{-uT}$ taken out exactly: $G_m = e^{-uT}\int_{\sqrt u}^1 t^{2m} e^{-T\,d\,(t + \sqrt u)}dt$, $d = t - \sqrt u$, interval length $1-\sqrt u = w/(1+\sqrt u)$.

A difference is accepted if its fraction is below $7/9$ (`kFracMax`, amplification below 8). Among accepted candidates the smaller fraction wins; ties go to (B). If neither is accepted, (C) is used. The header argues that then both outer intervals hold at least 3.5 times the mass of $[\sqrt u, 1]$, which bounds the log-variation of the log-concave integrand by about 0.25, where 8 nodes are exact to rounding. (C) is used directly, without trying (A) and (B), when $w\,(T + m_\mathrm{max} + 1) < 0.2$ (`kDirectQuadrature`). $e^{-uT}$ is computed from the exact product $uT = p + \ell$ (FMA split) as $e^{-p}(1-\ell)$.

Source: `src/math/boys_erfc.cpp` lines 87–103
```cpp
  const vd pre = set1(kSqrtPiOver2) / rt;
  vd psi = pre * erfcx(s * rt);
  vd phi = pre * erfcx(rt);
  const vd h = set1(0.5) / Ts;
  const vd etau = exp_neg(Ts * w);
  vd sp = s;
  for (int m = 0; m <= mmax; ++m) {
    const vd q = etau * phi;
    const vd f = q / psi;
    simd::store(G + m * ld, eu * (psi - q));
    // invalid lanes and NaN -> 2 (never accepted)
    simd::store(fr + m * ld, simd::select(tail_ok & simd::lt(f, set1(2.0)), f, set1(2.0)));
    const vd c = set1(2.0 * m + 1.0);
    psi = (c * psi + sp) * h;
    phi = (c * phi + set1(1.0)) * h;
    sp = sp * u;
  }
```

`psi` is $\psi_m(\sqrt u)$, `phi` is $\psi_m(1)$, `sp` is $(\sqrt u)^{2m+1}$. The candidate value and its fraction `fr` are stored per order. The quadrature (C) (`quadrature_vector`) evaluates the node values $e^{-T d (t+\sqrt u)}$ once and multiplies by $t^2$ for each higher order.

Source: `src/math/boys_erfc.cpp` lines 184–197
```cpp
      for (int i = 0; i < na; ++i) {  // (A), per lane: the smaller accepted fraction wins (ties: B)
        const int l = idx[i];
        const double ul = Fixed ? u0 : ua[l];
        double p = std::sqrt(ul);
        for (int m = 0; m <= mmax; ++m) {
          const double f1 = F[static_cast<std::size_t>(m) * ldf + static_cast<std::size_t>(i)];
          const double t2 = p * F[static_cast<std::size_t>(m) * ldf + static_cast<std::size_t>(nap + i)];
          const double ra = t2 / f1;
          if (ra < kFracMax && ra < fr[m * ld + l]) {
            Gl[m * ld + l] = f1 - t2;
            fr[m * ld + l] = ra;
          }
          p = p * ul;
        }
```

**Order of work.** Arguments are processed in chunks of 16 lanes. (B) runs first on whole vectors (two erfcx, two exp, no Boys function). Only lanes where (B) is not accepted at every order go to (A); their $F_m(T)$ and $F_m(uT)$ come from one compacted `boys_batch_simd_exact` call. (C) runs for vectors that still have an order without an accepted candidate. Every choice depends only on the lane's own values, so a lane gives the same bits in any batch. The kernels call the batched form through `erfc_seeds_all` (`integrals/erfc_seeds.hpp`) for all primitive pairs of a shell pair and a shell at once.

**Error.** `boys_erfc.hpp` and `verification.md`: at most 1.8e-14 relative to $G_m$ itself (test bound 3e-14) against a ≥40-digit reference over 1618 points, $m \le 40$, $T \in [0, 10^9]$, $u \in [10^{-300}, 1-2^{-52}]$. On the same scan "1/r minus erf" has unbounded relative error. Integral blocks: erfc rows of the `verification.md` table, e.g. 6e-14 / 4e-14 / 4e-14 (2c/3c/4c, $L \le 4$, $\omega \le -5$) relative to the block's own Schwarz scale. **Known limitation** (`verification.md`): in the "delta-like" regime ($\omega^2$ much larger than the exponents, high $L$) the seeds are nearly independent of $n$ and the MD contraction itself cancels by up to $(\omega^2/\rho)^{L/2}$; this amplifies the 1e-14 seed rounding, in the library and in the oracle alike.

**Effect.** `history/status-log.md`: erfc costs 1.3–1.6 times the erf time.

### 4. McMurchie–Davidson as implemented

#### Hermite expansion coefficients $E$

**Problem.** A product of two cartesian Gaussians must be written in Hermite Gaussians about the product centre. Only then do the Coulomb integrals reduce to derivatives of one Boys-type function.

**Mathematics.** Standard MD (Helgaker, Jørgensen, Olsen, ch. 9). For exponents $a, b$: $p = a+b$, $\mu = ab/p$, $X_{AB} = A_x - B_x$, $X_{PA} = -(b/p)X_{AB}$, $X_{PB} = (a/p)X_{AB}$. Hermite Gaussians are $\Lambda_t(x; p, P) = (\partial/\partial P_x)^t e^{-p x_P^2}$, and

$$x_A^i e^{-a x_A^2}\, x_B^j e^{-b x_B^2} = \sum_{t=0}^{i+j} E_t^{ij}\,\Lambda_t(x; p, P),$$
$$E_t^{i+1,j} = \tfrac{1}{2p}E_{t-1}^{ij} + X_{PA}E_t^{ij} + (t+1)E_{t+1}^{ij}, \qquad E_t^{i,j+1} = \tfrac{1}{2p}E_{t-1}^{ij} + X_{PB}E_t^{ij} + (t+1)E_{t+1}^{ij},$$

with $E_0^{00} = e^{-\mu X_{AB}^2}$: the Gaussian-product prefactor is inside $E$. One-centre expansion (auxiliary shells): $b = 0$, $P = A$, $E_0^{00} = 1$. The code variant: $X_{PA}$ and $X_{PB}$ are always formed from the centre difference $X_{AB}$, never as $(aA_x + bB_x)/p - A_x$ (section 5, D1).

Source: `src/md/hermite.cpp` lines 43–54
```cpp
  at(0, 0)[0] = std::exp(-mu * XAB * XAB);
  // raise i with j = 0
  for (int i = 0; i < la; ++i) {
    const double* s = at(i, 0);
    double* d = at(i + 1, 0);
    for (int t = 0; t <= i + 1; ++t) {
      double v = XPA * s[t];  // s[i+1] == 0
      if (t > 0) v += oo2p * s[t - 1];
      if (t + 1 <= i) v += (t + 1) * s[t + 1];
      d[t] = v;
    }
  }
```

`XPA = -(b/p)*XAB` and `oo2p = 0.5/p` are set just above (lines 36–40). $i$ is raised first with $j = 0$, then $j$ for every $i$. The 1-D table layout is `E[((i*(lb+1) + j)*(la+lb+1) + t)]`, zeros included. The pair-data builder uses `hermite_e_1d_from` (precomputed $1/(2p)$, $X_{PA}$, $X_{PB}$, $E_0^{00}$), with fully unrolled instantiations for $l_a, l_b < 4$ that perform the same operations (bit-identical tables).

#### Hermite Coulomb integrals $R$

**Mathematics.** Standard: for $\alpha > 0$ and $\mathbf R_{PC} = \mathbf P - \mathbf C$, $R_{tuv} = \partial_{P_x}^t\partial_{P_y}^u\partial_{P_z}^v F_0(\alpha|\mathbf R_{PC}|^2)$, built from auxiliaries

$$R^n_{000} = s_n, \qquad R^n_{t+1,u,v} = t\,R^{n+1}_{t-1,u,v} + X_{PC}\,R^{n+1}_{tuv}\ \ (\text{likewise } u \text{ with } Y_{PC},\ v \text{ with } Z_{PC}), \qquad R_{tuv} = R^0_{tuv},$$

with seeds $s_n = (-2\alpha)^n F_n(\alpha R_{PC}^2)$ for $1/r$, and the erf/erfc seeds of section 3. The recursion coefficients do not depend on $\alpha$, so the recursion is linear in the seeds. The code variant is stage-wise: stage $m$ (from $L$ down to 0) holds $R^m_{tuv}$ for all $t+u+v \le L-m$ and is computed from stage $m+1$ in two ping-pong buffers, arranged so that stage 0 lands in the output. Each entry uses the first non-zero index ($t$, else $u$, else $v$).

Source: `src/md/hermite_box.cpp` lines 57–67
```cpp
  // t >= 2
  for (int t = 2; t <= Lm; ++t) {
    const double c = t - 1;
    for (int u = 0; u <= Lm - t; ++u) {
      double* d = dst + box_off(Lm, t, u);
      const double* s1 = src + box_off(Lm - 1, t - 1, u);
      const double* s2 = src + box_off(Lm - 1, t - 2, u);
      const int n = Lm - t - u + 1;
      for (int v = 0; v < n; ++v) d[v] = fmadd(X, s1[v], c * s2[v]);
    }
  }
```

The kernels use the "box" layout (`md/hermite_box.hpp`): index `box_off(L,t,u) + v` with $v$ contiguous. Every $(t,u)$ line is a contiguous run, so the recursion and the later index shifts $h + h'$ are unit-stride loops. `hermite_r_box` dispatches $L \le 16$ to fully unrolled instantiations. The batched SIMD routines (section 8) use the tetrahedral `herm_index` order instead.

#### Where bra and ket meet

For a bra pair $(p, \mathbf P)$ and ket pair $(q, \mathbf Q)$, $\alpha = pq/(p+q)$, the standard MD formula is

$$(ab|cd) = \frac{2\pi^{5/2}}{pq\sqrt{p+q}}\sum_{h}E^{ab}_{h}\sum_{h'}(-1)^{|h'|}E^{cd}_{h'}\,R_{h+h'}(\alpha, \mathbf P - \mathbf Q),$$

$h = (t,u,v)$, $h+h'$ componentwise, $|h'| = t'+u'+v'$. The sign comes from $\partial/\partial Q = -\partial/\partial P$. Bra and ket meet only through the index sum $h + h'$ of one $R$ table per primitive quartet. All other work is per side.

**Error.** Exact recursions; rounding only. Coordinate conditioning is inherent (`verification.md`: relative error about $\varepsilon\,|R|\sqrt\alpha$ for tight functions far from the origin).

### 5. Shell-pair data (`pair_data.*`)

#### Structure

**Problem.** In $(ab|c)$ and $(ab|cd)$ the bra pair is combined with many partners. Everything that depends only on $(a, b)$ (primitive-pair geometry, Hermite expansion, contraction, cart→sph) should be computed once per pair. `ShellPairData` holds this.

**Mathematics.** For each stored primitive pair $k$, the Hermite→function matrix

$$\rho_\mathrm{row}(\mathbf r) = \sum_k\sum_h E[k][h][\mathrm{row}]\,\Lambda_h(\mathbf r; p_k, \mathbf P_k), \qquad \mathrm{row} = ((\kappa_a n_{fa} + f_a)\,n_{cb} + \kappa_b)\,n_{fb} + f_b,$$

is the product density of output functions $\phi_{\kappa_a f_a}\phi_{\kappa_b f_b}$. Both shells' coefficients and both cart→sph matrices are folded in:
$E[k][h][f_a f_b] = d_{\kappa_a p}\, d_{\kappa_b q}\sum_{c_a,c_b} C^{(l_a)}_{f_a c_a} C^{(l_b)}_{f_b c_b}\, E^{x}_{t}E^{y}_{u}E^{z}_{v}$.
The layout is `E[(k*nherm + h)*nrows_pad + row]` with `h` the box index and `nrows_pad` a multiple of 4 (zero rows). The primitive arrays ($p$, $1/(2p)$, $\mathbf P$, $K_{ab}$, bound, primitive indices) are SoA. For general contractions the builder also keeps the coefficient-free blocks `Eu` and the coefficient products `wc`, because $E$ factorises per primitive pair; the 4c kernel uses them for large classes.

The block of one primitive pair is built by `build_block` from a cached per-class recipe (`BlockPlan`, one per (Angular, $l_a$, $l_b$)): a list of products $E^x E^y E^z$ ("points"), grouped by cartesian component pair $(c_a, c_b)$, and the scatter updates `block[udst] += ucoef * val[up]` with the non-zero cart→sph coefficient products. For $l_a, l_b \le 2$ the same recipe is generated at compile time (`fixed::Recipe`, `pair_data.cpp` lines 122–281) and runs as straight-line code with constant offsets; `block_plan` checks once per class that it equals the run-time recipe. Larger classes run the recipe group by group, with the rows and weights of a group in registers and one packed index word per point (lines 418–477). Every block entry receives at most one contribution per group, in group order, so all forms give the same bits as the flat update list (AKL007 2026-12-11: single-use (dd\|f) K=1 0.825 of the flat build, see `benchmarks.md`).

#### P−A, P−B from centre differences (defect D1)

**Problem.** `verification.md` D1: with coincident centres and erf with small $\omega$, elements that vanish by parity reached 3e-5 of the Schwarz scale. The cause was $P$ formed as $(aA + bB)/p - A$: offsets of order ulp$(|A|)$ fed odd Hermite terms, and for erf$(0.001r)$ the block scale is about $\omega^2$ below the term size.

**Mathematics.** $P - A = -(b/p)(A-B)$ and $P - B = (a/p)(A-B)$ exactly zero when $A = B$. $P$ itself is taken from the centre of the tighter primitive, $P = A + (P-A)$ if $a \ge b$, else $B + (P-B)$, so $P = A$ exactly when $A = B$. The same rule is used in the single-pair (`coulomb_3c_sv1`) and $(ss|s)$ paths of `coulomb_2c3c.cpp` and in `nuclear_batch.cpp`.

Source: `src/integrals/pair_data.cpp` lines 687–722
```cpp
      for (int x = 0; x < 3; ++x) {
        // P - A, P - B from the centre difference (exact zeros for coincident centres; the absolute form
        // (a A + b B)/p - A leaves ulp(|A|) offsets that odd Hermite terms amplify, e.g. for erf with small
        // omega), and P from the centre of the tighter primitive (P = A exactly when A = B)
        const double PA = -(eb * ip) * AB[x], PB = (ea * ip) * AB[x];
        P[x] = ea >= eb ? d.A[x] + PA : d.B[x] + PB;
        // the full Gaussian-product factor K goes into the x table
        e1d(oo2p, PA, PB, x == 0 ? K : 1.0, e + sz(x) * e1);
      }
      const double s = std::sqrt(2.0 * pp);
      const double pq = kPi * ip;
      double bd = wmax * pq * std::sqrt(pq);
      if (la + lb > 0 && ncand > 1)
        bd *= pair_size(la, lb, e, e1, s);
      else
        bd *= K;
      if (!(bd > 0.0)) continue;
// ...
  // screening + compaction (keeps the original order)
  const double cut = threshold * bmax;
  int m = 0;
  for (int k = 0; k < n; ++k) {
    if (bound[k] < cut) continue;
```

#### Primitive-pair screening

**Problem.** Contracted shells contain many primitive pairs whose product density is negligible (large $\mu|AB|^2$, or tiny coefficients). They cost a full $R$ evaluation per partner. Before this screening the contracted water/cc-pVTZ $(ab|cd)$ case was 47 times slower than libcint (`history/status-log.md`).

**Mathematics.** Primitives with zero coefficient in every contraction are dropped, and so are pairs with an underflowing $K_{ab} = e^{-\mu|AB|^2}$ (exact zeros). Pair $k$ is then dropped if $B_k < \tau \max_{k'} B_{k'}$ with

$$B_k = w_k \Big(\frac{\pi}{p_k}\Big)^{3/2}\max_{(c_a, c_b)}\prod_{d=x,y,z}\ \sum_t |E_t^{i_d j_d}|\,(2p_k)^{t/2}, \qquad w_k = \max_{\kappa_a,\kappa_b}|d_{\kappa_a}d_{\kappa_b}| ,$$

a charge-like size of the pair density in which each Hermite component is weighted by the growth of its potential derivatives. The maximum runs over actual component pairs $(c_a, c_b)$, not over each direction separately (the header explains that the separate maximum inflated the bound of tight high-$l$ primitives and made the relative cut unsafe). For an $s$–$s$ pair or a single candidate, $B_k = w_k K_{ab}(\pi/p_k)^{3/2}$. $\tau$ = `kPairThreshold` = 1e-20 (`pair_data.hpp` line 98); $\tau = 0$ disables the test.

Source: `src/integrals/pair_data.cpp` lines 487–502
```cpp
  for (int d = 0; d < 3; ++d)
    for (int i = 0; i <= la; ++i)
      for (int j = 0; j <= lb; ++j) {
        const double* e = E + sz(d) * e1 + md::e_index(la, lb, i, j, 0);
        double acc = 0.0, f = 1.0;
        for (int t = 0; t <= i + j; ++t, f *= s) acc += std::abs(e[t]) * f;
        S[d][i * (lb + 1) + j] = acc;
      }
// ...
          best = std::max(best, S[0][ia * (lb + 1) + ib] * S[1][ja * (lb + 1) + jb] * S[2][ka * (lb + 1) + kb]);
```

**Error.** Thresholded, relative to the largest pair of the same shell pair. The `pair_data.hpp` header records a measurement on adversarial shells (exponents 1e-2..1e6, separations up to 15 bohr, $l \le 4$, erf and erfc; `tests/unit/test_pair_data.cpp`): screening error at most 4e-21 of the Cauchy–Schwarz scale of every block; far-field remainders 1e7..1e10 below their Schwarz scale change by up to 6e-14 of their own maximum.

**Effect.** Water/cc-pVTZ $(ab|cd)$: ratio to libcint 47.35 (prototype) → 0.63 (`speed-2`) → 0.43 (final), `benchmarks.md`. The `speed-2` step combined pair data with screening, solid-harmonic kets, early contraction and the batched SIMD Boys/R (`history/status-log.md`); the share of each is not measured.

**Memory.** All arrays come from the caller's `Workspace` (section 12). Candidate arrays are allocated for all $n_a n_b$ pairs and compacted in place after screening (`memmove` of the raw 1-D tables `E1`), keeping the original order. `ShellPairData` is a trivially copyable view and stays valid until the workspace is released to a mark taken before the build. One-centre data (`make_one_centre_data`) skip $E$ and `E1` unless requested; the 2c/3c kernels need only the primitive arrays and the ket weights of section 6.

### 6. Solid-harmonic Hermite kets for auxiliary shells

**Problem.** In $(ab|P)$ and $(P|Q)$ an auxiliary shell enters as a one-centre function. Expanding it with general $E$ coefficients, per primitive, and transforming to spherical form afterwards wastes work: the expansion of a solid harmonic in Hermite Gaussians is exponent-independent up to a scalar.

**Mathematics.** Hermite Gaussians are derivatives with respect to the centre: $\Lambda_{tuv}(\mathbf r; a, \mathbf A) = \partial_{A_x}^t\partial_{A_y}^u\partial_{A_z}^v e^{-a r_A^2}$. Hobson's theorem gives $S_{lm}(\nabla_A)\,e^{-a r_A^2} = (2a)^l S_{lm}(\mathbf r_A)\,e^{-a r_A^2}$, hence

$$S_{lm}(\mathbf r_A)\,e^{-a r_A^2} = (2a)^{-l}\sum_{c} C^{(l)}_{mc}\,\Lambda_{c}(\mathbf r; a, \mathbf A),$$

where $c$ runs over the cartesian triples of degree $l$ used as Hermite indices. For cartesian shells each factor is $x_A^i e^{-a x_A^2} = \sum_k \frac{i!}{k!(i-2k)!}\,a^k (2a)^{-i}\Lambda_{i-2k}$, which produces "degree groups" $j = k_x + k_y + k_z$. In general (`pair_data.hpp`)

$$f = \sum_j w_j[\kappa][p]\sum_{h'}\mathrm{Int}_j[f][h']\,\Lambda_{h'}(\mathbf r; a_p, \mathbf A), \qquad |h'| = l - 2j, \qquad w_j[\kappa][p] = d_{\kappa p}\,(2a_p)^{-l}a_p^{\,j},$$

with exponent-independent tables $\mathrm{Int}_j$. Spherical shells have only $j = 0$, and $\mathrm{Int}_0 = C^{(l)}$. All $h'$ of one group have the same parity, so the ket sign $(-1)^{|h'|}$ is the constant $(-1)^{l}$.

Source: `src/integrals/pair_data.cpp` lines 558–564
```cpp
    // (2q)^-l and q^j by repeated multiplication
    double base = 1.0;
    const double inv2q = 0.5 / q;
    for (int x = 0; x < l; ++x) base *= inv2q;
    double qj = base;
    for (int j = 0; j < d.nj; ++j, qj *= q)
      for (int c = 0; c < nc; ++c) wj[(sz(j) * sz(nc) + sz(c)) * sz(m) + sz(i)] = a.coefs[c * K + k] * qj;
```

**What it saves.** (i) Because all ket primitives share the distance vector $\mathbf P_k - \mathbf C$ and the $R$ recursion is linear in its seeds, the ket primitives are summed into the seeds: one $R$ recursion per bra primitive pair and per (degree group, ket contraction), instead of one per primitive triple. (ii) Group $j$ needs $R$ only up to order $L - 2j$. (iii) The ket side has no $E$ matrix and no later cart→sph step: the gather $R_{h+h'}$ with the sparse $\mathrm{Int}_j$ entries produces spherical columns directly. (iv) Building one-centre data costs a few multiplications per primitive.

Source: `src/integrals/coulomb_2c3c.cpp` lines 268–276
```cpp
        double g[md::box_max_L + 1];
        for (int n = 0; n < ns; ++n, f *= r) g[n] = f * F[sz(n) * sz(npp) + sz(k)];
        for (int j = 0; j < nj; ++j)
          for (int cc = 0; cc < ncc; ++cc) {
            const double w = c.wj[(sz(j) * sz(ncc) + sz(cc)) * sz(kc_n) + sz(kk)];
            double* s2 = sd + sz(j * ncc + cc) * sz(ns);
            const int nn = ns - 2 * j;
            for (int n = 0; n < nn; ++n) s2[n] += w * g[n];
          }
```

For each ket primitive `kk`, the Boys values of all bra primitive pairs are computed in one `math::boys_batch` call (lines 248–259). The scaled seed sequence `g` ($\pm 2\pi^{5/2}/(pq\sqrt{p+q})\,(-2\alpha)^n F_n$) is added with weight $w_j$ into the seed vector of every (group, contraction). The exponent-independent tables are built once per $(l, \text{Angular})$ (`ket_table`, static, $l \le 10$).

**Error.** Exact identity; rounding only.

**Effect.** Part of the `speed-2` step (section 5); not measured separately.

### 7. Order of operations: early contraction

#### $(ab|P)$

**Problem.** A primitive-level scheme evaluates and transforms every primitive triple and then contracts and transforms to spherical form. bite contracts as early as possible: ket primitives in the seeds, bra primitives and the bra cart→sph inside one final matrix product.

**Mathematics.** With $k$ over the stored bra primitive pairs (with $\mathbf P_k$), $h \in \mathrm{box}(L_{ab})$:

$$\mathrm{seeds}_{j,\kappa}[k][n] = \sum_{p} w_j[\kappa][p]\,\frac{(-1)^{l_c}2\pi^{5/2}}{p_k q_p\sqrt{p_k+q_p}}\,s_n(\alpha_{kp}, |\mathbf P_k - \mathbf C|^2), \qquad R_{j\kappa}^{(k)} = \text{recursion of } \mathrm{seeds}_{j,\kappa}[k],$$
$$W[\kappa f][k, h] = \sum_j\sum_{h'}\mathrm{Int}_j[f][h']\,R^{(k)}_{j\kappa}[h + h'], \qquad \mathrm{out}[\mathrm{row}][\kappa f] = \sum_{k,h} E_{ab}[k][h][\mathrm{row}]\,W[\kappa f][k,h].$$

Counts per shell triple, with $K_{ab}$ stored bra pairs, $K_c$ ket primitives, $n_j n_\kappa$ (group, contraction) combinations: $K_{ab}K_c$ seed sequences (unavoidable, one Boys evaluation each), $K_{ab}\,n_j n_\kappa$ recursions, one gather per bra pair, and one product of size $n_\mathrm{rows}\times n_\mathrm{col}\times K_{ab}\,n_\mathrm{herm}(L_{ab})$. Rows and columns are already contracted and spherical, so nothing follows.

Source: `src/integrals/coulomb_2c3c.cpp` lines 310–360
```cpp
  for (int k = 0; k < npp; ++k) {
    const double PC[3] = {ab.Px[k] - Cx, ab.Py[k] - Cy, ab.Pz[k] - Cz};
    const double* sd = seeds + sz(k) * sz(ncombo) * sz(ns);
    for (int j = 0; j < nj; ++j)
      for (int cc = 0; cc < ncc; ++cc) {
        const int ci = j * ncc + cc;
        md::hermite_r_box(L0 - 2 * j, sd + sz(ci) * sz(ns), PC, Rj + sz(ci) * sz(nh0), S);
      }
// ...
          if (ge - gb == 1) {
            const double val = kv[gb];
            double* __restrict dst = Wc + sz(kf[gb]) * sz(ktot);
            for (int h = 0; h < nhb; ++h) dst[h] += val * R[idx[h]];
            continue;
          }
// ...
  gemm_wt_e(ncol, ktot, W, sz(ktot), ab.E, nrp, XT);
```

The gather index `idx[g*nhb + h] = box_index(L0 - 2j, h + h'_g)` comes from a cached plan per (Angular, $l_c$, $L_{ab}$). For a group with several table entries, the gathered row is copied once (`gath`) and reused for every entry. `gemm_wt_e` is a register-tiled product (4 columns × 8 rows of 4-wide vectors) that writes the transposed block, which is then copied into `out[row][col]`.

**$(P|Q)$.** Both sides are one-centre, so the distance $\mathbf A - \mathbf B$ is common to all $K_aK_b$ primitive pairs. Every primitive pair only adds its scaled seeds to the seed vector of each (group of $a$, group of $b$, contraction of $a$, contraction of $b$) combination. There is one recursion per combination, then a two-sided contraction with $\mathrm{Int}_a$ and $\mathrm{Int}_b$ (`coulomb_2c_core`).

#### $(ab|cd)$

**Mathematics.** One pair is chosen as "outer" $X$, the other as "inner" $Y$. For each outer primitive pair $k$:

$$W_k[h][r_Y] = (-1)^{|h|}\sum_{l}\sum_{h'}\tilde R_{kl}[h + h']\,E_Y[l][h'][r_Y], \qquad C[r_X][r_Y] \mathrel{+}= \sum_{k,h}E_X[k][h][r_X]\,W_k[h][r_Y],$$

with $\tilde R_{kl}$ the $R$ table of quartet $(k,l)$ scaled by $2\pi^{5/2}/(p_kq_l\sqrt{p_k+q_l})$. $R$ is evaluated at $\mathbf P_Y - \mathbf P_X$; then $R_{h+h'}(\mathbf P_Y - \mathbf P_X) = (-1)^{|h|+|h'|}R_{h+h'}(\mathbf P_X - \mathbf P_Y)$, so the ket sign reduces to $(-1)^{|h|}$ on the outer index for either orientation. The inner pair is contracted over $l$ inside $W_k$ before the outer $E$ product. That product therefore runs once per outer primitive pair, not once per quartet. Both $E$ matrices are already contracted and spherical.

Source: `src/integrals/coulomb_4c.cpp` lines 833–838
```cpp
  auto cost = [](const ShellPairData& X, const ShellPairData& Y) {
    const double nX = X.nprim, nY = Y.nprim, hX = X.nherm, hY = Y.nherm;
    const double ny = (Y.nherm == 1 && Y.nrows == 1) ? 0.25 : Y.nrows_pad;
    return nX * nY * hX * hY * (ny + 2.0) + nX * hX * X.nrows * Y.nrows_pad;
  };
  const bool x_is_ab = cost(ab, cd) <= cost(cd, ab);
```

The orientation is the one with the smaller flop model: inner product $n_Xn_Yh_Xh_Y(n_{rY}+2)$ plus outer product $n_Xh_Xn_{rX}n_{rY}$.

Source: `src/integrals/coulomb_4c.cpp` lines 1022–1143
```cpp
        if (ys1) {
          for (int h = 0; h < nhX; ++h) {
            const double* __restrict r = Rb + sz(idx_all[h]) * ldr + sz(off);
            double acc = 0.0;
            for (int s = 0; s < c; ++s) acc += r[s];
            Wm[h] = sgn[h] * acc;
          }
        } else if (!bigT) {
          gemm1(nhX, c, Rb + off, ldr, lane_l + off, YE, estride, idx_all, nhY, sgn, nrYp, Wm);
// ...
      if (gemm2_t)
        gemm_seg(nrY, nrXp, ns, seg2, 1, sz(ldw), sz(nrXp), C, sz(nrXp), !first);
      else
        gemm_seg(nrX, nrYp, ns, seg2, 1, sz(nrXp), sz(nrYp), C, sz(nrYp), !first);
```

Three forms of the inner step exist. (i) `ys1`: an $s$-type inner pair with one row; its $E$ value is folded into the lane scale and $W_k$ is a plain sum over lanes. (ii) Small blocks: `gemm1`, a register-tiled kernel that reads $\tilde R$ through the cached index plan directly. Its tiles, and those of the segmented GEMM below, take rows in near-equal blocks of at most 5 (8-column tiles) or 10 (4-column tiles): every accumulator is one FMA chain, and blocks of 4 plus a 1–3 row remainder left the 4-column tiles latency-bound (2026-12-12, i65; each element keeps its operations, so results are unchanged). (iii) Large blocks ($h_Xh_Y \ge 700$): an explicit gathered matrix $T_k[h][(l,h')]$ followed by a dense segmented product; for generally contracted inner pairs it runs over the coefficient-free `Eu` and applies the weights afterwards (`gcY`). The outer product is one segmented GEMM (general matrix–matrix multiply) over all outer primitives of a batch. Consecutive primitives merge into one segment, and skipped primitives cost nothing.

**Quartet screening.** Quartet $(k,l)$ is skipped if $B_kB_l\sqrt{\alpha_{kl}} < \tau_4\max_{kl}(\ldots)$, $\tau_4$ = `kQuartetThreshold` = 1e-18 (`kernels.hpp` line 164). An $O(n_X + n_Y)$ pre-test with the extreme bounds and exponents skips the per-quartet test when nothing can be removed (`screening_needed`); the two-centre pair builder stores these extremes (`ShellPairData::ext_*`, used while the arrays and count they were taken from are unchanged). No separate accuracy measurement of $\tau_4$ is recorded; the 4c rows of the `verification.md` table (at most 7e-13) include it.

**Error.** Early contraction is exact reordering. Rounding differs from a primitive-level evaluation only in summation order.

**Effect.** Part of `speed-2` (section 5). `benchmarks.md`: $(ab|cd)$ single-thread ratio to libcint 0.43–0.56 (final).

### 8. SIMD

#### Width abstraction (`simd.hpp`)

**Problem.** The kernels must vectorise on AVX2 (x86 256-bit vectors), SSE2/NEON (128-bit) and scalar targets from one source. Scalar and vector routes must also agree bit for bit where tests compare them.

**Mathematics.** None. Rounding policy: the project compiles with `-ffp-contract=off`, so the compiler never fuses on its own. `fmadd` fuses exactly where the hardware has FMA, using the same rule as the scalar `boys.cpp`. `fma_exact` always fuses and is used only for error-free transformations.

Source: `src/math/simd.hpp` lines 175–180
```cpp
BITE_SIMD_INLINE vd fmadd(vd a, vd b, vd c) noexcept {
#if BITE_SIMD_HW_FMA
  return fma_exact(a, b, c);
#else
  return a * b + c;
#endif
```

The width $W$ is chosen at compile time (lines 28–38): 4 with AVX, 2 with SSE2 or NEON, 1 otherwise or when forced by `BITE_SIMD_WIDTH`. `vd` is a GNU vector-extension type of $W$ doubles (plain `double` for $W = 1$), so every routine compiles to scalar code in the width-1 build. Width 8 exists only when forced. AVX-512 is not used (measured in W53 M7 and not worth it on a Xeon 8160: `docs/optimization-backlog.md` row 54). Raw intrinsics are the AVX2 gather and, for GCC (which lacks clang's `__builtin_elementwise_*`), AVX replacements of per-lane loops (`sqrt`, `floor`, `any`, `all`, `set1`, `load2_transpose`; `BITE_SIMD_GCC_AVX`) with the same per-lane results. Two GCC-only macros (empty for clang) fix GCC 11 code generation: `BITE_LAMBDA_INLINE` forces hot lambdas inline, `BITE_UNROLL_FULL` unrolls the constant-bound loops of register tiles early so that their accumulators stay in registers.

#### Batched Hermite integrals (`hermite_batch`, `hermite_scaled_batch`)

**Problem.** The $R$ recursion is short per primitive quartet but is executed for thousands of quartets. Vectorising inside one recursion gives ragged loops; vectorising across quartets gives full vectors.

**Mathematics.** Unchanged recursion (section 4), executed for 8 lanes at once. Lane $i$ has its own $\alpha_i$ and $\mathbf{PC}_i$. `hermite_r_batch_scaled` folds a per-lane scale into the seeds, $s_n = \mathrm{scale}\,(-2\alpha)^nF_n$, so the prefactor costs no extra pass over $R$.

Source: `src/md/hermite_batch.cpp` lines 104–113
```cpp
  // t >= 2: entry k of level N <- entry k of levels N-1 and N-2, coefficient t-1 per run
  for (int t = N; t >= 2; --t) {
    const vd c = set1(static_cast<double>(t - 1));
    for (int e = 0; e <= N - t; ++e, ++k)
      for (int j = 0; j < NV; ++j)
        out(oD + k, j, X[j] * simd::load(A + k * CH + j * W) + c * simd::load(B + k * CH + j * W));
  }
  // t = 1
  for (; k < N * (N + 1) / 2; ++k)
    for (int j = 0; j < NV; ++j) out(oD + k, j, X[j] * simd::load(A + k * CH + j * W));
```

In the tetrahedral order, entry $k$ of level $N$ with $t \ge 1$ uses entry $k$ of levels $N-1$ and $N-2$. The inner loops are therefore index-free streams over whole vectors, with `NV = 8/W` vectors per block. The per-lane operations are those of the scalar `hermite_r_from_seeds` (separate multiply and add, Boys values from the exact SIMD variant), so `hermite_r_batch` equals `md::hermite_r` bit for bit (`hermite_batch.hpp`: 3.8 million values, $L \le 24$, all three operators, widths 4/2/1).

The scaled variant (`hermite_scaled_batch.cpp`) multiplies the per-lane scale into the seed sequence (lines 138–143) and differs in three further points: Boys values for the whole batch from one call of the fast (anchor) variant; fully unrolled recursions for $L \le 8$; inputs padded to a multiple of 8 (padding lanes: $\alpha = 1$, $\mathbf{PC} = 0$, scale 0). It handles $\omega = 0$ only. The kernels use `hermite_r_batch` (then scale) for $\omega \ne 0$.

#### What is vectorised over what

| Routine | SIMD lanes |
|---|---|
| `boys_batch_simd*`, `boys_erfc_batch` | arguments $T$ (erfc: chunks of 16) |
| `hermite_r_batch*` | $(\alpha, \mathbf{PC})$ pairs, blocks of 8 |
| batched $(ab\vert c_i)$ list | lanes $(k, s)$: bra primitive pair × auxiliary primitive slot |
| `coulomb_4c` | surviving quartets $(k,l)$ of a batch of outer primitives; GEMM tiles over rows |
| `coulomb_2c3c` core | scalar box recursion per bra pair; GEMM tiles (4-wide) over bra rows |
| `one_body_gh` | primitive pairs |
| `overlap_3c` | primitive triples |
| nuclear attraction | point charges |

**Error.** Bit-identical to the scalar recursion for `hermite_r_batch`. `hermite_r_batch_scaled` differs from the exact route only through the fast Boys variant for $L \ge 6$ (within the Boys accuracy of section 2).

**Effect.** `speed-2` (pair data, solid-harmonic kets, early contraction, batched SIMD Boys/R, Gauss–Hermite one-electron integrals together; `history/status-log.md`) moved the single-thread ratios from 4–6 (prototype) to $(ab|P)$ 0.76–0.94 and $(ab|cd)$ 0.63–0.75 (`benchmarks.md` "prototype" and "speed-2" columns).

### 9. Special paths

#### Batched $(ab|P)$ list entry (`coulomb_3c_batch.cpp`)

**Problem.** Drivers call $(ab|c)$ for one bra pair and all auxiliary shells. Shell by shell, each call has short vectors (few auxiliary primitives) and a small final product.

**Mathematics.** Same formula as section 7. Auxiliary shells are grouped by $l_c$ and processed in chunks of $n_I$ shells. Lanes are $(k, s)$, $k$ a bra primitive pair, $s$ an auxiliary primitive slot of the chunk. $R$ is evaluated for all lanes at once and scaled per lane by $(-1)^{l_c}2\pi^{5/2}w/(pq\sqrt{p+q})$. Lanes of a contracted shell are summed afterwards. The ket step writes $W[k][h][f\,n_I + i]$ and one product per chunk gives $C[\mathrm{row}][f\,n_I + i]$.

The lane set-up (`lane_tables`, lines 399–412) is itself vectorised over the auxiliary slots: $\alpha = pq/(p+q)$, $\mathbf{PC} = \mathbf P_k - \mathbf C_s$ and the scale for $W$ slots per instruction. $R$ then comes from `hermite_r_batch_scaled` ($\omega = 0$) or `hermite_r_batch` plus scaling ($\omega \ne 0$).

Source: `src/integrals/coulomb_3c_batch.cpp` lines 548–556
```cpp
      for (int h = 0; h < nhb; ++h) {
        const double* __restrict r = Rs + sz(idx[h]) * ldrs + roff;
        double* __restrict wrow = Wk + sz(h) * sz(ldw);
        if (j == 0) {
          for (int e = gb; e < ge; ++e) {
            const double val = kv[e];
            double* __restrict d = wrow + sz(kf[e]) * sz(nI);
            for (int i = 0; i < nI; ++i) d[i] += val * r[i];
          }
```

The ket step's inner loop runs over the $n_I$ shells of the chunk (contiguous in the reduced $R$ rows).

Source: `src/integrals/coulomb_3c_batch.cpp` lines 1703–1713
```cpp
    while (i < e) {
      int nI = 0, S = 0;
      while (i + nI < e) {
        const int K = cs[sz(list[i + nI])]->nprim;
        const std::size_t lanes = sz(npp) * sz(S + K);
        const std::size_t wsz = sz(npp) * sz(nhb) * sz(nf) * sz(nI + 1);
        if (nI > 0 && (lanes * sz(nh0) > kRBudget || wsz > kWBudget || lanes > 512)) break;
        S += K;
        ++nI;
      }
      run_chunk(cx, lc, list + i, nI, ws);
```

Chunks grow while the $R$ tables stay within `kRBudget` = 24576 doubles, $W$ within `kWBudget` = 32768 doubles, and the lane count within 512. Shells that do not fit the scheme (general contractions; contracted cartesian shells with several degree groups) go through the single-shell kernel. Every output element is computed by the same operation chain whatever shares its chunk, so results do not depend on the list composition. They are not bit-identical to the single-shell entry (`kernels.hpp`).

**Effect.** `speed-3` ("kernel pass 2": batched list entry, low-$L$ paths and `coulomb_4c_diag` together; `history/status-log.md`) moved $(ab|P)$ from 0.76–0.94 to 0.45–0.68 of libcint; e.g. benzene/def2-SVP+jkfit 0.76 → 0.45 (`benchmarks.md`).

#### Low angular momentum paths

**Problem.** For small classes, the set-up (pair data, plans, workspace) dominates the arithmetic.

The paths in the code: (i) segmented $(ss|s)$ from `ShellView`s with $\omega = 0$: `coulomb_sss` sums $2\pi^{5/2}c_ac_bc_cK\,F_0/(pq\sqrt{p+q})$ directly, without pair data; $(ss|s)$ and $(s|s)$ in the pair-data cores use $F_0$ only. (ii) Single-use $(ab|c)$ with one significant primitive in $a$ and in $b$, $l_a + l_b \le 3$, segmented $c$: `coulomb_3c_sv1` builds no pair data, and the bra Hermite→function step is a sparse product over the non-zero entries (`pair_block_product`); one-centre data of a small segmented $c$ ($K \le 16$) live on the stack. (iii) $s$ ket: identity gather. (iv) 4c: $L = 0$ classes use a direct batched $F_0$ path; batches of at most 3 lanes use the scalar unrolled box recursion (`kScalarLanes`). (v) Unrolled code: 1-D $E$ tables for $l_a, l_b < 4$, box recursion for $L \le 16$, scaled batch for $L \le 8$, Gauss–Hermite pass 2 for $l_a, l_b \le 3$, ⟨abc⟩ for $l_a, l_b \le 2$, $l_c \le 4$.

Source: `src/integrals/coulomb_2c3c.cpp` lines 652–658
```cpp
  // (the sparse bra product beats pair data + dense product only for small bra classes: measured gain
  // for la + lb <= 3, break-even at 4, clearly slower at 6)
  const bool lok = a.l >= 0 && b.l >= 0 && a.l + b.l <= kSv1MaxLb && c.ncontr == 1;
  const int ia = lok ? single_prim(a) : -1;
  const int ib = ia >= 0 ? single_prim(b) : -1;
  const bool sv1 = ia >= 0 && ib >= 0;  // one primitive pair, segmented third shell: no pair data
  const ShellPairData ab = sv1 ? ShellPairData{} : make_shell_pair_data(a, b, ang, ws);
```

**Effect.** Micro $(ss|ss)$, K=1: 0.36 of libcint; $(ss|s)$, K=1: 0.45 (`benchmarks.md`). Micro $(dd|f)$ and $(ff|g)$ with K=1 remain slower than libcint (1.37, 1.03).

#### Schwarz diagonal kernel `coulomb_4c_diag`

**Problem.** Schwarz screening needs only the diagonal $(ab|ab)_{rr}$. The full block would cost a complete outer product.

**Mathematics.** With bra = ket, $\mathrm{diag}[r] = \sum_{k,l}f_r(k,l)$ and $f_r(k,l) = f_r(l,k)$. Only $l \ge k$ is evaluated, with weight 2 for $l > k$ folded into the lane scale:

$$W_k[h][r] = (-1)^{|h|}\sum_{l\ge k}\sum_{h'}w_{kl}\tilde R_{kl}[h+h']\,E[l][h'][r], \qquad \mathrm{diag}[r] \mathrel{+}= \sum_h E[k][h][r]\,W_k[h][r].$$

The second (outer) product of the full block becomes an elementwise product. No primitive-quartet screening is applied.

Source: `src/integrals/coulomb_4c.cpp` lines 562–585
```cpp
    for (int k = k0; k < k1; ++k) {
      const double pk = ab.p[k], xk = ab.Px[k], yk = ab.Py[k], zk = ab.Pz[k];
      for (int l = k; l < nP; ++l, ++i) {
        const double q = ab.p[l];
        const double s = 1.0 / (pk + q);
        alpha[i] = pk * q * s;
        PCx[i] = ab.Px[l] - xk;
        PCy[i] = ab.Py[l] - yk;
        PCz[i] = ab.Pz[l] - zk;
        scale[i] = (l > k ? 2.0 : 1.0) * (kTwoPi52 / (pk * q) * std::sqrt(s));
        lane_l[i] = l;
      }
// ...
      const double* __restrict ek = ab.E + sz(k) * estride;
      const double* __restrict w = W;
      double* __restrict a = acc;
      for (int h = 0; h < nh; ++h)
        for (int j = 0; j < nrp; ++j) a[j] += ek[sz(h) * sz(nrp) + sz(j)] * w[sz(h) * sz(nrp) + sz(j)];
```

**Error.** Exact (no screening); equal to the diagonal of the full kernel up to rounding.

### 10. One-electron integrals

#### Gauss–Hermite quadrature (overlap, kinetic, multipoles)

**Problem.** The MD route for overlap-type integrals builds $E$ tables by recursion and contracts them. The 1-D integrand is a polynomial times one Gaussian, so a quadrature with enough nodes is exact and needs no recursion at all.

**Mathematics.** $e^{-ax_A^2 - bx_B^2} = e^{-\mu X_{AB}^2}e^{-p(x-P)^2}$. With Gauss–Hermite (GH) nodes $r_n$ and normalised weights $w_n$ ($\sum w_n = 1$):

$$D^e_{ij} = \int x_A^i x_B^j x_O^e\,e^{-ax_A^2-bx_B^2}dx = e^{-\mu X_{AB}^2}\sqrt{\pi/p}\sum_{n=1}^{N}w_n(X_{PA}+u_n)^i(X_{PB}+u_n)^j(X_{PO}+u_n)^e, \qquad u_n = r_n/\sqrt p .$$

The $N$-node rule is exact for polynomial degree $\le 2N-1$; the code uses $N = \lfloor(i+j+e)/2\rfloor + 1$, so the result is exact, not approximate. $X_{PA}$, $X_{PB}$ come from centre differences and $X_{PO} = X_{PA} + (A - O)$. Overlap is $D^0D^0D^0$, a multipole $x_O^{e_x}y_O^{e_y}z_O^{e_z}$ is $D^{e_x}D^{e_y}D^{e_z}$.

**Paired nodes.** The rule is symmetric ($r_{N-1-n} = -r_n$, equal weights) and every factor is a polynomial $q(u) = E(u^2) + u\,O(u^2)$, so a node pair contributes $w\,q_1(u)q_2(u) + w\,q_1(-u)q_2(-u) = 2w\,(E_1E_2 + \tilde O_1\tilde O_2)$ with $\tilde O = uO$. The code sums over the non-negative nodes only (weight $2w$; $w$ for the node $r = 0$ of an odd rule, where $\tilde O = 0$) and forms the parts of $(X+u)^k$ by $E' = XE + u\tilde O$, $\tilde O' = X\tilde O + uE$, whose two terms always have the same sign. Summing the plain products over all nodes cancels the odd-$u$ terms numerically: for an odd total power with $\sqrt p\,|X_{PA}|, \sqrt p\,|X_{PB}| \ll 1$ (near-coincident centres, or a tight / diffuse pair with $X_{PA} = -(b/p)X_{AB}$) the exact value is $\sim\sqrt p\,X$ times the terms, and before W52 Q34 the error relative to the block maximum grew like $10^{-16}/(\sqrt p\,X)$ (audit Q33, finding F1: 1e-6 at $X = 10^{-10}$; relative to the natural scale $\sqrt{S_{aa}S_{bb}}$ it stayed $\le 2\cdot10^{-16}$). The paired parts carry the odd powers of $X$ explicitly. The three-centre overlap uses the same parts (three factors).

Source: `src/integrals/one_body_gh.cpp` lines 118–130
```cpp
template <bool Z>
inline void eo_powers(vd X, vd u, vd w, int M, vd* E, vd* Ou) noexcept {
  E[0] = w;
  if constexpr (Z) {
    for (int k = 1; k < M; ++k) E[k] = E[k - 1] * X;
  } else {
    Ou[0] = simd::set1(0.0);
    for (int k = 1; k < M; ++k) {
      E[k] = X * E[k - 1] + u * Ou[k - 1];
      Ou[k] = X * Ou[k - 1] + u * E[k - 1];
    }
  }
}
```

**Kinetic energy.** $T = T^xS^yS^z + S^xT^yS^z + S^xS^yT^z$ with the 1-D factor $T^x_{ij} = -\tfrac12\int f_i\,g_j''$ taken with the second derivative on the *more diffuse* function of each primitive pair (lane select):

$$a \ge b:\ T^x_{ij} = b(2j+1)S_{ij} - 2b^2S_{i,j+2} - \tfrac{j(j-1)}2S_{i,j-2}, \qquad a < b:\ T^x_{ij} = a(2i+1)S_{ij} - 2a^2S_{i+2,j} - \tfrac{i(i-1)}2S_{i-2,j},$$

from one extended overlap table ($S_{ij}$ with $i \le l_a+2, j \le l_b$ or $i \le l_a, j \le l_b+2$: degree $\le l_a+l_b+2$, exact with the kinetic node count). The terms are of size $\min(a,b)\,S$ and the result $\sim(ab/p)S \ge \min(a,b)S/2$: no cancellation. Differentiating the tight function cancels by $\sim\max(a,b)/\min(a,b)$ — the ket form for a tight ket, and also the symmetric gradient form $\tfrac12\int\nabla a\cdot\nabla b$ used before W52 Q34 (e.g. $\tfrac12\int(1 - 2bx^2)e^{-px^2} \propto a/p$ for a tight $b$; audit Q33 cases 742 / 751: 5e-10 / 8e-10 of the block for $p/a \approx 10^7$).

Pass 1 orders the primitive pairs of the kinds with a side choice (kinetic energy, centre derivatives) by side so nearly every vector of $W$ pairs lies on one side: pass 2 then forms only that side's powers and table entries and one form of the factor (`side`; mixed vectors build both and select per lane). The order depends only on the two shells, not on which is the bra: the pairs whose more diffuse function belongs to the lower-ranked shell (key $(l, K, \alpha_1, \mathbf{C})$) come first, with that shell's primitive as the outer index. Because the Laplacian acts on the more diffuse function of each pair, $T(a,b)$ and $T(b,a)^{\mathsf T}$ (and $T_{ij}$, $T_{ji}$ in the block of a shell with itself) still round differently, by up to $10^{-14}\max|T|$ for $l = 8$ with general contractions; `one_body_gh` therefore computes the kinetic block for one fixed order of the two shells (`shell_order`) and transposes it for the other, and symmetrises the block of a shell with itself, so the kinetic matrix is exactly symmetric (unit test "Gauss-Hermite kinetic energy is exactly symmetric ...").

Source: `src/integrals/one_body_gh.cpp` lines 244–272
```cpp
      for_node_pairs(N, [&](auto ztag, int n) {
        constexpr bool Z = decltype(ztag)::value;
        const vd u = sig * simd::set1(r[n]);
        const vd wn = simd::set1(Z ? wq[n] : 2.0 * wq[n]);
        vd ea[MA], oa[MA], eb[MB], ob[MB], eo[NE], oo[NE];
        if constexpr (SD) {
          // only the powers and table entries the side(s) of this vector read (compile-time extents per side)
          auto acc = [&](auto stag) {
            constexpr int SV = decltype(stag)::value;
            constexpr int ma = SV == 2 ? NA : MA, mb = SV == 1 ? NB : MB;
            eo_powers<Z>(xpa, u, d == 0 ? wn * scale : wn, ma, ea, oa);
            eo_powers<Z>(xpb, u, simd::set1(1.0), mb, eb, ob);
            for (int i = 0; i < ma; ++i)
              for (int j = 0; j < (i < NA ? mb : NB); ++j) {
                vd& t = tx[i * XB + j];
                if constexpr (Z)
                  t = t + ea[i] * eb[j];
                else
                  t = t + (ea[i] * eb[j] + oa[i] * ob[j]);
              }
          };
          if (side == 1)
            acc(std::integral_constant<int, 1>{});
          else if (side == 2)
            acc(std::integral_constant<int, 2>{});
          else
            acc(std::integral_constant<int, 0>{});
          return;
        }
```

Lanes are primitive pairs. Pass 1 computes the SoA geometry with a vector `exp`: scale $= w\,K\,\pi^{3/2}p^{-3/2}$ (the segmented coefficient product and, for $l \le 1$ spherical indices, the cart→sph factor folded in), $p^{-1/2}$, $X_{PA}$, $X_{PB}$, $X_{PO}$. Pass 2 builds the three 1-D tables at the node pairs; the node weight and the scale enter through `ea[0]` of the $x$ direction only. The products are accumulated per lane, with one horizontal sum per element at the end (fixed order, deterministic). The kinetic factor is formed from the extended table after the node loop (`kin_factor`, the side chosen per lane by `simd::lt(a, b)`). General contractions are accumulated with per-lane weights. The derivative kinds use the same paired-node table with the derivatives on the diffuse side (section 11, "One-body centre derivatives on the diffuse side").

**Error.** Exact quadrature; rounding only. `verification.md` table: overlap at most 7e-12, kinetic at most 1e-11, multipoles (order $\le 4$, far origins) at most 6e-13 relative to the natural scale.

**Effect.** Between the prototype and `speed-2` (the milestone that introduced GH quadrature, `history/status-log.md`): overlap 2.47 → 0.68, kinetic 1.93 → 0.43 of libcint (`benchmarks.md`). Final: 0.68 and 0.43.

#### Three-centre overlap ⟨abc⟩

**Problem.** The earlier MD formulation, $\sum_t E_t^{ij}\sum_{t'}F_{t'}^k f_{t+t'}(X_{PC})$, has terms that grow like $|X_{PB}|^j(2\alpha X)^n$ and cancel. The `overlap_3c.cpp` header records losses up to 2.6e-10 relative to the block maximum on (7,7,0) triples and 6e-12 on a (0,0,10) triple with exponent ratio 1e5.

**Mathematics.** The three Gaussians combine into one: $e^{-ax_A^2-bx_B^2-cx_C^2} = e^{-\alpha X_{PC}^2}e^{-\mu X_{AB}^2}e^{-s(x-W)^2}$ with $s = a+b+c$, $p = a+b$, $\alpha = pc/s$, $W = (pP + cC)/s$. From centre differences only:

$$W-A = \tfrac{p(P-A) + c(C-A)}{s},\quad W-B = \tfrac{p(P-B)+c(C-B)}{s},\quad W-C = \tfrac{p(P-C)}{s},\qquad P-C = (P-A)-(C-A).$$

The polynomial $(x-A)^i(x-B)^j(x-C)^k$ has degree $\le L = l_a+l_b+l_c$, so the $\lfloor L/2\rfloor+1$-node GH rule about $W$ is exact:
$S_{ijk} = \sqrt{\pi/s}\sum_n w_n(d_A+u_n)^i(d_B+u_n)^j(d_C+u_n)^k$, $u_n = r_n/\sqrt s$, and $\langle abc\rangle = K_{ab}e^{-\alpha|PC|^2}(\pi/s)^{3/2}\prod_d S^d$. Every term is a product of directly evaluated factors. The only cancellation left is the sign change of the integrand itself.

Source: `src/integrals/overlap_3c.cpp` lines 297–304
```cpp
      for (int d = 0; d < 3; ++d) {
        const vd pa_ = simd::load(ab.PA + sz(d) * st + sz(k0));
        const vd pcd = pa_ - vCA[d];  // P - C = (P - A) + (A - C)
        const vd dA = tp * pa_ + tc * vCA[d];
        const vd dB = tp * simd::load(ab.PB + sz(d) * st + sz(k0)) + tc * vCB[d];
        simd::store(field(2 + d) + t, dA);
        simd::store(field(5 + d) + t, dB);
        simd::store(field(8 + d) + t, tp * pcd);
```

`tp` $= p/s$, `tc` $= c/s$, `vCA` $= C - A$. Lanes are primitive triples (pair data `OverlapPairData` × primitives of $c$). The overlap pair data deliberately has no relative pair screening, because a tight third function on $A$ can make a pair with tiny $K$ dominate. Instead, triples are screened: a triple is skipped if its estimate $w_\mathrm{max}|c_c|K e^{-\alpha|PC|^2}(\pi/s)^{3/2}\times$(polynomial bound $\prod(2(d^2 + h^2))^{l/2}$, $h^2 = (L+1)/(2s)$) is below `kTripleThreshold` = 1e-20 (`overlap_3c.cpp` line 58) of the block's largest estimate. There is no absolute cut.

**Error.** Exact quadrature plus the relative 1e-20 triple threshold. `history/status-log.md`: the ⟨abc⟩ cancellation fix brought the error to at most 1.2e-14. `verification.md` table, int abc: at most 2e-13 relative to the sup-norm scale (independent oracle `ovl3_ref`).

**Effect.** `benchmarks.md`: benzene/def2-SVP+jkfit ⟨abP⟩ 3.84 (prototype) → 0.64 (`speed-2`) → 0.62 (final).

#### Nuclear attraction batched over point charges

**Problem.** $V_{ab} = -\sum_C q_C\,\langle a|1/|\mathbf r - \mathbf C||b\rangle$ with many charges. Per charge, a scalar route repeats the Hermite→cartesian contraction.

**Mathematics.** Standard MD, $V_{ab} = \sum_C(-q_C)(2\pi/p)\sum_{tuv}E^x_tE^y_uE^z_vR_{tuv}(p, \mathbf P - \mathbf C)$. The sum over charges is moved inside: $R^\Sigma_{tuv} = \sum_C(-q_C)R_{tuv}(p, \mathbf P - \mathbf C)$ per primitive pair, then one $E$ contraction.

Source: `src/integrals/nuclear_batch.cpp` lines 70–78
```cpp
        double P[3];
        for (int d = 0; d < 3; ++d) {  // from the centre difference: P = A exactly for coincident centres
          const double XAB = a.center[d] - b.center[d];
          P[d] = ea >= eb ? a.center[d] - (eb / p) * XAB : b.center[d] + (ea / p) * XAB;
        }
        md::hermite_r_batch_sum(L, p, P, nq, cx, cy, cz, w, 0.0, Rsum, scratch);
        md::hermite_contract_e3_r(la, lb, E, Rsum, prim);
        const ContractionIndex idx[2] = {contraction_index(a, ia), contraction_index(b, ib)};
        accumulate_primitive(1, idx, 2.0 * md::pi / p, prim, contr);
```

`hermite_r_batch_sum` puts charges in lanes, 8 per block. The weight $-q_C$ is applied in the last recursion stage (a `sink` that does `acc += w * R`, `hermite_batch.cpp` lines 261–264), so individual $R$ tables are never stored; the lane accumulators are summed at the end. The Hermite→cartesian cost is independent of the number of charges. Charges with $q = 0$ are dropped. This kernel contracts per primitive pair (`accumulate_primitive`) and transforms to spherical form after contraction.

**Error.** Rounding only. `verification.md`: at most 3e-13 (up to 3000 charges).

**Effect.** `benchmarks.md`: benzene/def2-TZVP nuclear 0.30 (prototype) → 0.13 (`speed-2` and final).

### 11. First-derivative kernels

#### Auxiliary-shell method (one-electron classes, ⟨abc⟩, test reference)

**Mathematics.** Standard:

$$\frac{\partial}{\partial A_x}\big[x_A^iy_A^jz_A^k e^{-ar_A^2}\big] = 2a\,x_A^{i+1}y_A^jz_A^ke^{-ar_A^2} - i\,x_A^{i-1}y_A^jz_A^ke^{-ar_A^2},$$

so $\partial_{A_x}s_{(i,j,k)} = s^+_{(i+1,j,k)} - i\,s^-_{(i-1,j,k)}$ with $s^+$ (shell $l+1$, coefficients $2a_pd_{\kappa p}$) and $s^-$ (shell $l-1$, coefficients $d_{\kappa p}$). The derivative block is assembled from cartesian blocks of the energy kernels over these shells, then transformed to spherical form (`deriv::assemble`). Kinetic, nuclear and multipole derivatives use this route. With all centres selected and a translation-invariant operator, the centre with the highest $l$ is obtained as minus the sum of the others (`invariance_skip`).

#### Hermite method for Coulomb classes: auxiliary centre as index shift

**Problem.** The auxiliary-shell method needs $l\pm1$ shells and two kernel calls per centre. For one-centre (auxiliary) functions, the centre derivative of a Hermite Gaussian is exactly another Hermite Gaussian.

**Mathematics.** $\partial_{C_x}\Lambda_{h'}(\mathbf r; c, \mathbf C) = \Lambda_{h'+e_x}$. With the ket written as solid-harmonic Hermite expansion (section 6), $\partial_{C_x}$ shifts the Hermite index by one. In the 3c kernel this means one $R$ evaluation of order $L_{ab} + l_c + 1$ per bra pair and ket contraction, giving $W_1[f][k,h']$ for all $h' \in \mathrm{box}(L_{ab}+1)$; then

$$\partial_{C_x}(ab|c) = -\sum_{k,h}E[k][h][\mathrm{row}]\,W_1[f][k, h + e_x] .$$

The minus sign comes from the dependence of $R$ on $\mathbf P - \mathbf C$ (header of `deriv_fast_coulomb.cpp`). For $(a|b)$, every $R$ index is shifted by $e_x$ to give $\partial_{A_x}$, and $\partial_B = -\partial_A$.

Source: `src/integrals/deriv_fast_coulomb.cpp` lines 564–573
```cpp
  if (outC) {
    // W1 is read through the shift map (no shifted copy); the C block of x and its translational partner
    // -(outBra + outC) are written in one pass
    const int* sh = shift_plan(Lb).sh.data();
    gemm_wt_e_sh3(ncol, npp, nhb, nhb1, sh, W1, sz(ktot1), base.E, nrp, XT);
    const std::size_t xb = sz(nrows) * sz(ncol);
    for (int x = 0; x < 3; ++x)
      put_block<true>(nrows, ncol, XT + sz(x) * sz(ncol) * sz(nrp), sz(nrp), outC + sz(x) * xb,
                      outInv ? outBra + sz(x) * xb : nullptr, outInv ? outInv + sz(x) * xb : nullptr);
  }
```

`sh[x*nhb + h] = box_index(Lb+1, h + e_x)` is a cached shift table. `gemm_wt_e_sh` is the product against the plain $E$ with the $W_1$ column of term $(k, h)$ read at $(k, \mathrm{sh}[h])$: the same products in the same order as a product over a shifted copy of $W_1$, which it replaced on 2026-12-11 (bit-identical). Since i71 (2026-12-13) `gemm_wt_e_sh3` runs the three shifts $x$ in one pass (each $E$ row loaded once, three independent accumulator sets; width-4 builds, other widths call `gemm_wt_e_sh` three times), and the bra product takes up to 6 / 4 / 3 / 2 row vectors per pass for column blocks of 1 / 2 / 3 / 4: per element the same fmadd sequence from a zero accumulator, so the blocks stay bit-identical. `DerivEngine::coulomb(a, b, c)` keeps the one-centre data of $c$ in a 512-slot table keyed by the address of `c.exps` and checked by a value snapshot (rebuilt after 2048 misses), so a loop over all auxiliary shells per pair no longer rebuilds them. `put_block` writes the block from the transposed product (compile-time column counts for 1, 3, 5, 6, 7 and 9 columns) and, when asked, the third centre by translational invariance in the same pass. Because no $l+1$ auxiliary shell is formed, an $l_c = 10$ auxiliary is allowed when $C$ is not differentiated (defect D7; the check now applies only when $C$ is in the mask).

#### Fast bra derivative

**Mathematics.** For the two-centre pair, the derivative of each product function is re-expanded per primitive pair in Hermite Gaussians up to order $l_a + l_b + 1$:

$$D^A_t(i,j) = 2a\,E_t^{i+1,j} - i\,E_t^{i-1,j}, \qquad D^B_t(i,j) = 2b\,E_t^{i,j+1} - j\,E_t^{i,j-1},$$

times the plain $y$, $z$ factors. Contraction and cart→sph are folded in exactly as in `ShellPairData::E`, over the same screened primitive pairs.

Source: `src/integrals/deriv_fast_bra.cpp` lines 255–265
```cpp
      md::hermite_e_1d_from(la + 1, lb + 1, B.inv_2p[k], -eb / p * XAB, ea / p * XAB, d == 0 ? B.Kab[k] : 1.0, Td);
      for (int i = 0; i <= la; ++i)
        for (int j = 0; j <= lb; ++j)
          for (int t = 0; t <= L1; ++t) {
            double vA = 2.0 * ea * Td[TL.plain(i + 1, j, t)];
            if (i > 0) vA -= static_cast<double>(i) * Td[TL.plain(i - 1, j, t)];
            double vB = 2.0 * eb * Td[TL.plain(i, j + 1, t)];
            if (j > 0) vB -= static_cast<double>(j) * Td[TL.plain(i, j - 1, t)];
            Td[TL.der(0, i, j, t)] = vA;
            Td[TL.der(1, i, j, t)] = vB;
          }
```

The result is stored as `ShellPairData` views with $L = l_a+l_b+1$ and rows $[x][\mathrm{row}]$ ($3n_\mathrm{rows}$, or $6n_\mathrm{rows}$ for A and B together). The unmodified energy kernels consume these views, so one kernel call gives all three directions with one $R$ evaluation. $(ab|cd)$ derivatives are `coulomb_4c` over derivative views. Translational invariance supplies the remaining centre ($(ab|c)$: $\partial_B = -(\partial_A + \partial_C)$, computed as `B[e] = -(A[e] + C[e])` in `deriv_fast_coulomb.cpp` lines 507–515, where one `core3` call yields $\partial_A$ and $\partial_C$; $(ab|cd)$: $\partial_D = -(\partial_A+\partial_B+\partial_C)$).

#### Plan cache (defect D2)
The recipe of the derivative block (`DerivPlan`) is cached per (Angular, side, $l_a$, $l_b$). D2 (`verification.md`): the cache was sized $[\texttt{deriv\_max\_l}+1]^2$, although only the differentiated shell is limited to $l \le 9$; an $l = 10$ partner read another class's plan or corrupted the heap. The table `g_dplans[2][2][kMaxL + 1][kMaxL + 1]` is now sized by `kMaxL = max_angular_momentum` (`deriv_fast_bra.cpp` lines 86–90).

#### Block build order and the single-use pair
`build_block` of `deriv_fast_bra.cpp` writes the derivative block one Hermite row $h'$ at a time: the plan stores its points and updates sorted (stably) by $h'$, with the update range of every row, so all updates of a row hit the row just zeroed in L1. In cartesian-pair order every update landed in another row of the whole block (nherm$(L+1)\times 3n_\mathrm{rows}$ doubles, 142 KB for $(ff)$) and missed L1. The per-destination summation order is unchanged, so the blocks are bit-identical to the old order. The single-use entry `coulomb_3c_deriv(a, b, c, ...)` with only A or only B selected passes `kPairNoBaseE`: `core3` then reads just the derivative view (no Hermite shift for C, no translational invariance), so the plain Hermite $\to$ AO block of the base pair is not built (`make_shell_pair_data(..., with_e = false)`).

#### One-body centre derivatives on the diffuse side

$\partial_A\langle a|b\rangle$ (kind `kOverlapDeriv`), $\partial_A\langle a|T|b\rangle$ (`kKineticDeriv`), $\partial_A$ and $\partial_B$ of the multipoles (`kMultipoleDeriv`), and the second derivatives of the overlap, kinetic energy and multipoles (`kOverlapHess`, `kKineticHess`, `kMultipoleHess`) are computed by GH quadrature in one pass, with no $l\pm1$ shells; $\partial_B = -\partial_A$ for overlap and kinetic energy. Every 1-D factor is a mixed derivative $Q^{(p,q)} = \partial_A^p\partial_B^q\int f_i\,g_j\,x_O^e$, formed per primitive pair with *all* derivatives on the more diffuse function: with $\partial_A + \partial_B + \partial_O = 0$ ($\partial_O$ only for multipoles) and $\partial_O x_O^e = -e\,x_O^{e-1}$,

$$a \ge b:\quad Q^{(p,q)} = (-1)^q\sum_r \binom{p}{r}\frac{e!}{(e-r)!}\sum_m c^{(p+q-r)}_{jm}(b)\,D^{e-r}_{im},$$

and the mirror form in $i$ for $a < b$, where $\partial_x^s(x^je^{-bx^2}) = \sum_m c^{(s)}_{jm}x^me^{-bx^2}$ and $D^e_{ij}$ is the extended table of $\int f_i g_j x_O^e$ (up to $K$ extra powers on either side, $K$ the derivative order of the kind; the 1-D kinetic factor is $-\tfrac12 Q^{(2,0)}$ of the overlap). Differentiating the tight function instead cancels by about $\sqrt{\max/\min}$ to $\max/\min$ of the exponents: before W52 Q34 the balanced forms ($-\int f_1g_1$ etc.) and the auxiliary-shell kinetic and multipole first derivatives reached 3e-9 of the block (audit Q35, finding G1). For $l_a, l_b \le 3$ the overlap derivative stays in the compile-time pass (`der_factor`, the same choice with one extra power).

Source: `src/integrals/one_body_gh.cpp` lines 622–635
```cpp
            for (int k = 0; k < nq; ++k) {
              const int p = qs[k].p, q = qs[k].q;
              vd va = simd::set1(0.0), vb = va;
              double ff = 1.0;  // e! / (e - r)!
              for (int rr = 0; rr <= std::max(p, q) && rr <= e; ++rr) {
                if (rr <= q) va = va + simd::set1(kBin[q][rr] * ff) * FA(p + q - rr, e - rr);
                if (rr <= p) vb = vb + simd::set1(kBin[p][rr] * ff) * FB(p + q - rr, e - rr);
                ff *= e - rr;
              }
              if (p & 1) va = -va;
              if (q & 1) vb = -vb;
              simd::store(Q + ((sz(d) * sz(nq) + sz(k)) * sz(NT) + sz((e * NA + i) * NB + j)) * W,
                          simd::select(sideA, va, vb));
            }
```

**Error.** All formulas are exact. A centre obtained by translational invariance carries the absolute rounding of the computed centres (about $10^{-16}(|\partial_A| + |\partial_C|)$ elementwise, never amplified); elements far below the natural scale have no relative accuracy (`verification.md`, limitations). Measured: first derivatives, one-electron at most 2e-11; Coulomb and int abc at most 1e-11 (`verification.md` table).

**Effect.** `benchmarks.md` "d/E" (derivative time over energy time, same library): bite 1.7 (`int1e_ipovlp`), 2.0 (`int2e_ip1` water/cc-pVTZ), 1.8–1.9 (`int3c2e_ip1`/`ip2`), against libcint 1.7, 2.2, 2.2. bite's d/E is higher than libcint's for `ipkin` (3.8 vs 1.9; measured with the auxiliary-shell method that kinetic_deriv used before W52 Q34) and `ipnuc` (3.9 vs 2.2, auxiliary-shell method).

### 12. Workspaces and memory layout inside the kernels

#### Arena allocator

**Problem.** Kernels need many temporaries of class-dependent size. `malloc` per call costs time and fragments memory under threads.

`Workspace` is a per-thread pointer-bump arena with stack discipline: take a mark, allocate, release to the mark (`Workspace::Scope` does this RAII-style). Growth adds a block and never moves existing allocations. When the arena is released completely and consists of several blocks, they are merged into one block of the combined size, so after warm-up no heap allocation happens. Every allocation is 64-byte aligned and rounded up to a multiple of 8 doubles. Memory is not initialised; a debug build with `-DBITE_POISON_WORKSPACE` fills every allocation with a NaN (`=2`: the finite value −1.35e250), so that a read of workspace memory no kernel wrote gives a wrong result instead of passing by chance (used for backlog F3).

Source: `src/integrals/workspace.hpp` lines 103–111
```cpp
  double* alloc(std::size_t n) {
    // sizes beyond any addressable arena (e.g. a negative int cast to size_t) must not wrap around in the
    // rounding below or in n * sizeof(double): fail like an allocation failure instead
    if (n > kMaxDoubles) throw std::bad_alloc();
    n = (n + 7) & ~std::size_t{7};
    if (n == 0) n = 8;
    if (blocks_.empty() || blocks_[cur_].size - used_ < n) return alloc_slow(n);
    double* p = blocks_[cur_].ptr + used_;
    used_ += n;
```

`alloc_slow` moves to the next block if it is large enough, else drops the blocks after the current one and adds one of twice the current capacity (at least 128 KiB, at least the request). An arena may track its high-water mark (`set_tracking`, or constructed under a `kernel::TrackPeaks`, as in the probe of the scratch estimate `bite::workspace_bytes`): then a block's fast-path `size` is the highest end reached in it (`real` is its true size), so only an allocation that raises the mark takes `alloc_slow`, which records it; `filled` keeps what was allocated from a block when the arena moved on, so unused tails do not count. An untracked arena runs exactly the code above and the unchanged `release()`: a compare per `alloc()` or per `release()` made the three-centre kernel benchmarks 1–2 % slower; `alloc_slow` is kept out of line (inlined, the water (ab|P) benchmark was 3–5 % slower). Under `set_limit(n)` (a call with `ExecOptions::workspace_bytes_max`) the arena grows only by about the request and never beyond `n` doubles, else it throws `workspace_limit_error` (guide section 11.2).

Kernels usually make one allocation and carve it into all buffers, each part rounded up to 8 doubles (`r8`) so that 64-byte alignment is kept (e.g. `coulomb_2c3c.cpp` lines 223–227).

**Layout rules used throughout.** Lane arrays are SoA with strides padded to 8 (one cache line, 1/2/4 vectors at widths 4/2/1). Row counts of $E$ are padded to multiples of 4 (`nrows_pad`) with zero rows, so the GEMM tiles need no remainder handling in that dimension. Batch $R$ tables are `[h][lane]` with the lane fastest. Batch sizes are bounded by soft budgets (e.g. 4c: $R$ 16384 and $W$ 65536 doubles per batch, at most 256 lanes; 3c list: section 9). The hot loops keep bounds in locals and use `__restrict`, because clang-cl compiles with `-fno-strict-aliasing` (comment in several kernel files).

**Plan caches.** Index plans and recipes (block, gather, derivative plans, ket tables) are built on first use and kept for the process lifetime. Lookup is lock-free (acquire load of an atomic pointer); construction takes a mutex and double-checks.

#### Size limits (defects D3–D5)
- **D3** (`workspace.hpp`): requests above $2^{58}$ doubles (`kMaxDoubles`) throw `std::bad_alloc`. Before, $(n+7)\,\&\,\sim7$ and $n\cdot$`sizeof(double)` could wrap a huge request (for example a negative `int` cast to `size_t`) to a tiny block.
- **D4**: huge general contractions overflowed `int` sizes. `Basis` now throws `std::invalid_argument` when `ncontr * ncart(l)` does not fit in `int`, and `make_shell_pair_data` throws `std::length_error` when the function-pair count exceeds `INT_MAX/8` (derivative views use $6\,n_\mathrm{rows}$):

Source: `src/integrals/pair_data.cpp` lines 636–640
```cpp
  // row counts are int (derivative views use 6 * nrows): refuse pairs whose function-pair count cannot be
  // represented instead of wrapping around (huge general contractions)
  if (static_cast<long long>(d.ncontr_a) * d.nfa * d.ncontr_b * d.nfb > std::numeric_limits<int>::max() / 8)
    throw std::length_error("bite::kernel::make_shell_pair_data: shell pair has too many function pairs");
  d.nrows = d.ncontr_a * d.nfa * d.ncontr_b * d.nfb;
```

- **D5** (driver level, `drivers.cpp`, `deriv_drivers.cpp`): `coulomb_4c` with $n_\mathrm{bf} > 65535$ and `coulomb_4c_deriv` with $n_\mathrm{bf} > 40000$ throw `std::length_error` instead of wrapping $n_\mathrm{bf}^4$ in `size_t`.

**Error.** Not applicable (no numerical effect). Results do not depend on the workspace state.

## Part 2 – drivers, screening and contracted routines

### 1. Driver structure

#### 1.1 What a tensor driver does around the kernels

**Problem.** A kernel (part 1) computes one shell block, such as $(ab|P)$ for one orbital shell pair and one auxiliary shell. A whole tensor needs millions of such calls. The driver has to choose which blocks to compute, write them into the caller's layout, fill symmetric partners, and do this on many threads without changing a single bit of the result.

**Mathematics.** Shell blocks are indexed by shells $a \ge b$ (orbital), $P$ (auxiliary) and, for four-index tensors, pairs $(ab) \ge (cd)$. Only unique tuples are computed. The real-valued kernels give the symmetries

$$ (\mu\nu|P) = (\nu\mu|P), \qquad (\mu\nu|\lambda\sigma) = (\nu\mu|\lambda\sigma) = (\mu\nu|\sigma\lambda) = (\lambda\sigma|\mu\nu) = \dots $$

(eight images for $(ab|cd)$, two for $(ab|P)$, two for symmetric two-index operators). The unique pair index of the packed layouts is $\mathrm{pair}(\mu,\nu) = \mu(\mu+1)/2 + \nu$ for $\mu \ge \nu$ (`packed_pair_index` in `include/bite/drivers.hpp`).

Every driver follows the same steps: build shell tables (`Shells`: views, block dimensions, offsets); build the shell-pair data (part 1) or one-centre data once per call, in parallel (`PairTable`, `OneCentreTable`), with the Schwarz factors if screening is on; decide per block "compute" or "exact zero" (section 2); cut the unique tuples into cost-balanced tasks (section 6); let each task write its block and all symmetric images straight into the output, so every output element is written once.

**Code.** The two-index loop (`run2`, used for overlap, kinetic, nuclear, multipole and $(P|Q)$):

Source: `src/drivers/drivers.cpp` lines 157–178
```cpp
    for (size_t j = tk.begin; j < tk.end; ++j) {
      const ShellView& sb = B.v[j];
      const size_t dj = B.dim[j];
      st.blk.resize(nc * di * dj);
      double* blk = st.blk.data();
      const bool zero = skip(i, j);
      if (zero)
        std::fill(st.blk.begin(), st.blk.end(), 0.0);
      else
        fn(i, j, st.ws, blk);
      const bool diag = sym && i == j;
      for (size_t c = 0; c < nc; ++c) {
        double* b = blk + c * di * dj;
        if (diag)  // exact symmetry inside the diagonal block: lower triangle is the master
          for (size_t x = 0; x < di; ++x)
            for (size_t y = x + 1; y < dj; ++y) b[x * dj + y] = b[y * dj + x];
        double* o = out + c * na * nb;
        for (size_t x = 0; x < di; ++x) std::memcpy(o + (sa.offset + x) * nb + sb.offset, b + x * dj, dj * sizeof(double));
        if (sym && !diag)
          for (size_t x = 0; x < di; ++x)
            for (size_t y = 0; y < dj; ++y) o[(sb.offset + y) * nb + sa.offset + x] = b[x * dj + y];
      }
```

A task is one row shell $i$ and a range of partner shells $j$. The block buffer `st.blk` belongs to the thread (section 7). A screened block is filled with exact zeros, not left untouched, so the caller's buffer never needs pre-zeroing. Inside a diagonal block ($i = j$) the upper triangle is overwritten by the lower one. The kernel's two triangles agree only to rounding; after this copy the output is exactly symmetric. Off-diagonal blocks are written once in row order (contiguous `memcpy` rows) and once transposed.

#### 1.2 Three-index layouts and symmetry in $(ab|P)$

The three-index drivers (`ThreeCentre` in `drivers.cpp`) have three layouts: dense `[mu][nu][P]` ($n^2 n_{aux}$ doubles), packed `[pair(mu>=nu)][P]` ($n(n+1)/2 \cdot n_{aux}$), and a shell-pair list (one block `[mu in i][nu in j][P]` per listed pair, `coulomb_3c_pairs`). The rows of the work are the unique orbital pairs $i \ge j$. A task holds one pair and a range of auxiliary shells; all of its columns go into a row buffer `buf[row][col]` with row $= x\,d_j + y$.

Source: `src/drivers/drivers.cpp` lines 484–505
```cpp
      if (diag)  // exact symmetry in (mu, nu): lower triangle is the master
        for (size_t x = 0; x < di; ++x)
          for (size_t y = x + 1; y < dj; ++y) std::memcpy(buf + (x * dj + y) * ncols, buf + (y * dj + x) * ncols, ncols * sizeof(double));
// ...
      switch (layout) {
        case Layout3::Dense:
          for (size_t x = 0; x < di; ++x) {
            const double* src = buf + x * dj * ncols;
            if (ncols == m)  // rows (mu, nu..nu+dj) are contiguous in the output
              put(out + ((sa.offset + x) * n + sb.offset) * m, src, dj * m);
            else
              for (size_t y = 0; y < dj; ++y) put(out + ((sa.offset + x) * n + sb.offset + y) * m + col0, src + y * ncols, ncols);
            if (!diag)
              for (size_t y = 0; y < dj; ++y) put(out + ((sb.offset + y) * n + sa.offset + x) * m + col0, src + y * ncols, ncols);
          }
          break;
```

In the dense layout the pair $(i, j)$ is written twice: once at $[\mu][\nu]$ and once at $[\nu][\mu]$, both from the same buffer row, so mirror elements are bit-identical. If a task covers all auxiliary shells (`ncols == m`), the $d_j$ rows $(\mu, \nu..\nu+d_j)$ are one contiguous run of $d_j m$ doubles and go out in one call. The packed case (lines 506–516) writes each row $x$ once at `packed_pair_index(mu, ...)`; for a diagonal pair only $y \le x$ is written (`ymax = x + 1`), so only $\nu \le \mu$ is stored. `put` is either `memcpy` or a streaming copy (section 7.4). The pair-list layout copies the buffer to `out + pair_off[r]` unchanged; diagonal pairs then hold the full symmetric block (`drivers.hpp`).

#### 1.3 Four-index symmetry: canonical representatives

For $(ab|cd)$ the unique quartets are bra pair $p$ and ket pair $q \le p$ in the natural pair order $p = i(i+1)/2 + j$. When shells coincide ($i = j$, $k = l$ or $p = q$) one kernel block contains several elements of the same permutation orbit. The kernel computes each of them separately, so they differ by rounding. `canonicalise4` replaces every element by its orbit representative:

Source: `src/drivers/drivers.cpp` lines 585–597
```cpp
  for (size_t a = 0; a < di; ++a)
    for (size_t b = 0; b < dj; ++b)
      for (size_t c = 0; c < dk; ++c)
        for (size_t d = 0; d < dl; ++d) {
          size_t A = a, B = b, C = c, D = d;
          if (ij && A < B) std::swap(A, B);
          if (kl && C < D) std::swap(C, D);
          if (pq && A * dj + B < C * dl + D) {
            std::swap(A, C);
            std::swap(B, D);
          }
          dst[((a * dj + b) * dk + c) * dl + d] = src[((A * dj + B) * dk + C) * dl + D];
        }
```

The representative is the lower triangle of each equal-shell pair and the larger bra index first. After this step all eight images of an element carry the same bits. The dense tensor is then assembled from these blocks (section 7.3).

**Error.** Exact. Symmetric filling only copies values; no arithmetic is added.

**Effect.** `docs/benchmarks.md`, single thread: `(ab|P)` with the a>=b packed layout, benzene/def2-TZVP+jkfit, 106 ms against 215 ms for libcint (ratio 0.49); dense $(ab|P)$ benzene/def2-SVP+jkfit ratio 0.43; $(ab|cd)$ ratios 0.43–0.56. These ratios include the kernels of part 1; the symmetry use alone was not measured separately.

### 2. Rigorous Schwarz screening

**Problem.** In extended molecules most shell blocks are negligible. Computing them costs time; skipping them must not change any element by more than a stated amount. The drivers skip a block only if a rigorous upper bound of every element is below the threshold $\tau$.

#### 2.1 The bounds

**Mathematics.** All three operators $g(r_{12}) = 1/r_{12}$, $\mathrm{erf}(\omega r_{12})/r_{12}$, $\mathrm{erfc}(|\omega| r_{12})/r_{12}$ are positive semidefinite kernels (header comment of `src/drivers/screening.hpp`, tested in `tests/properties/test_bounds.cpp`). The Cauchy–Schwarz inequality for the inner product $(f|h) = \iint f(1) g(r_{12}) h(2)$ gives

$$ |(\mu\nu|\lambda\sigma)| \le \sqrt{(\mu\nu|\mu\nu)}\,\sqrt{(\lambda\sigma|\lambda\sigma)} \le Q_{ab} Q_{cd}, \qquad Q_{ab} = \Big(\max_{\mu\nu \in ab} (\mu\nu|\mu\nu)\Big)^{1/2}, $$

and in the same way $|(\mu\nu|P)| \le Q_{ab} Q_P$ and $|(P|Q)| \le Q_P Q_Q$ with $Q_P = (\max_{f \in P} (f|f))^{1/2}$. This is the textbook Schwarz bound. The code uses the maximum diagonal element over the whole shell block, so one number bounds every element of the block.

For the three-centre overlap ⟨abP⟩ there is no Schwarz inequality of this form. The code uses Gaussian envelopes instead. For every function $f$ of a shell with centre $C$,

$$ |f(\mathbf r)| \le M\, e^{-\alpha |\mathbf r - \mathbf C|^2}, $$

derived from three facts: the angular part is bounded by $c_l r^l$ ($c_l = \sqrt{(2l+1)/4\pi}$ for orthonormal real solid harmonics, 1 for cartesian functions); $r^l e^{-a r^2} \le (l/(2e\delta a))^{l/2} e^{-(1-\delta) a r^2}$ (the maximum of $r^l e^{-\delta a r^2}$ is at $r^2 = l/(2\delta a)$), with $\delta = 0.2$ for $l > 0$ and $\delta = 0$ for $l = 0$; and $\sum_p |c_{kp}| e^{-a_p r^2} \le (\sum_p |c_{kp}|)\, e^{-a_{\min} r^2}$. Hence

$$ M = c_l \max_k \sum_p |c_{kp}| \Big(\frac{l}{2e\delta a_p}\Big)^{l/2}, \qquad \alpha = (1-\delta)\, a_{\min}. $$

The product of two envelopes is one Gaussian (Gaussian product theorem): $|a(\mathbf r) b(\mathbf r)| \le W e^{-p|\mathbf r - \mathbf P|^2}$ with $p = \alpha_a + \alpha_b$, $\mathbf P = (\alpha_a \mathbf A + \alpha_b \mathbf B)/p$, $W = M_a M_b e^{-\alpha_a\alpha_b R_{AB}^2/p}$. Two bounds follow:

$$ |\langle abc \rangle| \le W M_c \Big(\frac{\pi}{p+\gamma}\Big)^{3/2} \exp\!\Big(-\frac{p\gamma}{p+\gamma} |\mathbf P - \mathbf C|^2\Big), \qquad \gamma = \alpha_c, $$

$$ Q_{ab} \le Q^{\mathrm{env}}_{ab} = W \Big(\frac{2\pi^{5/2}}{p^2 \sqrt{2p}}\Big)^{1/2}. $$

The second one uses $0 \le g(r_{12}) \le 1/r_{12}$ for all three operators and the self-repulsion $2\pi^{5/2}/(p\,p\sqrt{p+p})$ of $e^{-p r^2}$.

**Code.** Exact Schwarz factors:

Source: `src/drivers/screening.cpp` lines 92–112
```cpp
double schwarz_pair(const kernel::ShellPairData& ab, double omega, kernel::Workspace& ws) {
  if (ab.nprim == 0) return 0.0;
  kernel::Workspace::Scope scope(ws);
  const std::size_t n = static_cast<std::size_t>(ab.nrows);
  double* dg = ws.alloc(n);
  kernel::coulomb_4c_diag(ab, omega, ws, dg);  // diagonal of (ab|ab) only, no primitive-quartet screening
  double m = 0.0;
  for (std::size_t r = 0; r < n; ++r) m = std::max(m, std::fabs(dg[r]));
  return std::sqrt(m);
}

double schwarz_aux(const kernel::ShellPairData& p, double omega, kernel::Workspace& ws) {
  if (p.nprim == 0) return 0.0;
  kernel::Workspace::Scope scope(ws);
  const std::size_t n = static_cast<std::size_t>(p.ncontr_a) * static_cast<std::size_t>(p.nfa);
  double* blk = ws.alloc(n * n);
  kernel::coulomb_2c(p, p, omega, ws, blk);
  double m = 0.0;
  for (std::size_t r = 0; r < n; ++r) m = std::max(m, std::fabs(blk[r * n + r]));
  return std::sqrt(m);
}
```

$Q_{ab}$ comes from `coulomb_4c_diag`, which computes only the diagonal $(\mu\nu|\mu\nu)$ of the block, from the same pair data the integrals use, and without primitive-quartet screening. $Q_P$ is the diagonal of the full $(P|P)$ block. Both are computed with the `omega` of the call. Because the bound is built from the same pair data as the integrals, it bounds the computed integrals, not only the exact ones (header of `screening.hpp`).

The envelope height $M$ (and the far-field moment of section 3) is computed per shell in `shell_envelope` (`screening.cpp` lines 24–69), exactly as in the formula above; primitives with zero coefficient in every contraction are ignored for $a_{\min}$.

#### 2.2 Which Q values are computed where

| driver | bound | Q values |
|---|---|---|
| `coulomb_2c` | $Q_P Q_Q$ | exact $Q_P$ for every auxiliary shell (`OneCentreTable`) |
| `coulomb_3c*` | $Q_{ab} Q_P$ | exact $Q_P$; $Q_{ab}$ = envelope bound, replaced by the exact value where needed |
| `overlap_3c*` | envelope product bound | no Q; envelopes only |
| `coulomb_4c` | $Q_{ab} Q_{cd}$ | exact $Q_{ab}$ for every pair (`PairTable`) |
| one-electron drivers | none | never screened |

For `coulomb_3c` the exact $Q_{ab}$ costs one diagonal $(ab|ab)$ block per pair. The code avoids most of them:

Source: `src/drivers/drivers.cpp` lines 268–289
```cpp
      // Schwarz factors of the orbital pairs: the envelope bound Q_env >= Q_ab is free; the exact Q_ab
      // (one diagonal (ab|ab) block) is computed only where it can change a screening decision, i.e.
      // Q_env max_P Q_P >= tau > Q_env min_P Q_P (Estimate mode: wherever Q_env max_P Q_P >= tau).
      std::vector<double> qenv;
      double qpmin = 0.0, qpmax = 0.0;
      if (scr) {
        qenv.resize(pairs.size());
        for (size_t p = 0; p < pairs.size(); ++p)
          qenv[p] = drv::schwarz_envelope(drv::pair_envelope(envO[pairs[p].i], envO[pairs[p].j]));
        if (!aux->q.empty()) {
          qpmin = *std::min_element(aux->q.begin(), aux->q.end());
          qpmax = *std::max_element(aux->q.begin(), aux->q.end());
        }
      }
      qab = std::move(qenv);
      if (scr)
        parallel_for(pairs.size(), nt, [&](size_t p, ThreadState& st) {
          if (!(qab[p] * qpmax >= tau && (estimate || qab[p] * qpmin < tau))) return;
          Workspace::Scope s(st.ws);
          const kernel::ShellPairData pd = kernel::make_shell_pair_data(O.v[pairs[p].i], O.v[pairs[p].j], O.ang, st.ws);
          qab[p] = drv::schwarz_pair(pd, opt.omega, st.ws);
        });
```

Three cases per pair. (a) $Q^{\mathrm{env}}_{ab} \max_P Q_P < \tau$: every block of the pair is skipped already; no exact value is needed. (b) $Q^{\mathrm{env}}_{ab} \min_P Q_P \ge \tau$: with the envelope value no block of the pair is skipped. The code keeps the envelope value. The exact $Q_{ab}$ is smaller and could skip some blocks, so this case trades a few skips for one fewer diagonal block; it stays rigorous because $Q^{\mathrm{env}} \ge Q$. (c) Otherwise the exact value is computed. In Estimate mode (section 3) the exact value is computed in cases (b) and (c), because the estimate starts from $Q_{ab} Q_P$.

The per-block decision walks auxiliary shells grouped by centre:

Source: `src/drivers/drivers.cpp` lines 338–352
```cpp
    for (const Group& g : groups) {
      if (kind == Kind3::Coulomb) {
        if (qab * g.qmax < tau) continue;
        for (size_t k = g.b; k < g.e; ++k) {
          const double qp = aux->q[k];
          if (qab * qp < tau) continue;
          if (estimate && drv::estimate_3c(pe, qab, envX[k], qp, opt.omega, tau) < tau) continue;
          push(k);
        }
      } else {
        if (drv::overlap3_bound(pe, g.env) < tau) continue;
        for (size_t k = g.b; k < g.e; ++k)
          if (drv::overlap3_bound(pe, envX[k]) >= tau) push(k);
      }
    }
```

A group is a run of consecutive auxiliary shells on the same centre. Its Coulomb bound uses $\max Q_P$ of the group; its overlap bound uses the largest $M$ and the smallest $\alpha$ of the group, an envelope that dominates every member. A whole group is rejected with one test. The survivors are stored as runs of shell indices and cut into segments of at most `kSegShells = 8` computed shells (`segments_of`); these segments are the items of the task planner (section 6).

`coulomb_3c_significant_pairs` returns the pairs that have at least one surviving block (`significant[r]`).

#### 2.3 Threshold and guarantee

The threshold is `Screening::threshold`, default `1e-14` (`include/bite/drivers.hpp`), absolute, in the natural unit of the integral. The effective value is computed by `screen_threshold` in `drivers.cpp` (and the copies in `contracted_detail.hpp` and `deriv_drivers.cpp`): it is 0, meaning "off", if `enabled` is false, the threshold is $\le 0$ or $+\infty$. A NaN threshold with `enabled` set is rejected with `std::invalid_argument` at the entry point (`drv::check_screening`, `drivers/options_check.hpp`), which also checks `omega` (finite, $|\omega| \le$ `max_abs_omega` $= 10^{100}$). `Screening::off()` sets `enabled = false`; every unique tuple is then computed.

**Error.** Thresholded. A skipped block satisfies (bound) $< \tau$, and the bound holds for every element, so

$$ |\text{screened} - \text{unscreened}| < \tau \quad \text{for every output element,} $$

up to the rounding of the bound itself (about $10^{-16}$ relative, `drivers.hpp`). Blocks that are computed come from the same kernel call as without screening and are bit-identical to the unscreened ones. `docs/verification.md` reports that screening errors in the stress runs (rigorous and estimate, thresholds 1e-14, 1e-10, 1e-8) stayed below the documented bounds.

### 3. Estimate mode for $(ab|P)$

**Problem.** The Schwarz bound $Q_{ab} Q_P$ does not decay with the distance between the pair and $P$. For 1/r the true integral decays like $R^{-(l_P+1)}$, and for erfc it vanishes once the attenuated potential of $P$ no longer reaches the pair. `Screening::Mode::Estimate` adds a distance-dependent, non-rigorous estimate for the Coulomb three-index drivers.

**Mathematics.** The method follows the SQV$_l$ idea of Hollman, Schaefer and Valeev with the Valeev/Shiozaki fix for contracted kets (header of `screening.hpp`). With the bra pair envelope ($W$, $p$, $\mathbf P_{ab}$, $S_{ab} = W(\pi/p)^{3/2} \ge \int |a||b|$) and the auxiliary envelope ($\alpha_P$, centre $\mathbf C$):

$$ L = \ln\frac{Q_{ab} Q_P}{\tau}, \qquad r_{ab} = \sqrt{L/p}, \qquad r_P = \sqrt{L/\gamma}, \qquad \gamma = \begin{cases} \alpha_P & \omega = 0 \\ \alpha_P\omega^2/(\alpha_P + \omega^2) & \omega \ne 0 \end{cases} $$

$r_{ab}$ and $r_P$ are the radii at which the envelopes fall to $\tau/(Q_{ab}Q_P)$ of their peak, so the tails cut off are themselves at the threshold scale. For $\omega \ne 0$ the attenuated potential of $P$ behaves like a Gaussian of exponent $\gamma$. With $R = |\mathbf P_{ab} - \mathbf C|$:

$$ \mathrm{est}_{abP} = \begin{cases} Q_{ab} Q_P & R - r_{ab} \le r_P \text{ (distributions overlap)} \\ 0 & \omega < 0 \text{ (erfc) and separated} \\ \min\!\Big(Q_{ab}Q_P,\ \dfrac{S_{ab}\, m_P}{(R - r_{ab})^{l_{\mathrm{eff}}+1}}\Big) & \text{otherwise.} \end{cases} $$

$m_P$ bounds the far field of the lowest multipole of $P$. For a spherical shell $l_{\mathrm{eff}} = l$ and

$$ m_P = \sqrt{\frac{4\pi}{2l+1}}\ \max_k \sum_p |c_{kp}|\,\frac{\Gamma(l+3/2)}{2\,a_p^{\,l+3/2}}, $$

which is $\int_0^\infty r^{2l+2} e^{-a r^2} dr$ per primitive, i.e. the $2^l$-pole moment of $r^l Y_{lm}$ times a sum of absolute primitive moments. For a cartesian shell the code takes $l_{\mathrm{eff}} = l \bmod 2$, prefactor $4\pi/\sqrt{2l_{\mathrm{eff}}+1}$ and the power $(l + l_{\mathrm{eff}} + 3)/2$ (`shell_envelope`, `mpow`, `mpref`). A block is skipped if $\mathrm{est} < \tau$.

**Code.**

Source: `src/drivers/screening.cpp` lines 114–129
```cpp
double estimate_3c(const PairEnvelope& ab, double qab, const Envelope& p, double qp, double omega,
                   double threshold) {
  const double schwarz = qab * qp;
  if (!(schwarz > threshold) || threshold <= 0.0) return schwarz;
  const double L = std::log(schwarz / threshold);
  const double r_ab = std::sqrt(L / ab.p);
  double g = p.alpha;
  if (omega != 0.0) g = g * omega * omega / (g + omega * omega);
  const double r_p = std::sqrt(L / g);
  const double R = std::sqrt(dist2(ab.P, p.C));
  const double Rp = R - r_ab;
  if (Rp <= r_p) return schwarz;
  if (omega < 0.0) return 0.0;  // short-range potential of P has decayed over the bra
  const double est = ab.S * p.moment / std::pow(Rp, p.l_eff + 1);
  return std::min(schwarz, est);
}
```

The estimate is called only for blocks that already pass the Schwarz test (line 344 of `drivers.cpp`, shown in section 2.2). It can only remove further blocks. The estimate is never larger than $Q_{ab}Q_P$.

**Where it applies.** `coulomb_3c`, `coulomb_3c_packed`, `coulomb_3c_pairs` and `coulomb_3c_significant_pairs` (`estimate` is set only for `Kind3::Coulomb`). All other drivers, including the density-contracted ones, `build_jk` and the derivative drivers, treat Estimate as Rigorous.

**Error.** Not guaranteed. `drivers.hpp` reports the measured maximum error in `tests/unit/test_screening.cpp` (water dimer 10 Å apart, decane, benzene / def2-SVP + jkfit; 1/r, erf, erfc with $|\omega| = 0.3$; thresholds 1e-14, 1e-10, 1e-8): at most $1.0\,\tau$; the test enforces $10\,\tau$, the documented limit. It is least tight for very diffuse auxiliary functions and for cartesian high-$l$ auxiliaries. `docs/verification.md` describes one stress case (erfc, $\omega = -1000$, raw diffuse auxiliary) that first looked like a violation; with the direct erfc evaluation its screening error is $8\times10^{-21}$ against an allowed $10^{-13}$, and the earlier value was rounding noise in the reference.

### 4. Screening in the derivative drivers

**Problem.** The ip1 derivative tensors $\partial(\mu\nu|P)/\partial A$ and $\partial(\mu\nu|\lambda\sigma)/\partial A$ are 3 times larger than the energy tensors and each block is more expensive. The Schwarz factors of the undifferentiated functions do not bound derivatives. The derivative drivers use bounds of the differentiated functions.

**Mathematics.** For a cartesian Gaussian, $\partial_{A_x} (x-A_x)^i e^{-a|\mathbf r-\mathbf A|^2} = 2a (x-A_x)^{i+1}e^{\dots} - i (x-A_x)^{i-1} e^{\dots}$. So the centre derivative of a shell of angular momentum $l$ is a combination of an $l+1$ shell ("plus", coefficients $2a\,c$) and an $l-1$ shell ("minus") with weight $i \le l$. A spherical function is a combination of cartesian ones with row sums $r_s = \max_m \sum_c |C_l[m][c]|$ ($r_s = 1$ for cartesian shells). This gives (`deriv_drivers.cpp`, `DerivEnv`):

$$ |\partial_{A_x} f| \le r_s\big(M_+ e^{-\alpha_+|\mathbf r-\mathbf A|^2} + l\, M_- e^{-\alpha_-|\mathbf r-\mathbf A|^2}\big), $$

and every bound used here is linear in the envelope height, so a derivative bound is $r_s(\text{bound}_+ + l\,\text{bound}_-)$. The drivers use

$$ \Big|\frac{\partial (ab|P)}{\partial A}\Big|, \Big|\frac{\partial (ab|P)}{\partial B}\Big| \le Q^d_{ab} Q_P, \qquad Q^d_{ab} = \max(\|\partial_A a\, b\|, \|a\, \partial_B b\|), $$

$$ \Big|\frac{\partial (ab|P)}{\partial C}\Big| \le Q_{ab} Q^d_P, \qquad Q^d_P = r_s\big(Q(P_+) + l\,Q(P_-)\big), $$

$$ \Big|\frac{\partial (ab|cd)}{\partial A}\Big|, \Big|\frac{\partial (ab|cd)}{\partial B}\Big| \le Q^d_{ab} Q_{cd}, \qquad \Big|\frac{\partial (ab|cd)}{\partial C}\Big|, \Big|\frac{\partial (ab|cd)}{\partial D}\Big| \le Q_{ab} Q^d_{cd}, $$

where $\|x\| = (x|x)^{1/2}$ is the Coulomb norm (Schwarz again). For the three-centre overlap the envelope bound of section 2.1 is applied with the $l\pm1$ envelopes of the differentiated shell.

**Code.** The four-index driver computes exact $Q$ and $Q^d$ from the derivative views of the same pair data:

Source: `src/drivers/deriv_drivers.cpp` lines 438–449
```cpp
  // Screening (as coulomb_4c): |d(ab|cd)/dA|, |d/dB| <= Qd_ab Q_cd and |d/dC|, |d/dD| <= Q_ab Qd_cd with the exact
  // Schwarz factors Q (plain pair) and Qd = max(||dA a b||, ||a dB b||) (derivative views of the same pair data);
  // a quartet is written as exact zeros when all four bounds are below the threshold.
  const double tau = screen_tau(opt);
  const bool scr = tau > 0.0;
  std::vector<double> qs(scr ? np : 0), qds(scr ? np : 0);
  if (scr)
    drv::parallel_for(np, opt.nthreads, [&](size_t p, ThreadState& st) {
      qs[p] = view_schwarz(tab.d[p].base, opt.omega, st.ws);
      qds[p] = std::max(view_schwarz(tab.d[p].da, opt.omega, st.ws), view_schwarz(tab.d[p].db, opt.omega, st.ws));
    });
  auto skip = [&](size_t p, size_t r) { return scr && std::max(qds[p] * qs[r], qs[p] * qds[r]) < tau; };
```

`view_schwarz` runs `coulomb_4c_diag` on a derivative view `[x][row]`, so the maximum runs over all three directions. In the three-index derivative driver (`run3_ip`) $Q^d_{ab}$ starts from the envelope bound (`schwarz_deriv_envelope`) and is replaced by the minimum of the envelope and the exact value only where $Q^d \max Q_P \ge \tau > Q^d \min Q_P$, the same rule as in section 2.2. $Q^d_P$ is computed exactly from one-centre data of the cartesian $P_\pm$ shells.

**Error.** Thresholded and rigorous: a block is written as exact zeros only if every derivative element it holds is bounded by less than $\tau$, so $|\text{screened} - \text{unscreened}| < \tau$ per element (`derivatives.hpp`). This applies to `coulomb_3c_deriv_orb/_aux`, `overlap_3c_deriv_orb/_aux` and `coulomb_4c_deriv`. The one-electron and `coulomb_2c` derivative drivers and the overlap, kinetic, nuclear and `coulomb_2c` gradient helpers compute every block. `coulomb_3c_gradient` is covered in section 5.3.

### 5. Density-weighted screening

**Problem.** In a contraction such as $\gamma_P = \sum_{\mu\nu} D_{\mu\nu}(\mu\nu|P)$ a block matters only through its product with the density or coefficients. Where the density block is small, larger integrals can be skipped with the same effect on the result.

#### 5.1 Contracted three-index drivers

**Mathematics.** For a block (pair $ab$, auxiliary shell $P$) with rigorous bound $B_{abP}$ ($Q_{ab}Q_P$ for the Coulomb metric, the envelope bound for the overlap metric) the weight is

$$ w = \max_{d}\max_{\mu\nu \in ab} |D^{(d)}_{\mu\nu} + D^{(d)}_{\nu\mu}| \ (\gamma;\ |D_{\mu\nu}| \text{ for } a = b), \qquad w = \max_d \max_{f \in P} |c^{(d)}_f| \ (J). $$

The block is skipped if $B_{abP} < \tau$ or $B_{abP}\,w < \tau$, i.e. if $B_{abP}\min(1, w) < \tau$.

**Code.**

Source: `src/drivers/contracted_3c.cpp` lines 251–258
```cpp
  /// Is block (pair r, auxiliary shell k) computed?
  bool compute_block(size_t r, size_t k, const drv::PairEnvelope& pe) const {
    if (tau <= 0.0) return true;
    const double w = mode == Mode::Gamma ? std::min(1.0, wpair[r]) : std::min(1.0, wP[k]);
    if (w == 0.0) return false;
    const double bound = metric == FitMetric::Coulomb ? qab[r] * aux->q[k] : drv::overlap3_bound(pe, envX[k]);
    return bound * w >= tau;
  }
```

Before the main loop the constructor of `Contract3` drops whole pairs: with $x_{\max}$ the largest auxiliary factor ($Q_P$, times $\min(1, w_P)$ for $J$), a pair is dropped if $Q^{\mathrm{env}}_{ab}\,x_{\max}\,\min(1,w) < \tau$; the exact $Q_{ab}$ is computed only if the envelope does not already keep every block (the same three cases as in section 2.2; here the stored value is $\min(Q^{\mathrm{env}}, Q)$). A pair whose density block is exactly zero has $w = 0$ and no block of it is computed, also if the threshold would otherwise keep it.

**Error.** For a skipped block, if $w \le 1$ the contribution to one $\gamma$ element is at most $n_{\mathrm{rows}}\, w\, B < n_{\mathrm{rows}}\tau$; if $w > 1$, $B < \tau$ and the contribution is below $n_{\mathrm{rows}}\, w\,\tau$. This is the statement of `density_fitting.hpp`: each skipped block changes an element by at most $n_{\mathrm{func}}\,\tau\max(1, w)$ ($n_{\mathrm{func}}$ = functions of the pair for $\gamma$, of $P$ for $J$). Measured deviation from the unscreened contraction relative to $\max|\text{result}|$ at the default threshold (`tests/ref/test_contracted_3c.cpp`: water, benzene, decane, Fe(CO)$_5$, water dimer 10 Å; SVP/TZVP + jkfit): Coulomb $\le 3\times10^{-15}$, overlap $\le 2.2\times10^{-14}$ (decane); at thresholds 1e-12 / 1e-9 the absolute error is $\le 5\times10^{-12}$ / $6\times10^{-9}$.

#### 5.2 `build_jk`

**Mathematics.** For a quartet $(ab|cd)$ the weight uses the shell-block maxima $D^{\max}_{IJ}$ of the symmetrised density over all densities, only for the requested matrices:

$$ w = \max\big(D^{\max}_{ab}, D^{\max}_{cd}\ [J];\ D^{\max}_{ac}, D^{\max}_{ad}, D^{\max}_{bc}, D^{\max}_{bd}\ [K]\big), \qquad \text{skip if } Q_{ab}Q_{cd}\min(1, w) < \tau. $$

**Code.** The struct `Bra` and the lambdas `bra` and `path` in `jk_direct.cpp` implement this formula. The test runs twice per quartet (cost model and chunk loop, about $1.5\times10^8$ times each for 430 functions), so the bra part ($Q_{ab}$, $D^{\max}_{ab}$, the two rows of $D^{\max}$ of the bra shells) is formed once per bra row and the per-pair data are kept in contiguous arrays; the maxima are exact, so the decisions are those of the plain formula. Pairs are pre-filtered: a pair $p$ is kept only if $Q_p \max_q Q_q \min(1, \max D^{\max}) \ge \tau$ (line 103). All $Q$ values here are exact (`PairTable` with `want_q`).

**Paths (W52 Q27, 2026-12-25).** `path` also decides how a computed quartet is formed: the full path (integral block, $J$ and $K$ update) if $K$ is requested and $Q_{ab}Q_{cd}\min(1, w_K) \ge \tau$ (or without screening), else it is $J$ only: if the ket batches (`coulomb_4c_tile`, section 10) take both of its pairs and both have $L \le 2$ (`kJOnlyTileMaxL`) it is computed there with a $J$ update alone (`kJtile`, W53), otherwise it takes the J-engine path (section 10). Since the ket batches exist this per-quartet rule is faster than the J-engine for every J-only quartet and than the J-engine switched off (`docs/benchmarks.md`, 2026-12-29); it depends on the two pairs only. Rounding is monotone, so $Q_{ab}Q_{cd}\min(1, \max(w_J, w_K)) \ge \tau$ holds exactly when one of the two separate tests holds: the computed quartets are those of the single test. The J-engine is used only for a single density ($n_d = 1$, `kJEngineMaxDensities` in `src/drivers/jk_rule.hpp`) whose Hermite densities fit in `kJEngineMaxHermite` = $2^{26}$ doubles: its contraction costs $2 n_d n_{herm,ab} n_{herm,cd}$ per primitive quartet (the R tables are shared by all densities), while the full path forms a block once and digests every density per contracted quartet; review R30 measured $J$ alone 0.6–0.8 at $n_d = 1$ but 0.9–1.2 at $n_d = 2$, 1.7 at 4, 3.1 at 12 and 9.7 at 69 (new / old, 8–12 threads), $J$+$K$ alike. With $J$ and $K$ requested the J-engine is moreover used only if the J-only quartets carry at least `kJengMinShare` = 0.3 of the cost model's work ($\sum w_p w_q$ over J-only against all computed quartets, taken over the quartets with $(p+q) \bmod 32 = 0$ from 1024 kept pairs on (per row in $q$ order, then in row order; within 0.001 of the full sum on the systems below, about 0.1 % of a J+K call), so the decision depends on the basis, densities and threshold only, never on $n_t$); below it every quartet takes the full path, bit for bit as before. Measured shares (def2-SVP, converged densities, $\tau = 10^{-12}$, J+K / dJ+dK): decane 0.023 / 0.062, sucrose 0.036 / 0.099, C$_{33}$H$_{68}$ 0.193 / 0.428, polyglycine-15 0.407 / 0.640; up to about 0.2 (C$_{33}$H$_{68}$ J+K: no gain at 16 threads, not reliably faster at 1 thread; decane and sucrose 1–3 % slower) the J-engine's fixed costs (Hermite densities, the second split test, short ket lists) outweighed the few, cheap J-only quartets (`docs/benchmarks.md`, 2026-12-25). When the J-engine is used, $K$ receives only the quartets whose $K$ test passes (before, also those kept only for $J$); each omitted one is inside the per-quartet bound below.

**Error.** `fock.hpp` states that each skipped quartet changes an element of $J$ or $K$ by at most $n_{\mathrm{func}}^2\,\tau\max(1,\max|D|)$, and gives the measured deviation from the unscreened build: $\le 10^{-15}$ relative to $\max|J|$, $\max|K|$ at the default threshold; at 1e-12 / 1e-9 the absolute error is $\le 8\times10^{-13}$ / $8\times10^{-10}$ (`tests/ref/test_contracted_jk.cpp`, water dimer 10 Å apart).

#### 5.3 `coulomb_3c_gradient`

The RI-J gradient skips a (pair, auxiliary shell) contribution if

$$ 2\,(Q^d_{ab} Q_P + Q_{ab} Q^d_P)\ \sum_{r}|w_r|\ \sum_{f\in P}|c_f| < \tau, $$

with $w_r$ the symmetrised density of the pair block. Here $Q_{ab}$ and $Q^d_{ab}$ (from $\partial_A a$ only) are envelope bounds and $Q_P$, $Q^d_P$ exact. The factor 2 covers the centre $B$, which the kernel obtains as $-(A + C)$ (section 11), so $|g_A| + |g_B| + |g_C| \le 2(|g_A| + |g_C|)$.

Source: `src/drivers/deriv_drivers.cpp` lines 878–891
```cpp
      if (!nz) continue;
      double wsum = 0.0;
      for (double x : w) wsum += std::fabs(x);
      // density-contracted derivative bra (once per pair), then one contracted kernel call per aux shell
      const kernel::ContractedBra cb = kernel::contract_deriv_bra(pd, w.data(), st.pair_ws);
      for (size_t k = 0; k < X.size(); ++k) {
        const ShellView& sc = X.v[k];
        if (tau > 0.0 && 2.0 * (qdab * qp[k] + qab * qdp[k]) * wsum * csum[k] < tau) continue;
        double gk[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        kernel::coulomb_3c_deriv_contracted(cb, aux1.d[k], c + sc.offset, opt.omega, st.ws, gk);
        const int atoms[3] = {sa.atom, sb.atom, sc.atom};
        for (size_t cen = 0; cen < 3; ++cen)
          for (size_t x = 0; x < 3; ++x) g[3 * static_cast<size_t>(atoms[cen]) + x] += gk[cen][x];
      }
```

**Error.** Each skipped contribution is below $\tau$ (`derivatives.hpp`); the gradient error is at most the number of skipped contributions times $\tau$. The three-index pass of `ri_jk_gradient` (`detail::coulomb_3c_gradient_weighted`) uses the same factors with the block sum of $|w|$ (no separate coefficient sum). Measured on the K part of the n-octane / def2-TZVP B3LYP gradient (SCF density from DUSK, def2-universal-jkfit, $\tau = 10^{-12}$, `audit/i50`): 23.9 % of the (pair, auxiliary shell) blocks skipped, max $|\text{screened} - \text{unscreened}| = 2.7\times10^{-12}$ against $\max|g| = 4.9\times10^{-2}$.

#### 5.4 `coulomb_3c_deriv_bounds` (a caller's `DerivEngine::coulomb` loop)

A consumer that contracts `DerivEngine::coulomb(a, b, P)` blocks itself (DUSK's RI-K gradient forms $\Gamma_{\mu\nu P}$ per shell pair and calls the engine for every significant pair and auxiliary shell) gets no screening from the engine. `coulomb_3c_deriv_bounds(orb, pairs, aux, opt)` returns the factors for an opt-in test in that loop. Unlike the `ShellPair` convention elsewhere ($i \ge j$), the pairs may be listed in either index order and in any list order. C ABI: `bite_coulomb_3c_deriv_bounds` (same factors, bit-identical).

**Mathematics.** With the exact Schwarz factors of the derivative drivers (`derivatives.hpp`: $Q_{ab}$, $Q^d_{ab} = \max(\lVert\partial_A ab\rVert, \lVert a\,\partial_B b\rVert)$ from the derivative pair data, $Q_P$, $Q^d_P = r_s(Q_{P^+} + l\,Q_{P^-})$), Cauchy-Schwarz gives for every element of the nine blocks

$$ |\partial_X (ab|P)| \le B_{abP} = \max(Q^d_{ab} Q_P,\ Q_{ab} Q^d_P). $$

A triple adds to a gradient element one block contracted with $\Gamma$, or (two centres on one atom) minus the third block, or (three) zero, so its contribution to any element is at most $|w|\,B_{abP}\sum_{\text{block}}|\Gamma|$. The caller skips the triple when this is below $\tau$.

**Error.** Rigorous up to rounding and underflow (a pair whose $(ab|ab)$ underflows gets $Q = 0$, hence $B = 0$, while its elements can be nonzero below about $10^{-160}$, e.g. s/s with exponent 1 at 30 bohr). Below $\tau$ per skipped triple and gradient element; the gradient changes by at most (skipped triples) $\times\,\tau$. Measured (`tests/unit/test_deriv_3c_bounds.cpp`): $\max|\text{element}|/B$ = 0.9975 to 0.999999 (water def2-SVP / jkfit, spherical and cartesian, $\omega$ = 0, $\pm 0.3$); propane def2-SVP / jkfit with the weight $u_\mu u_\nu v_P$: worst skipped triple 0.13 $\tau$ / 0.83 $\tau$, gradient error 0.13 $\tau$ / 1.39 $\tau$ at $\tau = 10^{-9}$ / $10^{-6}$. DUSK n-octane / def2-TZVP B3LYP gradient with the test in its RI-K loop (scratch copy, $\tau$ = DUSK's `integral_threshold` $10^{-12}$): 13.0 % of the triples skipped, max gradient difference 9.7e-12 (the same comparison between two unscreened runs: 2.3e-15).

**Cost.** One diagonal $(ab|ab)$ evaluation of the plain and the derivative pair per listed pair and one $(P|P)$ per auxiliary shell: 0.21 s at 1 thread, 0.03 s at 8 threads for n-octane (10 707 pairs, 308 auxiliary shells), about 3 % of that RI-K gradient.

#### 5.5 `coulomb_3c_hessian`

**Problem.** The RI-J three-index Hessian term $\sum D_{\mu\nu} c_P\, \partial^2(\mu\nu|P)$ visits every (orbital shell pair, auxiliary shell) triple; without screening its cost grows with the number of shell pairs ($N^3$ triples) instead of the significant ones ($N^2$).

**Mathematics.** For $f_i = x_A^i e^{-a x_A^2}$, $\partial_{A_x} f_i = 2a f_{i+1} - i f_{i-1}$, hence for a cartesian function

$$ \partial^2_{A_x A_x} f = f^{++} - (2i+1) f^{+-} + i(i-1) f^{--}, \qquad \partial^2_{A_x A_y} f = f^{++} - j f^{+-} - i f^{-+} + ij\, f^{--} \ (x \ne y), $$

with the cartesian shells $P_{++}$ ($l+2$, coefficients $4a^2 c$), $P_{+-}$ ($l$, $2a\,c$) and $P_{--}$ ($l-2$, $c$), i.e. `kernel::make_deriv_shell` applied twice. Since $i + j \le l$ and $ij \le l^2/4 \le l(l-1)$ for $l \ge 2$ ($ij = 0$ for $l = 1$), every second derivative of every function of the shell is bounded componentwise by $r_s\big(|P_{++}| + (2l+1)|P_{+-}| + l(l-1)|P_{--}|\big)$, and every bound used is linear in the function. With section 4's first-derivative factors this gives

$$ Q^{dd}_{ab} = r_s\big(\lVert P_{++} b\rVert + (2l+1)\lVert P_{+-} b\rVert + l(l-1)\lVert P_{--} b\rVert\big) \ (\text{envelopes, } a = \text{shell } i), \qquad Q^{dd}_P = r_s\big(Q(P_{++}) + (2l+1)Q(P_{+-}) + l(l-1) Q(P_{--})\big)\ (\text{exact}), $$

and by Cauchy-Schwarz every element of the computed centre blocks obeys $|AA| \le Q^{dd}_{ab}Q_P$, $|AC| \le Q^d_{ab}Q^d_P$, $|CC| \le Q_{ab}Q^{dd}_P$; the others follow by translational invariance, the largest being $BB = AA + AC + AC^T + CC$. A triple adds to a Hessian element one block, or (two centres on one atom) a sum of blocks that equals another block (e.g. $A = B$: $(\partial_A + \partial_B)^2 = \partial_C^2$), so its contribution to any element is at most

$$ B_{abP} = \big(Q^{dd}_{ab} Q_P + 2\,Q^d_{ab} Q^d_P + Q_{ab} Q^{dd}_P\big)\ \sum_r |w_r|\ \sum_{f\in P}|c_f|, $$

and the triple is skipped if $B_{abP} < \tau$ ($w$: symmetrised density of the pair block, as in section 5.3).

**Code.** Per auxiliary shell the three factors $Q_P|c|_1$, $2Q^d_P|c|_1$, $Q^{dd}_P|c|_1$ and their maxima over all shells are formed once; per orbital shell the envelopes of the shell and of its $P_{\pm}$, $P_{++}$, $P_{+-}$, $P_{--}$ shells. A pair is dropped before its bra is built when the bound with the three maxima is below $\tau$ (every per-triple test would skip, so the decisions are those of the per-triple test):

Source: `src/drivers/hessians_3c.cpp` lines 196–217
```cpp
          // symmetrised density weights of the pair block; an all-zero block contributes nothing
          const double wsum = pair_weights(i, j, st, st.w);
          if (wsum == 0.0) continue;
          if (cc) cc->visited += A == B ? nx - nx_atom[static_cast<size_t>(A)] : nx;
          PairQ q{0.0, 0.0, 0.0};
          if (tau > 0.0) {
            q = pair_q(i, j);
            if (!pair_kept(q, wsum)) continue;
          }
          kernel::Workspace::Scope scope(st.pair_ws);
          const kernel::ShellPairData base =
              kernel::make_shell_pair_data(sa, sb, ang, st.pair_ws, kernel::kPairThreshold, false);
          // a, c on atom A and b elsewhere needs d^2 / dB^2 (kLoneBExponent)
          const bool tight = A != B && std::max(detail::max_exponent(sa), xmax[static_cast<size_t>(A)]) > detail::kLoneBExponent;
          const kernel::ContractedHessBra cb =
              kernel::contract_hess_bra(base, sa, sb, st.w.data(), st.pair_ws, tight);
          kernel::ContractedHessBra cb_b = cb;
          cb_b.DEAA = cb.DEBB;
          for (size_t k = 0; k < nx; ++k) {
            const int C = vx[k].atom;
            if (A == B && B == C) continue;  // all centres on one atom: zero by translational invariance
            if (tau > 0.0 && wsum * (q.q2 * f0[k] + q.q1 * f1[k] + q.q0 * f2[k]) < tau) continue;
```

The accumulator's fixed chunks (section 6) are cut by the row costs; with screening a row counts only its kept pairs (a pass over the pairs before the main loop), without screening the cost model is the unscreened one, so `Screening::off()`, `enabled = false` and a threshold $\le 0$ or not finite give the result of the code before screening existed bit for bit. Pair factors are envelope bounds and not exact Schwarz factors: on decane / eicosane def2-SVP with the core density, exact $Q_{ab}$, $Q^d_{ab}$, $Q^{dd}_{ab}$ (from the derivative views of the pair) would skip 22.6 % / 51.9 % of the triples against 19.8 % / 49.5 % with the envelopes, for a diagonal $(ab|ab)$ evaluation of three views per pair; the exact contribution per triple below $\tau$ (ideal) is 28.1 % / 57.8 %. Also bounding $AC$ and $CC$ by the pair's own derivatives ($AC = -(AA + AB)$, $CC = AA + AB + BA + BB$, no $Q^{dd}_P$ of tight auxiliary shells) adds 0.2 points. Neither is used.

**Error.** Rigorous up to rounding and underflow (section 5.4): below $\tau$ per skipped triple and Hessian element; the Hessian changes by at most (skipped triples) $\times\,\tau$. Measured (`tests/properties/test_hessian_3c_screening.cpp`): butane def2-SVP + jkfit, core density, random $c$, spherical / cartesian, $\omega$ = 0 / $-0.3$: 0.5 % / 1.1 % / 3.1 % / 8.5 % of the triples skipped at $\tau$ = 1e-14 / 1e-10 / 1e-7 / 1e-4, max $|H - H_{\text{off}}|$ = 0.002 to 1.9 $\tau$ (max $|H|$ 21 to 57); single random triples (shells $l \le 4$ / auxiliary $l \le 6$, three atoms or the pair on one atom, $\omega$ = 0, $\pm 0.3$): max $|H|/B_{abP}$ between 5e-21 and 1.9e-5 (far, tight shells make the envelope and Schwarz bounds loose). Decane / eicosane def2-SVP + def2-universal-jkfit at the default $10^{-14}$ (core density, fitted $c$): 19.8 % / 49.5 % of the triples skipped, max $|H - H_{\text{off}}|$ = 1.4e-14 / 4.1e-13 against max $|H|$ = 73 / 97; for eicosane the summation order alone (chunks cut by the screened cost model, $\tau = 10^{-300}$) gives 4.2e-13. Random $D$ and $c$ on decane: 14.2 %, 1.4e-14.

**Cost.** Per auxiliary shell up to six one-centre $(P|P)$-type evaluations, per orbital shell six envelopes, per pair seven envelope Schwarz bounds (twice: cost pass and main loop), all negligible against the triples.

**Two atoms (W53 Q50).** A triple or quartet with all centres but one on one atom has $H = X \bigl(\begin{smallmatrix}1 & -1\\ -1 & 1\end{smallmatrix}\bigr)$ with $X$ the second derivative of the lone centre. The 3c drivers (all three forms) and `coulomb_4c_hessian` take $X$ directly and derive no block: the same-atom blocks of the other centres are of size exponent times integral and cancel only in exact arithmetic (before: up to 1.3e-12 $E_h/a_0^2$ in the RI-J Hessian of Br$_2$ def2-SVP, up to 3e-8 relative in random cases). For $(\mu\nu|P)$ with $\mu$ and $P$ on one atom, $X$ is $\partial^2_{BB}$ of the pair, built next to the A blocks (`contract_hess_bra` `need_bb` / `kHessNeedBB`) and passed to the unchanged kernels as their AA block. It is built only if shell $\mu$ or an auxiliary shell of that atom has an exponent above 100 (`kLoneBExponent`); below that the block is derived by invariance, whose rounding is then negligible.

**General weights (BITE #50: `coulomb_3c_hessian_general`, `src/drivers/hessians_3c_general.cpp`).** The RI-K term $\sum \Gamma^P_{\mu\nu}\,\partial^2(\mu\nu|P)$ with $\Gamma^P_{\mu\nu} = \sum_{ij} C_{\mu i} C_{\nu j} d^P_{ij}$ does not factorise into $D_{\mu\nu} c_P$; through the factorised driver it takes $n_\mathrm{occ}(n_\mathrm{occ}+1)/2$ calls. The general driver keeps the work items, the accumulator, the one-atom skip and the translational-invariance blocks of the factorised one. The weight can no longer be folded into the bra once per pair, so per pair it forms the symmetrised block $W_{rP}$ ($\Gamma^P_{\mu\nu} + \Gamma^P_{\nu\mu}$ off the diagonal, $r$ the pair row) over every $P$ once and builds the uncontracted views of the pair (`make_hess_pair`: $\partial_A$, $\partial^2_{AA}$ and the plain E); per auxiliary shell `kernel::coulomb_3c_hess_general` evaluates R once per bra primitive pair, gathers the ket per auxiliary function $f$ into $W2_{fh}$, forms $V_{hr} = \sum_f W_{rf} W2_{fh}$ and contracts it with the views as the contracted kernel does with its single bra (AA: $E^{AA}\cdot V$, AC: $-E^A_x\cdot V[h + e_y]$, CC: $E\cdot V[h + e_x + e_y]$, now also summed over $r$). Per triple and bra primitive pair that is $n_r n_f n_h(L+2)$ multiply-adds for V and $n_r(6 n_h(L+2) + 9 n_h(L+1) + 6 n_h(L))$ for the products, against $6 n_h(L+2) + 9 n_h(L+1) + 6 n_h(L)$ in the factorised kernel: one call costs about 6.6 factorised calls on (H2O)6 def2-SVP / def2-universal-jkfit.

Screening: every element of AA, AC and CC of every function triple obeys the Schwarz products above, so a triple changes any Hessian element by at most $(Q^{dd}_{ab} Q_P + 2 Q^d_{ab} Q^d_P + Q_{ab} Q^{dd}_P)\sum_{r, f \in P} |W_{rf}|$: the factorised bound with $\sum_r |w_r| \sum_f |c_f|$ (which equals $\sum_{rf} |w_r c_f|$) replaced by the exact sum over the triple's block, rigorous for any weights and taken from the block itself (one pass over $W$ per pair). A pair is dropped before its views are built when all its triples are skipped. The work split counts the kept pairs (dense form: an extra pass over the blocks). With the callback form the block exists only after the call; an optional caller bound $B_{ij} \ge |\Gamma^P_{\mu\nu}|$ (pair, both orders, every $P$) gives $\sum_{r, f\in k}|W_{rf}| \le s\, B_{ij} n_i n_j n_k$ ($s = 2$ off the diagonal, else 1), and the pair is skipped without the call if $s B_{ij} n_i n_j (Q^{dd}_{ab} M_0 + Q^d_{ab} M_1 + Q_{ab} M_2) < \tau$ with $M_0 = \max_k n_k Q_P$, $M_1 = \max_k 2 n_k Q^d_P$, $M_2 = \max_k n_k Q^{dd}_P$; without a bound every pair's block is requested and the work split is the unscreened one. Measured (`tests/properties/test_hessian_general_weights.cpp`, RI-K weights from core-guess orbitals and fitted $d_{ij}$, butane def2-SVP + jkfit, spherical / cartesian, $\omega$ = 0 / $-0.3$): 0.5 to 0.6 % / 1.8 to 2.2 % / 4.9 to 5.8 % / 16 to 20 % of the triples skipped at $\tau$ = 1e-14 / 1e-10 / 1e-7 / 1e-4, max $|H - H_\text{off}|$ = 0.02 to 1.8 $\tau$. RI-K weights are less local than a density times fit coefficients ($\Gamma$ couples every occupied pair), hence fewer skips than the 14 to 20 % of `coulomb_3c_hessian` on comparable systems.

With $\Gamma = D \otimes c$ the result equals `coulomb_3c_hessian` to rounding, not bit for bit: the factorised path contracts $D$ into the bra at the cartesian level before the Hermite step, the general path contracts the spherical rows of the views afterwards (at most 4.3e-15 relative in the tests). `coulomb_2c_hessian_general` needs no new kernel: its body is that of `coulomb_2c_hessian` with the pair weight as a template argument ($G_{PQ} + G_{QP}$ instead of $c_P c'_Q + c_Q c'_P$, the same doubles for $G = c\,c'^T$ under `-ffp-contract=off`), so the rank-1 case is bit-identical and the factorised function is unchanged bit for bit.

**Low-rank weights (`coulomb_3c_hessian_lowrank`, `src/drivers/hessians_3c_lowrank.cpp`).** For $\Gamma^P_{\mu\nu} = \sum_{t<r} a_{\mu t} b_{\nu t} c_{Pt}$ (the RI-K term with $r = n_\mathrm{occ}(n_\mathrm{occ}+1)/2$) the cheapest inner algorithm depends on $r$. The general kernel costs about $6.6$ factorised calls independent of $r$ (plus the pair-block build, negligible); $r$ factorised calls cost $r$ times one. The fused driver closes part of that gap: per orbital shell pair every rank's symmetrised density block $a_{\mu t} b_{\nu t} + a_{\nu t} b_{\mu t}$ is contracted into its second-derivative bra (`contract_hess_bra`, $r$ bras held), and per auxiliary shell `kernel::coulomb_3c_hess_contracted_multi` forms the seeds and the Hermite R boxes of each bra primitive pair once and then, per rank, only the ket gather $V^{(t)}_h = \sum \gamma^{(t)} R_{h+\dots}$ and the three short dot products with that rank's bra. The shared part is the seeds and R boxes; the measured cost per rank is 0.69 to 0.72 of a factorised call on (H2O)$_6$, so the fused driver beats the general call up to rank 9 (rank 9: 0.94, rank 10: 1.05). Rank 1 is one `coulomb_3c_hessian` call (the fused driver was 1.09 [1.02, 1.16] of it: bra set-up and bookkeeping). Above rank 9 `coulomb_3c_hessian_general` is called with a callback that builds the symmetrised half-block $\tfrac12\sum_t (a_{\mu t} b_{\nu t} + a_{\nu t} b_{\mu t}) c_{Pt}$ per pair (`symmetric = true`, one block per pair). The route depends on $r$ only, so a result is bit-identical for every thread count. Screening of the fused driver: a triple is skipped if $\sum_t \|w_t\|_1 (Q^{dd}_{ab} f_{0,t} + Q^d_{ab} f_{1,t} + Q_{ab} f_{2,t}) < \tau$ with the per-rank factors of the factorised bound, so each skipped triple still changes each element by less than $\tau$; the other routes screen as `coulomb_3c_hessian` and `coulomb_3c_hessian_general`. Different routes skip different triples, so screened results of different routes differ by up to (skipped triples) $\times\,\tau$ (7e-13 relative at 1e-14 on (H2O)$_6$); with screening off they agree to rounding.

#### 5.6 `coulomb_4c_hessian`

**Problem.** The exact four-centre J/K term $\sum_t\sum_{\mu\nu\kappa\lambda} W^t_{\mu\nu\kappa\lambda}\,\partial^2(\mu\nu|\kappa\lambda)/\partial R_{Ax}\partial R_{By}$ (weights $W$ of `coulomb_4c_gradient`) has $12 \times 12$ centre-direction pairs per quartet, 78 unique components; all of them directly would cost three times what translational invariance needs, and the quartet count grows as $N^4$ unless density-weighted screening removes the negligible ones.

**Mathematics.** Every second derivative is an energy-kernel call on pair views (section 4: rows $[x][\text{row}]$, the ket sign inside the kernel). `kernel::make_hess_pair` (`hess_bra.cpp`) builds besides the plain pair, $\partial_A$ and $\partial^2_{AA}$ (piece 3) the 6-component view $d_1 = [\partial_A \mid \partial_B]$ and the 21-component view $d_2 = [\partial^2_{AA}\ (6) \mid \partial^2_{AB}\ (9) \mid \partial^2_{BB}\ (6)]$ of a pair, so that $(d_2|cd)$ gives AA, AB, BB, $(ab|d_2)$ gives CC, CD, DD and $(d_1|d_1)$ the mixed blocks; `kernel::coulomb_4c_hess` (`hess_4c.cpp`) returns all 78 that way and is the block reference of the tests. The driver forms per unique quartet (8-fold permutational symmetry, degeneracy $f$, $W$ image-averaged and contracted in the kernel output stage as in the gradient) only what invariance does not give, with the centres on one atom treated together:

* $A$, $B$ on one atom and $C$, $D$ on one atom: $(ab|r_2\,cd)$ (6 components), the second derivative of the ket under a rigid shift of its atom; the other three blocks by invariance. `kHessNeedR2` builds $r_2$ as the plain $E$ with the Hermite index raised by $e_x + e_y$ (a rigid shift moves $P$ and leaves $E$ unchanged), copied without arithmetic. Until W52 Q36 this case summed CC + 2 CD + DD of $(ab|d_2\,cd)$: for a pair on one atom each of the three carries terms of order $\mu E$ ($\mu = cd/(c+d)$) that cancel only in exact arithmetic, a relative error of about $\varepsilon$ times the largest exponent of the pair (2.7e-10 for s functions with exponents $10^6$ and 1; now below 1e-15, `properties.test_hessian_coulomb_4c` "exponent disparity").
* Tight / diffuse primitive pairs (W52 Q47): in the 1-D factor tables of `fill_tables` (`hess_bra.cpp`, all second-derivative views) the direct factors of the tighter centre ($4 a^2 E_{i+2} - 2 a (2i+1) E_i + \dots$) cancel to $O(b)$ when $a/b$ is large (relative rounding about $\varepsilon a/b$, the G1 of the one-electron integrals). When $a > 16 b$ (or $b > 16 a$) the tight side is built from the diffuse centre and the rigid shift $R$ ($E$ index $t \to t-1$, $\partial_A + \partial_B = R$): $\partial_A = R - \partial_B$, $\partial_A^2 = R^2 - 2R\,\partial_B + \partial_B^2$, $\partial_A\partial_B = R\,\partial_B - \partial_B^2$ (and mirrored). Pairs with ratio $\le 16$ are unchanged bit for bit. Reproducer of a $(aa|ab)$ quartet (exponents $0.0034 \dots 7396$ against $777 \dots 790$): 6.2e-11 -> 3.2e-14 of max|H|.
* else $A$, $B$ on one atom: $(ab|d_2\,cd)$ (21 contracted components: CC, CD, DD; $C$, $D$ on two atoms); the bra group by invariance.
* else $C$, $D$ on one atom: $(d_2\,ab|cd)$ (AA, AB, BB); the ket group by invariance.
* else $(d_2\,ab|cd)$ (21), $(d_1\,ab|\partial_C\,cd)$ (18: AC, BC, both derivative indices contracted) and $(ab|\partial^2_{CC}\,cd)$ (6): 45 components; centre $D$ by invariance.

All blocks of a quartet come from one call of `kernel::contract_coulomb_4c_hess` (`hess_4c_contract.cpp`, W52 Q13): $R_{h+h'}$ once per primitive quartet (one order for all blocks), and the weights are taken into one pair first, $F_y[h'][c_Y r_X] = \sum_{r_Y} E^Y_y[h'][c_Y r_Y]\, w[r_X][r_Y]$ (ket sign included), then $G_x[h] = \sum_{y,h'} R_{h+h'} F_y[h']$ and $T[c_X][c_Y] = \sum_{x,h,r_X} E^X_x[h][c_X r_X] G_x[h][c_Y r_X]$; which pair plays $X$ is chosen per block by the flop count, so no integral block is formed (the three energy-kernel calls formed $(21 n_{ab}) \times n_{cd}$ etc. and reduced them). $G$ runs as register tiles over the columns, or over the summed primitives when those are $\ge 4$ (lanes padded to whole vectors); the driver builds its views component-minor (`kHessCompMinor`, rows $[r][c]$) so that $T$ accumulates contiguous component rows in registers.

With the computed blocks $G_{ij}$ and the derived group $k$: $G_{ik} = -\sum_j G_{ij}$, $G_{kk} = -\sum_i G_{ik}^T$. All four centres on one atom contribute nothing (skipped). The blocks go to the `HessianAccumulator` (section 6); items are bra pairs with all their ket pairs $\le$ (tiles of 32 ket pairs), cost = shell costs of the pairs (screened quartets 1 %).

**Screening** (`opt.screening` as `coulomb_4c_gradient`; Estimate is treated as Rigorous). Pair factors: $Q_{ab}$ exact ($\sqrt{\max (ab|ab)}$, `coulomb_4c_diag`), $Q^d_{ab} \ge$ the Coulomb norm of every first derivative ($\partial_A$ and $\partial_B$) and $Q^{dd}_{ab} \ge$ that of every second derivative (AA, AB, BB) of every function pair, from the envelopes of the derivative shells of section 5.5 (`drivers/hessian_bounds.hpp`, shared with `coulomb_3c_hessian`; $\partial_A\partial_B$ as the product of the two first-derivative bounds). By Cauchy-Schwarz every element of every block of a quartet is at most $M = \max(Q^{dd}_P Q_R,\ Q^d_P Q^d_R,\ Q_P Q^{dd}_R)$. A quartet adds to one Hessian element a sum of centre blocks over two atoms; with $\sum_Y G_{XY} = 0$ every such sum equals a sum of at most four blocks, so it changes each element by at most

$$ B_{PR} = 4 f M \sum_t \Big(|h^J_t|\,(\bar A_P \bar B_R + \bar A_R \bar B_P) + |h^K_t| \textstyle\sum_{4\ \text{exchange pairings}} \bar A \bar B\Big), $$

$\bar A$, $\bar B$: $L_1$ norms of the shell blocks of the symmetrised densities, $h^J = c_J/2$, $h^K = c_K/4$ (the same form as $W$). The quartet is skipped when $B_{PR} < \tau$. A pair whose bound with the largest partner factors ($f \le 8$, largest $Q$, $Q^d$, $Q^{dd}$ and density block norms) is below $\tau$ is dropped before its views are built. Exact Schwarz factors of the $d_1$ / $d_2$ views would be tighter but cost a $(d_2|d_2)$ diagonal per pair (21 components at $l+2$), which for small and generally contracted systems exceeded the quartets themselves; the envelopes cost microseconds.

**Error.** Rigorous up to rounding (section 5.4): each skipped quartet changes each element by less than $\tau$, the Hessian by at most (skipped quartets) $\times\,\tau$. Measured: see `verification.md` (`coulomb_4c_hessian` screening). With screening off (`Screening::off()`, `enabled = false`, threshold $\le 0$ or not finite) every pair is kept, the cost model is the unscreened one and the result is one set of bits.

**Memory** (`ExecOptions::buffer_bytes`, default 4 GiB). If the five views (plain, $\partial_A$, $\partial^2_{AA}$, $d_1$, $d_2$; plain and $r_2$ for a pair on one atom) of all kept pairs fit in `buffer_bytes` (sizes planned from the primitive-pair counts of the Schwarz pass, exact), they are built once and held for the call (4 times the gradient's pair views: 451 MiB against 116 MiB for decane def2-SVP). Otherwise (streamed mode) the ket tiles (32 ket pairs) are taken in phases: a block of consecutive tiles whose ket views (plain, $\partial_A$, $\partial^2_{AA}$, $d_2$; plain and $r_2$ for a pair on one atom) take at most half of `buffer_bytes` (at least one tile) is built once and shared by all threads; then groups of consecutive chunks build the bra views (plain, $d_1$, $d_2$; plain on one atom) of their rows that meet the block and run its tiles. A group holds at most what one thread could if the whole team ran at once (and at most $n_{\text{chunk}}/(4 n_{\text{threads}})$ chunks) and starts only while the bra views of the running groups fit next to the block (as the chunk window of `build_jk`, section 10), so threads wait instead of exceeding the cap; a chunk that does not fit alone runs alone and builds its bra views per tile in blocks of rows. One tile and one bra pair are always held. Every chunk adds its quartets in the order of the resident mode (tiles ascending: phase by phase; rows; kets), the chunks are the same and every view is built from the plain pair data alone, so the result is bit-identical for every `buffer_bytes` and thread count. Each ket view is built once as in the resident mode; the extra cost is the bra views rebuilt once per phase (and per tile for split chunks), see `benchmarks.md`.

**Cost.** Per quartet 45 contracted components at most against the gradient's 9: 4.8 screened gradients on decane def2-SVP at 1 and 8 threads, 2.8 to 4.2 on water def2-TZVP (`benchmarks.md`).

#### 5.7 Per-atom contracted RI derivatives (`coulomb_3c_deriv_atoms_*`, `coulomb_2c_deriv_atoms`)

**Problem.** RI CPHF right-hand sides and RI Hessians need the first derivatives $(\mu\nu|P)^x$ per atom and direction, contracted with a density over $\mu\nu$ or with coefficient vectors over $P$. The dense tensors of `coulomb_3c_deriv_orb/aux` take $3n^2 n_{aux}$ doubles each.

**Mathematics.** For a triple (pair $ab$, auxiliary shell $P$), atom $T$ receives $[A\in T]\,g_A + [B\in T]\,g_B + [P\in T]\,g_C$ of the contracted pieces, with $g_B = -(g_A + g_C)$ by translational invariance applied to the contracted values. Only the centres a listed atom needs are computed: a pair on one atom needs $g_C$ alone, and a triple on one atom is skipped. The density form contracts the rows of the pair's Hermite-to-AO matrices $E$ and $E^A$ with the densities once per pair. The unmodified block kernel then returns $[3][n_{dens}][n_P]$ instead of $[3][n_{rows}][n_P]$ (`contract_deriv_pair_rows`). The coefficient form contracts the ket intermediate $W_1[f][k,h']$ with the vectors before the Hermite-to-AO products (`coulomb_3c_deriv_ket_contracted`). The 2c form uses $\partial_Q = -\partial_P$ per pair on two atoms.

**Screening.** The bound $B_{abP}$ of section 5.4 times the weight sum of the triple is tested per density or vector, so each skipped triple changes each element by less than $\tau$, and every density, vector and atom gets the bits of a call of its own.

**Reproducibility.** In the density form, the auxiliary shells are the tasks of phases of pre-built pairs, and each output element is summed over the pairs in a fixed order. In the coefficient form, each pair is one task that writes its block once. In the 2c form, each auxiliary shell is a task that owns its row, and pairs on two atoms are computed from both sides. Results are bit-identical for every thread count.

**Error and cost.** See `docs/verification.md` and `docs/benchmarks.md` (sections "Per-atom contracted RI derivatives").

#### 5.8 MO-transformed per-atom RI derivatives (`coulomb_3c_deriv_atoms_mo`, `_half`)

**Problem.** RI exchange in CPHF right-hand sides and Hessians needs $b^{A x}_{p i P} = \sum_{\mu\nu} C^{(1)}_{\mu p} C^{(2)}_{\nu i}\, \partial(\mu\nu|P)/\partial R_{A x}$ per atom (DUSK: $p$ over all MOs, $i$ over the occupied ones). Through the dense tensors this costs $2 \cdot 3 n^2 n_{aux}$ doubles plus the transformed copies.

**Mathematics.** The total derivative for atom $T$ is split into rows and an auxiliary part. Row $R_{\mu\nu P}$ ($\mu$ on $T$, every $\nu$) is the part carried by the centre of $\mu$: $\partial_A$ for $\mu$ in the first shell of a two-atom pair, $\partial_B = -(\partial_A + \partial_C)$ for the second (translational invariance, one kernel call), and $-\partial_C$ on the first shell's row for a pair on one atom (only $\partial_A + \partial_B$ counts; $-\partial_C/2$ on both orders for $i = j$). The auxiliary part $Y_{\mu\nu P} = \partial_C$ ($P$ on $T$, both orders). Then
$G_{piP} = \sum_{\mu \in T} \bigl(C^{(1)}_{\mu p} (C^{(2)T} R)_{\mu i P} + C^{(2)}_{\mu i} (C^{(1)T} R)_{p \mu P}\bigr) + (C^{(1)T} Y C^{(2)})_{p i P}$,
so the products with the full $C^{(1)}$ touch only the rows of the atom: summed over atoms they cost what the dense route's transformation of $3 n^2 n_{aux}$ costs. A triple on one atom is skipped ($-\partial_C$ on the row, $+\partial_C$ in $Y$).

**Memory and scheduling.** A batch of atoms is processed in blocks of auxiliary shells: integral blocks are assigned into $R$ and $Y$ (auxiliary shells as tasks, each owning its columns), then single-threaded products in fixed tasks ($C^{(2)T} R$, $C^{(1)T} R$ per row, $Y C^{(2)}$ per $\mu$; then per atom, direction and 16 rows of $p$ the three terms in a fixed order, the first with $\beta = 0$). The pointer form uses one batch (every distinct listed atom, one integral pass); the streamed form uses batches of as many atoms as fit `buffer_bytes / 2` with their output blocks. Results are bit-identical for every thread count.

**Screening.** A triple is skipped when the element bound of section 5.4 times $a_1(i) a_2(j) + a_1(j) a_2(i)$ is below $\tau$, with $a(s) = \max_p \sum_{\mu \in s} |C_{\mu p}|$ (identity: 1): each skipped triple changes each element by less than $\tau$.

**Error and cost.** See `docs/verification.md` and `docs/benchmarks.md` (sections "MO-transformed per-atom RI derivatives").

### 6. Task scheduling and bit-identical results

**Problem.** Shell tuples differ in cost by orders of magnitude ($l$, primitives, contractions, screening). A static split leaves threads idle, especially on hybrid CPUs with fast and slow cores. A dynamic split must not change any result bit.

#### 6.1 Cost model

**Mathematics.** The relative cost weight of a shell is

$$ w(s) = (K_s + 0.5\, n^{\mathrm{contr}}_s)\cdot 1.7^{\,l_s}, $$

with $K_s$ primitives and $n^{\mathrm{contr}}_s$ contractions. The estimated cost of a pair, triple or quartet is the product of its shells' weights. A screened block (only zero-filled) costs $10^{-3}$ of its full cost in the tensor drivers and $10^{-2}$ in `build_jk`.

Source: `src/drivers/parallel.hpp` lines 421–428
```cpp
/// Relative cost weight of a shell for task planning: the cost of a shell tuple (pair, triple, quartet) is
/// estimated as the product of its shells' weights. Fitted to measured times of the Hermite kernels (one
/// shell pair against a whole auxiliary basis): time ~ 1.7^(sum of l) x (product of primitives + overhead).
inline double shell_cost(const ShellView& s) {
  double w = static_cast<double>(s.nprim) + 0.5 * static_cast<double>(s.ncontr);
  for (int l = 0; l < s.l; ++l) w *= 1.7;
  return w;
}
```

The comment says the model was fitted to measured kernel times (one shell pair against a whole auxiliary basis). The fit data are not in the repository; the commit c745dc1 only says "task cost model refitted".

#### 6.2 Task granularity, ordering and dispatch

`plan_tasks` (`parallel.hpp` lines 631–682) takes "rows" (a bra pair with its range of items: partner shells, segments of auxiliary shells, ket pairs) and cuts them into contiguous item ranges. The target task cost is total$/(16\,n_t)$ (`tasks_per_thread = 16`). A row cheaper than the target is one task; a more expensive row is cut where the accumulated cost reaches the target. Row costs, task counts and the task list are computed in parallel (three `parallel_for` passes). By default the list is then sorted by decreasing cost (`std::stable_sort`, so equal costs keep row order), so the most expensive tasks start first and the small ones fill the end. The 4c drivers keep row order instead (section 7.3).

The RI Hessian drivers (`coulomb_2c_hessian`, `coulomb_3c_hessian`, their `_general` forms and the fused `_lowrank` driver) cannot cut their rows by the thread count: the chunks of `HessianAccumulator` fix the summation order. They hand the fixed chunks out by decreasing estimated cost instead (`HessianAccumulator::chunk`, W52 Q49). With fewer than 128 shells every row is one chunk and the row costs grow with the row index, so index order would start the largest chunks last. Slots and the final sum are indexed by the chunk, so the order changes no bit.

Tasks are handed out by one atomic counter inside an OpenMP `parallel` region; there is no `omp for` and no OpenMP `schedule` clause:

Source: `src/drivers/parallel.hpp` lines 576–593
```cpp
  auto work = [&]() {
    try {
      detail::StateLease lease(probe);
      ThreadState& st = lease.get();
      st.tid = next_tid.fetch_add(1, std::memory_order_relaxed);
      detail::BudgetedState bs(st, budget);
      while (!failed.load(std::memory_order_relaxed)) {
        const std::size_t t = next.fetch_add(1, std::memory_order_relaxed);
        if (t >= ntasks) break;
        f(t, st);
        bs.check();
      }
    } catch (...) {
      std::lock_guard<std::mutex> lk(err_mutex);
      if (!err) err = std::current_exception();
      failed.store(true);
    }
  };
```

`probe` and `budget` are the calling thread's scratch probe and `WorkspaceBudget` (section 7.1); both are null in an ordinary call. The region is opened with `#pragma omp parallel num_threads(nt)`, $n_t$ = `ExecOptions::nthreads` or `omp_get_max_threads()`, never more than the number of tasks. The library never changes global OpenMP state. An exception in a task stops the other threads at their next task and is rethrown in the caller. `parallel_for` (cheap per-item work such as pair data) uses the same mechanism with $16\,n_t$ equal blocks.

In the three-index drivers a task is one orbital pair and a range of segments. All computed auxiliary shells of a task go into one call of the batched list kernel `kernel::coulomb_3c(pair, list, ...)` (part 1), which writes into the row buffer with row stride `ncols`.

#### 6.3 Why results are bit-identical for every thread count

The plan depends on the thread count (the target does). The values do not, for these reasons:

1. **Tensor drivers.** Tasks only decide which thread computes a block. Every output element is produced by one kernel call whose arguments (pair data, auxiliary data, `omega`) do not depend on the plan. Pair data are built into per-thread arenas, but their content does not depend on which thread built them. For the batched $(ab|P)$ list kernel the composition of the list does change with the plan; its header (`kernels.hpp`) states that every block is independent of the other shells in the list (per-lane R bit-identical to the scalar recursion, fixed reduction order, every GEMM element the same FMA chain). Screened elements are exact zeros. Each element is written once, so there are no reductions.
2. **Contracted drivers and `build_jk`.** These sum over pairs or quartets. The work is cut into chunks by `fixed_chunks`, whose boundaries depend only on the costs, not on $n_t$. One chunk is one task and is processed sequentially in a fixed order. Each chunk accumulates into its own buffer, and `OrderedFold` adds the buffers to the target in chunk order 0, 1, 2, ...:

Source: `src/drivers/contracted_detail.hpp` lines 164–179
```cpp
  void submit(size_t c, double* buf) {
    std::unique_lock<std::mutex> lk(m_);
    slot_[c] = buf;
    if (folding_) return;  // the active folder picks it up when its turn comes
    folding_ = true;
    while (next_ < slot_.size() && slot_[next_] != nullptr) {
      double* s = slot_[next_];
      lk.unlock();
      for (size_t i = 0; i < len_; ++i) target_[i] += s[i];
      lk.lock();
      free_.push_back(s);
      slot_[next_] = nullptr;
      ++next_;
    }
    folding_ = false;
  }
```

   A thread that finishes chunk $c$ deposits its buffer. If no other thread is folding, it folds every chunk whose predecessors are done, outside the lock. The order of the floating-point additions is therefore fixed. `contract_3c_coefficients` needs no fold: each pair writes only its own block of $J$ and its mirror.
3. **Gradient helpers.** `run_rows` gives each orbital shell row its own `[natom][3]` slot and sums the slots in row order after the parallel loop.
4. **Within a kernel**, sums with several partial accumulators use a fixed pattern (for example `dot4` in `contracted_3c.cpp`: four partial sums combined as $(s_0+s_1)+(s_2+s_3)$), so no compiler reassociation flag is needed.

The one exception is the factorisation of the fitting metric in `DensityFitter` with MKL (section 9).

**Error.** Exact: identical bits for 1, 3, 8 and 32 threads were checked in the stress tool (`docs/verification.md`).

**Effect.** `docs/benchmarks.md`, 8 threads on the P-cores of an i9-13900: parallel efficiency 82 % for dense $(ab|P)$, 60 % for packed $(ab|P)$ decane, 70 % for dense $(ab|cd)$, 76 % for packed ⟨abP⟩; 32 threads give 1.5–2.5× over 8 threads. The benchmark notes that on this CPU the all-core clock is lower than the single-core clock (8 independent single-thread jobs ran at about 78 % each); this is one indication, not a hard ceiling.

### 7. Memory handling

#### 7.1 Per-thread workspaces kept between calls

**Problem.** Each driver call needs scratch memory on every thread. Allocating it fresh in every call means fresh pages, and page faults on many threads at once serialise in the operating system (comment in `parallel.hpp`).

**Code.** `kernel::Workspace` (`src/integrals/workspace.hpp`) is a stack arena: 64-byte aligned allocations rounded to 8 doubles, blocks grown by doubling (at least 128 KiB), merged into one block when the arena is released completely, so that after warm-up no heap allocation happens. A `ThreadState` holds two workspaces and some vectors. One `ThreadState` per OS thread is kept between calls:

Source: `src/drivers/parallel.hpp` lines 179–211
```cpp
  explicit StateLease(ProbeRecord* probe) : probe_(probe) {
    StateSlot& s = state_slot();
    if (probe) {
// ...
    } else if (!s.busy.exchange(true, std::memory_order_acquire)) {
      if (!s.st) s.st = std::make_unique<ThreadState>();
      pooled_ = true;
      p_ = s.st.get();
    } else {
      own_ = std::make_unique<ThreadState>();
      p_ = own_.get();
    }
  }
  ~StateLease() {
    if (probe_) {
// ...
    }
    if (!pooled_) return;
    StateSlot& s = state_slot();
    if (p_->held() > kKeepDoubles) s.st.reset();
    s.busy.store(false, std::memory_order_release);
  }
```

The slot is `thread_local`; the `busy` flag lends the state to one `parallel_tasks` call at a time (a nested call on the same thread gets a fresh state). After a call, a state holding more than `kKeepDoubles` $= 2^{23}$ doubles (64 MiB) is freed. All slots are registered in a process-wide list so that `release_memory()` can free the states of all threads; it takes the same `busy` flag atomically and skips states in use.

Scratch estimate and cap (issue #44, `src/drivers/workspace.cpp`). `bite::workspace_bytes` installs a thread-local `ProbeRecord` and runs the entry point on one thread for an envelope basis (per l the shell with the most primitives and the one with the most contractions, on two centres 1e-4 bohr apart, all coefficients 1, so that no primitive pair is dropped); every `StateLease` of the probe uses the probe's own state and records its high-water marks (`ThreadState::peak()`: arena peaks plus the largest vector sizes) in its destructor. The parts that grow with `nbf`, `naux` or `nmo` (point-potential row buffers, `mo_eri` slabs, the B-tensor transform block, `ao_values` of the real basis) are added by formula; results are cached by a hash of basis and options. A covered entry point with `ExecOptions::workspace_bytes_max` installs a thread-local `WorkspaceBudget` (an enclosing one stays in force): `resolve_threads` then returns at most `cap / need` threads, and `BudgetedState` in `parallel_tasks` replaces a kept state larger than the share, reserves the estimated need of both arenas (`ws` and `pair_ws`) in one block each, limits each arena to what the thread's other buffers leave of the share, sizes vectors exactly (`ThreadState::fit`), and checks the share after every task.

Estimate and cap of the per-atom derivative drivers, the general Hessians and `multipole_hessian` (W52 Q22). The same
probe (`ThreadNeed`), plus `ThreadNeed::shared`: doubles the call holds once whatever the thread count (the fixed
chunk plan of `HessianAccumulator`, the multipole slots, the pair weights of the density form, one unit of each batch).
`WorkspaceBudget` takes `shared` off the cap, divides the rest over the threads (`Budget::per_thread`) and records what
is left beyond the estimate of ONE thread (`Budget::spare`: a function of the cap and the problem only, never of `nthreads`,
`OMP_NUM_THREADS` or the core count, so that a cap gives the same batches and the same bytes everywhere) for the batched
buffers; the driver then calls `WorkspaceBudget::reserve(bytes)` and the team is cut to `(cap - shared - reserved) / total`: `budget_batch_bytes(wanted, min_unit, frac)` is
the buffer an uncapped call would take, reduced to `min_unit + frac * spare`. Batched: the accumulation window of
`coulomb_4c_deriv_jk` (chunks fold in order: bit-identical), the 256 MiB pair-data phases of the density form (each
output element is summed over the pairs in a fixed order: bit-identical) and the blocks and phases of the MO forms
(rounding level). A probe records the peaks of `ws`, of `pair_ws` and of everything else a thread holds separately,
and probes are combined and extended part by part (`tmax`, `grown`): both arenas are reserved at their estimate, so
the largest total of several drivers would not cover the largest of each part. The `NuclearDerivAtoms` probe has one charge group per listed atom; `coulomb_4c_deriv_jk` is probed on a four-centre envelope (`envelope_basis(b, 4)`) because a
quartet on four atoms uses the three-centre kernel set. Every `ThreadState` vector of these drivers is sized with
`ThreadState::fit` / `fit_zero` (exact capacity under a limit, plain `resize` / `assign` without).
The shell-pair data that `coulomb_4c_deriv_jk` holds for the whole call are in `shared`: `deriv_pair_doubles` builds one
`DerivPair` per shell class combination (l, primitives, contractions), reads its arena peak and multiplies by the
number of pairs of the combination. Some kernels choose
their layout by cost or by a budget (`coulomb_4c`: which pair is the outer one; `contract_coulomb_4c_hess`: the roles per
block; the 3c batches: lanes per batch), so their size does not grow with the primitives; in a probe they note the bound
over all layouts of at most their primitives (`Workspace::note`). The primitive-screening lists of `coulomb_4c` are
allocated whether or not they are used, so no size depends on exponents or coefficients. The point-potential drivers add
a bound over the shell classes of the real basis (`point_potential_pair_need`: buffers of partly kept blocks, and for
`PointPotentialGrid` the pair data that the plan does not hold). Counts of the call (listed atoms $U$,
densities or vectors, point charges) enter by an upper bound, not by extrapolation. Buffer $i$ of a thread has
$b_i(n, s)$ doubles for the counts $n$ and the shell tuple $s$; with small counts $n_0$ of the probe,
$\max_s \sum_i b_i(n, s) \le \max_s \sum_i b_i(n_0, s) + \sum_i \max_s [b_i(n, s) - b_i(n_0, s)]$. The driver is probed at
$n_0$ (at most two listed atoms, one density, 64 charges) and `grown` adds the growth of every count-dependent buffer from its
size formula at the largest shells (a line through two probes is no bound: the maximum over $s$ is convex in $n$). The probe
lists the atoms of the envelope, so that every pair on two atoms takes the A and C derivatives of every auxiliary shell;
the two-index form is probed on the envelope of the auxiliary basis for the same reason.
The envelope can hide a kernel that takes only small shells: `build_jk` computes segmented $s$ / $p$ pairs with
`coulomb_4c_tile` (section 10), but next to a generally contracted or long shell of the same $l$ the envelope has no such pair. Its
arena is therefore bounded by formula, $m_{held} + \max(m_{probe}, m_{tile})$: the block buffer a chunk holds (32 x 232 doubles, `kJKTile`, `kJKTileBlock`)
and the larger of the probe's arena and the kernel's need over the $(l_a, l_b, L_{cd})$ of the real basis (`ket_batch_need`). `coulomb_4c_deriv_jk` has no
per-thread buffer that grows with a count; the low-rank Hessian is probed at the rank itself up to
`kLowRankFusedMaxRank`, above that only four rows of coefficients (`4 rank` doubles) depend on the rank. All arithmetic on `natoms` / `ndens` saturates, and
`workspace_bytes` throws `std::length_error` (C: `BITE_ERR_INVALID_ARGUMENT`) if the estimate does not fit; an `order`
outside 0..4 is `std::invalid_argument`.

#### 7.2 Pair-data arena pool

Pair data and one-centre data must live for a whole driver call, across several parallel regions, so they cannot use the thread workspaces. They go into arenas (`PooledArena`, one per thread) taken from a process-wide pool (`ArenaPool` in `parallel.hpp`). On return an arena is reset to empty and kept. The pool keeps at most `kPoolDoubles` $= 2^{25}$ doubles (256 MiB); an arena that would exceed the cap is freed. Returning never throws (`ArenaPool::release` is `noexcept` and runs in `~PooledArena`, also while a `std::bad_alloc` unwinds): if the list of the pool cannot grow, the arena is freed instead, so an allocation failure reaches the caller as `std::bad_alloc`, not as `std::terminate` (i58).

#### 7.3 Dense $(ab|cd)$ through a packed buffer

**Problem.** Writing every unique quartet block to its eight places of the $n^4$ tensor produces short runs all over the tensor: partial cache lines and one TLB miss per run. The code comment states that this scatter cost more than the integrals.

**Mathematics.** Phase 1 computes every canonicalised unique block $(p, q \le p)$ into a packed buffer, block $(p,q)$ at offset $\mathrm{rowoff}[p] + d_p\,\mathrm{cum}[q]$ with $d_p = \dim(i)\dim(j)$ and $\mathrm{cum}[q] = \sum_{q' < q} d_{q'}$. The buffer holds $\sum_p d_p\,\mathrm{cum}[p+1] \approx n^4/8$ doubles. Phase 2 builds the dense tensor slab by slab: a slab task (bra pair $P = \{a,b\}$, range of shells $c$) gathers $(ab|c\,\cdot)$ from the blocks $(P,Q)$ or $(Q,P)$ of all ket pairs $Q = \{c, d\}$ into a thread buffer and writes complete rows $[a][b][c][:]$ and $[b][a][c][:]$ of length $d_c\,n$.

**Code.** Both phases share one task queue so that the compute-bound phase 1 and the memory-bound phase 2 overlap. Rows are computed in descending order. Slab $P$ needs rows $P..n_p-1$ (its blocks $(P, Q \le P)$ and $(Q > P, P)$); it is queued behind the last piece of row $P$ with a lag of $4n_t$ queue entries (`drivers.cpp` lines 784–794; queue entries $\ge 0$ are row tasks, negative ones slab tasks). A row counts its pieces down with an atomic counter; when a row is complete, `row_finished` advances a `frontier` (every row $\ge$ frontier is complete). A slab task whose rows are not yet complete spins with `std::this_thread::yield()` until `frontier <= P`. All rows it needs were handed out earlier, so the wait ends. Phase 2 only copies, so every element carries the canonical value of its orbit and the result does not depend on the schedule.

The packed buffer is cached for the next call (`ScratchCache`, one per process) if it is at most `kKeep4c` = 512 MiB. The code comment gives the reason: releasing and first touching a buffer of hundreds of MB costs the operating system 10–20 ms (page faults, TLB shoot-downs). If the buffer cannot be allocated (`new (std::nothrow)` returns null), `run4` falls back to the direct eight-fold scatter (`scatter4`), which needs no extra memory. `drv::force_4c_fallback` forces this path for tests.

**Effect.** `docs/benchmarks.md`: dense $(ab|cd)$ benzene/def2-SVP, 0.522 s on 1 thread and 0.0925 s on 8 (70 % efficiency; libcint loop 65 %); the benchmark notes that this case is limited by the scatter into a large tensor for both libraries.

#### 7.4 Streaming stores

**Problem.** Outputs much larger than the caches are written once and not read again by the driver. Ordinary stores first read each cache line (read for ownership) and evict useful data.

**Code.** `simd::stream_copy` (`src/math/simd.hpp` lines 390–409): ordinary stores up to the first 64-byte boundary of `dst`, then `__builtin_nontemporal_store` of two 32-byte vectors per line, then ordinary stores for the tail. Whole 64-byte lines are written with non-temporal stores; the partial lines at both ends with ordinary stores. Values are copied bit for bit. The drivers use it when the whole output is at least `kStreamBytes` = 32 MiB (`drivers.cpp`, for the 3c layouts and for dense $(ab|cd)$). Every task ends with `stream_fence()` (a sequentially consistent fence) so that the stores are ordered before the task's completion becomes visible. Without GNU vector builtins the function is a plain `memcpy`.

**Error.** Exact (bit copy).

#### 7.5 `release_memory()` and `buffer_bytes`

`release_memory()` frees the kept thread states, the arena pool and the $(ab|cd)$ scratch buffer (`drivers.cpp` lines 1076–1081), and in MKL builds calls `mkl_free_buffers()` (`la::release_buffers`, `linalg.cpp`): MKL's memory manager keeps the packing buffers of its level-3 routines (about 4 MiB per thread that ran a `trsm`/`trmm`/`gemm` in the density fitting) until then. Which pool threads hold such a buffer depends on the scheduling, so without this the process heap after `release_memory()` drifted upwards under CPU load (the heap check of `unit.test_release_memory` failed under `ctest -j8`, i55). It is thread-safe; buffers in use by a concurrent call are skipped. The two batch buffers of `ao_values` are part of the thread state (`ThreadState::ao`) and are freed with it. The scratch of the ECP functions (`ThreadState::ecp`) is freed at the end of every call (`~StateLease`, W53 Q54): its angular tables depend on the geometry and take tens of MB per thread. They lie in one uninitialised block of 64 MiB per thread (`ecpk::Scratch::ang_buf`), of which only the pages in use are resident (16 or 4 MiB if the system refuses it; a full block is emptied and refilled). The size matters: glibc maps every request above 32 MiB separately and unmaps it on `free`, while the thousands of 10 KB vectors used before stayed in the heaps of the threads even after they were freed (W(CO)6, 8 threads: 180 MB resident). With 32 threads the kept memory is at most about 2.8 GiB (`docs/guide.md` §11.1). `ExecOptions::buffer_bytes` (default 4 GiB) limits the chunk buffers of `build_jk` (section 10) and the derivative pair views of `coulomb_4c_hessian` (part 2, section 5.6). Per-call buffers (outputs, `build_jk` accumulators, `coulomb_4c_hessian` pair views, the partial sums of the contracted drivers) are freed before a driver returns.

### 8. J-engine for the density-contracted three-index drivers

**Problem.** $\gamma_P = \sum_{\mu\nu} D_{\mu\nu}(\mu\nu|P)$ and $J_{\mu\nu} = \sum_P c_P(\mu\nu|P)$ can be computed by forming each AO block $(ab|P)$ and contracting it. Forming the block maps the Hermite expansion of the pair to every AO row for every auxiliary shell. The J-engine contracts the density (or coefficients) in the Hermite basis instead, so the AO rows are touched once per pair, and the three-index tensor is never formed.

#### 8.1 Formulas

**Mathematics.** The product of two shell functions (AO row $r$ of the pair, $r = x\,d_j + y$) has the McMurchie–Davidson expansion (part 1)

$$ \chi_\mu\chi_\nu \ \to\ \rho_r = \sum_{k}\sum_{h} E[k][h][r]\ \Lambda_h(\mathbf r; p_k, \mathbf P_k), $$

with $k$ the primitive pairs, $h = (t,u,v)$ the Hermite indices up to $L = l_a + l_b$, $\Lambda_h$ Hermite Gaussians, and contraction coefficients folded into $E$. So $(ab|c_f)[r] = \sum_{k,h} E[k][h][r]\,(\Lambda_{k,h}|c_f)$, and for a solid-harmonic auxiliary function (part 1)

$$ (\Lambda_{k,h}|c_f) = \mathrm{pref}\,(-1)^{l_c} \sum_g \mathrm{Int}[f][g]\, R_{h + h'_g}, $$

where $g$ runs over the Hermite degree groups of the ket table and $R$ are the Hermite Coulomb integrals of the lane (bra primitive pair $k$, auxiliary primitive $s$).

*Density side* (`contract_3c_density`). With the pair density $D^p_r = D_{\mu\nu} + D_{\nu\mu}$ for $a \ne b$ and $D_{\mu\nu}$ for $a = b$:

$$ \gamma_{c,f} \mathrel{+}= \sum_r D^p_r\,(ab|c_f)[r] = \sum_{k,h} D^h[k][h]\,(\Lambda_{k,h}|c_f), \qquad D^h[k][h] = \sum_r E[k][h][r]\, D^p_r . $$

$D^h$ is formed once per pair (`hermite_density`). Per auxiliary chunk the kernel computes $u[g][s] = \sum_k\sum_h D^h[k][h]\, R[\mathrm{idx}[g][h]][k,s]$ and then $\gamma_i[f] \mathrel{+}= \sum_g \mathrm{Int}[f][g]\, q_i^{j(g)} \sum_{s \in i} u[g][s]$ ($q_i^{j}$ is a per-shell factor of contracted cartesian shells, part 1).

*Potential side* (`contract_3c_coefficients`). The coefficients are first folded into the solid-harmonic ket, $C_l[g][s] = q_i^{j(g)} \sum_f \mathrm{Int}[f][g]\, c_{i,f}$ for every primitive slot $s$ of shell $i$; then

$$ V^h[k][h] \mathrel{+}= \sum_s\sum_g C_l[g][s]\, R[\mathrm{idx}[g][h]][k,s], \qquad J_r = \sum_{k,h} E[k][h][r]\, V^h[k][h] . $$

$V^h$ is accumulated over all surviving auxiliary shells of the pair and mapped to the AO block once (`hermite_apply`).

**Where the auxiliary solid-harmonic step happens.** The map from Hermite degree groups to solid-harmonic auxiliary functions ($\mathrm{Int}[f][g]$) is applied per auxiliary shell after the $R$ contraction on the density side, and to the coefficients before the $R$ contraction on the potential side. Neither side forms a cartesian or AO auxiliary block.

#### 8.2 Code

The driver side of $\gamma$ (one pair):

Source: `src/drivers/contracted_3c.cpp` lines 420–435
```cpp
        // pair density Dp[d][row]: D_ab + D_ba off the diagonal (both orders of the pair), D_ab on it
        double* Dp = st.ws.alloc(nd * drow);
        for (size_t d = 0; d < nd; ++d) {
          const double* Dd = in + d * n * n;
          for (size_t x = 0; x < di; ++x)
            for (size_t y = 0; y < dj; ++y) {
              const size_t mu = sa.offset + x, nu = sb.offset + y;
              Dp[d * drow + x * dj + y] = diag ? Dd[mu * n + nu] : Dd[mu * n + nu] + Dd[nu * n + mu];
            }
        }
        const size_t ldh = static_cast<size_t>(cpd.nprim) * static_cast<size_t>(cpd.nherm);
        double* Dh = st.ws.alloc(nd * ldh);
        kernel::hermite_density(cpd, nd, Dp, ldh, Dh);
        if (nl > 0)
          kernel::coulomb_3c_jdens(cpd, nd, Dh, ldh, Dp, jset, std::span<const std::uint32_t>(sel, nl), naux, opt.omega,
                                   st.ws, buf);
```

`sel` holds the surviving auxiliary shells of the pair (section 5.1) as indices into `jset`, sorted by $l$, because the kernel groups shells of equal $l$ into chunks that share one $R$ table set-up. `jset` (`kernel::JAuxSet`, `build_jset`) is built once per call: $l$, kind (batched / AO block / empty) and slot offsets per shell, exponent, centre and $w/q$ per primitive slot, all contiguous, so the per-pair set-up reads these arrays instead of every shell's pair data (a run of consecutive shells is used in place, other selections are gathered). With screening, $\gamma$ orders each $l$ group by $Q_P$ descending: the shells a pair keeps are then a prefix of every group and `aux_sel` stops at the first one that fails (the same decisions as `compute_block`; every $\gamma$ element depends only on its own shell, so the order does not change any bit). $J$ keeps `xorder`, because $V^h$ accumulates in list order. `buf` is the chunk's $\gamma$ buffer of the ordered fold (`kFoldChunks` = 256 chunks; fewer than for $J$ because every chunk folds a whole $\gamma$-sized buffer). Because $D^p$ uses $D_{\mu\nu} + D_{\nu\mu}$, a non-symmetric $D$ gives exactly the result of $(D + D^T)/2$.

The Hermite density itself:

Source: `src/integrals/coulomb_3c_batch.cpp` lines 1723–1743
```cpp
void hermite_density(const ShellPairData& ab, std::size_t nd, const double* Dp, std::size_t ldh, double* Dh) {
  BITE_ISA_TRY_AVX2(hermite_density(ab, nd, Dp, ldh, Dh));
  const int nrows = ab.nrows, nrp = ab.nrows_pad, nk = ab.nprim * ab.nherm;
  for (std::size_t d = 0; d < nd; ++d) {
    const double* __restrict dp = Dp + d * sz(nrows);
    double* __restrict dh = Dh + d * ldh;
    for (int kh = 0; kh < nk; ++kh) {
      const double* __restrict e = ab.E + sz(kh) * sz(nrp);
      double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
      int r = 0;
      for (; r + 4 <= nrows; r += 4) {
        s0 += e[r] * dp[r];
        s1 += e[r + 1] * dp[r + 1];
        s2 += e[r + 2] * dp[r + 2];
        s3 += e[r + 3] * dp[r + 3];
      }
      for (; r < nrows; ++r) s0 += e[r] * dp[r];
      dh[kh] = (s0 + s1) + (s2 + s3);
    }
  }
}
```

$E$ is stored as `E[k*nherm + h][row]` with padded rows, so each $(k,h)$ is a dot product over contiguous rows, with four fixed partial sums.

The potential side, coefficient folding into the ket (inside `jpot_chunk`):

Source: `src/integrals/coulomb_3c_batch.cpp` lines 1416–1426
```cpp
    const double* fv = cx.fold ? cx.fold + d * cx.ldf : nullptr;
    for (int gi = 0; gi < ng; ++gi) {
      const int j = plan.gj[sz(gi)], gb = plan.gbeg[sz(gi)], ge = plan.gend[sz(gi)];
      double* __restrict cl = Cl + sz(gi) * S8;
      for (int i = 0; i < nI; ++i) {
        double v = fv ? fv[cx.foff[shells[i]] + sz(gi)] : ket_fold(kt, gb, ge, cv + ch.col[i]);
        if (j > 0) v *= lt.qp[j * nI + i];
        for (int s = lt.so[i]; s < lt.so[i + 1]; ++s) cl[s] = v;
      }
      for (std::size_t s = sz(S); s < S8; ++s) cl[s] = 0.0;
    }
```

`kt` is the sparse ket table (entries $(f, \mathrm{Int}[f][g])$ of group $g$); `ket_fold` sums $\sum_e \mathrm{Int}_e\, c_{f_e}$ over the entries of a group in table order. The driver route (`JAuxSet` overload with a `JCoefFold`) reads these sums from `fv`, built once per call by `kernel::fold_jcoef` with the same `ket_fold` (I68: bit-identical, the fold no longer runs for every bra pair); the list overloads fold per chunk. `jpot_hobson` takes its $C_a$ rows from the same values. The value is copied to every primitive slot of the shell and the slots are padded with zeros to a multiple of 8, so the following tile loop (`jp_tile`, 4-wide SIMD over 8 slots, horizontal sums in a fixed order) has no remainder. The driver (`run_j_jengine`, `contracted_3c.cpp` lines 394–426, after `fold_jcoef` once per call) zeroes $V^h$, calls `coulomb_3c_jpot` with all surviving auxiliary shells of the pair and then `hermite_apply` once. Its accumulator `acc` is the pair's $J$ block; `store_j_block` symmetrises a diagonal block (lower triangle master) and writes it and its mirror. Auxiliary shells that do not fit the batched scheme (general contractions, contracted cartesian shells with several degree groups) take the AO-block route inside the same kernel calls: the block is formed and contracted with $D^p$ or added to `acc` directly.

**Spherical kets on the density side (`jdens_hobson`, I45).** A spherical auxiliary shell expands into Hermite functions of degree $l_c$ only, and its ket-table row $S_f(\mathbf y) = \sum_{|\mathbf a| = l_c} \mathrm{Int}[f][\mathbf a]\,\mathbf y^{\mathbf a}$ is a solid harmonic. Hobson's theorem, $S_f(\nabla) F(r^2) = 2^{l_c} S_f(\mathbf x) F^{(l_c)}(r^2)$, and Leibniz's rule then give $\gamma$ from the stage-$l_c$ table $R^{(l_c)}_{\mathbf h}$, $|\mathbf h| \le L_b$ (Boys orders $l_c \ldots L_b + l_c$ only, `math::boys_batch_simd_range`; `md::hermite_r_batch_scaled_sorted_m0`), instead of the full table up to $L_b + l_c$:
$$\sum_{\mathbf a} \mathrm{Int}[f][\mathbf a]\,U[\mathbf a] = \sum_{\mathbf a} \mathrm{Int}[f][\mathbf a]\,\mathbf a!\,\tilde Q[\mathbf a],\qquad \tilde Q[\mathbf a] = \sum_{\mathbf h_1 \le \mathbf a,\ |\mathbf h_1| \le L_b} W[\mathbf h_1]\,\frac{\mathbf x^{\mathbf a - \mathbf h_1}}{(\mathbf a - \mathbf h_1)!},\qquad W[\mathbf h_1] = \sum_{\mathbf h_2} \binom{\mathbf h_1 + \mathbf h_2}{\mathbf h_1} D[\mathbf h_1 + \mathbf h_2]\,R^{(l_c)}_{\mathbf h_2},$$
with $\mathbf x = \mathbf P_k - \mathbf C_s$ per lane (a single $\mathbf a!\,\tilde Q[\mathbf a]$ differs from $U[\mathbf a]$; only the harmonic combinations agree). The tables (`PlanH`, built by `hob_tables`) are compile-time constants for $L_b \le 3$, $l_c \le 4$ (`HobK`, every loop unrolled) and runtime tables otherwise. Cartesian kets, $l_c = 0$ and $\omega \ne 0$ keep the full-table path. The result is not bit-identical to the full table: on malbacNi/def2-TZVP + jkfit $\max|\Delta\gamma| / \max|\gamma| = 1.0 \cdot 10^{-15}$.

**Spherical kets on the potential side (`jpot_hobson`, I61).** $V^h$ is the transpose of the same linear map, so the terms above are read backwards with the coefficients folded into the ket first:
$$C_{\mathbf a}(s) = \mathbf a! \sum_f \mathrm{Int}[f][\mathbf a]\,c_i[f]\ (s \in i),\qquad Y[\mathbf h_1] = \sum_{\mathbf a \ge \mathbf h_1} C_{\mathbf a}\,\frac{\mathbf x^{\mathbf a - \mathbf h_1}}{(\mathbf a - \mathbf h_1)!},\qquad V^h[k][\mathbf h] \mathrel{+}= \sum_s \sum_{\mathbf h_1 + \mathbf h_2 = \mathbf h} \binom{\mathbf h}{\mathbf h_1} Y[\mathbf h_1]\,R^{(l_c)}_{\mathbf h_2}.$$
The $W$ terms of `PlanH` are regrouped by the box $\mathbf h$ (`pbeg` / `pw` / `prow` / `pc`; compile-time `HobT` for the unrolled kernel `HobPK`, same limits as `HobK`), every box accumulates 8 lanes over the slot blocks of one primitive pair and is summed horizontally in `jp_tile`'s order. Same exceptions as the density side (cartesian, $l_c = 0$, $\omega \ne 0$: `jpot_chunk`).

**Where the Hobson form is used (`hobson_ok`, I61b).** Both sides take it only for $L_b \le 6$ and $1 \le l_c \le 6$ (one predicate, so that $J$ and $\gamma$ remain transposes of each other). The form replaces the table entries $R_{\mathbf h + \mathbf a}$ by sums of binomially weighted products $\binom{\mathbf h}{\mathbf h_1} D[\mathbf h]\,R^{(l_c)}_{\mathbf h_2}\,\mathbf x^{\mathbf a - \mathbf h_1}/(\mathbf a - \mathbf h_1)!$ that cancel in the harmonic combination; the cancellation grows with $L_b$ (more and larger binomial terms) and with the auxiliary exponent relative to the bra exponents (tight auxiliary shell near the pair). Against the dense $(ab|c)$ kernel, random single primitives (exponents 0.08–25, auxiliary shell up to 2 bohr from the bra), the Hobson error stays within about a factor 2 of the full table's up to $L_b = 6$, $l_c \le 6$, up to 8 times larger for $l_c \ge 7$ and 3–50 times from $L_b = 7$ on (worst seen: $l_a = l_b = 10$, $l_c = 9$, auxiliary shell on a bra centre, $2 \cdot 10^{-9}$ against $6 \cdot 10^{-12}$). Bra pairs up to $f\,f$ and auxiliary shells up to $i$ (def2-universal-jkfit) keep the shortcut. Not bit-identical to the full table: malbacNi/def2-TZVP + jkfit $\max|\Delta J| / \max|J| = 1.5 \cdot 10^{-16}$ (SVP $1.6 \cdot 10^{-16}$, decane $1.1 \cdot 10^{-16}$).

The overlap metric (`FitMetric::Overlap`) has no J-engine: each block ⟨abP⟩ is computed by the production kernel from pair data built once per pair, contracted immediately and dropped (`for_blocks`).

#### 8.3 Why the tensor is never formed, and the operation count

Memory is $O(n_d(n^2 + n_{aux}))$ for the inputs and outputs, plus per-thread scratch of one pair ($D^p$, $D^h$ or $V^h$, the $R$ tables of one chunk) and, for $\gamma$, the chunk buffers of the fold ($n_d\,n_{aux}$ doubles each).

Counting from the loops, with $n_{\mathrm{row}} = d_a d_b$ AO rows, $K_{ab}$ primitive pairs, $H_{ab}$ Hermite functions of the pair, $S$ primitives of an auxiliary shell, $n_g$ ket degree groups and $n_f$ auxiliary functions:

```text
AO-block route, per (pair, aux shell):  dense product  n_row * K_ab * H_ab * n_f   (+ contraction n_row * n_f)
J-engine, per (pair, aux shell):        R contraction  K_ab * S * H_ab * n_g        (no n_row factor)
J-engine, once per pair:                hermite_density / hermite_apply  n_d * K_ab * H_ab * n_row
```

The factor $n_{\mathrm{row}}$ moves from the inner loop over auxiliary shells to once per pair. The $R$ tables are needed in both routes. This argument comes from the loop structure; the measured effect is below.

**Error.** Rounding level; different summation order from the AO route, so not bit-identical to "tensor then contract". Screening as in section 5.1. The stress tool checks the J-engine kernels per orbital shell pair against the Engine's $(ab|c)$ blocks, auxiliary $l$ up to 8 (`docs/verification.md`, routes `jengine-gamma` / `jengine-J`).

**Effect.** `docs/benchmarks.md`: $\gamma$ and $J(c)$ are 2–3× faster than building the packed tensor and contracting with MKL (gt/dense 0.34–0.54) and 3.8–6.3× faster than a libcint loop (0.16–0.26). Example: $\gamma$ decane/def2-SVP+jkfit, 0.0995 s against 0.204 s (dense) and 0.641 s (libcint) on one thread.

### 9. `DensityFitter` and `coulomb_matrix_ri`

**Problem.** Density fitting needs the metric $M$, a stable solve $c = M^{-1}\gamma$ for each density, optionally exact charge conservation, and a fallback when $M$ is numerically singular.

**Mathematics.** $M_{PQ} = (P|Q)$ (Coulomb metric, operator of `exec.omega`) or $\langle P|Q\rangle$ (overlap metric). The fit minimises $\|\rho - \rho_{\mathrm{fit}}\|_M^2$, giving $Mc = \gamma$ with $\gamma$ from section 8. With the charge constraint $n^T c = N$, $n_P = \int\chi_P\,d^3r$, $N = \sum_{\mu\nu} D_{\mu\nu} S_{\mu\nu} = \mathrm{Tr}(DS)$ for symmetric $S$, the Lagrangian $\tfrac12 c^T M c - c^T\gamma - \lambda(n^T c - N)$ gives

$$ c = M^{+}(\gamma + \lambda n), \qquad \lambda = \frac{N - n^T M^{+}\gamma}{n^T M^{+} n}. $$

$n_P$ is analytic (`function_integrals`): for spherical shells only $l = 0$ functions are nonzero.

Factorisation, `Solver::Auto` (default): Cholesky $M = LL^T$; accepted if it succeeds and the 1-norm condition estimate (Hager/Higham) is $\le$ `max_condition` (default $10^{12}$). Otherwise the eigen-decomposition $M = V\,\mathrm{diag}(\lambda)\,V^T$ and the pseudo-inverse

$$ M^{+} = V\,\mathrm{diag}\big(1/\lambda_k \ \text{if}\ \lambda_k > \lambda_{\max}/\mathrm{max\_condition}\ \text{and}\ \lambda_k > 0,\ \text{else}\ 0\big)\,V^T . $$

`Solver::Cholesky` throws `std::runtime_error` on failure; `Solver::Eigen` always uses the pseudo-inverse.

**Code.** The constructor first copies $M$ to `L` and calls `la::cholesky`; on success it computes `la::cholesky_condition` and accepts the factor if the solver is `Cholesky` or the estimate is within `max_condition` (lines 124–147). Otherwise:

Source: `src/drivers/density_fit.cpp` lines 182–199
```cpp
    if (!done) {
      V = M;
      std::vector<double> w(n);
      if (la::eigh(ni, V.data(), w.data(), metric_threads) != 0)
        throw std::runtime_error("bite::DensityFitter: eigen-decomposition of the metric did not converge");
      info.method = FitInfo::Method::EigenPseudoInverse;
      info.lambda_min = w.front();
      info.lambda_max = w.back();
      info.condition = w.front() > 0.0 ? w.back() / w.front() : std::numeric_limits<double>::infinity();
      const double cut = w.back() / opt.max_condition;
      winv.assign(n, 0.0);
      for (size_t k = 0; k < n; ++k) {
        if (w[k] > cut && w[k] > 0.0)
          winv[k] = 1.0 / w[k];
        else
          ++info.ndropped;
      }
    }
```

The pseudo-inverse is triggered by a failed Cholesky (non-positive or non-finite pivot; `info.note` names the column) or by a condition estimate above `max_condition`. `FitInfo` reports method, condition, $\lambda_{\min}$, $\lambda_{\max}$, dropped eigenvectors and the reason. The metric $M$ is computed by the `coulomb_2c` or `overlap` driver with the fitter's `ExecOptions`, so the default Schwarz screening applies to $(P|Q)$ as well (elements below $10^{-14}$ by bound become zero).

The solve is per vector: two triangular solves `la::trsv_lower` (plain C++ in every build) on the Cholesky path, or two plain C++ `gemv` (`la::fallback::gemv`) on the eigen path. The comment in `apply_inverse` gives the reason: the result of one vector does not depend on how many vectors are solved together, which a blocked multi-right-hand-side solve would not guarantee. The constraint is then added per vector:

Source: `src/drivers/density_fit.cpp` lines 249–257
```cpp
    const bool constrain = opt.conserve_charge && charges != nullptr;
    std::vector<double> lam(nvec, 0.0);
    if (constrain)
      for (size_t v = 0; v < nvec; ++v) {
        double nc = 0.0;
        for (size_t P = 0; P < n; ++P) nc += nP[P] * c[v * n + P];
        lam[v] = (charges[v] - nc) / nMn;
        for (size_t P = 0; P < n; ++P) c[v * n + P] += lam[v] * Mn[P];
      }
```

$M^{+}n$ and $n^T M^{+} n$ are computed once in the constructor; a zero $n^T M^{+} n$ (no $s$ functions) throws. In `fit`, $N$ is $\sum_{\mu\nu} D_{\mu\nu}S_{\mu\nu}$ with $S$ from the `overlap` driver.

**BLAS/LAPACK use** (`src/drivers/linalg.hpp/.cpp`). With `BITE_BLAS=MKL`: Cholesky `LAPACKE_dpotrf`, eigen-decomposition `LAPACKE_dsyevd`, and `cblas_dgemv` for the residual diagnostics in `FitResult`. The thread count is set with `mkl_set_num_threads_local` for the call only. The condition estimator's solves are BITE's own blocked triangular solves with every back end (since 2026-12-23; MKL's threaded `LAPACKE_dpotrs` gave a different estimate for different MKL thread counts, and so possibly a different Auto choice near `max_condition`). Without MKL the built-in routines are used: Cholesky, the eigen-decomposition, cache-blocked gemm. The built-in eigen-decomposition (`la::eigh` for n > 64, since 2026-12-24, W52 q15; n <= 64 and `fallback::eigh` keep the unblocked EISPACK tred2/tql2 lineage) follows LAPACK `dsyevd`: (1) blocked Householder reduction to tridiagonal form in 32-column panels as `dlatrd` (lower triangle): per column the symmetric product with the trailing matrix of the panel start in 64-row blocks, each block computing its rows' dot products and, in a vector of its own, the transposed contributions of its rows, which are added in block order; corrected by the panel's V and W; one OpenMP team per panel with barriers between the phases (column update, reflector, product, w); after the panel the rank-2k update A -= V W^T + W V^T of the lower 128 tiles through the register-tiled `gemm_nt_sub`; (2) Cuppen divide and conquer on the tridiagonal matrix (`dstedc`/`dlaed0`-`dlaed4`): leaves of at most 32 rows by implicit QL, merges with `dlaed2`'s deflation (small weight, or close poles rotated together), each secular root solved relative to the nearer pole (`dlaed4`'s origin shift, so the differences d_i - lambda near the root keep full relative accuracy) by a two-pole model step inside a bracket with bisection as safeguard and `dlaed4`'s stopping test, the Gu-Eisenstat weights recomputed from the roots (orthogonal eigenvectors whatever the root accuracy), the eigenvector products through the packed gemm on the upper and lower row blocks separately; independent merges of a level as tasks, the top merges with their roots and product rows as tasks; (3) back-transformation in compact-WY blocks of 128 reflectors (T from V^T V as `dlarft`), three products per block over 64-column tasks of the eigenvector matrix. Every partition (panels, row blocks, tiles, merge tree, root and column blocks) depends on n alone and every element is computed by one task in a fixed order, so eigenvalues and eigenvectors are bit-identical for every thread count. Residual, orthogonality and eigenvalues agree with MKL `dsyevd` to LAPACK level (`docs/benchmarks.md`, W52 q15). NaN or Inf in the lower triangle returns a failure code (the fitter throws). For naux > 128 the built-in factorisation, X = L^-T and the condition estimate's solves are blocked like the MKL path (`cholesky_fixed_tiles`: 128 tiles, the diagonal tile in 32-column steps; panel solves on 32-row chunks held transposed, one vector lane per row; trailing updates by a 6 x 8 register-tiled product with fused multiply-adds via `simd::fmadd`, k blocked by 256; `inverse_transpose_lower_fixed`: 64-row blocks of X in 128-column tiles; `cholesky_condition`: 256-row diagonal blocks, off-diagonal updates over threads), with tiles fixed by naux, so L, X and the estimate are bit-identical for every thread count. They differ from the unblocked loops (used for naux <= 128) by rounding only (issue #41). The built-in triangular product of the B tensor (`trmm_right_upper*`) and `gemm` use one packed register-tiled kernel (since 2026-12-23, W52 i41b): op(B) or the upper triangle of U packed in 8-column panels (exact zeros below the diagonal), 6 x 8 tiles of `simd::fmadd` chains over k chunks of 256, 128-row passes; the triangular product runs the chunks from the last to the first so that it stays in place, and computes only the 8-column blocks of a column range. On a CPU with AVX-512 (CPUID at run time, AVX2 + FMA builds, `BITE_AVX512_DISPATCH`) an 8 x 16 clone with 512-bit vectors runs the same per-element chains, so the bits are the same as with the AVX2 kernel, also for non-finite inputs (`la::set_avx512_products` switches the clone off for the unit test that compares the two). The bits of an element depend neither on the other rows of a call nor on the column range nor on the thread count; products with m n k <= 32^3 keep the plain loops. The packed panels and row blocks lie in 64-byte aligned buffers (`aligned64`, since 2026-12-24, W52 q8), so a panel row of 8 doubles is one cache line; 16 or 32 bytes off a line, every vector load from a panel is split over two lines, and the product ran about 20 % slower in programs whose heap happened to give such addresses (the bits do not depend on it). The zeros below the diagonal of U are multiplied inside 8-column blocks, so an Inf or NaN in B also turns the up to 7 columns left of it in its block into NaN (`dtrmm` keeps them finite). The bits are those of one build: a build without hardware FMA (no `BITE_ARCH`, or below x86-64-v3) rounds each product before the sum and gives other bits, correct to rounding; the same holds for the blocked Cholesky, L^-T and condition estimate above. The integral contractions themselves use no BLAS. With `BITE_BLAS=OPENBLAS` the same CBLAS/LAPACKE calls go to OpenBLAS (and a separate `lapacke` library where OpenBLAS has none) and use the caller's OpenBLAS thread settings; with `BITE_BLAS=ACCELERATE` they go to Accelerate's LAPACK, translated to column-major, and a one-thread request sets Accelerate's per-thread `BLASSetThreading` (macOS 15 and later) for the call only.

`coulomb_matrix_ri(orb, aux, D, J, opt)` builds a `DensityFitter` with the Coulomb metric and the Auto solver, fits $c$ for every density, and computes $J = \sum_P c_P (\mu\nu|P)$ with `contract_3c_coefficients` (Coulomb, same `omega`). `DensityFitter::coulomb_matrix` always uses the Coulomb three-index integrals, whatever the metric.

**Error.** Rounding level for the solve; the coefficients carry the usual forward error of order $u\,\kappa(M)$. With MKL the factorisation may differ in the last bits between thread counts, so $c$ agrees to about $10^{-16}\kappa$; $\gamma$ is bit-identical (`density_fitting.hpp`). `docs/verification.md` records a metric condition of $1.3\times10^{10}$ for Fe(CO)$_5$, where MKL and the fallback Cholesky solves differ by $1.009\times10^{-8}$, within the first-order bound $\kappa u$. Plus the screening error of $\gamma$, $J$ and $M$.

**Effect.** `docs/benchmarks.md`, full RI fit (metric, Cholesky, $\gamma$, solve) decane/def2-SVP+jkfit: 0.53–0.67 of the dense route and 0.18–0.39 of the libcint loop.

### 10. `build_jk`: integral-direct J and K

**Problem.** $J_{\mu\nu} = \sum_{\lambda\sigma}(\mu\nu|\lambda\sigma)D_{\lambda\sigma}$ and $K_{\mu\nu} = \sum_{\lambda\sigma}(\mu\lambda|\nu\sigma)D_{\lambda\sigma}$ without storing $n^4$ integrals, with eight-fold symmetry, on many threads, bit-identical and with bounded memory.

**Mathematics.** Each unique quartet $(ab|cd)$, $(IJ) \ge (KL)$, represents an orbit of $f = (I\ne J ? 2:1)(K\ne L ? 2:1)(P \ne Q ? 2:1)$ quartets. With the symmetrised density $D^s = (D + D^T)/2$ and $v = f\,(ab|cd)$, a chunk accumulates

$$ J^{\mathrm{acc}}_{ab} \mathrel{+}= v\,D^s_{cd}, \quad J^{\mathrm{acc}}_{cd} \mathrel{+}= v\,D^s_{ab}, \quad K^{\mathrm{acc}}_{ac} \mathrel{+}= v\,D^s_{bd}, \quad K^{\mathrm{acc}}_{bd} \mathrel{+}= v\,D^s_{ac}, \quad K^{\mathrm{acc}}_{ad} \mathrel{+}= v\,D^s_{bc}, \quad K^{\mathrm{acc}}_{bc} \mathrel{+}= v\,D^s_{ad}, $$

and finally

$$ J = \tfrac14\big(J^{\mathrm{acc}} + (J^{\mathrm{acc}})^T\big), \qquad K = \tfrac18\big(K^{\mathrm{acc}} + (K^{\mathrm{acc}})^T\big). $$

Check for a quartet with four different shells ($f = 8$): the true contribution to $J_{ab}$ is $(ab|cd)D_{cd} + (ab|dc)D_{dc} = 2(ab|cd)D^s_{cd}$; the code gives $(8(ab|cd)D^s_{cd} + 0)/4$. For $K_{ac}$ the true contribution is $(ab|cd)D^s_{bd}$ and the code gives $8(ab|cd)D^s_{bd}/8$. The transposes collect the mirror images, so $J$ and $K$ are exactly symmetric.

**Code.** The update of one quartet:

Source: `src/drivers/jk_direct.cpp` lines 649–671
```cpp
    // J / K update with the block v of quartet (p, q), degeneracy included; withK only if wantK, false for a kJtile quartet
    // (these exist for a single density only, never with interleaved planes)
    auto digest = [&](size_t p, size_t q, const double* v, bool withK) {
      const size_t I = ki[p], Jn = kj[p], Kn = ki[q], Ln = kj[q];
      const size_t di = O.dim[I], dj = O.dim[Jn], dk = O.dim[Kn], dl = O.dim[Ln];
      const size_t oi = O.v[I].offset, oj = O.v[Jn].offset, ok = O.v[Kn].offset, ol = O.v[Ln].offset;
      if (wantJ) rowJ[I] = 1, rowJ[Kn] = 1;  // J[ab] (rows of I), J[cd] (rows of K)
      if (withK) rowK[I] = 1, rowK[Jn] = 1;  // K[a.], K[b.]
      // updates go straight into the chunk buffer (rows of length n; the d loop runs along rows)
      if (inter) {
        UpdateArgs u{n, di, dj, dk, dl, oi, oj, ok, ol, v, Dt.data(), wantJ ? buf : nullptr, wantK ? buf + lenJ : nullptr};
        quartet_update_multi(u, ndens, ndk, st.tmp.data());
        return;
      }
      const UpdateFn update = update_for(dk, dl);
      UpdateArgs u{n, di, dj, dk, dl, oi, oj, ok, ol, v, nullptr, nullptr, nullptr};
      for (size_t d = 0; d < ndk; ++d) {
        u.D = Ds.data() + d * n2;
        u.Ja = wantJ && d < ndens ? buf + d * n2 : nullptr;
        u.Ka = withK ? buf + lenJ + d * n2 : nullptr;
        update(u);
      }
    };
```

and, per density plane, `quartet_update` (the $J$ half; the ket dims `dk`, `dl` are compile-time constants for 1, 3, 5 and 6 functions):

Source: `src/drivers/jk_update.hpp` lines 26–50
```cpp
template <size_t DK, size_t DL>
void quartet_update(const UpdateArgs& u) {
  const size_t n = u.n, di = u.di, dj = u.dj, dk = DK ? DK : u.dk, dl = DL ? DL : u.dl, skl = dk * dl;
  const size_t oi = u.oi, oj = u.oj, ok = u.ok, ol = u.ol;
  const double* Dd = u.D;
  double* Ja = u.Ja;
  double* Ka = u.Ka;
  for (size_t a = 0; a < di; ++a) {
    const size_t ia = oi + a;
    for (size_t b = 0; b < dj; ++b) {
      const size_t ib = oj + b;
      const double* vab = u.v + (a * dj + b) * skl;
      if (Ja) {
        const double dab = Dd[ia * n + ib];
        double s = 0.0;
        for (size_t cc = 0; cc < dk; ++cc) {
          const double* vr = vab + cc * dl;
          const double* Dr = Dd + (ok + cc) * n + ol;
          double* Jr = Ja + (ok + cc) * n + ol;
          for (size_t dd = 0; dd < dl; ++dd) {
            s += vr[dd] * Dr[dd];
            Jr[dd] += vr[dd] * dab;
          }
        }
        Ja[ia * n + ib] += s;
```

Each quartet block comes from `kernel::coulomb_4c_tile` (ket batches, below) or `kernel::coulomb_4c`, on pair data built once per call (`PairTable`). The innermost loop runs along rows of length $n$ of $D$ and of the accumulator, so loads and stores are contiguous. The $K$ part (lines 52–72) does the same with the four cross terms. `update_for` picks an instantiation with fixed ket dims (s, p, spherical and cartesian d; any other dims take the run-time form `quartet_update<0, 0>`): with run-time trip counts the loops of one to six iterations were dominated by loop overhead and mispredicted loop exits. All instantiations perform the same operations in the same order, so the results are bit-identical to the run-time form (`docs/benchmarks.md`, 2026-12-10). With `ExecOptions::nonsymmetric_k` the antisymmetric parts $D^a = (D - D^T)/2$ are appended as $n_d$ further densities that only the $K$ part sees (`ndk` $= 2 n_d$), and the result is $K = 	frac18(K^{\mathrm{acc}}[D^s] + K^{\mathrm{acc}}[D^s]^T) + 	frac18(K^{\mathrm{acc}}[D^a] - K^{\mathrm{acc}}[D^a]^T)$: the four mirror images of a quartet contribute $K^{\mathrm{acc}}[D^T]^T$, which is $+K^{\mathrm{acc}}[D^s]^T$ for the symmetric and $-K^{\mathrm{acc}}[D^a]^T$ for the antisymmetric part.

**Quartet loop and chunking.** The kept pairs (section 5.2) are in natural order; quartets are numbered linearly $L = p(p+1)/2 + q$, $q \le p$. The number of chunks is $\mathrm{clamp}(N_Q/64, 1, 512)$; chunk boundaries are placed where the accumulated quartet cost reaches total$/n_{\mathrm{chunk}}$ (cost $w_p w_q$, $\times 0.01$ for screened quartets). The boundaries do not depend on $n_t$. Inside a chunk, quartets are visited in tiles of `kTile` = 32 ket pairs: for each tile all bra rows of the chunk pass over it, so the ket pair data stay in cache. The tiles are grouped in blocks of `kJBlock` = 256 ket pairs; after the full-path quartets of a block come its J-engine quartets (below). The order depends only on the chunk. In the cost model a J-engine quartet counts $0.25\,w_p w_q$ (a `shortcut:` estimate; it moves only chunk boundaries).

**Ket batches (W53 M1, 2026-12-29).** A def2 quartet has only about 7 primitive quartets, too few to fill the SIMD lanes of the Boys function, the $R$ recursion and the lane set-up, and with one kernel call per quartet the fixed cost of a call is a large part of the time. For a bra pair and kets with $L \le 3$ each ($L \le 2$ until W53 M1b; spherical, segmented, at most 128 primitive pairs: `coulomb_4c_tile_takes`) `build_jk` therefore collects the full-path kets of one bra row in one ket tile (at most 32) and calls `kernel::coulomb_4c_tile` once per ket $L$. Its lanes $s = (j, l)$ are the primitive pairs of all kets $j$. For each bra primitive $k$ it forms $\tilde R_{n}[k, s]$, the $R$ tables with the prefactor and the degeneracy $f$ folded into the seeds, and contracts the bra side first, vectorised over $s$:

$$ W_r[h'][s] = \sum_k \sum_{h \in \mathrm{nz}(r)} E^{ab}_{k,h,r}\,\tilde R_{h+h'}[k, s], \qquad f\,(ab|cd_j)_{r c} = \sum_{l,h'} (-1)^{|h'|}\, W_r[h'][(j,l)]\, E^{cd_j}_{l,h',c}. $$

$\mathrm{nz}(r)$ are the Hermite components which the product of the two harmonics of row $r$ can have (a compile-time table; on average 3.7 of 10 for a $pp$ pair); the other elements of $E^{ab}$ are structural zeros. The kernel applies no primitive-quartet screening (the $10^{-18}$ test of `coulomb_4c` would only mask lanes). The lane arithmetic does not depend on the neighbouring lanes and the second sum runs over one ket's lanes, so a block has the same bits whatever other kets are in the call (`tests/unit/test_coulomb_4c_tile.cpp`): chunk cuts through a row change nothing. The blocks of a row are buffered (32 × 232 doubles per thread, from the arena) and digested together with the row's other quartets in ket order. The screening decisions are untouched; $J$ and $K$ differ from the unbatched build by rounding.

Classes with $L_{ab} = 3$ or $L_{cd} = 3$ use the same two steps with run-time Hermite counts (`coulomb_4c_tile_l3.cpp`; fully unrolled, their code would dominate the build time): 2 × 4-vector register tiles over $(h', s)$ and the non-zeros of a row, and the rows of $W$ packed as closely as the lanes in use allow. `StoredJK::create` and `create_streaming` fill their blocks with the same calls (`compute_row` in `stored_jk.cpp`), at most 32 kets each, through a buffer, because the kernel writes up to three doubles behind a block and the neighbour may belong to another thread.

**Ket batches of the gradient (W53 M1b, 2026-12-29).** `coulomb_4c_gradient` queues its quartets in the same way for pairs with $L \le 2$ and calls `kernel::coulomb_4c_tile_grad`. With the weights of a ket contracted with its $E^{cd}$ beforehand, $G_r[h', s]$, the energy-like sum of one ket is $S = \sum_{r,h,h'} E^{ab}_{r h}\,\tilde R_{h+h'}\,G_r[h']$. One pass over the lanes forms three partial contractions, from which all centre derivatives follow with $\mathbf P$ and $\mathbf A - \mathbf B$ (bra) and $\mathbf Q$ and $\mathbf C - \mathbf D$ (ket) as independent variables:

$$ \mathbf F_A = \frac{a}{p}\,\frac{\partial S}{\partial \mathbf P} + \frac{\partial E^{ab}}{\partial(\mathbf A-\mathbf B)}\cdot V, \qquad \mathbf F_C = -\frac{c}{q}\,\frac{\partial S}{\partial \mathbf P} + \frac{\partial E^{cd}}{\partial(\mathbf C-\mathbf D)}\cdot I, $$

where $V = \tilde R G$ and $I = E^{ab} \tilde R$, $\mathbf F_B = \partial S/\partial\mathbf P - \mathbf F_A$ and $\mathbf F_D = -(\mathbf F_A + \mathbf F_B + \mathbf F_C)$. The screening tests are those of the unbatched gradient, and a ket's result does not depend on the other kets of the call, so the gradient has the same bits for every thread count. Quartets with a pair of $L \ge 3$ still go one by one through `contract_coulomb_4c_deriv`.

**J-engine (W52 Q27, 2026-12-25).** A quartet that only $J$ needs (section 5.2) and that the ket batches do not take does not form its AO block. With the McMurchie-Davidson pair expansion $\phi_a\phi_b = \sum_{k,h} E^{ab}_{k,h}\,\Lambda_h(P_k)$ (contraction and cart-to-sph folded into $E$, `ShellPairData`), the Hermite density of a pair is $\tilde D^{ab}_{k,h} = \sum_{r} E^{ab}_{k,h,r} D^s_r$ ($r$ the rows of the pair block; `hermite_density`, built once per call for every kept pair: $8 n_d \sum_p n^{\mathrm{prim}}_p n^{\mathrm{herm}}_p$ bytes). With $G_{kl}[h][h'] = \frac{2\pi^{5/2}}{p_k q_l\sqrt{p_k+q_l}}(-1)^{|h'|}R_{h+h'}(\alpha_{kl}, P_k - Q_l)$, the formula of `coulomb_4c`,

$$ (ab|cd)\,D^s_{cd}\ \text{summed over } cd = \sum_{k,h} E^{ab}_{k,h}\,V^{ab}_{k,h}, \qquad V^{ab}_{k,h} = \sum_{l,h'} G_{kl}[h][h']\,\tilde D^{cd}_{l,h'}, $$

and symmetrically $V^{cd}_{l,h'} = \sum_{k,h} G_{kl}[h][h']\,\tilde D^{ab}_{k,h}$. `kernel::coulomb_4c_jengine` takes one bra pair and its J-engine kets of one block with equal $L$ (degeneracy $f$ as the scale), forms the lanes $(k, l)$ of all kets in batches of up to 256 (one `lane_r` call per batch: the same primitive screening, Boys / R code and $\omega$ handling as `coulomb_4c`), and per density contracts $R$ with the ket densities ($V^{ab}$, summed over the lanes of one bra primitive) and with the bra density ($V^{cd}$, per lane), vectorised over lanes. `hermite_apply` turns $V^{ab}$ into $J^{\mathrm{acc}}$ rows after the bra row and every $V^{cd}$ after the block. Per primitive quartet this costs the $R$ table plus $2 n_d n^{\mathrm{herm}}_{ab} n^{\mathrm{herm}}_{cd}$ multiply-adds, against the full path's AO transformation and the $J$/$K$ update of $n_{ab} n_{cd}$ elements. $J$ equals the full path's to rounding (bench `build_jk conv`: $\le 6\times10^{-15}$ relative to $\max|J|$); the batches never depend on $n_d$, so $n_d$ copies of one density give the single call's bits, and $J$ is bit-identical for every thread count.

**Ordered fold and the memory cap (defect D8).** Every chunk has a buffer of $n_d n^2$ doubles per requested matrix, folded in chunk order by `SlicedFold` (`jk_direct.cpp`; the order of `OrderedFold`, section 6.3, see "Many densities" below). Before defect D8 was fixed, the number of buffers was unbounded (one per chunk in flight, up to 512). Now a chunk may start only when the chunk `window` places earlier has been folded:

Source: `src/drivers/jk_direct.cpp` lines 557–562
```cpp
  // Memory bound: chunk c may start only once chunk c - window has been folded, so at most `window` chunk
  // buffers exist at a time (window = opt.buffer_bytes / buffer size, >= 1). Chunks are handed out in
  // increasing order, so the oldest unfolded chunk is always running or being folded (never waiting): no
  // deadlock. The window decides only WHEN a chunk runs, never what it adds or in which order buffers are folded.
  const size_t buf_bytes = std::max<size_t>(1, (lenJ + lenK) * sizeof(double));
  const size_t window = std::max<size_t>(1, opt.buffer_bytes / buf_bytes);
```

Source: `src/drivers/jk_direct.cpp` lines 754–762
```cpp
  parallel_tasks(nch, nt, [&](size_t c, ThreadState& st) {
    // folded(): buffers folded in every slice (a finished chunk's buffer stays until its last slice is folded);
    // before waiting, help with what is ready
    if (c >= window && c - window >= fold.folded()) fold.finish();
    {
      std::unique_lock<std::mutex> lk(wmtx);
      wcv.wait(lk, [&] { return aborted || c < fold.folded() + window; });
      if (aborted) return;  // another chunk threw; parallel_tasks rethrows its exception
    }
```

A thread waits on a condition variable until `c < fold.folded() + window`, where `fold.folded()` is the number of leading chunks whose buffers are folded in every slice (free again); before it waits it folds what is ready itself. Every time `fold.folded()` grows (the only state besides `aborted` that the waiters test), the thread that folded the chunk's last slice, in a submit or in such a pre-wait fold, locks and unlocks the window mutex and wakes all waiters (the `on_folded` callback of `SlicedFold`). A first version woke them only after a chunk's submit, so a fold completed in the pre-wait call was never announced and `build_jk` could hang (review R21, 2026-12-24: 5 of 420 calls at 16 threads, 15 at 7; `tests/unit/test_jk_window_stress.cpp`). Since 2026-12-24 (W52 Q12) the bound counts folded buffers; before, it counted finished chunks, so buffers that waited for the serial fold came on top (decane def2-SVP, 69 densities, 48 threads: 6.3 GB RSS at a 6 GB cap; folding by slices without the new bound 7.9 GB). If a chunk throws, `aborted` releases the waiters and `parallel_tasks` rethrows. With `buffer_bytes` below $n_t \times$ buffer size some threads idle; the values do not change (`docs/verification.md`, limitations).

After the loop (and `fold.finish()`), lines 473–506 form $J = \frac14(J^{\mathrm{acc}} + (J^{\mathrm{acc}})^T)$ and $K = \frac18(K^{\mathrm{acc}} + (K^{\mathrm{acc}})^T)$ element by element. The `omega` of the call reaches `coulomb_4c` and the Schwarz factors, so range-separated exchange is `build_jk` with $\omega \ne 0$ (`fock.hpp`).

**Many densities (W52 Q12, 2026-12-24).** A call with $n_d$ densities (DUSK's exact-K CPHF: one call per batch of up to $3 n_{\mathrm{atom}}$ response densities) computes each kept quartet once and applies it to every density; the screening weight is the block maximum over all densities, so a quartet is skipped only if every density would skip it. Two parts of the call grew with $n_d$ and are now changed, both bit-exact:

- *Density-interleaved update.* From `kInterleaveMin` = 14 density planes on (symmetric plus antisymmetric), the densities are copied to the layout $D[(r n + c) n_d + d]$ and the chunk buffers use the same layout; `quartet_update_multi` (`jk_update.hpp`) applies each integral with one contiguous, vectorised loop over the densities. Per density it performs exactly the operations of `quartet_update` in the same order (the density loop is the innermost one; where two targets can coincide, $a = b$ in a diagonal bra shell, the two updates stay in separate loops in the planar order), so the bits do not depend on the layout. Below about a dozen planes the planar form with compile-time ket dims is faster (measurements at `kInterleaveMin`).
- *Fold of what was written, on several threads.* A chunk writes only the rows of its bra shells $I$, $J$ (the $K$ part) and of $I$ and its ket shells $K$ (the $J$ part); `SlicedFold` records them per shell, zeroes only those rows when the buffer is reused and folds only those rows (the other rows hold $+0.0$; the target, a sum of such buffers starting at $+0.0$, is never $-0.0$, so skipping them changes no bit; the same argument as `StoredJK::contract`, I73). The rows are cut into up to 64 slices of shells; each slice has its own next chunk, and a thread that hands in a buffer folds every slice no other thread is folding. Every element still receives the buffers in chunk order. Before, one thread folded whole buffers of $2 n_d n^2$ doubles (35 MB for $n_d = 69$, heptane def2-SVP) up to 512 times per call, and that serial fold bounded the call: 3.7 s at 16 and 3.5 s at 48 threads.

For $n_d > 1$ a density's $J$, $K$ differ from its single call by the quartets another density keeps and by the chunk boundaries (the cost model sees the maximum weights); both are rounding-level and inside the per-quartet screening bound (`docs/benchmarks.md`, 2026-12-24). With one density and with $n_d$ copies of one density the bits equal the single call (`tests/ref/test_contracted_jk.cpp`). Memory is unchanged: at most `buffer_bytes` / ($8 (n_J + n_K) n_d n^2$) chunk buffers.

**Error.** Rounding level plus the screening of section 5.2. Bit-identical for every thread count (fixed chunks, ordered fold, window affects only timing).

**Effect.** `docs/benchmarks.md`: J+K benzene/def2-SVP 0.483 s / 0.0851 s / 0.0518 s at 1 / 8 / 32 threads, 0.66 / 0.73 / 1.02 of the libcint loop and 0.42–0.80 of the dense route; decane/def2-SVP 0.78–0.85 of libcint. `docs/history/status-log.md` records 64–74 % 8-thread efficiency for `build_jk`, with the loss in the chunk work and no simple fix found.

**Thread scaling, measured 2026-11-28** (i9-13900, suite `scf`, cases `build_jk scaling`; throwaway per-thread instrumentation, since removed). Water18 (18 waters on a grid, 432 functions), J + K, thread-summed times of one call at 1 / 8 / 24 threads before the change: integral kernel 19.7 / 34.7 / 57.8 s, contraction into the chunk buffer 4.5 / 8.2 / 12.4 s, zeroing and folding of the chunk buffers 0.21 / 0.30 / 0.62 s, waiting on the window 0, idle at the end 0 / 0.3 / 2.2 s; set-up 3.3 / 0.73 / 0.52 s wall, final symmetrisation below 1 ms. Kernel and contraction grow by the same factor with the thread count (contraction / kernel 0.23 / 0.24 / 0.21), so the loss is not in the accumulation buffers: it is the per-core speed. Sustained all-core load on this CPU is power-limited: the P-core clock falls from about 4.8 GHz (1 thread) to 3.8 GHz (8 threads) and 2.8 GHz (24 threads) about 6 s into the load (the first call of a fresh process is up to 1.6 times faster; with 30 s pauses every call is). With 8 threads, one per P-core (affinity mask 0x5555) is 5.4 s against 6.5 s unrestricted (the scheduler shares cores); 8 threads on 4 P-cores with hyper-threading 7.8 s; 16 threads on the 16 E-cores 4.3–4.6 s, the same as 16 unrestricted. Efficiency against the single-thread time therefore cannot reach 100 % on this machine whatever the code does. The one algorithmic loss was the screening test: evaluated about $1.5\times10^8$ times in the cost model (most of the 3.3 s set-up, partly serial in the chunk boundaries) and again in the chunk loop, at about 20 ns each through `kept[]`/`all[]` indirections. With the bra part hoisted (section 5.2) the set-up is 0.07 s at 8 threads, and the results are bit-identical to the previous code (same decisions, same chunk boundaries). Same-binary A/B against the previous code (the old `build_jk`, since removed from the code), best of 5 after a warm-up pair, new / old: water18 0.80 / 0.85 / 0.84 / 0.83 / 0.83 at 1 / 4 / 8 / 16 / 24 threads (5.48 s at 8, 3.14 s at 24); eicosane 0.85 / 0.89 / 0.88 / 0.88 / 0.88; decane 0.90 / 0.89 / 0.87 / 0.86 / 0.86.

### 11. Derivative drivers and gradient helpers

#### 11.1 Translational invariance

**Problem.** A three-centre derivative has three centres and a four-centre one four, each with three directions. Computing all of them directly multiplies the cost.

**Mathematics.** The integrals depend only on centre differences, so $\sum_X \partial/\partial X = 0$:

$$ \frac{\partial (ab|P)}{\partial B} = -\frac{\partial (ab|P)}{\partial A} - \frac{\partial (ab|P)}{\partial C}, \qquad \frac{\partial (ab|cd)}{\partial D} = -\Big(\frac{\partial}{\partial A} + \frac{\partial}{\partial B} + \frac{\partial}{\partial C}\Big)(ab|cd). $$

**Code.** The pair-data "need" flags select what is built:

Source: `src/drivers/deriv_drivers.cpp` lines 239–241
```cpp
  // Coulomb: d/dA direct (derivative bra), d/dC by the Hermite shift, d/dB = -(A + C); aux derivative: plain pair
  const unsigned need = kind == 0 ? (which == 0 ? kernel::kPairNeedA : kernel::kPairNeedBase)
                                  : (which == 0 ? (kernel::kPairNeedA | kernel::kPairNeedB) : kernel::kPairNeedBase);
```

For Coulomb $(ab|P)$ only the derivative bra of $A$ is built; the derivative with respect to $C$ is a shift of the Hermite index of the one-centre function (part 1), and $B$ follows from invariance. The auxiliary-centre derivative needs only the plain pair. The three-centre overlap builds both $A$ and $B$ derivatives. For $(ab|cd)$ the pair table holds combined $(\partial_A, \partial_B)$ views; every quartet uses $(\partial_{AB}\,ab|cd)$ and $(ab|\partial_C\,cd)$, and $D$ follows from invariance (`DerivPairTable`, lines 393–399). The ip1 tensor writes the $A$ block at $[\mu][\nu]$ and the $B$ block at $[\nu][\mu]$, so one kernel call fills both places. The derivative tensor drivers use the planner of section 6; `run3_ip` builds the pair data lazily, only if some block of the task survives screening.

**Error.** Rounding level, but a derived centre carries an absolute error at the natural (Schwarz) scale of the derivative: elements far below that scale have no relative accuracy (`docs/verification.md`, known limitations, with the example of a $(ss|f)$ derivative at $10^{-6}$ bohr separation).

#### 11.2 Contracted RI-J gradient

**Problem.** The RI-J gradient term $\sum_{\mu\nu P} D_{\mu\nu} c_P\,\partial(\mu\nu|P)/\partial R$ would need the $3 n^2 n_{aux}$ derivative tensor.

**Mathematics.** For each pair the density is contracted with the derivative bra first ($\sum_r w_r\,\partial_A E[\cdot][\cdot][r]$, `contract_deriv_bra`), and the coefficients with the auxiliary functions inside the kernel (`coulomb_3c_deriv_contracted`), which returns the $3\times3$ pieces $g_A, g_B, g_C$ of one (pair, auxiliary shell) combination. $w_r$ is the pair density of section 8.1.

**Code.** See the excerpt in section 5.3: the contracted bra is built once per pair; each auxiliary shell costs one contracted kernel call that adds nine numbers to the row's gradient slot. Rows (orbital shells $i$, all $j \le i$) are tasks of `run_rows`, taken largest index first, each with its own `[natom][3]` slot summed in row order (section 6.3). The nuclear-attraction gradient helpers use the same pattern (`nuclear_pair_contracted`).

**Error.** Rounding level plus the screening of section 5.3.

**Effect.** `docs/benchmarks.md`, 8 threads, benzene/def2-SVP+jkfit: `coulomb_3c_gradient` 11.3 ms against 87.9 ms for the libcint loop (0.13); its time is 2.3× that of the energy `coulomb_3c` driver, against 6.8× for libcint.

### 12. Range separation in the drivers

**Problem.** Range-separated functionals need $\mathrm{erf}(\omega r)/r$ and $\mathrm{erfc}(|\omega| r)/r$ in every Coulomb class, with screening that stays valid.

**Mathematics and convention.** `ExecOptions::omega`: $\omega = 0$ gives $1/r_{12}$, $\omega > 0$ gives $\mathrm{erf}(\omega r_{12})/r_{12}$ (long range), $\omega < 0$ gives $\mathrm{erfc}(|\omega| r_{12})/r_{12}$ (short range), the libcint sign convention (`docs/conventions.md`). The kernels (part 1) evaluate erfc directly with the short-range Boys function (defect D6), not as $1/r$ minus erf.

**How it reaches the kernels.** The drivers pass `opt.omega` unchanged to every Coulomb kernel call and to every Schwarz factor:

Source: `src/drivers/drivers.cpp` lines 206–209
```cpp
  run2(
      A, B, sym, 1, out, opt,
      [&](size_t i, size_t j, Workspace& ws, double* o) { kernel::coulomb_2c(ta.d[i], tb.d[j], opt.omega, ws, o); },
      [&](size_t i, size_t j) { return scr && ta.q[i] * tb.q[j] < tau; });
```

The same holds for `coulomb_3c`, `coulomb_4c`, `build_jk`, the contracted Coulomb drivers, the Coulomb metric of `DensityFitter` and the Coulomb derivative drivers. One-electron drivers, ⟨abP⟩ and the overlap metric ignore `omega`.

**How it reaches the screening bounds.** (1) $Q_{ab}$, $Q_P$ and $Q^d$ are computed with the operator of the call, so the Schwarz bound is the bound of that operator (positive semidefinite for all three). (2) The envelope bound $Q^{\mathrm{env}}$ uses $0 \le g(r_{12}) \le 1/r_{12}$ and is valid for all three without change. (3) The estimate (section 3) replaces the auxiliary exponent by $\alpha_P\omega^2/(\alpha_P + \omega^2)$ for $\omega \ne 0$ and sets separated erfc blocks to zero.

**Error.** See part 1 for the kernels; `docs/verification.md` lists the delta-like erfc regime ($\omega^2 \gg$ exponents, high $L$) as a known limitation of the recursion.

**Effect.** `docs/history/status-log.md`: an erfc integral costs 1.3–1.6× the erf integral.

### 13. Compiler and build settings

**Problem.** Bit-identical results across thread counts require that the compiler does not change the arithmetic between code paths. Speed requires SIMD code generation for the target.

**Code.**

Source: `cmake/Options.cmake` lines 199–212
```cpp
# Warnings, arch and fp-contract on every target; runtime + BLAS on the library
# (PUBLIC, so test executables inherit them). Never -ffast-math.
function(bite_apply_options tgt)
  get_target_property(_type ${tgt} TYPE)
  if(BITE_CLANG_CL)
    target_compile_options(${tgt} PRIVATE /W4 /clang:-ffp-contract=off)
    if(BITE_ARCH MATCHES "^x86-64-v[234]$")
      target_compile_options(${tgt} PRIVATE /clang:-march=${BITE_ARCH})
    elseif(BITE_ARCH STREQUAL "native")
      target_compile_options(${tgt} PRIVATE /clang:-march=native)
    endif()
    target_compile_definitions(${tgt} PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
  else()
    target_compile_options(${tgt} PRIVATE -Wall -Wextra -ffp-contract=off)
```

- **`-ffp-contract=off`** on every target. The compiler may not fuse `a*b + c` on its own. Fused operations appear only where the code asks for them (`simd.hpp`: `fmadd` is fused where the target has hardware FMA, with the same rule as the scalar Boys code so that scalar and batched results can match bit for bit; `fma_exact` is always fused, for error-free transformations). The batched kernels rely on this when they state that every element is the same FMA chain regardless of the list (section 6.3).
- **No `-ffast-math`** (comment above). No reassociation, so fixed summation orders (`dot4`, four partial sums in `hermite_density`, fixed horizontal sums in `jp_tile`) stay fixed.
- **`BITE_AVX2`** (default `OFF`, `cmake/Avx2Option.cmake`, W52 q11): `ON` replaces `BITE_ARCH` `portable` by `x86-64-v3` through a normal variable (the cache keeps the user's value, so switching `OFF` again restores portable), keeps `v3` / `v4` / `native` and stops with `FATAL_ERROR` for other values; the dispatch copies are off because `BITE_AVX2_DISPATCH` needs `BITE_ARCH=portable`. Only when `ON`: `check_cxx_source_compiles` with the flags (`__AVX2__` and `__FMA__` must be defined) and `try_run` of `cmake/avx2_host_check.cpp` (built without AVX flags: cpuid leaf 1 / 7, xgetbv XCR0 bits 1 + 2) on the build machine (warning, `BITE_AVX2_STRICT=ON`: error, cross-compiling: skipped). `tests/avx2_option_matrix.cmake` (`unit.avx2_option_matrix`) configures the cases OFF / ON / ON + `x86-64` / `v2` / `v3` / `v4` / `native` / STRICT. The usage requirements of the exported target are unchanged (ISA flags are PRIVATE; the load-time guard reads `BITE_ARCH_KIND` from `config.hpp`).
- **`BITE_ARCH`**: `portable` (no `-march`), `x86-64-v2`, `x86-64-v3` (AVX2 + FMA, opt-in), `x86-64-v4` or `native`; `portable` is the default on every platform since issue #52 (a hard `-march` would override a parent project's ISA choice). A library compiled for any extension of the table `src/core/cpu_isa_table.txt` (SSE3 ... SSE4.2, POPCNT, CX16, SAHF, AVX, AVX2, FMA, BMI, F16C, LZCNT, MOVBE, XSAVE, AVX-512 F/CD/BW/DQ/VL/IFMA/VBMI/VBMI2/VNNI/BITALG/VPOPCNTDQ/BF16/FP16, GFNI, VAES, VPCLMULQDQ, AES, PCLMUL, ADX, SHA, RDRND, RDSEED, SSE4A, AMX, ...; from `BITE_ARCH`, a parent's `-march=...` or `-mavx2`) is checked when it is loaded. The table is the single source: one row per extension with the compiler macro, the CPUID leaf / sub-leaf / register / bit and the XCR0 state it needs (none, ymm, opmask + zmm, AMX tile). `cmake/CpuIsa.cmake` generates `core/cpu_isa_detect.inc` (the CPUID tests, used by `cpu_guard.cpp`) and `core/cpu_isa_compiled.inc` (`#if defined(<macro>)` per row, used by `cpu_features.cpp`, so the mask is that of the real build flags, data only); extensions the compiler defines but never emits for ordinary code (SGX, PCONFIG, RTM, PKU, CET, Key Locker, ...) are `ignore` rows with a reason. `unit.cpu_isa_table` (`tests/cpu_isa_table.cmake`) asks the compiler for `-march=X -dM -E` of 16 values plus `native` (x86-64, v2/v3/v4, haswell ... znver4, sapphirerapids, alderlake) and fails when it defines an ISA macro that is not in the table (a new `-march`, a newer compiler or a new build host), when the generated mask differs from the macros read through the table, or when the mask of x86-64, v2, v3, v4 is not exactly the expected set. `core/cpu_guard.cpp` has a `constructor(101)` (`.CRT$XCAA` with MSVC) that reads CPUID and XCR0 (`<cpuid.h>` / `<intrin.h>`, plain C, no `std::string`) and, if an extension or the OS state for it is missing, writes ONE line to stderr (`bite: this CPU or OS lacks <names>, which this build of BITE (BITE_ARCH=<arch>, and the compiler flags of the project that built it) was compiled for. Rebuild ...`) and calls `abort()`. CMake compiles that file with `-mno-sse3 -mno-avx ... -mno-avx512f` after the parent's flags (`/arch:SSE2` for cl.exe), `unit.cpu_guard_isa` disassembles its object and fails on any VEX/EVEX/BMI/LZCNT/MOVBE/POPCNT/CRC32 instruction, and `basis.cpp`, `basis_io.cpp`, `ecp.cpp`, `engine.cpp`, `deriv_engine.cpp`, `version.cpp`, `capi.cpp` carry an anchor symbol that makes a static link pull the guard in. The test hook (`BITE_CPU_GUARD_TEST_HIDE=AVX2,FMA` makes the guard behave as if those were required and missing) is compiled only into a second copy of the guard, `generated/core/cpu_guard_hook.cpp` (defines `BITE_CPU_GUARD_TEST_HOOK`, includes `cpu_guard.cpp`), that is linked into the unit-test executable alone: libbite, an installed library and any consumer never contain the string, so no environment of an end user can enable it. A per-call check could not cover free functions such as `parse_gaussian94`, whose AVX2 code runs on entry. With AVX the SIMD width is 4 doubles, with SSE2 or NEON 2, else 1 (`simd.hpp`); AVX-512 is not used unless the width is forced, except for the `StoredJK::contract` row kernels: on x86-64 with clang or GCC they also exist as an x86-64-v4 clone (256-bit vectors), chosen at run time by CPUID, with the same operations and results (`BITE_AVX512_DISPATCH`, default `ON`).
  Since W52 Q2 five more sources have copies: `integrals/ecp_kernel` (the semi-local ECP kernel), `md/hermite_point_batch` (the R tables of the point potentials), `drivers/point_potential` and `drivers/stored_jk`, and `drivers/linalg` in builds with `BITE_BLAS=NONE` only (the built-in Cholesky, triangular, gemm and eigen code; with a BLAS the time is in the BLAS and the `BITE_LA_*` macros of `linalg.hpp` are empty). Not copied: `jk_direct` (portable + dispatch within 1 % of x86-64-v3 on build_jk) and `ao_values`. Two rules make driver sources copyable. (1) Pre-include: `BITE_AVX2_PRE_<stem>` in CMakeLists.txt lists internal headers that the wrapper includes before the target region, so their inline functions and class members (`StoredJK::Impl`, `PointPotentialPlan::Impl`, `Scratch`, `ThreadState`, the parallel helpers) stay baseline code shared by both copies; the two `Impl` structs moved into `stored_jk_impl.hpp` / `point_potential_impl.hpp` for that. (2) Selective copy: the public members, planning, file I/O and test hooks of these drivers are compiled in the baseline only (`#if !defined(BITE_ISA_AVX2_TU)`) and call the hot internals through entry functions in `drv::sjk` / `drv::pp` (inside `BITE_ISA_BEGIN/END`), so there is one public symbol per function; globals the hooks set (`g_chunk_doubles`, `g_block_tests`, `g_block_stats`, `la::detail::g_avx512_products`) are declared `extern` and defined in the baseline. A `target("arch=x86-64-v4")` on a function inside the region wins over the pragma, so the AVX-512 clones of `StoredJK` and of the no-BLAS products (i41b) exist in the AVX2 copies too and fuse like those of an x86-64-v3 build (the baseline's clones have no FMA in their source); `set_avx512_products` switches the clone of whichever copy runs. Per-thread caches whose layout depends on the vector width remember the copy that filled them: the ECP angular tables (`Scratch::ang_copy`) are cleared when `isa::set_mode` switches copies within a process (without that the AVX2 copy read the baseline's 2-wide padded tables and its radial quadrature did not converge). OpenMP in a copied source (W52 q29, review XREV_W8 F1): clang outlines a `#pragma omp parallel` region into a function of its own, and that function does not get the `target("avx2,fma")` of the wrapper's pragma region, so code written directly in the region is baseline code inside the AVX2 copy, and a 256-bit `sd::vd` passed or returned there is a compile error (the default clang Linux build, portable + `BITE_BLAS=NONE` + OpenMP, did not compile after Q15). A parallel region in a copied source therefore only calls a lambda defined in the source (the blocked eigh's team in `sytrd_blocked`); the `drv::parallel_*` helpers do the same. `tests/isa_dispatch_objs.sh` fails on an SSE (non-VEX) instruction in an outlined region of a copy, and on a global `avx2::` function of a copy that no object references, i.e. a copy whose baseline does not start with `BITE_ISA_TRY_AVX2` (XREV_W8 F2: the #51 kernels `contract_deriv_pair_rows` and `coulomb_3c_deriv_ket_contracted` were defined inside `BITE_ISA_BEGIN/END` but declared outside, so portable builds always ran their SSE2 code).
  Since W52 Q43 the fused small-class steps of the four-centre kernel (`small_step`, `small_step_s1`, W52 Q31) are explicitly instantiated in `integrals/coulomb_4c_small_x0.cpp` ... `_x3.cpp`, one source per outer pair L, each with its own copy (definitions in `coulomb_4c_small.hpp`, declared between `BITE_ISA_BEGIN/END`), instead of implicitly in `coulomb_4c.cpp`, whose object (and copy) took five to six times as long to compile as before Q31 (clang), 15 to 30 times with GCC. The machine code is the same instruction for instruction; the grouping by the outer pair's L is what keeps it so (clang's optimisation of a function depends on the other users of shared helpers in its module: a split by the inner pair's L, or of the LX = 3 group, changes register assignments).
- **OpenMP runtime** (`BITE_OPENMP`): `IOMP` (Intel runtime from the project environment; default on Windows), `SYSTEM` (the compiler's own; default on Linux), `LLVM`, or `OFF` (default on macOS; drivers run serially and ignore `nthreads`). One interface target carries the single runtime to link. MKL uses `intel_thread` threading with IOMP and the sequential variant with `LLVM` or `OFF`, to keep a single OpenMP runtime in the process. GCC has no `-fopenmp=<runtime>`: with `IOMP` it compiles with `-fopenmp` and links only libiomp5, which provides the `GOMP_*` entry points.
- **Aliasing.** Hot loops keep bounds in locals and use `__restrict` because clang-cl compiles with `-fno-strict-aliasing` (comments in `coulomb_3c_batch.cpp` and other kernels).

**Error.** Bit-identical results are claimed for different thread counts of one build, not between builds with different compiler, `BITE_ARCH` or OpenMP setting (`docs/guide.md` §7). One exception by construction: a portable clang build with `BITE_AVX2_DISPATCH` on a CPU with AVX2 + FMA computes the dispatched kernels with the code of an `x86-64-v3` build and gives its bits (memcmp-equal on 14 driver results, `docs/benchmarks.md`); on CPUs without AVX2 or with `BITE_ISA=baseline` it differs from that in the last digits (baseline against AVX2 on one CPU, largest difference relative to the largest element of each result (53 driver results, review R14): integrals, first derivatives, gradients, point potentials and `build_jk` J / K at most 4.0e-16, the ECP matrix 7.2e-16; Hessians 1.3e-16 to 4.6e-15 (four-centre erf); results behind the density-fitting solve more, `coulomb_matrix_ri` 3.4e-14 and `ri_jk_gradient` 1.7e-12 (its exchange part 2.5e-11 of its own largest element). The last is the condition of the fit, not lost accuracy: the Coulomb metric of def2-universal-jkfit for benzene has condition 2.2e9, and a change of the density by one unit in the last place (2.2e-16 relative) moves the same two results by 2.4e-14 and 6.6e-12 with the baseline kernels alone; #52's portable and `x86-64-v3` builds differ by the same amounts), and so do paths through kernels outside the dispatched set that use `simd::fmadd` (`ao_values`). Since W52 Q2 the ECP integrals and their derivatives, point potentials (dense, contracted, several densities, plans, gradients, Hessians), `StoredJK` and, without BLAS, the built-in linear algebra are also memcmp-equal to x86-64-v3 (24 more results, OpenMP off and Intel OpenMP with 1 and 8 threads). Since W52 q29 also `coulomb_3c_deriv_atoms_density` / `_coefficients` (their #51 kernels had dead copies until then, XREV_W8 F2): on the review harness (`scratch-w52-q29/h/xr.cpp`, 28 results on C6H5F def2-SVP / def2-universal-jkfit) portable + dispatch + MKL gives the bits of x86-64-v3 + MKL in 28 of 28 (1 thread), and portable + libomp + `BITE_BLAS=NONE` those of x86-64-v3 + libomp + `BITE_BLAS=NONE` in 28 of 28 at 1 and 4 threads, including the blocked eigh with its OpenMP team (n = 300).

**Effect.** All numbers in `docs/benchmarks.md` were measured with clang-cl 22.1.8, RelWithDebInfo, `x86-64-v3`, `-ffp-contract=off`, Intel OpenMP. No comparison against other settings is recorded.

## Portability status

Checked 2026-12-11 (BITE issue #4, i49) by cross-compiling only; nothing was run on ARM64 or macOS.

**Command.** clang++ 22 on x86-64 Linux, `--target=aarch64-linux-gnu -fsyntax-only -std=c++20 -Wall -Wextra -ffp-contract=off -O2`, include paths `include`, the generated directory and `src`, with the host libstdc++ 11 headers and glibc headers. The glibc headers of the host are x86-64 ones, so two shim headers were put first on the include path: an empty `gnu/stubs-32.h` and a `bits/wordsize.h` defining `__WORDSIZE 64`. Without the second one `uintptr_t` becomes 32 bit and every pointer cast fails, which is an artefact of the host headers, not of the sources. Configuration as verify config C (`BITE_OPENMP=OFF`, `BITE_BLAS=NONE`).

**Result.** All 55 translation units of `src/` and the 66 test translation units compile with 0 errors and 0 warnings, for the default width (2 lanes, GNU vectors lowered to NEON) and for `-DBITE_SIMD_WIDTH=1` (scalar) and `-DBITE_SIMD_WIDTH=4` (src only). Nothing x86-specific is reachable: the AVX2 intrinsics in `math/simd.hpp` sit behind `BITE_SIMD_WIDTH == 4 && __AVX2__`, `malloc.h` is included for MSVC only, `release_memory` and `/proc/self/cgroup` code is under `__linux__`, aligned allocation uses `posix_memalign`, `BITE_HOT_ALIGN` is `__attribute__((aligned(64)))`, FMA is detected with `__aarch64__`, and there is no `long double` in the library (only in a test reference). `-march=x86-64-v3` is now only passed on x86 CPUs (an explicit `-DBITE_ARCH=x86-64-v3` on ARM64 used to give a compiler error); the default on ARM is already `portable`, and `native` on Apple silicon uses `-mcpu=native`.

**Not covered (needs real hardware or an SDK).**
- macOS: no Apple SDK or libc++ on the cluster, so `--target=arm64-apple-macos` cannot be checked (against glibc headers it fails in system headers only). Untested: AppleClang with `BITE_BLAS=ACCELERATE`, `BITE_OPENMP=SYSTEM` (libomp from Homebrew), the Accelerate LAPACKE availability, `bench/main.cpp` (needs the libcint adapter; its affinity code is `__linux__` only, CPU brand falls back to "unknown" off Linux and Windows).
- Linking and running: no `qemu-aarch64` on the cluster (checked), so no statically linked test was run. Numerical behaviour on ARM (FMA fused in `fmadd` through `__builtin_fma`, denormals, `libm` `exp`/`erf` differences) is unverified; tests with tight bitwise comparisons between the scalar and vector routes should be run first.
- Performance: there is no hand-written NEON path; the 2-lane GNU vector code relies on the compiler. See `optimization-backlog.md`.
