# Migrating from libcint

A side-by-side mapping for code that currently builds `atm`/`bas`/`env` and calls libcint (directly, or
through PySCF-style wrappers). The mapping is the one used and tested by the libcint adapter of the test
suite (`reference/libcint_adapter.cpp`, `reference/libcint_adapter_deriv.cpp`; libcint 6.1.3 fork with
`PYPZPX=ON`, `WITH_RANGE_COULOMB=ON`). Definitions of the bite side: [conventions.md](conventions.md),
usage: [guide.md](guide.md). The code in sections 1 and 2 was compiled and run (the results are printed below).

## 0. Checklist of the things that differ

| topic | libcint | bite |
|---|---|---|
| input | `atm`, `bas`, `env` int/double arrays, shell tuples `shls[]` | `Shell` / `Basis` objects, shells addressed by index or `ShellView` |
| output layout | `out[comp][..][j][i]`, **first** shell index fastest (column-major) | `out[comp][i][j]..`, **last** index fastest (row-major) |
| spherical p order | `x y z`, or `y z x` if libcint was built with `PYPZPX` | always `y z x` |
| spherical `l >= 2` | real solid harmonics, same tables | identical (`g_trans_cart2sph` compared, deviation 0 up to `l = 4`, `<= 2e-13` for `l <= 10`) |
| cartesian normalisation | coefficient you put in `env` (typically `CINTgto_norm(l,a)`); libcint multiplies `s`, `p` shells by `sqrt(1/4pi)`, `sqrt(3/4pi)` internally | `Unit`: `N_cart(l,a)` (axis component normalised), see section 2 |
| nuclear attraction | `int1e_nuc`: nuclei from `atm` (charge, position), sign included | `nuclear(basis, charges)`, `q = +Z`, sign included, arbitrary charges |
| `int1e_rinv` | `+1/\|r-R\|` at `env[PTR_RINV_ORIG]` | `nuclear(basis, {{-1.0, R}})` |
| multipoles | `int1e_r` (3), `rr` (9), `rrr` (27), `rrrr` (81) components, origin `env[PTR_COMMON_ORIG]` | `multipole(basis, origin, order)`, unique components only: 3, 6, 10, 15 |
| `omega` | `env[PTR_RANGE_OMEGA]` (`>0` erf, `<0` erfc) | `ExecOptions::omega`, same sign convention |
| derivatives | `ip` integrals: gradient with respect to the **electron** coordinate of the first function | centre derivative `d/dA`, **= - ip**; see section 5 |
| optimizer / cache / dims | `CINTOpt`, `cache`, `dims`, `ao_loc` | not needed: pair data are built internally per call; `Engine` owns its scratch; offsets are `Basis::offset(i)` |
| threading | your loop | OpenMP drivers; bit-identical for every thread count |

## 1. Basis input: `atm` / `bas` / `env` -> `Shell` / `Basis`

A libcint shell is one row of `bas` (8 ints) plus data in `env`:

| libcint | bite |
|---|---|
| `bas[ATOM_OF]` -> `atm[ATM_SLOTS*a + PTR_COORD]` -> 3 doubles in `env` | `Shell::center` (bohr); `Shell::atom = a` |
| `bas[ANG_OF]` | `Shell::l` (0..10) |
| `bas[NPRIM_OF]`, `bas[PTR_EXP]` | `Shell::exponents` (size `nprim`) |
| `bas[NCTR_OF]` | `Shell::ncontr` |
| `bas[PTR_COEFF]`: `nprim * nctr` values, `env[ptr + k*nprim + p]` | `Shell::coefficients[k*nprim + p]` (same layout) |
| `bas[KAPPA_OF]` | must be 0 (no spinor support) |
| spherical (`*_sph`) / cartesian (`*_cart`) function suffix | `Angular::Spherical` / `Angular::Cartesian` of the whole `Basis` |

### Coefficients and normalisation

libcint applies **no** normalisation: what you store in `env` is what multiplies the function (apart from the
internal factors for cartesian `s`, `p`). The usual recipe (PySCF `gto.mole`) stores, for spherical shells,

    env_coef[k,p] = d[k,p] * CINTgto_norm(l, a_p) * Nc_k

with `d` the basis-set-file coefficients (normalised primitives), `CINTgto_norm(l,a) = 1/sqrt(int_0^inf r^(2l+2) e^{-2ar^2} dr)
= sqrt(2 (2a)^(l+3/2) / Gamma(l+3/2))` and `Nc_k = 1/sqrt(sum_pq d_kp d_kq (2 sqrt(a_p a_q)/(a_p+a_q))^(l+3/2))`.
**This is exactly bite's `Normalization::Unit` for spherical shells**: `CINTgto_norm` equals bite's `N_rad`,
and `Nc_k` is bite's contraction normalisation. So from *basis-file* coefficients just build the bite
`Shell` with the file coefficients and the default `Unit`; bite's internal coefficient equals your
`env_coef` (`coefs = d * N_rad * Nc`).

Spherical shells: no factor from the harmonics is needed on either side (libcint multiplies `s` by
`sqrt(1/4pi)` and `p` by `sqrt(3/4pi)` internally, bite's cart-to-spherical matrix contains the same
numbers; both give orthonormal real harmonics).

**Cartesian shells differ.** bite (`Unit`/`Primitive`) uses `N_cart(l,a) = (2a/pi)^(3/4) (4a)^(l/2)/sqrt((2l-1)!!)`
for all components; libcint (with `CINTgto_norm` coefficients) uses `N_rad` times the internal `s`/`p` factor.
For `l = 0, 1` the two agree (`N_cart = N_rad * fac_sp(l)`); for `l >= 2` they do not: with `CINTgto_norm`
coefficients a libcint cartesian d shell has `xx` self-overlap `4pi/5 = 2.5133` (printed below),
a bite `Unit` d shell has 1. The reference adapter shows the exact relation: libcint `env_coef` =
bite internal coefficient / `fac_sp(l)`, with `fac_sp = sqrt(1/4pi)` (`l=0`), `sqrt(3/4pi)` (`l=1`), 1 (`l>=2`).

To reproduce **exactly the functions libcint evaluates for your `env`** (whatever normalisation you used),
import with `Normalization::Raw`, which uses the coefficients as given:

```cpp
inline bite::Basis basis_from_libcint(const int* atm, const int* bas, int nbas, const double* env, bool spherical) {
  constexpr int ATM_SLOTS = 6, PTR_COORD = 1;                                      // atm layout
  constexpr int BAS_SLOTS = 8, ATOM_OF = 0, ANG_OF = 1, NPRIM_OF = 2, NCTR_OF = 3,  // bas layout
      PTR_EXP = 5, PTR_COEFF = 6;
  constexpr double pi = 3.14159265358979323846;
  std::vector<bite::Shell> shells;
  for (int i = 0; i < nbas; ++i) {
    const int* b = bas + BAS_SLOTS * i;
    bite::Shell s;
    s.l = b[ANG_OF];
    s.ncontr = b[NCTR_OF];
    s.atom = b[ATOM_OF];
    const double* xyz = env + atm[ATM_SLOTS * b[ATOM_OF] + PTR_COORD];
    s.center = {xyz[0], xyz[1], xyz[2]};
    s.exponents.assign(env + b[PTR_EXP], env + b[PTR_EXP] + b[NPRIM_OF]);
    s.coefficients.assign(env + b[PTR_COEFF], env + b[PTR_COEFF] + b[NPRIM_OF] * b[NCTR_OF]);  // [k*nprim + p]
    if (!spherical && s.l < 2) {  // libcint multiplies cartesian s and p shells by this factor internally
      const double fac = s.l == 0 ? std::sqrt(1.0 / (4.0 * pi)) : std::sqrt(3.0 / (4.0 * pi));
      for (double& c : s.coefficients) c *= fac;
    }
    shells.push_back(std::move(s));
  }
  // Raw: the coefficients are used exactly as libcint uses them (no normalisation added)
  return bite::Basis(std::move(shells), spherical ? bite::Angular::Spherical : bite::Angular::Cartesian,
                       bite::Normalization::Raw);
}
```

(needs `<cmath>`, `<vector>`, `<bite/bite.hpp>`; no libcint header.) Check, with an `env` built by the recipe above
for a contracted shell (2 primitives, 2 contracted functions), compared with a bite `Unit` basis built from the
file coefficients `d`:

    l=1 spherical: max |S(libcint env, Raw) - S(Unit)| = 4.4e-16
    l=1 cartesian: max |S(libcint env, Raw) - S(Unit)| = 4.4e-16
    l=2 spherical: max |S(libcint env, Raw) - S(Unit)| = 0.0
    l=2 cartesian: max |S(libcint env, Raw) - S(Unit)| = 1.5     (libcint's d shell: xx self-overlap 2.513274)

`mol._atm`, `mol._bas`, `mol._env` of a PySCF molecule have exactly this layout, so the same function (or a
transcription into `bite_basis_create` calls from Python) applies.

### Shell order and general contraction

Within a shell both libraries put the contraction index slowest and the angular component fastest
(`function = offset + k*nfunc_per_contr + c`); the adapter relies on this and the tests compare general
contractions. bite numbers functions by the order of the shells in the `Basis`; with `make_basis` that is
atom by atom in basis-file order. If your `bas` order differs, build the `Basis` in your order (the
`basis_from_libcint` above keeps `bas` order). The auxiliary basis of `int3c2e` (shells appended to `bas` in libcint) is a
separate `Basis` in bite.

### Spherical p order

bite's spherical p shell is `(y, z, x)` = libcint built with `PYPZPX`. If your libcint is built without it
(shells `x, y, z`), permute the p components when comparing: bite component `c` = libcint component
`(c + 1) % 3` (y = 1, z = 2, x = 0), equivalently libcint `m` -> bite `(m + 2) % 3`. `l >= 2` need no change
(same harmonics, same signs, same order `m = -l..l`). Cartesian order (`xx xy xz yy yz zz`, x power descending)
is the same in both.

## 2. Output layout

libcint writes a shell block with the **first** shell index fastest and the operator component slowest:
`out[comp][k][j][i]` at flat index `comp*di*dj*dk + i + di*(j + dj*k)`. bite blocks and tensors are
row-major in argument order, component first: `out[comp][i][j][k]` at `((comp*di + i)*dj + j)*dk + k`. For two
indices that is just a transpose; for symmetric matrices (overlap, kinetic, Coulomb metrics) the two coincide.

```cpp
inline std::vector<double> libcint_to_bite(const double* buf, int ncomp, const std::vector<std::size_t>& dims) {
  const std::size_t n = dims.size();
  std::size_t total = 1;
  for (std::size_t d : dims) total *= d;
  std::vector<std::size_t> rm(n, 1), cm(n, 1);  // strides: row-major (bite), column-major (libcint)
  for (std::size_t i = n - 1; i-- > 0;) rm[i] = rm[i + 1] * dims[i + 1];
  for (std::size_t i = 1; i < n; ++i) cm[i] = cm[i - 1] * dims[i - 1];
  std::vector<double> out(static_cast<std::size_t>(ncomp) * total);
  for (std::size_t f = 0; f < total; ++f) {  // f = bite flat index within one component
    std::size_t col = 0;
    for (std::size_t i = 0; i < n; ++i) col += ((f / rm[i]) % dims[i]) * cm[i];
    for (int c = 0; c < ncomp; ++c) out[c * total + f] = buf[c * total + col];
  }
  return out;
}
```

(`dims` = shell extents in the argument order of the libcint call; tested on a 3x2x4 block.) The same conversion
applies to whole tensors with `dims` = `{nbf, nbf, naux}` etc. Operator components that libcint orders
differently: `int1e_rr` gives `xx xy xz yx yy yz zx zy zz` (9); bite order 2 has the six unique
`xx xy xz yy yz zz`; likewise `rrr` (27) and `rrrr` (81) contain redundant permutations of bite's 10 and 15 components.

## 3. Calls: libcint function -> bite

`_sph`/`_cart` selects `Angular`. "driver" = whole tensor (`bite/drivers.hpp`), "engine" = shell block
(`Engine` in `bite/engine.hpp`; C: `bite_engine_*`). The C whole-tensor drivers take a trailing
`const bite_exec_options*` (NULL = defaults), see guide section 2.1.

| libcint | bite driver | bite engine | notes |
|---|---|---|---|
| `int1e_ovlp` | `overlap(basis)`, `overlap(bra, ket)` | `overlap(a,b)` | |
| `int1e_kin` | `kinetic(basis)` | `kinetic(a,b)` | `<mu\|-1/2 nabla^2\|nu>` |
| `int1e_nuc` | `nuclear(basis, charges)` | `nuclear(a,b,q)` | `charges = {+Z, position}` per nucleus; libcint takes them from `atm` (point nuclei); sign included in both |
| `int1e_rinv` | `nuclear(basis, {{-1.0, R}})` | same | libcint: `+1/\|r-R\|`, `R = env[PTR_RINV_ORIG]` |
| `int1e_r` | `multipole(basis, O, 1)` | `multipole(a,b,O,1)` | `<\|r-O\|>`, origin `env[PTR_COMMON_ORIG]`; no electron-charge sign in either |
| `int1e_rr` | `multipole(basis, O, 2)` | | 9 -> 6 components |
| `int1e_rrr`, `int1e_rrrr` | `multipole(basis, O, 3)`, `(..., 4)` | | 27 -> 10, 81 -> 15 components; bite orders 3 and 4 are verified by identities, not by libcint |
| `int2c2e` | `coulomb_2c(aux)`, `coulomb_2c(bra, ket)` | `coulomb(a,b)` | |
| `int3c2e` | `coulomb_3c(orb, aux)`, `*_packed`, `*_pairs` | `coulomb(a,b,c)` | `(ab\|P)`; layout `[mu][nu][P]` |
| `int3c1e` | `overlap_3c(orb, aux)`, `*_packed`, `*_pairs` | `overlap_3c(a,b,c)` | `int a b c d^3r` |
| `int2e` | `coulomb_4c(orb)` | `coulomb(a,b,c,d)` | `(ab\|cd)`; dense `n^4`: use `build_jk` for real work |
| `int2c2e`, `int3c2e`, `int2e` with `PTR_RANGE_OMEGA = w` | `ExecOptions::omega = w` (C: `bite_exec_options::omega`) | `omega` argument | `w > 0` erf, `w < 0` erfc(`\|w\|`), as in libcint (`erf + erfc = 1/r`) |
| (PySCF `get_jk`, `df.incore`, ...) | `build_jk`, `DensityFitter`, `coulomb_matrix_ri`, `contract_3c_*` | | not libcint calls; see the guide |

`ncomp > 1` classes (`r`, `rr`, ...) have the component **first** in bite (`[comp][mu][nu]`), like libcint's slowest index.

## 4. Derivatives

libcint's `ip` integrals apply the gradient of the **electron coordinate** to the first function
(`<nabla a|b>`), which equals **minus** the derivative with respect to the centre `A`:

    bite d/dA  =  - libcint ip        (and likewise for every operator below)

so every row of the following table also needs the layout conversion of section 2 (component `x,y,z` is
the slowest index in both) and the sign flip.

| libcint | bite (ip1 form, `[3][mu][nu]...`) | bite block (`DerivEngine`) |
|---|---|---|
| `int1e_ipovlp` | `overlap_deriv(basis) = -ipovlp` | `overlap(a,b)` -> `[2][3][a][b]` |
| `int1e_ipkin` | `kinetic_deriv(basis) = -ipkin` | `kinetic(a,b)` |
| `int1e_ipnuc` | `nuclear_deriv(basis, q) = -ipnuc` (function-centre part, charges fixed; equivalently `sum_C q_C iprinv(R_C)`) | `nuclear(a,b,q)` |
| `int1e_iprinv` | no per-charge equivalent of the ip-on-function part; the charge-position derivative `dV/dC_k` is `nuclear_charge_deriv(basis, q, D)` / `DerivEngine::nuclear_all` (by translational invariance, `d/dC <a\|1/\|r-C\|\|b> = ip_a + ip_b` of `iprinv` with origin `C`) | `nuclear_all(a,b,q)` |
| `int2c2e_ip1` | `coulomb_2c_deriv(aux) = -int2c2e_ip1` | `coulomb(a,b)` |
| `int3c2e_ip1` | `coulomb_3c_deriv_orb(orb, aux) = -int3c2e_ip1` | `coulomb(a,b,c)` -> `[3][3][a][b][c]` |
| `int3c2e_ip2` | `coulomb_3c_deriv_aux(orb, aux) = -int3c2e_ip2` | same block, centre C |
| `int3c1e_ip1` | `overlap_3c_deriv_orb(orb, aux) = -int3c1e_ip1` | `overlap_3c(a,b,c)` |
| (no `int3c1e_ip2`) | `overlap_3c_deriv_aux(orb, aux)` | same block, centre C |
| `int2e_ip1` | `coulomb_4c_deriv(orb) = -int2e_ip1` | `coulomb(a,b,c,d)` -> `[4][3][a][b][c][d]` |
| (multipole derivatives) | `multipole_deriv(basis, O, order)` | `multipole(a,b,O,order)` |

Differences in scope: bite blocks contain **all** centres (A, B, C, D) in one call; libcint needs one integral
per centre and none exists for some (e.g. the centre of the ket in `int2e_ip1`: you permute shells). The
derivative with respect to the second index follows from the first by symmetry
(`dS_{mu nu}/dB_nu = (dS/dA)[x][nu][mu]`). The density-contracted gradient helpers (`overlap_gradient`,
`kinetic_gradient`, `nuclear_gradient`, `coulomb_3c_gradient`, `coulomb_2c_gradient`) have no libcint
counterpart: they replace the contraction `einsum('xij,ij->x', ...)` over ip integrals. (For `omega < 0` the
bite derivative tests build the erfc reference as `libcint(0) - libcint(erf)`.)

## 5. What exists on one side only

**libcint has, bite does not** (as of this writing): spinor (two-component) integrals and
all `_spinor` functions; relativistic and spin-orbit operators (`sp`, `spsp`, `spnucsp`, Gaunt/Breit, ...) except `pnucp`;
second derivatives as tensors (`ipip`, `ipvip`, ...: bite gives them contracted to nuclear Hessians, `hessians.hpp`, signs and
the matching libcint integrals in [conventions.md](conventions.md#6-derivative-conventions)) and all higher ones;
magnetic-field / GIAO / NMR operators (`ig`, `a01gp`, ...); F12, Slater/Yukawa-type two-electron operators and other
non-Coulomb kernels (only `1/r`, erf and erfc here); complex-valued integrals, except the overlap with plane waves
(`fourier.hpp`). `int1e_grids` corresponds to `point_potential`, the ECP integrals of PySCF's libcint extension to `ecp`.
(libcint's README lists lower angular-momentum limits for derivatives and
for the four-index classes than bite's `l <= 10`, `l <= 9` for first and `l <= 8` for second derivatives.)

**bite has, libcint does not:** nuclear attraction for any number of arbitrary (also negative) point charges in one
call (libcint: one `rinv` call per charge, or the nuclei of `atm`); density-fitting drivers (`DensityFitter`
with Coulomb or overlap metric, charge-conserving fit, `coulomb_matrix_ri`, `contract_3c_density/_coefficients`);
integral-direct `build_jk` with Schwarz and density-weighted screening (J, K, range-separated K); packed and
shell-pair-list three-centre outputs and the `*_significant_pairs` helpers; screening with a rigorous error
bound (`|screened - unscreened| < threshold`); derivative blocks with all centres and the contracted gradient
helpers; thread-count-independent (bit-identical) results; a C++ API without `atm/bas/env` bookkeeping.

## 6. Accuracy and numerical differences

* bite has no `PTR_EXPCUTOFF`: primitive pairs are dropped by internal bounds, shell blocks by the
  screening of [guide.md](guide.md#6-screening) (default `1e-14`, rigorous). libcint skips primitives by its
  cutoff (default 60 in the exponent, `env[PTR_EXPCUTOFF]`).
* libcint loses digits for high total angular momentum: `int3c1e` for `la+lb+lc > 7` (relative error grows by
  about a decade per unit of `L`, up to 1e-9 at `L = 14..18` for moderate exponents; up to 5e-4 for the worst random
  `(6,1,7)` blocks), `int1e_ovlp`/`kin` for `la+lb > 8` (up to ~1e-10 in the checks). bite is at about
  1e-14 for these classes. Measurements, method and causes: [libcint_accuracy_notes.md](libcint_accuracy_notes.md).
  The `PTR_EXPCUTOFF` environment setting has no effect on `int3c1e` in libcint (the macro is used).
* Where both are accurate they agree to the tolerances of the test suite (`tests/ref`; the multithreaded benchmark
  cross-check uses `|bite - libcint| <= 1e-10 + 1e-8 |libcint|` and passes; golden data in `data/golden`).
* Benchmarks against libcint (single-thread and OpenMP drivers): [benchmarks.md](benchmarks.md).
