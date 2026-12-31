# bite conventions (reference)

This is the precise statement of every convention that affects the numbers or the memory layout you
get back. The authoritative sources are the header comments (`include/bite/basis.hpp`,
`engine.hpp`, `drivers.hpp`, `derivatives.hpp`, `density_fitting.hpp`, `fock.hpp`, `bite.h`); this
page is checked against them. Differences to libcint are collected in
[migrating_from_libcint.md](migrating_from_libcint.md).

Notation: `n` = `Basis::nbf()` of the (orbital) basis, `naux` = `nbf()` of the auxiliary basis,
`dim(s)` = number of functions of one shell = `ncontr * nfunc_per_contr`. All index formulas are
0-based and describe flat C arrays of `double`.

## 1. Units

Atomic units throughout. Lengths (centres, charge positions, multipole origins) in **bohr**, exponents in
bohr^-2, charges in units of the elementary charge (`+Z` for a nucleus), integrals in the corresponding
atomic-unit combinations (hartree for kinetic, nuclear attraction and Coulomb integrals).
`bite::bohr_per_angstrom = 1.8897261246257702` is provided for converting geometries.
The library never converts units.

## 2. Basis functions

A *shell* has an angular momentum `l` (0 .. 10, `max_angular_momentum`), a centre `A`, `nprim` exponents
`a_p`, and `ncontr` contracted functions sharing those primitives (general contraction). The user
coefficient of primitive `p` in contracted function `k` is `d[k*nprim + p]` (contraction index
slowest; the C ABI uses the same layout).

With `r_A = r - A` the functions are

    cartesian:  chi_{k,(i,j,m)}(r) = Nc_k * sum_p d_kp * Np(l,a_p) * x_A^i y_A^j z_A^m exp(-a_p |r_A|^2),   i+j+m = l
    spherical:  chi_{k,mu}(r)      = Nc_k * sum_p d_kp * Np(l,a_p) * r_A^l Y_{l mu}(r_A/|r_A|) exp(-a_p |r_A|^2)

where `Y_{l mu}` are the **orthonormal real spherical harmonics** (`int |Y|^2 dOmega = 1`), so
`r^l Y_{l mu}` is a real solid harmonic: a fixed homogeneous polynomial of degree `l`
(tables in section 3). Integral kernels always work with unnormalised cartesian primitives times an
internal coefficient; for spherical bases the cartesian-to-solid-harmonic matrix is applied afterwards.

### Normalisation modes (`Normalization`)

| mode | internal coefficient of primitive p, function k | meaning of the user coefficient `d` |
|---|---|---|
| `Unit` (default) | `d_kp * Np(l,a_p) * Nc_k` | coefficients of **normalised primitives** (basis-set-file convention); every contracted function is normalised |
| `Primitive` | `d_kp * Np(l,a_p)` (`Nc = 1`) | coefficients of normalised primitives, contraction left as it is |
| `Raw` | `d_kp` | coefficients multiply the bare functions (`x^i y^j z^m e^{-ar^2}` or `r^l Y_lmu e^{-ar^2}`) |

Primitive normalisation constants:

    spherical:  Np = N_rad(l,a) = 1 / sqrt( int_0^inf r^(2l+2) exp(-2 a r^2) dr ) = sqrt( 2 (2a)^(l+3/2) / Gamma(l+3/2) )
                (equal to libcint's CINTgto_norm(l,a)); makes  int |N_rad r^l Y_lmu e^{-a r^2}|^2 d^3r = 1.
    cartesian:  Np = N_cart(l,a) = (2a/pi)^(3/4) (4a)^(l/2) / sqrt((2l-1)!!)
                normalises the axis component x^l e^{-a r^2}. ALL components of a cartesian shell share this
                constant, so mixed components are not unit-normalised: the self-overlap of the component
                x^i y^j z^m of a single normalised primitive is (2i-1)!!(2j-1)!!(2m-1)!!/(2l-1)!!
                (d shell: xx, yy, zz = 1, xy, xz, yz = 1/3; verified numerically).

Contraction normalisation (mode `Unit` only), same formula for both angular types (for cartesian it refers
to `x^l`):

    Nc_k = 1 / sqrt( sum_{p,q} d_kp d_kq ( 2 sqrt(a_p a_q) / (a_p + a_q) )^(l + 3/2) )

so with `Unit` every spherical function has self-overlap 1; contracted functions `k != k'` of one shell
are *not* orthogonalised. A contracted function with non-positive norm is rejected
(`std::invalid_argument`). `Basis` validates: `0 <= l <= 10`, at least one exponent, `ncontr >= 1`,
`coefficients.size() == ncontr * nprim`, exponents finite, `> 0` and `<= max_exponent(l) = 10^(15 - l)` (above it
the four-centre kernels overflow for some shell combinations), coefficients and centre finite.
`Engine` and `DerivEngine` repeat the exponent rule (finite, `> 0`) and the centre rule for a `ShellView` built by
hand only for their cached shells (`a`, `b` of `coulomb(a,b,c[,d])` and `overlap_3c`, `a` of `Engine::coulomb(a,b)`;
checked on a cache miss, so at no per-call cost; not `a`, `b` of `Engine::coulomb(a,b,c)` when all three are segmented
s shells and `omega = 0`, a direct path without the cache). Elsewhere such a view is not detected and gives NaN / inf
(or meaningless finite) blocks, no crash; it used to crash in the erfc Boys function (NaN, `omega < 0`) and in the
Boys function (negative exponent), both of which now return NaN for such arguments.

## 3. Component orderings

### Index within a shell and across shells

    function index = offset(shell) + k * nfunc_per_contr + c          (k = contraction, slowest; c = component, fastest)
    nfunc_per_contr = 2l+1 (spherical) | (l+1)(l+2)/2 (cartesian);   dim = ncontr * nfunc_per_contr
    offset(0) = 0,  offset(i+1) = offset(i) + dim(i)                  (shells in the order given to Basis)

`make_basis` creates the shells atom by atom (all shells of atom 0 in file order, then atom 1, ...),
sets `Shell::atom`, and splits `SP` shells (and `L` shells with three columns) of a basis-set file into an s and a p shell; `L` with two columns is l = 8. Files
parsed by `parse_gaussian94` always give `ncontr = 1` shells (a "general contraction" written as
separate blocks with zero coefficients stays several shells); `ncontr > 1` only arises from shells
you build yourself.

### Cartesian (`Angular::Cartesian`)

Lexicographic with the `x` power descending, then `y` descending:
`i = l, l-1, ..., 0`; for each `i`: `j = l-i, ..., 0`; `m = l-i-j`. In closed form

    index(i,j,m) = (j+m)(j+m+1)/2 + m          (cart_index(i,j,m); l = i+j+m)

| l | components (index 0, 1, 2, ...) |
|---|---|
| 0 | 1 |
| 1 | x y z |
| 2 | xx xy xz yy yz zz |
| 3 | xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz |

Higher `l`: same rule (`ncart(l) = (l+1)(l+2)/2` components). `cart_powers(l, idx, i, j, m)` is the inverse.

### Spherical (`Angular::Spherical`)

`mu = -l, ..., +l` (index `mu + l`) of the **real** solid harmonics `S_{l mu} = r^l Y_{l mu}` of Helgaker et al.,
*Molecular Electronic-Structure Theory*, eq. 6.4.47-6.4.48 (Condon-Shortley based real combinations:
`mu < 0` ~ `sin(|mu| phi)`, `mu > 0` ~ `cos(mu phi)`, no extra sign factors). The coefficients of the
cartesian monomials were generated in exact arithmetic and agree with libcint's `g_trans_cart2sph`
table for `l = 2..10` (`tools/gen_cart2sph.py`). **A p shell is ordered (y, z, x)**, not (x, y, z).

| l | index 0 .. 2l (polynomial x normalisation constant) |
|---|---|
| 0 | `1` * sqrt(1/4pi) |
| 1 | `y`, `z`, `x`, each * sqrt(3/4pi) |
| 2 | `xy` * sqrt(15/4pi); `yz` * sqrt(15/4pi); `(3z^2 - r^2)` * sqrt(5/16pi); `xz` * sqrt(15/4pi); `(x^2 - y^2)` * sqrt(15/16pi) |
| 3 | `(3x^2 y - y^3)` * sqrt(35/32pi); `xyz` * sqrt(105/4pi); `y(5z^2 - r^2)` * sqrt(21/32pi); `z(5z^2 - 3r^2)` * sqrt(7/16pi); `x(5z^2 - r^2)` * sqrt(21/32pi); `z(x^2 - y^2)` * sqrt(105/16pi); `(x^3 - 3xy^2)` * sqrt(35/32pi) |

(`r^2 = x^2+y^2+z^2`; all prefactors positive, polynomials as written.) Higher `l`: `mu = -l .. l`,
same construction; the cartesian coefficient tables are in `src/math/cart2sph_tables.inc`.
Check of the p order: for a p shell at the origin and an s function displaced along `x`, only
component index 2 has non-zero overlap.

## 4. Operators and sign conventions

| quantity | definition |
|---|---|
| overlap `S_{mu nu}` | `<mu|nu>` |
| kinetic `T_{mu nu}` | `<mu| -1/2 nabla^2 |nu>` |
| nuclear attraction `V_{mu nu}` | `<mu| -sum_C q_C / |r - R_C| |nu>`; pass `q_C = +Z_C` for the usual (negative) attraction; an empty charge list gives zeros; any number of arbitrary charges (also negative), no nuclear model other than point charges |
| multipole, `order` 0..4 | `<mu| (x-Ox)^i (y-Oy)^j (z-Oz)^m |nu>`, `i+j+m = order`, origin `O` in bohr, **no charge sign** (`<mu|r-O|nu>`, not `-r`), `ncomp = (order+1)(order+2)/2`, components in cartesian lexicographic order for `l = order`: order 1: x y z; order 2: xx xy xz yy yz zz; order 3: xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz; order 0 = overlap. Components are cartesian monomials also when the basis functions are spherical |
| Coulomb `(ab|cd)` | `int int a(1) b(1) w(r12) c(2) d(2) d1 d2` (chemists' notation), `w = 1/r12` |
| `(ab|P)`, `(P|Q)` | same with two / one function on one side; `(a|b)` is `coulomb_2c` |
| three-centre overlap `<a b c>` | `int a(r) b(r) c(r) d^3r` |
| range separation | `ExecOptions::omega` / `omega` argument: `omega = 0`: `1/r12`; `omega > 0`: `erf(omega r12)/r12` (long range); `omega < 0`: `erfc(abs(omega) r12)/r12` (short range). `erf + erfc = 1/r12` holds to the integrals' accuracy (max difference 1.4e-14 for (P\|Q) of water/def2-universal-jkfit, `omega = 0.4`). Same sign convention as libcint's `PTR_RANGE_OMEGA` |

`omega` applies to the Coulomb classes only (`coulomb_2c/3c/4c`, `build_jk`, density-fitting drivers
with the Coulomb metric); overlap, kinetic, nuclear, multipole and three-centre overlap ignore it.
The nuclear attraction is *not* range separated. Where it applies, `omega` must be finite with
`|omega| <= max_abs_omega = 1e100` (`std::invalid_argument` otherwise; NaN and infinite values used to give
all-zero integrals). Nothing useful is excluded: from `|omega| ~ 1e8` on, erf equals `1/r12` and erfc vanishes.

### Contracted quantities

    density          rho(r) = sum_{mu nu} D_{mu nu} chi_mu(r) chi_nu(r),   N = Tr(D S)    (D includes the occupations)
    J[D]_{mu nu}     = sum_{la si} (mu nu|la si) D_{la si}
    K[D]_{mu nu}     = sum_{la si} (mu la|nu si) D_{la si}                                  (no 1/2 and no sign in the definition)
    gamma_P          = sum_{mu nu} D_{mu nu} (mu nu|P)          (Coulomb metric)   or  <mu nu P>   (Overlap metric)
    M_{PQ}           = (P|Q)                                    (Coulomb)          or  <P|Q>
    fit              c = M^-1 gamma                              minimises the metric norm of rho - sum_P c_P chi_P
    charge constraint  sum_P c_P int chi_P d^3r = Tr(D S)       (FitOptions::conserve_charge, Lagrange multiplier)
    RI-J             J_{mu nu} = sum_P c_P (mu nu|P)             (always the Coulomb integrals, whatever the fit metric)
    FitResult        projection = c^T gamma, metric_norm = c^T M c, error_norm(exact) = exact - 2 projection + metric_norm
                     (Coulomb metric: exact = (rho|rho) = Tr(D J[D]))

Non-symmetric `D`: all `D`-contracted drivers use `(D + D^T)/2` (for `K` this is a definition), and
`J`, `K` come out exactly symmetric (bit-identical mirror elements).
`function_integrals` returns `int chi_mu d^3r`; for spherical bases only `l = 0` functions are non-zero.

## 5. Tensor layouts

All arrays are row-major (C order), **last index fastest**, operator components first, function indices as
in section 3. Several densities / vectors are stored one after another.

### Whole-tensor drivers (`drivers.hpp`; C: `bite_*`)

| call | element | flat index | size |
|---|---|---|---|
| `overlap`, `kinetic`, `nuclear` | `[mu][nu]` | `mu*n + nu` | `n^2` |
| `overlap(bra, ket)`, `coulomb_2c(bra, ket)` | `[mu in bra][nu in ket]` | `mu*n_ket + nu` | `n_bra n_ket` |
| `multipole(b, O, order)` | `[comp][mu][nu]` | `(comp*n + mu)*n + nu` | `ncomp n^2` |
| `coulomb_2c(aux)` | `[P][Q]` | `P*naux + Q` | `naux^2` |
| `coulomb_3c`, `overlap_3c` | `(mu nu|P)` as `[mu][nu][P]` | `(mu*n + nu)*naux + P` | `n^2 naux` |
| `coulomb_4c` | `(mu nu|la si)` as `[mu][nu][la][si]` | `((mu*n + nu)*n + la)*n + si` | `n^4` |
| `*_3c_packed` | `[pair][P]`, `mu >= nu` | `packed_pair_index(mu,nu)*naux + P` | `n(n+1)/2 naux` |
| `*_3c_pairs` | blocks `[mu in i][nu in j][P]` | see below | `pair_blocks_size(...)` |

**Packed pair index** (`mu >= nu`): `pair(mu,nu) = mu(mu+1)/2 + nu`, `npair = n(n+1)/2`
(`bite::packed_pair_index`). The values are those of the dense tensor at `[mu][nu][P]`.

**Pair-list layout.** For a list of shell pairs `(i, j)` (`j <= i`, i.e. `ShellPair{i,j}` as produced by
`*_significant_pairs`, sorted by `i` then `j`) the output holds one block per listed pair, one after
another in list order; block `b` starts at
`base_b = sum_{b' < b} dim(i_b') dim(j_b') naux` and element `(p, q, P)` (`p < dim(i)`, `q < dim(j)`,
function indices `offset(i)+p`, `offset(j)+q`) is at `base_b + (p*dim(j) + q)*naux + P`. Diagonal pairs
(`i == j`) hold the full symmetric block. Auxiliary blocks removed by screening are exact zeros.

### Shell-block engines

`Engine` (`engine.hpp`; C: `bite_engine_*`) returns a `std::span<const double>` of one shell block:

| call | layout | size |
|---|---|---|
| `overlap(a,b)`, `kinetic(a,b)`, `nuclear(a,b,q)`, `coulomb(a,b)` | `[a][b]` | `dim a * dim b` |
| `multipole(a,b,O,order)` | `[comp][a][b]` | `ncomp dim a dim b` |
| `coulomb(a,b,c)`, `overlap_3c(a,b,c)` | `[a][b][c]` | `dim a dim b dim c` |
| `coulomb(a,b,c,d)` | `[a][b][c][d]` | product of the four dims |

with `dim(s) = Engine::dim(s) = s.nfunc`. The block elements correspond to the global indices
`s.offset + (0 .. dim-1)`.

### Derivatives (`derivatives.hpp`)

Derivative components come first: `[centre][xyz]` for blocks, `[xyz]` for the whole-tensor drivers.

| call | layout | flat index |
|---|---|---|
| `DerivEngine::overlap/kinetic/nuclear/coulomb(a,b)` | `[2][3][a][b]` (centres A, B) | `((c*3 + x)*da + p)*db + q` |
| `DerivEngine::nuclear_all(a,b,q)` | `[2+nq][3][a][b]` (A, B, charge 0..nq-1) | same with `c < 2+nq` |
| `DerivEngine::multipole(a,b,O,order)` | `[2][3][ncomp][a][b]` | `(((c*3 + x)*ncomp + k)*da + p)*db + q` |
| `DerivEngine::coulomb(a,b,c)`, `overlap_3c(a,b,c)` | `[3][3][a][b][c]` (A, B, C) | |
| `DerivEngine::coulomb(a,b,c,d)` | `[4][3][a][b][c][d]` | |
| `overlap_deriv`, `kinetic_deriv`, `nuclear_deriv` | `[3][mu][nu]` | `(x*n + mu)*n + nu` |
| `multipole_deriv` | `[3][comp][mu][nu]` | `((x*ncomp + k)*n + mu)*n + nu` |
| `coulomb_2c_deriv` | `[3][P][Q]` | `(x*naux + P)*naux + Q` |
| `coulomb_3c_deriv_orb/aux`, `overlap_3c_deriv_orb/aux` | `[3][mu][nu][P]` | `((x*n + mu)*n + nu)*naux + P` |
| `coulomb_4c_deriv` | `[3][mu][nu][la][si]` | |
| `nuclear_charge_deriv` | `[ncharge][3]` | `3k + x` |
| `*_gradient` helpers | `[natom][3]` | `3*atom + x` |
| `*_hessian` helpers (`hessians.hpp`) | `[3 natom][3 natom]` | `(3*A + x)*3*natom + 3*B + y` |
| `multipole_hessian(b, O, order, D)` | `[comp][3 natom][3 natom]` | `(k*3*natom + 3*A + x)*3*natom + 3*B + y` |
| `nuclear_deriv_atoms`, `ecp_deriv_atoms` | `[atoms][3][mu][nu]` | `((k*3 + x)*n + mu)*n + nu` |
| `multipole_deriv_atoms` | `[atoms][3][comp][mu][nu]` | `(((k*3 + x)*ncomp + c)*n + mu)*n + nu` |

### Contracted drivers (`density_fitting.hpp`, `fock.hpp`)

| quantity | layout | flat index |
|---|---|---|
| `D`, `J`, `K` (`ndens` densities) | `[d][mu][nu]` | `(d*n + mu)*n + nu` |
| `gamma`, `c` (`ndens` / `nvec` vectors) | `[d][P]` | `d*naux + P` |
| `contract_3c_coefficients` output | `[d][mu][nu]` | `(d*n + mu)*n + nu` |

C ABI: identical layouts; every array argument carries its length (`nout`, `nD`, `nc`, ...), see
[guide.md](guide.md#10-error-handling).

## 6. Derivative conventions

* All derivatives are with respect to **centre coordinates** `d/dA_x, d/dA_y, d/dA_z` of the basis-function
  centre `A` (or of a point-charge position), *not* electron coordinates. The nuclear gradient of
  `E = sum D_{mu nu} X_{mu nu}` is `dE/dR_atom = sum D_{mu nu} dX_{mu nu}/dR_atom` with these derivatives
  directly (basis functions follow their atom).
* libcint's `ip` integrals apply `nabla_r` of the *electron* coordinate to the first function, which is the
  negative centre derivative: **bite `d/dA` = - libcint `ip`** (`int1e_ipovlp`, `int2e_ip1`,
  `int3c2e_ip1`, ... checked against libcint in the test suite).
* "ip1" drivers (`overlap_deriv`, `coulomb_3c_deriv_orb`, ...) differentiate with respect to the centre of
  the **first** function index only. The derivative with respect to the second function follows by
  symmetry, e.g. `dS_{mu nu}/dB_nu = (dS/dA)[x][nu][mu]`. `coulomb_3c_deriv_aux` differentiates the centre
  of `P`. `nuclear_deriv` is the function-centre part only (all charges fixed);
  the charge positions are covered by `nuclear_charge_deriv` / `DerivEngine::nuclear_all` /
  `nuclear_gradient`.
* Blocks (`DerivEngine`) contain **all** centres. Translational invariance holds: the sum over the centres is
  zero for overlap, kinetic, Coulomb and three-centre overlap; `A + B + sum of charge derivatives = 0`
  for `nuclear_all`. For multipoles the derivative with respect to the origin `O` is `-(dA + dB)` and is not
  returned.
* Gradient helpers return `dE/dR_atom` for the contracted quantity: `overlap_gradient(b, W)` =
  `sum W_{mu nu} dS_{mu nu}`, `kinetic_gradient(b, D)`, `nuclear_gradient(b, q, D, qatom)` (function centres
  and charge positions; the derivative with respect to charge `k` is added to atom `qatom[k]`, `-1`
  drops it, empty `qatom`: charge `k` belongs to atom `k`), `coulomb_3c_gradient(orb, aux, D, c)` =
  `sum D_{mu nu} c_P d(mu nu|P)`, `coulomb_2c_gradient(aux, c, c2)` = `sum c_P c2_Q d(P|Q)`.
  The atom of a shell is `Shell::atom` (`make_basis` and `bite_basis_from_gaussian94` set it; shells built
  with `bite_basis_create` have none and need the `shell_atom` array of the C functions). Matrices
  need not be symmetric. An energy-weighted density enters `overlap_gradient` with the sign your energy
  expression has: the library returns `sum W dS` and nothing else.
* Differentiated shells must have `l <= 9` (`max_angular_momentum - 1`).
* Second derivatives (`hessians.hpp`, BITE #17): contracted nuclear Hessians
  `out[(3A+x)*3natom + 3B+y] = sum weights d^2 X / dR_{A,x} dR_{B,y}`, `3 natom x 3 natom` row-major. The rules
  of the gradient helpers above carry over: total derivatives with respect to atom positions (every centre on
  atom `A` moves with it, through `Shell::atom` and, for point charges, `qatom` as in `nuclear_gradient`), weights
  held fixed and not required symmetric, `out` overwritten. The result is exactly symmetric (upper triangle
  computed and mirrored), bit-identical for every thread count, and its rows sum to zero over `B` (translational
  invariance, to rounding) whenever every centre belongs to an atom. Twice-differentiated shells must have
  `l <= 8` (`max_angular_momentum - 2`). Available:

  | function | contracted quantity | C ABI |
  |---|---|---|
  | `overlap_hessian(b, W)` | `sum W_mn d^2 S_mn` | `bite_overlap_hessian` |
  | `kinetic_hessian(b, D)` | `sum D_mn d^2 T_mn` | `bite_kinetic_hessian` |
  | `nuclear_hessian(b, q, D, qatom)` | `sum D_mn d^2 V_mn`, `V = -sum_k q_k/\|r - C_k\|` (all blocks, charges included) | `bite_nuclear_hessian` |
  | `coulomb_2c_hessian(aux, c, c2)` | `sum c_P c2_Q d^2(P\|Q)` | `bite_coulomb_2c_hessian` |
  | `coulomb_3c_hessian(orb, aux, D, c)` | `sum D_mn c_P d^2(mn\|P)` (density convention of `coulomb_3c_gradient`) | `bite_coulomb_3c_hessian` |
  | `coulomb_2c_hessian_general(aux, G)` | `sum G_PQ d^2(P\|Q)` (general weights, BITE #50; `G = c c2^T` gives `coulomb_2c_hessian` bit for bit) | `bite_coulomb_2c_hessian_general` |
  | `coulomb_3c_hessian_general(orb, aux, Gamma)` | `sum Gamma_mn^P d^2(mn\|P)` (general weights, e.g. the RI-K term; dense `[mu][nu][P]` or a `Coulomb3cWeights` callback per shell pair) | `bite_coulomb_3c_hessian_general` (dense), `bite_coulomb_3c_hessian_general_cb` (callback) |
  | `coulomb_3c_hessian_lowrank(orb, aux, a, b, c, rank)` | `sum Gamma_mn^P d^2(mn\|P)`, `Gamma_mn^P = sum_t a_mt b_nt c_Pt` (factor form of the RI-K term, rank `nocc (nocc + 1) / 2`; route chosen from the rank) | `bite_coulomb_3c_hessian_lowrank` |
  | `coulomb_4c_hessian(orb, Da, Db, cj, ck)` | `sum_t cj[t] Da_mn Db_ls d^2(mn\|ls) + ck[t] Da_ml Db_ns d^2(mn\|ls)` (arguments and density conventions of `coulomb_4c_gradient`) | `bite_coulomb_4c_hessian` |
  | `ecp_hessian(b, centers, D)` (`ecp.hpp`) | `sum D_mn d^2 U_mn`, semi-local ECP (function and ECP-centre blocks; centres move with `EcpCenter::atom`, `-1` fixed, as `ecp_gradient`) | `bite_ecp_hessian` |
  | `multipole_hessian(b, O, order, D)` | `sum D_mn d^2 M^c_mn` per multipole component `c` (order 0..4, components of `multipole`), `[comp][3 natom][3 natom]`; origin `O` fixed, so the row sums are the origin derivative `e_y(c) g^(c - e_y)`, not zero | `bite_multipole_hessian` |

  `opt.omega` selects the operator of the Coulomb classes as everywhere and is checked as everywhere (finite,
  `|omega| <= max_abs_omega`, else `std::invalid_argument`); the one-electron and ECP classes ignore it unchecked.
  Every exponent `Basis` accepts (`<= max_exponent(l)`) gives finite Hessians up to `l = 8`.
  libcint's `ipip` / `ip1ip2` integrals apply two electron gradients, so the signs cancel: bite `d^2/dA dA` =
  libcint `int1e_ipipovlp` / `ipipkin` / `ipipnuc` / `int2c2e_ipip1`, `d^2/dA dB` = `int1e_ipovlpip` / `ipkinip` /
  `ipnucip` / `int2c2e_ip1ip2`, the charge blocks of `V` = `int1e_ipiprinv` / `iprinvip`, the dipole blocks of
  `multipole_hessian` (order 1) = `int1e_ipipr` (`[u][v][c]`) / `int1e_iprip` (`[u][c][v]`) with the common origin `O`; for `(ab|c)`:
  `int3c2e_ipip1` (AA), `ipvip1` (AB), `ip1ip2` (AC), `ipip2` (CC); for `(ab|cd)`: `int2e_ipip1` (AA), `ipvip1` (AB),
  `ip1ip2` (AC). A function on an ECP centre (same atom and
  position) moves with it, as in `ecp_gradient`. There is no driver for a complete RI-J/K Hessian
  (issue #17); `overlap_3c` and `pnucp` have first derivatives only. Second derivatives with respect to point
  positions (not atoms) are `point_potential_hessian` / `contract_point_potential_hessian` (`point_potential.hpp`).
* Per-atom first-derivative matrices (`hessians.hpp`, for CPHF right-hand sides): `nuclear_deriv_atoms(b, q, qatom,
  atoms)` = `dV_{mu nu}/dR_{atoms[k], x}` as `out[k][x][mu][nu]` (`[atoms.size()][3][nbf][nbf]`, overwritten, exactly
  symmetric in `mu, nu`; C: `bite_nuclear_deriv_atoms`): the total derivative with respect to the atom, function
  centres (`Shell::atom`) and charge positions (`qatom` as in `nuclear_gradient`, `-1` fixed) together.
  `sum D out[k][x]` = `nuclear_gradient` component `3 atoms[k] + x`. Any non-negative atom indices in any order;
  each matrix depends only on its atom (not on the rest of the list), so callers batch atoms to bound memory.
  Differentiated shells `l <= 9` (a first derivative). `ecp_deriv_atoms(b, centers, atoms)` (`ecp.hpp`; C:
  `bite_ecp_deriv_atoms`) is the same for the ECP matrix `U`: functions of the atom and ECP centres with
  `EcpCenter::atom` equal to it move, `sum D out[k][x]` = `ecp_gradient` component `3 atoms[k] + x` (screening off),
  shells `l <= 10` (the limits of `ecp_gradient`). `multipole_deriv_atoms(b, O, order, atoms)` (C:
  `bite_multipole_deriv_atoms`) is the same for the multipole integrals: `out[k][x][c][mu][nu]`, functions of the atom
  moving, origin `O` fixed, so the sum over every atom is `-dM^c/dO_x = e_x(c) M^(c - e_x)` (dipole: `delta_{c x} S`),
  not zero; shells `l <= 9`, order 0..4. `ri_jk_deriv` follows.
* Derivatives of the X2C-1e integral `W` of `pnucp` (`relativistic.hpp`, BITE #45): `pnucp_deriv_atoms(b, q, qatom,
  atoms)` (C: `bite_pnucp_deriv_atoms`) and `pnucp_gradient(b, q, D, qatom)` (C: `bite_pnucp_gradient`) follow
  `nuclear_deriv_atoms` and `nuclear_gradient` in everything (layouts, atom mapping of shells and charges, argument
  checks, symmetry, bit-identical threads); `sum D out[k][x]` = `pnucp_gradient` component `3 atoms[k] + x`. bite
  `dW/dA = -` libcint `int1e_ippnucp`. Differentiated shells `l <= 8` (the centre derivative needs `l + 1`).
* Per-atom contracted RI derivatives (`derivatives.hpp`, BITE #51; C: `bite_coulomb_3c_deriv_atoms_density`,
  `bite_coulomb_3c_deriv_atoms_coefficients`, `bite_coulomb_2c_deriv_atoms`): the total derivative with respect to atom
  `atoms[k]` (orbital and auxiliary functions through `Shell::atom`), contracted over one index. Layouts are row-major
  and `out` is overwritten: `coulomb_3c_deriv_atoms_density(orb, aux, D, atoms)` writes
  `[ndens][atoms.size()][3][naux]`, `coulomb_3c_deriv_atoms_coefficients(orb, aux, c, atoms)` writes
  `[nvec][atoms.size()][3][nbf][nbf]` (exactly symmetric) and `coulomb_2c_deriv_atoms(aux, c, atoms)` writes
  `[nvec][atoms.size()][3][naux]`. `D` follows the density convention of `coulomb_3c_gradient` (not required
  symmetric). The atom list follows the rules of `nuclear_deriv_atoms`, any `opt.omega`, shells `l <= 9`. Contracting
  with `c` or `D` gives `coulomb_3c_gradient`, and contracting the 2c form gives `coulomb_2c_gradient`.
* Per-atom derivative J and K matrices (`hessians.hpp`, BITE #49): `coulomb_4c_deriv_jk(orb, ndens, D, atoms, J, K)` (C:
  `bite_coulomb_4c_deriv_jk`) gives the derivative Coulomb and exchange matrices `J[d][k][x][mu][nu] = sum D_{la si}
  d(mu nu|la si)/dR_{atoms[k], x}` and `K[d][k][x][mu][nu] = sum D_{la si} d(mu la|nu si)/dR_{atoms[k], x}`
  (`[ndens][atoms.size()][3][nbf][nbf]`; the `J`, `K` of `build_jk` differentiated, `D` symmetrised, `J` or `K` null =
  not computed): `sum D' J[d][k][x]` = `coulomb_4c_gradient(orb, D', D[d], cj = 1)` component `3 atoms[k] + x` (`K`:
  `ck = 1`). The same list and batching rules (an atom's matrices agree for every list to rounding: the list changes
  only the summation order); shells `l <= 9`.
* MO-transformed per-atom RI derivatives (`derivatives.hpp`, follow-up of BITE #51; C:
  `bite_coulomb_3c_deriv_atoms_mo`, `bite_coulomb_3c_deriv_atoms_half`): the same total derivative with the orbital
  indices transformed. `coulomb_3c_deriv_atoms_mo(orb, aux, c1, c2, atoms)` writes `[atoms.size()][3][nmo1][nmo2][naux]`
  with `out[k][x][p][i][P] = sum_mn c1[m][p] c2[n][i] d(mn|P)/dR`, `coulomb_3c_deriv_atoms_half(orb, aux, c2, atoms)`
  writes `[atoms.size()][3][nbf][nmo2][naux]` (c1 = identity). Coefficients are row-major `[AO][MO]`
  (`MOCoefficients`). The streamed overloads pass `block = out[k]` to `sink(k, block)` for k in list order.

## 7. Equality and symmetry guarantees

* Drivers compute unique shell tuples only and copy the symmetric partners: symmetric outputs
  (`S`, `T`, `V`, `(P|Q)`, `J`, `K`, `(mu nu|P)` in `mu <-> nu`, `(mu nu|la si)` under all 8 permutations)
  are exactly symmetric (bit-identical mirror elements, also inside diagonal shell blocks).
* Driver results are bit-identical across thread counts, the `DensityFitter` Cholesky path included (fixed-tile
  factorisation and inverse root). Only its eigen path needs the metric thread count held fixed, see
  [guide.md](guide.md#7-threading).

## 8. Code examples in the documents

Every ```` ```cpp ```` and ```` ```c ```` fence in `README.md` and `docs/*.md` is compiled by the ctest `docs.examples_compile`
(`tools/check_doc_examples.py`, shared setup `tests/docs/prelude.hpp`: water / def2-SVP with `atoms`, `basis` (= `orb`), `aux`,
`D`, `W`, `n`, `natom`, `naux`, `nuclei`, `batch`, ...). A block with `int main(` is a complete program, built and run from the
source directory (a `// prints: text` comment must then appear in its output). Any other block is a snippet: compiled as a function body,
`#include` lines hoisted, run. Fence flags: ```` ```cpp compile-only ```` (compile, do not run), ```` ```cpp nocompile ```` (pseudo-code or a
fragment of a larger program, skipped). `inline`/`template` blocks go to file scope. A block directly under a
`Source: ...` line is a verbatim source excerpt checked by `tools/report/check_excerpts.py` instead. ````c` blocks are complete
programs, syntax-checked against `bite.h`. Change an API: run the test, fix the document, do not mark it `nocompile`.
