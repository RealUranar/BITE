// bite - semi-local effective core potential (ECP) integrals and their nuclear gradient.
//
// POTENTIAL. One ECP centre C (Stuttgart-Cologne / def2 type, as stored in Gaussian94 files) is
//     U_C = U_L(r_C) + sum_{l=0}^{L-1} sum_{m=-l}^{l} |Y_lm(C)> [U_l(r_C) - U_L(r_C)] <Y_lm(C)|,
// r_C = |r - C|, L = EcpPotential::lmax, |Y_lm(C)><Y_lm(C)| the projector onto angular momentum l about C
// (real orthonormal harmonics; the projector does not depend on their phase convention). Every radial
// function is a sum of terms
//     c r^(n-2) exp(-zeta r^2),   n = EcpTerm::power in {0, 1, 2}, zeta = exponent, c = coefficient
// (def2 ECPs use n = 2 only). EcpPotential::local holds U_L, semilocal[l] the terms of U_l - U_L, exactly as the
// blocks of a Gaussian94 file ("f-ul potential", "s-ul potential", ...; see parse_gaussian94_ecp in
// basis_io.hpp). ncore is carried along for the caller (who subtracts it from the nuclear charge); the
// integrals do not use it.
//
//   function                                  result                                           layout
//   ecp(basis, centers)                       U[mu][nu] = <mu| sum_C U_C |nu>                  nbf * nbf
//   ecp_gradient(basis, centers, D, natom)    g[atom][x] = sum_{mu nu} D[mu][nu] dU_mu nu/dR   natom * 3
//   ecp_hessian(basis, centers, D, natom)     sum D d2U / dR_{A x} dR_{B y}  (SECOND DERIVATIVES, below)  3 natom * 3 natom
//   ecp_deriv_atoms(basis, centers, atoms)    dU[mu][nu] / dR_{atoms[k], x}  (below)          atoms.size() * 3 * nbf * nbf
// Basis functions, order and normalisation are those of overlap() (bite/basis.hpp). U is exactly
// symmetric (mirror elements bit-identical). An empty centre list gives zeros.
//
// GRADIENT. Total derivative with respect to atom positions (the conventions of nuclear_gradient,
// derivatives.hpp: CENTRE derivatives): the function centres through Shell::atom (std::invalid_argument if a
// shell has atom < 0) and the ECP centre through EcpCenter::atom (-1: that part is dropped, e.g. a fixed
// external pseudopotential; any atom < -1 is treated the same, not an error). D need not be symmetric (both
// triangles are used as given, i.e. the result is that of (D + D^T)/2). The vector overload uses natom = 1 + the largest atom index of shells and centres.
//
// SECOND DERIVATIVES (BITE #17; the Hessian conventions of bite/hessians.hpp with the atom mapping of ecp_gradient).
//  * ecp_hessian: out[(3 A + x) * 3 natom + 3 B + y] = sum_{mu nu} D[mu][nu] d2<mu|U|nu> / dR_{A,x} dR_{B,y}, 3 natom x
//    3 natom row-major, OVERWRITTEN, exactly symmetric, bit-identical for every thread count; the function-function,
//    function-centre and centre-centre blocks. Function centres move with Shell::atom (every shell needs an atom in
//    [0, natom)), ECP centres with EcpCenter::atom (-1: fixed, its rows and columns are dropped; an atom >= natom is an
//    error); D need not be symmetric ((D + D^T)/2 is used). With every centre on an atom the rows sum to zero over B
//    (translational invariance). Shells l <= 8 (the l+2 shells of a second derivative), the potential limits above;
//    std::invalid_argument otherwise. opt.screening is not used (every block is computed; the kernel's a-priori skip of
//    integrals below 1e-17 per element stays). Vector overload: natom as for ecp_gradient, 9 natom^2 doubles.
//  * ecp_deriv_atoms: out[k][x][mu][nu] = d<mu|U|nu> / dR_{atoms[k], x}, the total derivative with every centre on the
//    atom moving (functions and ECP centres, as above), [atoms.size()][3][nbf][nbf] row-major, OVERWRITTEN, exactly
//    symmetric in mu, nu, bit-identical for every thread count; each matrix depends only on its own atom, so callers
//    batch atoms to bound memory. atoms: any non-negative indices, any order, repeats allowed (an atom with neither
//    shells nor centres gives zeros). sum_mn D_mn out[k][x] = ecp_gradient component 3 atoms[k] + x (screening off);
//    sum over every atom of out[.][x] = 0 when every centre is on an atom. Shells need an atom (Shell::atom >= 0), l <=
//    10 (the limits of ecp_gradient); opt.screening is not used. For CPHF right-hand sides (nuclear_deriv_atoms in
//    bite/hessians.hpp is the analogue for point charges).
//  METHOD. ecp_hessian: per shell pair and centre the blocks of the shells l+2, l+1, l, l-1, l-2 of both functions
//    (coefficients 4 a^2 c, 2 a c, 2 a c, c, c) in one pass over shared radial nodes when both functions are off the
//    ECP centre and the local part is empty or Gaussian (nine primitive blocks per radial integral, each converged on
//    its own by the criterion above; one projection pass per shell for its five degrees), otherwise the l+-1 / l+-2
//    pairs of cart_block calls; d2/dA dA, d2/dA dB, d2/dB dB from them by the l+-1 rule applied twice, the ECP-centre
//    blocks by translational invariance (dC = -(dA + dB)). A function on the ECP centre (same atom and position) moves
//    with it: only the other function's own block enters. ecp_deriv_atoms: the derivative blocks of ecp_gradient per
//    shell pair and centre, placed on the atoms of a, b and C. Tests: tests/properties/test_ecp_hessian.cpp.
//
// LIMITS (std::invalid_argument beyond them): basis functions l <= 10 (energy and gradient; exact checks up to
// l = 10, the independent quadrature oracle up to l = 6, gradients up to l = 3), lmax <= 5 (projectors l <= 4,
// all verified), power in {0, 1, 2},
// exponents finite and > 0, coefficients and positions finite.
//
// METHOD. Spherical coordinates about C, per shell pair, ECP centre and primitive pair:
//  * a local potential made entirely of power-2 terms is a contracted s Gaussian and is integrated
//    with the three-centre overlap kernel when the orbital shells are within its supported range.
//  * radial integrals (per primitive pair and radial function, all its terms on one grid, one grid per term if
//    that does not converge): Gauss-Legendre rules on the interval in which the Gaussian envelopes
//    exp(-p (r - r0)^2) r^M exceed exp(-60) of their maximum, doubled from 32 points until two successive rules
//    agree to
//        1e-13 x (sum of absolute contributions)  +  1e-15 / max|c_a c_b|
//    (c_a c_b: internal coefficient products of the primitive pair, normalisation included, so the second part is
//    an ABSOLUTE 1e-15 in the final matrix element). An integral whose rigorous a-priori bound is below 1e-17 in
//    the final element is skipped (exact zeros). The offsets of a node r from the envelope centre and from the
//    shell centres (r - r0, r - |P - C|) are formed from the rule's midpoint, (mid - c) + (r - mid), so a rule is
//    smooth to rounding eps (|mid - c| + |r - c|); formed as r - c they carried eps r, which the integrand amplifies
//    by its logarithmic derivative (about r sqrt(2 p) for a tight primitive far from C), and two such noisy rules
//    could agree within 1e-13 by chance (I54). At the last level (1024 points, one term) a change below the
//    ROUNDING FLOOR of the rule is accepted as well if the change before it (512 points) is below it too:
//        0.5 x eps x (weighted mean over the nodes of r (2 p |r - r0| + M sqrt(2 p))) x (sum of absolute contributions)
//    (M: polynomial degree; the node error eps r of the old evaluation, an upper bound since I54). Since I54 no tested
//    case needs it (tight primitives far from C, which formerly reached it, converge by the 1e-13 test); kept as a
//    safety net. std::runtime_error if 1024 points do not converge even so.
//  ACCURACY per matrix element (convergence estimate, not a rigorous bound): |error| <= 1e-13 x (sum over the
//    primitive pairs of |c_a c_b| x their absolute radial-angular integrals) + n_prim_a n_prim_b (lmax + 1)
//    x 1e-15 x rs_a rs_b, rs = largest row sum of |cart->sph| (1 for cartesian). Measured against the quadrature
//    oracle: <= 5e-15 relative to the largest element; tight s / p primitives (exponents 1e7 / 3e7 at 2 to 20 bohr,
//    against fixed 4096-point rules): <= 3e-14 of the largest element, <= 1.4e-12 of the primitive's own diagonal
//    element. 600 random cases (one or two ECP centres, up to 8 mixed-sign terms, exponents to 1e9; against fixed
//    8192-point rules, I54): median errors at the noise of the references; what remains above it is the absolute
//    1e-15 above (elements and matrices far below it) or rounding of the per-node evaluation (about eps of the
//    absolute contributions) in elements or gradients that cancel to 1e-4 ... 1e-10 of those contributions.
//  NEAR THE CENTRE (a function at distance d = 1e-16 ... 1e-3 bohr from C, exponents up to 1e5, l <= 4, matrix and
//    gradient shells; quad-precision series reference, unit.test_ecp_nearcentre): <= 3e-15 x
//    sqrt(max_i |U_ii| max_j |U_jj|) for a block between shells i and j (U_ii: the shell with itself), the same as on
//    and far from the centre; no threshold or switch depends on d (the on-centre code runs only for d == 0 exactly,
//    and d = 1e-16 agrees with it to rounding). Blocks that vanish by symmetry at d = 0 (e.g. s with p, or the
//    gradient blocks of s with s, all near C) are only O(sqrt(alpha) d) of that scale: their error RELATIVE to their
//    own size is about 1e-15 / (sqrt(alpha) d), e.g. 1e-10 for alpha = 1e3 bohr^-2, d = 3e-7 bohr - rounding of
//    angular sums whose terms are O(1), not a quadrature error. At d = 0 the same blocks are rounding noise of that
//    size instead of exact zeros.
//  * angular integrals at each radial node (the projections <Y_lm|chi>(r) of the semi-local channels, and
//    int chi_a chi_b dOmega of the local part with the product Gaussian): a Gaussian centred at P becomes
//    exp(-a (r - |P-C|)^2) exp(-x w), x = 2 a |P-C| r, w = 1 - cos(angle to P-C). In a frame along P - C the
//    angular integrand is exp(-x w) times a polynomial of degree D (= l_a + l, or l_a + l_b) in w and in
//    cos/sin(phi): trapezoid rule in phi with D+1 points (exact), Gauss-Laguerre in w with D/2+1 points
//    (exact up to e^-17) for x >= D + 25, else 64-point Gauss-Legendre in w (relative error <= 4e-14).
//    Function values are formed from the small displacements in that frame, never by expanding the
//    function about C (which cancels catastrophically for tight, high-l functions away from C, as the
//    Bessel-function expansion of McMurchie and Davidson 1981 / Shaw and Hill 2017 does in floating point).
//    No per-case parameters.
//  * function-centre derivatives from the shells l+1 (coefficients 2a c) and l-1; the ECP-centre derivative
//    by translational invariance, dC = -(dA + dB).
// opt.screening (default 1e-14) skips (shell pair, ECP centre) blocks with a rigorous Gaussian-envelope bound:
// every element changes by less than the threshold, every gradient component by less than npairs x threshold;
// Screening::off() is exact. The fixed a-priori test above (below 1e-17 per element) stays; neither depends on
// threads. Tests: tests/properties/test_ecp.cpp.
//
// REPRODUCIBILITY. One task per shell row; every block is computed by one call whose arguments do not
// depend on the thread count, centres are summed in list order: results are BIT-IDENTICAL for every
// thread count (opt.nthreads).
//
// Validation includes independent quadrature and stored PySCF ECP matrix and gradient values.
// See docs/verification.md and the libecpint comparison in docs/benchmarks.md.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite {

/// One term c r^(power-2) exp(-exponent r^2) of a radial ECP function.
struct EcpTerm {
  int power = 2;            ///< n in r^(n-2): 0, 1 or 2
  double exponent = 1.0;    ///< bohr^-2
  double coefficient = 0.0;
};

/// The potential of one element (as read from a file): local part and semi-local channels.
struct EcpPotential {
  int ncore = 0;                                ///< core electrons replaced (not used by the integrals)
  int lmax = 0;                                 ///< L: the local part is the "L-ul" block
  std::vector<EcpTerm> local;                   ///< U_L
  std::vector<std::vector<EcpTerm>> semilocal;  ///< [l], l = 0 .. lmax-1: terms of U_l - U_L
};

/// One ECP centre.
struct EcpCenter {
  std::array<double, 3> position{};  ///< bohr
  int atom = -1;                     ///< atom index for ecp_gradient, -1 = none (its derivative is dropped)
  EcpPotential potential;
};

/// out[mu][nu] = <mu| sum_C U_C |nu>, nbf * nbf doubles (overwritten).
void ecp(const Basis& basis, std::span<const EcpCenter> centers, double* out, const ExecOptions& opt = {});
std::vector<double> ecp(const Basis& basis, std::span<const EcpCenter> centers, const ExecOptions& opt = {});

/// out[natom][3] = sum_{mu nu} D[mu][nu] d<mu|U|nu>/dR_atom (D: nbf * nbf, row-major). natom must exceed every
/// atom index of the shells and centres.
void ecp_gradient(const Basis& basis, std::span<const EcpCenter> centers, const double* D, int natom, double* out,
                  const ExecOptions& opt = {});
std::vector<double> ecp_gradient(const Basis& basis, std::span<const EcpCenter> centers, std::span<const double> D,
                                 const ExecOptions& opt = {});

/// out[(3 A + x) * 3 natom + 3 B + y] = sum_{mu nu} D[mu][nu] d2<mu|U|nu> / dR_{A,x} dR_{B,y} (see SECOND DERIVATIVES).
void ecp_hessian(const Basis& basis, std::span<const EcpCenter> centers, const double* D, int natom, double* out,
                 const ExecOptions& opt = {});
std::vector<double> ecp_hessian(const Basis& basis, std::span<const EcpCenter> centers, std::span<const double> D,
                                const ExecOptions& opt = {});

/// out[k][x][mu][nu] = d<mu|U|nu> / dR_{atoms[k], x} (see SECOND DERIVATIVES), 3 atoms.size() nbf^2 doubles.
void ecp_deriv_atoms(const Basis& basis, std::span<const EcpCenter> centers, std::span<const int> atoms, double* out,
                     const ExecOptions& opt = {});
std::vector<double> ecp_deriv_atoms(const Basis& basis, std::span<const EcpCenter> centers, std::span<const int> atoms,
                                    const ExecOptions& opt = {});

}  // namespace bite
