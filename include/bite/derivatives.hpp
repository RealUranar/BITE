// bite - first derivatives with respect to nuclear (function-centre) coordinates.
// Second derivatives (contracted nuclear Hessians): bite/hessians.hpp.
//
// ================================================================================================
// SIGN CONVENTION (read this first)
// ================================================================================================
// Every function here returns derivatives with respect to CENTRE coordinates, d/dA_x, d/dA_y, d/dA_z,
// where A is the centre of a basis function (or the position of a point charge). libcint's "ip"
// integrals (int1e_ipovlp, int2e_ip1, int3c2e_ip1, ...) instead apply the ELECTRON-coordinate gradient
// nabla_r to the first function, which is MINUS the centre derivative:
//     bite d/dA  =  - libcint ip.
// (Verified against libcint in tests/ref/test_deriv_*.cpp.) The nuclear gradient of an energy
// E = sum D_mn X_mn is  dE/dR_atom = sum_mn D_mn dX_mn/dR_atom  with these derivatives directly.
//
// ================================================================================================
// Layouts
// ================================================================================================
// Row-major, last index fastest; derivative components first as [centre][xyz], then operator components,
// then function indices (block extents dim(s) = ncontr*(2l+1) or ncontr*(l+1)(l+2)/2, see engine.hpp).
//
// DerivEngine (one shell block):
//   overlap(a,b), kinetic(a,b), nuclear(a,b,q), coulomb(a,b)   [2][3][a][b]         centres A, B
//   nuclear_all(a,b,q)                                          [2+nq][3][a][b]      A, B, charge 0..nq-1
//   multipole(a,b,O,order)                                      [2][3][ncomp][a][b]  A, B
//   coulomb(a,b,c), overlap_3c(a,b,c)                           [3][3][a][b][c]      A, B, C
//   coulomb(a,b,c,d)                                            [4][3][a][b][c][d]   A, B, C, D
// All centres are returned; translational invariance (sum over centres = 0 for overlap, kinetic, Coulomb,
// three-centre overlap; A + B + sum of charges = 0 for nuclear_all) is used internally to save one centre
// of work when that is safe. Multipoles: the origin derivative is -(A + B) (not returned). nuclear(a,b,q)
// returns only the function-centre part (cheaper than nuclear_all).
//
// Whole-tensor drivers, "ip1" form = derivative w.r.t. the centre of the FIRST function index only
// (n = nbf of the basis, naux = nbf of the auxiliary basis; doubles written):
//   overlap_deriv(b), kinetic_deriv(b)            [3][mu][nu]               3 n^2       d/dA_mu
//   nuclear_deriv(b, q)                           [3][mu][nu]               3 n^2       d/dA_mu (function part)
//   multipole_deriv(b, O, order)                  [3][comp][mu][nu]         3 ncomp n^2 d/dA_mu
//   nuclear_charge_deriv(b, q, D)                 [ncharge][3]              sum_mn D_mn dV_mn/dC_k
//   coulomb_2c_deriv(aux)                         [3][P][Q]                 3 naux^2    d/dA_P
//   coulomb_3c_deriv_orb(orb, aux)                [3][mu][nu][P]            3 n^2 naux  d/dA_mu
//   coulomb_3c_deriv_aux(orb, aux)                [3][mu][nu][P]            3 n^2 naux  d/dA_P
//   overlap_3c_deriv_orb / overlap_3c_deriv_aux   as coulomb_3c_*
//   coulomb_4c_deriv(orb)                         [3][mu][nu][lam][sig]     3 n^4       d/dA_mu
//                                                 (memory 24 n^4 bytes: n = 100 -> 2.4 GB; small systems only)
// The derivative w.r.t. the second function index follows from the first by symmetry, e.g. for the overlap
// dS_mn/dB_nu = (dS/dA)[x][nu][mu]; the full nuclear gradient of a contracted quantity is provided by the
// gradient helpers below.
//
// Density-contracted gradient helpers, result [natom][3] (dE/dR_atom), atoms from Shell::atom
// (std::invalid_argument if any shell has atom < 0); vector overloads use natom = 1 + max atom index,
// pointer overloads take natom (> every atom index used):
//   overlap_gradient(b, W)              sum_mn W_mn dS_mn          (W: energy-weighted density, n x n)
//   kinetic_gradient(b, D)              sum_mn D_mn dT_mn
//   nuclear_gradient(b, q, D, qatom)    sum_mn D_mn dV_mn, function-centre AND charge-position parts; the
//                                       derivative w.r.t. charge k goes to atom qatom[k] (-1: dropped, e.g.
//                                       fixed external charges). Empty qatom: charge k belongs to atom k.
//   coulomb_3c_gradient(orb, aux, D, c) sum_mnP D_mn c_P d(mn|P)   (RI-J term; c: naux)
//   coulomb_2c_gradient(aux, c, c2)     sum_PQ c_P c2_Q d(P|Q)
// D / W / matrices need not be symmetric (both triangles are used as given).
//
// Execution: ExecOptions (drivers.hpp). The Coulomb classes use opt.omega (0: 1/r, > 0 erf, < 0 erfc).
// Results are bit-identical for every thread count. Differentiated shells must have l <= 9
// (max_angular_momentum - 1); std::invalid_argument otherwise.
//
// Method:
//  * Coulomb classes ((P|Q), (ab|P), (ab|cd)) and the nuclear-attraction gradient helpers: Hermite method.
//    One-centre (auxiliary) functions are solid-harmonic Hermite expansions whose centre derivative is a
//    shift of the Hermite index; orbital pairs get a "derivative bra" (Hermite expansion of d/dA (a b),
//    order la + lb + 1, built once per pair) that the energy kernels consume directly, so one kernel call
//    yields all three Cartesian directions. Remaining centres follow from translational invariance
//    ((ab|P): B = -(A + P); (P|Q): Q = -P; (ab|cd), all centres: D = -(A + B + C)).
//  * coulomb_3c_gradient / nuclear_gradient / nuclear_charge_deriv contract the density with the derivative
//    bra once per pair and the coefficient vector with the auxiliary functions before the Hermite step: no
//    derivative block is ever formed.
//  * Overlap, kinetic, multipole, three-centre overlap and the function-centre nuclear blocks: the centre
//    derivative of a cartesian Gaussian is a combination of the shells l+1 (coefficients 2a d) and l-1,
//    assembled from the validated cartesian kernels over these auxiliary shells.
// Screening (opt.screening; off for Screening::off() or threshold <= 0; Estimate is treated as Rigorous):
//  * coulomb_3c_deriv_orb / _aux, overlap_3c_deriv_orb / _aux, coulomb_4c_deriv: a shell block is written as
//    exact zeros only if a rigorous upper bound of every derivative element of the block is below the threshold,
//    so  |screened - unscreened| < threshold  for every element (as the energy drivers, drivers.hpp). Bounds:
//      d(ab|P)/dA, d/dB   <= Qd_ab Q_P        Qd_ab = max(||dA a b||, ||a dB b||) (Coulomb norms of the
//                                             derivative pair: exact from the pair data, or a Gaussian-envelope
//                                             bound where that already decides)
//      d(ab|P)/dC         <= Q_ab Qd_P        Qd_P = rs (Q(P+) + l Q(P-)), cartesian l+-1 shells of P
//      d(ab|cd)/dA,B      <= Qd_ab Q_cd,  d/dC,D <= Q_ab Qd_cd   (a quartet is skipped if all four are small)
//      d int a b P        Gaussian-envelope bounds with the l+-1 envelopes of the differentiated shell
//    (rs = max row sum of |cart->sph| coefficients, 1 for cartesian shells).
//  * coulomb_3c_gradient skips a (shell pair, auxiliary shell) contribution when
//    2 (Qd_ab Q_P + Q_ab Qd_P) sum|D| sum|c| < threshold (Schwarz x density x coefficients), so its error is
//    bounded by the threshold per contribution.
//  * Every other function here (one-electron and coulomb_2c derivative drivers, the engine, the overlap /
//    kinetic / nuclear / coulomb_2c gradient helpers) computes every block exactly. A caller that contracts
//    DerivEngine::coulomb(a, b, P) blocks itself can screen them with coulomb_3c_deriv_bounds (below).
// Tasks are planned like the energy drivers' (cost-balanced pair x auxiliary-range tasks, contiguous row writes).
#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite {

/// Per-thread shell-block derivative engine (same rules as Engine: not thread-safe, spans valid until the
/// next computing call on the same engine, one per thread; an exponent <= 0 or not finite, or a non-finite centre,
/// throws std::invalid_argument for a and b of coulomb(a,b,c[,d]) and overlap_3c, elsewhere it is not checked).
class DerivEngine {
 public:
  explicit DerivEngine(Angular angular);
  ~DerivEngine();
  DerivEngine(DerivEngine&&) noexcept;
  DerivEngine& operator=(DerivEngine&&) noexcept;
  DerivEngine(const DerivEngine&) = delete;
  DerivEngine& operator=(const DerivEngine&) = delete;

  Angular angular() const noexcept;
  int dim(const ShellView& s) const noexcept;

  [[nodiscard]] std::span<const double> overlap(const ShellView& a, const ShellView& b);  ///< [2][3][a][b]
  [[nodiscard]] std::span<const double> kinetic(const ShellView& a, const ShellView& b);  ///< [2][3][a][b]
  /// function-centre part, [2][3][a][b]
  [[nodiscard]] std::span<const double> nuclear(const ShellView& a, const ShellView& b,
                                                 std::span<const PointCharge> charges);
  /// function centres and every charge position, [2 + ncharge][3][a][b]
  [[nodiscard]] std::span<const double> nuclear_all(const ShellView& a, const ShellView& b,
                                                     std::span<const PointCharge> charges);
  /// [2][3][ncomp][a][b], order 0..4
  [[nodiscard]] std::span<const double> multipole(const ShellView& a, const ShellView& b,
                                                   const std::array<double, 3>& origin, int order);
  [[nodiscard]] std::span<const double> coulomb(const ShellView& a, const ShellView& b, double omega = 0.0);  ///< [2][3][a][b]
  /// (ab|c): [3][3][a][b][c]
  [[nodiscard]] std::span<const double> coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                                 double omega = 0.0);
  /// (ab|cd): [4][3][a][b][c][d]
  [[nodiscard]] std::span<const double> coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                                 const ShellView& d, double omega = 0.0);
  /// int a b c: [3][3][a][b][c]
  [[nodiscard]] std::span<const double> overlap_3c(const ShellView& a, const ShellView& b, const ShellView& c);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ---- whole-tensor derivative drivers (ip1 form) -----------------------------------------------------
void overlap_deriv(const Basis& basis, double* out, const ExecOptions& opt = {});
void kinetic_deriv(const Basis& basis, double* out, const ExecOptions& opt = {});
void nuclear_deriv(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt = {});
void multipole_deriv(const Basis& basis, const std::array<double, 3>& origin, int order, double* out,
                     const ExecOptions& opt = {});
/// out[ncharge][3] = sum_mn D[mu*n + nu] d V_mn / d C_k (V = -sum q/|r-C|), D: n x n row-major
void nuclear_charge_deriv(const Basis& basis, std::span<const PointCharge> charges, const double* D, double* out,
                          const ExecOptions& opt = {});
void coulomb_2c_deriv(const Basis& aux, double* out, const ExecOptions& opt = {});
void coulomb_3c_deriv_orb(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt = {});
void coulomb_3c_deriv_aux(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt = {});
void overlap_3c_deriv_orb(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt = {});
void overlap_3c_deriv_aux(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt = {});
void coulomb_4c_deriv(const Basis& orb, double* out, const ExecOptions& opt = {});

std::vector<double> overlap_deriv(const Basis& basis, const ExecOptions& opt = {});
std::vector<double> kinetic_deriv(const Basis& basis, const ExecOptions& opt = {});
std::vector<double> nuclear_deriv(const Basis& basis, std::span<const PointCharge> charges,
                                  const ExecOptions& opt = {});
std::vector<double> multipole_deriv(const Basis& basis, const std::array<double, 3>& origin, int order,
                                    const ExecOptions& opt = {});
std::vector<double> nuclear_charge_deriv(const Basis& basis, std::span<const PointCharge> charges,
                                         std::span<const double> D, const ExecOptions& opt = {});
std::vector<double> coulomb_2c_deriv(const Basis& aux, const ExecOptions& opt = {});
std::vector<double> coulomb_3c_deriv_orb(const Basis& orb, const Basis& aux, const ExecOptions& opt = {});
std::vector<double> coulomb_3c_deriv_aux(const Basis& orb, const Basis& aux, const ExecOptions& opt = {});
std::vector<double> overlap_3c_deriv_orb(const Basis& orb, const Basis& aux, const ExecOptions& opt = {});
std::vector<double> overlap_3c_deriv_aux(const Basis& orb, const Basis& aux, const ExecOptions& opt = {});
std::vector<double> coulomb_4c_deriv(const Basis& orb, const ExecOptions& opt = {});

// ---- density-contracted gradients, out[natom][3] ------------------------------------------------------
void overlap_gradient(const Basis& basis, const double* W, int natom, double* out, const ExecOptions& opt = {});
void kinetic_gradient(const Basis& basis, const double* D, int natom, double* out, const ExecOptions& opt = {});
void nuclear_gradient(const Basis& basis, std::span<const PointCharge> charges, const double* D,
                      std::span<const int> charge_atom, int natom, double* out, const ExecOptions& opt = {});
void coulomb_3c_gradient(const Basis& orb, const Basis& aux, const double* D, const double* c, int natom,
                         double* out, const ExecOptions& opt = {});
void coulomb_2c_gradient(const Basis& aux, const double* c, const double* c2, int natom, double* out,
                         const ExecOptions& opt = {});

std::vector<double> overlap_gradient(const Basis& basis, std::span<const double> W, const ExecOptions& opt = {});
std::vector<double> kinetic_gradient(const Basis& basis, std::span<const double> D, const ExecOptions& opt = {});
std::vector<double> nuclear_gradient(const Basis& basis, std::span<const PointCharge> charges,
                                     std::span<const double> D, std::span<const int> charge_atom = {},
                                     const ExecOptions& opt = {});
std::vector<double> coulomb_3c_gradient(const Basis& orb, const Basis& aux, std::span<const double> D,
                                        std::span<const double> c, const ExecOptions& opt = {});
std::vector<double> coulomb_2c_gradient(const Basis& aux, std::span<const double> c, std::span<const double> c2,
                                        const ExecOptions& opt = {});

// ---- element bounds for a consumer's DerivEngine::coulomb (ab|P) loop (opt-in screening) ----------------
// For callers that contract DerivEngine::coulomb(a, b, P) blocks with their own weights (e.g. the RI-K gradient
// Gamma_{mu nu P}, which no driver here takes). Every element of the nine blocks of
//     DerivEngine::coulomb(orb.shell(pairs[k].i), orb.shell(pairs[k].j), aux.shell(p), opt.omega)
// satisfies  |element| <= bound(k, p) = max(pair_qd[k] aux_q[p], pair_q[k] aux_qd[p])  (rigorous up to rounding and
// underflow: a pair whose (ab|ab) underflows gets Q = 0 and bound 0 although its elements may be nonzero, below
// about 1e-160, e.g. s/s exponent 1 at 30 bohr), with the
// exact Schwarz factors of the coulomb_3c_deriv_orb / _aux screening: Q_ab, Qd_ab = max(||dA a b||, ||a dB b||),
// Q_P and Qd_P = rs (Q(P+) + l Q(P-)) (Cauchy-Schwarz; 1/r, erf and erfc are positive definite).
// By translational invariance a triple adds at most one block's worth to any gradient element (two centres on one
// atom add minus the third block, three add zero), so a loop that skips the triple (k, p) when
//     |weight| * bound(k, p) * sum over the block of |Gamma|  <  threshold
// changes every gradient element by less than the threshold per skipped triple (density-weighted screening; the
// error of the whole gradient is at most the threshold times the number of skipped triples, in practice far less).
// opt: omega (must be the omega of the DerivEngine calls) and nthreads; opt.screening is not used. pairs: unlike
// the ShellPair convention elsewhere (i >= j), any shell indices of orb in either order (i < j allowed; entry k
// bounds coulomb(orb.shell(i), orb.shell(j), P) as listed) and the list in any order. C ABI:
// bite_coulomb_3c_deriv_bounds (bite.h), bit-identical factors.
// Cost: one diagonal (ab|ab) evaluation of the plain and the derivative pair per entry and one (P|P) per auxiliary
// shell. std::invalid_argument for an index out of range, different Angular of the bases, or l > 9.
struct Coulomb3cDerivBounds {
  std::vector<double> pair_q, pair_qd;  ///< Q_ab, Qd_ab per entry of pairs
  std::vector<double> aux_q, aux_qd;    ///< Q_P, Qd_P per auxiliary shell
  double operator()(std::size_t k, std::size_t p) const noexcept {
    const double x = pair_qd[k] * aux_q[p], y = pair_q[k] * aux_qd[p];
    return x > y ? x : y;
  }
};
Coulomb3cDerivBounds coulomb_3c_deriv_bounds(const Basis& orb, std::span<const ShellPair> pairs, const Basis& aux,
                                             const ExecOptions& opt = {});

// ---- density-contracted four-centre J/K gradient, out[natom][3] -----------------------------------------
// out[3 A + x] = sum_t sum_{mu nu la si} d(mu nu|la si)/dR_{A,x}
//                      ( cj[t] Da[t][mu][nu] Db[t][la][si] + ck[t] Da[t][mu][la] Db[t][nu][si] )
// = sum_t cj[t] dTr(Da J[Db]) + ck[t] dTr(Da K[Db]) at fixed densities (J, K as build_jk, fock.hpp), with the
// TOTAL derivative w.r.t. atom A (all function centres on A; atoms from Shell::atom, std::invalid_argument
// if a shell has atom < 0 or atom >= natom). Da, Db: nterm x nbf x nbf row-major; cj, ck: nterm (nullptr =
// all zero). Both densities are symmetrised first ((D + D^T)/2): exact for J; for a non-symmetric density the
// K part is that of the symmetric parts (as build_jk without nonsymmetric_k). Examples: RHF two-electron
// gradient: one term Da = Db = D, cj = 1/2, ck = -1/4; UHF: Da = Db = Dtot cj = 1/2 plus Da = Db = Dalpha
// and Dbeta with ck = -1/2; a range-separated exchange part is a second call with opt.omega.
// The dense derivative tensor is never formed: unique shell quartets (8-fold symmetry), one (dA dB ab|cd) and
// one (ab|dC cd) kernel call per quartet, D by translational invariance on the contracted pieces (only one
// call when the bra pair or the ket pair sits on one atom, none when all four shells do); fixed chunks
// as build_jk, bit-identical for every thread count. opt.omega as for the other Coulomb classes.
// Screening (opt.screening; Screening::off() or threshold <= 0: every quartet computed): a quartet is skipped
// when max(Qd_ab Q_cd, Q_ab Qd_cd) * Wmax < threshold, with exact Schwarz factors Q and Qd = max(||dA a b||,
// ||a dB b||) and Wmax the bound of the image-averaged density weight from shell-block maxima of |Da|, |Db|.
// This bounds every skipped derivative integral times its weight rigorously (Cauchy-Schwarz; 1/r, erf and
// erfc are positive definite), but NOT the sum over skipped quartets: for the gradient it is an estimate.
void coulomb_4c_gradient(const Basis& orb, std::size_t nterm, const double* Da, const double* Db, const double* cj,
                         const double* ck, int natom, double* out, const ExecOptions& opt = {});
/// nterm = Da.size() / nbf^2; Db the same size; cj, ck empty (all zero) or nterm entries.
std::vector<double> coulomb_4c_gradient(const Basis& orb, std::span<const double> Da, std::span<const double> Db,
                                        std::span<const double> cj, std::span<const double> ck,
                                        const ExecOptions& opt = {});

}  // namespace bite
