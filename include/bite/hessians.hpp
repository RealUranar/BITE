// bite - second derivatives with respect to nuclear (atom) coordinates: contracted nuclear Hessians.
//
// ================================================================================================
// Conventions (shared by every Hessian helper; the first-derivative rules of derivatives.hpp carry over)
// ================================================================================================
// * TOTAL derivative w.r.t. ATOM positions: every function centre on atom A (Shell::atom) moves with A.
//   std::invalid_argument if a shell has atom < 0 or atom >= natom. Centre derivatives, bohr.
// * Weights (densities, coefficient vectors) are held fixed; they need not be symmetric.
// * Result: out[(3 A + x) * 3 natom + (3 B + y)] = sum weights * d^2 X / dR_{A,x} dR_{B,y},
//   a 3 natom x 3 natom row-major matrix, OVERWRITTEN. It is exactly symmetric: the upper triangle is
//   computed and mirrored (bit-identical mirror elements).
// * Bit-identical for every thread count: shell tuples are cut into fixed chunks (independent of
//   opt.nthreads), each summing into its own buffer; the buffers are added in chunk order.
// * Translational invariance: sum_B out[(3 A + x) * 3 natom + 3 B + y] = 0 (to rounding) whenever every
//   centre belongs to an atom. It is also used to save work (centres on one atom cancel and are skipped).
// * Differentiated shells must have l <= 8 (max_angular_momentum - 2); std::invalid_argument otherwise.
// * opt.omega selects the operator of the Coulomb classes as everywhere (0: 1/r, > 0: erf, < 0: erfc).
//   opt.screening is not used (every contribution is computed).
// The vector overloads use natom = 1 + the largest Shell::atom (over all bases passed) and return 9 natom^2 doubles.
// bite - second derivatives (nuclear Hessians) of contracted integrals with respect to atom positions.
//
// Conventions (those of the gradient helpers in bite/derivatives.hpp, one order higher):
//  * Total derivative with respect to ATOM positions: every basis function follows its atom (Shell::atom,
//    std::invalid_argument if a shell has atom < 0 or atom >= natom). Centre derivatives (NOT libcint's
//    electron-coordinate "ip"), bohr.
//  * The weight matrix (W, D: nbf x nbf, row-major) is fixed and need not be symmetric: both triangles are
//    used as given, i.e. the result is that of (W + W^T)/2 (as overlap_gradient / kinetic_gradient).
//  * Output [3 natom][3 natom], row-major, OVERWRITTEN:
//        out[(3 A + x) * 3 natom + (3 B + y)] = sum_mn W_mn d2 X_mn / dR_{A,x} dR_{B,y}
//    exactly symmetric (every element and its mirror image are the same double). Rows of atoms without
//    shells (and, for nuclear_hessian, without charges) are zero.
//  * Vector overloads: natom = 1 + the largest Shell::atom (nuclear_hessian: or charge atom, as
//    nuclear_gradient); result 9 natom^2 doubles.
//  * Differentiated shells must have l <= 8 (max_angular_momentum - 2); std::invalid_argument otherwise.
//  * Execution: ExecOptions (drivers.hpp); nthreads only (no screening: every shell pair that can contribute
//    is computed; omega is not used). Results are bit-identical for every thread count.
//
// Entry points:
//   overlap_hessian(b, W)   sum_mn W_mn d2S_mn     (W: energy-weighted density)
//   kinetic_hessian(b, D)   sum_mn D_mn d2T_mn
//   nuclear_hessian(b, q, D, charge_atom)
//                           sum_mn D_mn d2V_mn,  V = -sum_k q_k / |r - C_k|  (point charges, no omega): the
//                           function-function, function-charge and charge-charge blocks. Charge k moves with atom
//                           charge_atom[k] (empty span: atom k; -1: the charge is fixed, its rows and columns are
//                           dropped), the conventions of nuclear_gradient; std::invalid_argument for a charge atom
//                           outside [-1, natom) or a size mismatch. With every charge on an atom the result is
//                           translationally invariant.
//
// Method: S and T depend on the centre difference A - B only, so for a shell pair on atoms a != b
//     d2/dA dA = d2/dB dB = h,   d2/dA dB = d2/dB dA = -h,      h = d2/dA_x dA_y (6 components),
// and pairs on one atom contribute nothing (skipped). h comes from one Gauss-Hermite pass over the
// twice-differentiated 1-D factors (the method of the overlap gradient, two orders up), contracted with the
// weights at once. Translational invariance, sum_B out[(A x)][(B y)] = 0, holds to rounding by construction.
// Parallel tasks are atom pairs (a > b), each summing its shell pairs in a fixed order into its own slot of
// six doubles; the 3 natom x 3 natom matrix is assembled from the slots serially (deterministic).
// nuclear_hessian: per shell pair on two atoms one Hermite pass with R of order la + lb + 2 per (primitive pair,
// charge) gives d2/dA dA (all charges), d2/dA dC_k and d2/dC_k dC_k for every charge k (the charge derivative is
// a shift of the Hermite index); the B blocks follow from A + B + C_k = 0 per charge. Pairs on one atom need only
// d2/dC_k dC_k. Shell pairs are cut into fixed chunks (independent of the thread count) with one Hessian buffer
// each, summed in chunk order (drivers/hessian_accum.hpp): bit-identical for every thread count.
#pragma once

#include <span>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite {

/// Hessian of the Coulomb interaction of two frozen fitted densities:
///   out[(3 A + x) * 3 natom + 3 B + y] = sum_PQ c_P c2_Q d^2 (P|Q) / dR_{A,x} dR_{B,y}      (c, c2: aux.nbf())
/// One kernel call per shell pair on two different atoms (d^2/dP dP; the PQ and QQ blocks follow from
/// translational invariance). With c2 = c it is c^T M^xy c, which enters the RI-J Hessian as -1/2 c^T M^xy c.
void coulomb_2c_hessian(const Basis& aux, const double* c, const double* c2, int natom, double* out,
                        const ExecOptions& opt = {});
std::vector<double> coulomb_2c_hessian(const Basis& aux, std::span<const double> c, std::span<const double> c2,
                                       const ExecOptions& opt = {});

/// RI-J three-index term with the density and the fit coefficients held fixed:
///   out[(3 A + x) * 3 natom + 3 B + y] = sum_{mn P} D_mn c_P d^2 (mn|P) / dR_{A,x} dR_{B,y}
/// D: orb.nbf() x orb.nbf() row-major, c: aux.nbf(); the density convention of coulomb_3c_gradient (D need not be
/// symmetric: every ordered pair m, n contributes D_mn (mn|P)^xy). orb and aux must have the same Angular type.
/// Per orbital shell pair the density is contracted into the second-derivative bra, per auxiliary shell the
/// coefficients into the ket (R of order l_m + l_n + l_P + 2); the centre pairs AA, AC, CC are computed, AB, BB,
/// BC follow from translational invariance. With c = M^-1 gamma[D] it is the term sum D c (mn|P)^xy of the RI-J
/// Hessian. Shells of both bases l <= 8; memory: per thread the contracted bra of one pair (workspace).
void coulomb_3c_hessian(const Basis& orb, const Basis& aux, const double* D, const double* c, int natom, double* out,
                        const ExecOptions& opt = {});
std::vector<double> coulomb_3c_hessian(const Basis& orb, const Basis& aux, std::span<const double> D,
                                       std::span<const double> c, const ExecOptions& opt = {});
void overlap_hessian(const Basis& basis, const double* W, int natom, double* out, const ExecOptions& opt = {});
void kinetic_hessian(const Basis& basis, const double* D, int natom, double* out, const ExecOptions& opt = {});
void nuclear_hessian(const Basis& basis, std::span<const PointCharge> charges, const double* D,
                     std::span<const int> charge_atom, int natom, double* out, const ExecOptions& opt = {});

std::vector<double> overlap_hessian(const Basis& basis, std::span<const double> W, const ExecOptions& opt = {});
std::vector<double> kinetic_hessian(const Basis& basis, std::span<const double> D, const ExecOptions& opt = {});
std::vector<double> nuclear_hessian(const Basis& basis, std::span<const PointCharge> charges,
                                    std::span<const double> D, std::span<const int> charge_atom = {},
                                    const ExecOptions& opt = {});

}  // namespace bite
