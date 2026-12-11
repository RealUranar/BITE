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

}  // namespace bite
