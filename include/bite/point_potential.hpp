// bite - batched point potentials (semi-numerical exchange, COSX / chain-of-spheres).
//
//   A[g][mu][nu] = (mu nu | 1/|r - r_g|) = int chi_mu(r) chi_nu(r) w(|r - r_g|) d^3r
// for grid points r_g (bohr), POSITIVE sign (= -nuclear() for a unit charge at r_g). The operator w is that of
// ExecOptions::omega like every Coulomb class (0: 1/r; > 0: erf(w r)/r; < 0: erfc(|w| r)/r; nuclear() itself
// is never range separated).
//   point_potential           out[g][mu][nu] = A[g][mu][nu]                   npts * nbf^2 doubles (small cases, tests)
//   contract_point_potential  G[g][mu] = sum_nu A[g][mu][nu] F[g][nu]          F, G: npts x nbf row-major
// The contracted form never stores A (production entry: 1e4..1e6 points). points = 3 * npts doubles (x y z per
// point). Outputs are OVERWRITTEN. A is exactly symmetric in mu <-> nu (point_potential mirror elements are
// bit-identical).
//
// ALGORITHM. Unique shell pairs (a >= b) with shell-pair data (Hermite -> AO matrix E, contraction and
// cart->sph folded in) built once per pair; for every pair and a block of points the Hermite integrals
// R_tuv(p_k, P_k - r_g) of every primitive pair k are evaluated SIMD across the points (the unsummed per-point
// variant of the nuclear-attraction batch), then A_g = sum_k (2 pi / p_k) E_k^T R_k. All l <= 10, spherical and
// cartesian, general contractions.
//
// SCREENING (ExecOptions::screening; Estimate treated as Rigorous). With the rigorous Gaussian envelope of the
// pair, |chi_mu(r) chi_nu(r)| <= W exp(-p |r - P|^2) (S = W (pi/p)^{3/2}, includes the overlap prefactor
// exp(-mu_ab |AB|^2)), and 0 <= w(r) <= 1/r for all three operators,
//     |A[g][mu][nu]| <= B_ab(r_g) = S * min(2 sqrt(p/pi), 1 / |P - r_g|)      for every mu in a, nu in b.
//   point_potential:           block (ab, g) skipped (exact zeros) if B_ab(r_g) < threshold
//                              => |screened - unscreened| < threshold for every element.
//   contract_point_potential:  (ab, g) skipped if B_ab(r_g) * max(max_{nu in b}|F[g][nu]|, max_{mu in a}|F[g][mu]|)
//                              < threshold, i.e. every dropped term |A[g][mu][nu] F[g][nu]| < threshold
//                              => |G_screened - G_unscreened| < nbf * threshold for every element.
// (Up to the rounding of the bound, ~1e-16 relative.) Default threshold 1e-14; Screening::off() computes every
// (pair, point) combination.
//
// REPRODUCIBILITY. Tasks are blocks of points; each G row (A slice) is owned by one task and accumulated over the
// shell pairs in a fixed order: results are BIT-IDENTICAL for every thread count.
//
// PLAN. Every call without a plan rebuilds the shell-pair data (benzene / def2-SVP, 1 thread: about 0.7 ms, half of
// a one-point call). PointPotentialPlan builds them once per basis; the overloads taking a plan give results
// BIT-IDENTICAL to the overloads without one (same pairs, same chunks, same order) for every omega and screening.
//
// Exceptions: std::invalid_argument for null pointers with non-zero sizes (and, for the span overloads, sizes that
// do not match); std::bad_alloc.
#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite {

/// out[g][mu][nu] = A[g][mu][nu] (npts * nbf^2 doubles, overwritten).
void point_potential(const Basis& basis, std::size_t npts, const double* points, double* out,
                     const ExecOptions& opt = {});

/// G[g][mu] = sum_nu A[g][mu][nu] F[g][nu]; F and G npts x nbf row-major (G overwritten, must not alias F).
void contract_point_potential(const Basis& basis, std::size_t npts, const double* points, const double* F, double* G,
                              const ExecOptions& opt = {});

/// npts = points.size() / 3 (must divide exactly).
std::vector<double> point_potential(const Basis& basis, std::span<const double> points, const ExecOptions& opt = {});

/// Second derivatives of the positive point potential with respect to the point coordinates.
/// out[g][component][mu][nu], with components xx, xy, xz, yy, yz, zz; 6 * npts * nbf^2 doubles, overwritten.
/// For an electronic density D, sum D[mu][nu] times these blocks for the electronic electric-field gradient.
/// For Coulomb the trace is the contact term -4 pi chi_mu(C) chi_nu(C), not zero; remove it for a traceless tensor.
/// Supports all omega values and uses opt.nthreads. The value-based screening bound is not used for derivatives.
void point_potential_hessian(const Basis& basis, std::size_t npts, const double* points, double* out,
                             const ExecOptions& opt = {});

/// npts = points.size() / 3 (must divide exactly).
std::vector<double> point_potential_hessian(const Basis& basis, std::span<const double> points,
                                            const ExecOptions& opt = {});

/// Electronic electric-field gradient from the row-major AO density D[mu][nu] (nbf^2 doubles).
/// out[point][xx,xy,xz,yy,yz,zz] = sum D[mu][nu] * point_potential_hessian[point][component][mu][nu].
/// The output (6 * npts doubles) is overwritten and must be disjoint from the inputs.
/// The density is projected into the Hermite basis without building per-point AO matrices.
/// Uses the same omega and screening rules as point_potential_hessian.
void contract_point_potential_hessian(const Basis& basis, std::size_t npts, const double* points, const double* D,
                                      double* out, const ExecOptions& opt = {});

/// npts = points.size() / 3; D.size() must be nbf * nbf.
std::vector<double> contract_point_potential_hessian(const Basis& basis, std::span<const double> points,
                                                     std::span<const double> D, const ExecOptions& opt = {});

/// npts = points.size() / 3; F.size() must be npts * nbf.
std::vector<double> contract_point_potential(const Basis& basis, std::span<const double> points,
                                             std::span<const double> F, const ExecOptions& opt = {});

/// Derivatives of sum_g left[g]^T A[g] right[g] with respect to the AO centres and the point coordinates.
/// points is [point][xyz], and both real factors are [point][AO]. The factors are held fixed and may share
/// storage. Use the same factor twice for a quadratic form. Include any quadrature or exchange prefactor
/// in a factor before calling. The caller adds factor and weight derivatives separately.
/// basis_gradient[atom][xyz] sums the AO-centre response by Shell::atom, with the grid fixed.
/// point_gradient[point][xyz] gives the operator response of each point, with the AOs fixed.
/// Both outputs are overwritten and must be disjoint from one another and the inputs.
/// All shell atom indices must be in [0, basis_gradient.size()/3), and shell l must be <= 9.
/// Supports Coulomb, erf and erfc.
/// The derivative evaluates all shell pairs with the usual primitive screening. Results are bit-identical
/// across integral thread counts for the same inputs.
void contract_point_potential_gradient(const Basis& basis, std::span<const double> points,
                                       std::span<const double> left, std::span<const double> right,
                                       std::span<double> basis_gradient, std::span<double> point_gradient,
                                       const ExecOptions& opt = {});

/// Shell-pair data of point_potential, contract_point_potential and (optionally) contract_point_potential_gradient,
/// built once for a basis and reused by the overloads below, for callers with many calls of few points each
/// (a COSX build per SCF iteration in small batches, electrostatic potentials point by point).
/// The plan keeps its own copy of the basis. The data do not depend on omega or the screening threshold, which
/// stay per call (ExecOptions of each call). Immutable after construction: one plan may be used by several threads
/// at once. Move-only; a moved-from plan is empty (valid() false): its accessors basis() and the overloads below
/// throw std::invalid_argument, has_gradient() is false and memory_bytes() 0. Assign a new plan to reuse it.
/// C ABI: bite_point_potential_plan_* (bite.h), without the gradient data; _create_with_budget takes budget_bytes.
///
/// MEMORY. What the plan holds is dominated by the pair data: per shell pair the Hermite -> AO matrix E
/// (nprim_a * nprim_b * nherm(la + lb) * nrows doubles, nrows padded to 4) with the primitive-pair arrays and 1-D
/// tables beside it (and Eu for general contractions); the gradient data add several times more. The pair
/// envelopes (a few doubles per pair) and the basis copy are small. budget_bytes (name and type of
/// StoredJK::create) caps the bytes of the pair data: the plan keeps those of the FIRST pairs of the packed order
/// (i >= j, i-major, the order of the calls' own pair loop) that fit, and every call builds the remaining pairs on
/// the fly exactly like the overloads without a plan. Both ways use the same builder, so results are
/// BIT-IDENTICAL to the unlimited plan and to the calls without a plan for every budget, thread count, omega and
/// screening; only the time grows with the share of rebuilt pairs (budget 0: about the time of the calls without a
/// plan). The budget covers the pair data and their views, i.e. memory_bytes() minus the always kept pair
/// envelopes; the kept prefix never exceeds it and does not depend on opt.nthreads. Default: unlimited. The
/// memory of every plan depends on the basis (and with_gradient, budget_bytes) only, not on opt.nthreads or on how
/// the threads were scheduled: two plans of one basis report the same memory_bytes().
class PointPotentialPlan {
 public:
  /// with_gradient: also build the derivative pair data for contract_point_potential_gradient (then every shell
  /// l must be <= 9, else std::invalid_argument; the budget covers both kinds, kept for the same prefix of
  /// pairs). opt.nthreads is used for the construction only.
  explicit PointPotentialPlan(const Basis& basis, bool with_gradient = false, const ExecOptions& opt = {},
                              std::size_t budget_bytes = std::numeric_limits<std::size_t>::max());
  ~PointPotentialPlan();
  PointPotentialPlan(PointPotentialPlan&&) noexcept;
  PointPotentialPlan& operator=(PointPotentialPlan&&) noexcept;

  /// False only for a moved-from plan.
  bool valid() const noexcept { return impl_ != nullptr; }
  explicit operator bool() const noexcept { return valid(); }

  /// std::invalid_argument for a moved-from plan.
  const Basis& basis() const;
  bool has_gradient() const noexcept;
  /// Bytes actually held: the allocated pair data and their views plus the pair envelopes (about the sum of the
  /// per-call chunks of the overloads without a plan for the full plan; the gradient data add several times
  /// more). Without a budget all pairs are held. 0 for a moved-from plan.
  std::size_t memory_bytes() const noexcept;
  /// Number of shell pairs (i >= j) and how many of them (the first ones) the plan holds pair data for; 0 for a
  /// moved-from plan. cached_pairs() == num_pairs() without a budget.
  std::size_t num_pairs() const noexcept;
  std::size_t cached_pairs() const noexcept;

  struct Impl;  ///< implementation detail (opaque)

 private:
  std::unique_ptr<const Impl> impl_;
  friend const Impl& plan_impl(const PointPotentialPlan&);
};

/// point_potential with the plan's basis and pair data. Same layout and results as the overload with a Basis.
void point_potential(const PointPotentialPlan& plan, std::size_t npts, const double* points, double* out,
                     const ExecOptions& opt = {});
std::vector<double> point_potential(const PointPotentialPlan& plan, std::span<const double> points,
                                    const ExecOptions& opt = {});

/// contract_point_potential with the plan's basis and pair data. Same layout and results as the overload with a Basis.
void contract_point_potential(const PointPotentialPlan& plan, std::size_t npts, const double* points, const double* F,
                              double* G, const ExecOptions& opt = {});
std::vector<double> contract_point_potential(const PointPotentialPlan& plan, std::span<const double> points,
                                             std::span<const double> F, const ExecOptions& opt = {});

/// contract_point_potential_gradient with the plan's basis and pair data; the plan must have been built with
/// with_gradient = true (else std::invalid_argument). Same layout and results as the overload with a Basis.
void contract_point_potential_gradient(const PointPotentialPlan& plan, std::span<const double> points,
                                       std::span<const double> left, std::span<const double> right,
                                       std::span<double> basis_gradient, std::span<double> point_gradient,
                                       const ExecOptions& opt = {});

}  // namespace bite
