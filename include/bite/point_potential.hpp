// bite - batched point potentials (semi-numerical exchange, COSX / chain-of-spheres).
//
//   A[g][mu][nu] = (mu nu | 1/|r - r_g|) = int chi_mu(r) chi_nu(r) w(|r - r_g|) d^3r
// for grid points r_g (bohr), POSITIVE sign (= -nuclear() for a unit charge at r_g). The operator w is that of
// ExecOptions::omega like every Coulomb class (0: 1/r; > 0: erf(w r)/r; < 0: erfc(|w| r)/r; nuclear() itself
// is never range separated).
//   point_potential           out[g][mu][nu] = A[g][mu][nu]                   npts * nbf^2 doubles (small cases, tests)
//   contract_point_potential  G[g][mu] = sum_nu A[g][mu][nu] F[g][nu]          F, G: npts x nbf row-major
//                             (also for ndens F_s at once, A evaluated once: issue #46, see the overload)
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
// The rule is first applied per block of 128 consecutive points (blocks of 8 or more; issue #47): with the block's
// bounding sphere and, per shell, the largest and the smallest of the points' factor maxima, a pair is skipped for the
// whole block if its bound at the sphere's nearest distance times the largest factors is below the threshold, and kept
// at every point without a per-point test if its bound at the farthest distance times the smallest factors is not. Each
// outcome implies the per-point rule's outcome at every point of the block (compared with a 1e-12 relative margin, far
// above the rounding), so the skipped (pair, point)s and the results are exactly those of the per-point rule of the
// same code (bit-identical to it with the block tests switched off, for every threshold and every input; a block with
// a NaN or infinite coordinate takes the per-point test). Not bit-identical to versions before W52 Q24 (see
// REPRODUCIBILITY). The block tests pay off for points in spatial order, consecutive points close
// together (a grid sorted into spatial blocks); scattered points fall through to the per-point test.
//
// REPRODUCIBILITY. Tasks are blocks of points, or consecutive ranges of a block's shell pairs (segments; their number
// depends on the number of points only: two for contracted values below 48 blocks of 128 points, ceil(96 / blocks) up
// to 4 for every gradient call); each G row (A slice) is accumulated over the pairs of a task in a fixed order and
// the segments' partial sums are added in segment order. The segment boundaries (and the pair-data chunks of very
// large bases, beyond 256 MiB) are cuts in the list of ALL shell pairs by a weight of the shell structure, so neither
// the screening nor the number or the values of the densities move them. Results are BIT-IDENTICAL for every thread
// count. These identities hold within one version of the code. Since W52 Q24 (segments; for small products one fused
// multiply-add chain per element for the Hermite-to-AO product instead of the BLAS) results differ from earlier
// versions by rounding only, also with Screening::off(): potentials about 1e-15 of the largest element; the basis
// gradient sums terms over all points, so its deviation grows with them: about 5e-17 of the sum of the terms'
// magnitudes, 1.6e-13 of its largest element at 16384 points (review XREV2_W10, F4). W52 q38 moved the segment
// boundaries (shell structure instead of the surviving pairs' data): contracted values below 48 blocks and gradients
// below 96 blocks again differ from the version before by rounding. The baseline kernels (BITE_ISA=baseline) differ
// from the default AVX2 ones by rounding only: potentials up to 7e-15, gradients up to 6e-14 of the largest element
// (review R29 of 251def4, shells up to l = 9).
// MEMORY: contracted values with two segments add the second segment's G rows of a block after the first segment's
// (whichever task ends first); a second segment that ends first keeps its rows in a per-call buffer (ndens x nbf x
// 128 doubles per such block, at most 64 MiB at a time; beyond that it waits for the first) outside
// ExecOptions::workspace_bytes_max.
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

/// Several densities in one call (issue #46): G_s[g][mu] = sum_nu A[g][mu][nu] F_s[g][nu] for s < ndens, with A
/// evaluated once per (shell pair, point block) and applied to every F_s (UHF alpha / beta, the two factors of a
/// non-symmetric density, batched response densities). F and G hold ndens npts x nbf matrices one after another
/// ([s][g][mu], index (s * npts + g) * nbf + mu; G overwritten, must not overlap F). ndens = 0: nothing to do.
/// SCREENING. The rule of the single-density call with the factor maxima taken over all densities: a (pair, point)
/// is skipped only if the single-density rule skips it for EVERY F_s (fl(S f) is monotone in f, so the kept set is
/// exactly the union of the single-density kept sets, block tests included). Every dropped term |A F_s| is still
/// below the threshold, so each G_s keeps the single call's bound |G_s - G_s(unscreened)| < nbf * threshold.
/// BIT-IDENTITY. ndens = 1 is bit-identical to the single-density call (same code path). For ndens > 1 each G_s
/// equals the single call with F_s exactly when no other density keeps a (pair, point) that F_s alone would skip;
/// otherwise G_s gains those terms (each |A F_s| < threshold, i.e. closer to the unscreened result) and the kept
/// (pair, point)s of a block form a larger gemm, so G_s can differ from the single call by those terms plus
/// rounding (bounded by nbf * threshold + rounding per element). Bit-identical for every thread count, and with
/// and without a plan; G_s depends on the other densities only through the kept set (the segment and chunk boundaries
/// do not depend on the densities, see REPRODUCIBILITY; until W52 q38 their number and the surviving pair list could
/// move them: XREV2 F2, F3).
void contract_point_potential(const Basis& basis, std::size_t npts, const double* points, std::size_t ndens,
                              const double* F, double* G, const ExecOptions& opt = {});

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
/// Supports Coulomb, erf and erfc. Results are bit-identical across integral thread counts for the same inputs.
///
/// SCREENING (opt.screening, as contract_point_potential: default threshold 1e-14, Estimate treated as Rigorous;
/// Screening::off() or threshold 0 evaluates every (pair, point); not bit-identical to versions before W52 Q24, see
/// REPRODUCIBILITY in the file header). With the Gaussian envelopes of the shell values and of their first centre derivatives
/// (|d/dA_x f(r)| <= M' exp(-a' |r - A|^2), from the l+1 / l-1 shells of the derivative; internal
/// drivers/hessian_bounds.hpp), the pair envelopes Da (A derivative times b) and Db (a times B derivative), with
/// heights S = W (pi/p)^{3/2}, bound every centre derivative of every element of the pair:
///     |d/dA_x (mu nu|w_g)|, |d/dB_x (mu nu|w_g)| <= Bd_ab(r_g) = max over Da, Db of S min(2 sqrt(p/pi), 1/|P - r_g|).
/// A (pair, point) is skipped if Bd_ab(r_g) * max(L_a R_b, L_b R_a) < threshold, with L_s / R_s the largest
/// |left[g][mu]| / |right[g][mu]| over the functions of shell s, i.e. every dropped term
/// |left[g][mu] right[g][nu] d(mu nu|w_g)| is below the threshold. Hence each skipped (pair, point) changes each of
/// its gradient components by less than 2 n_a n_b threshold (n_a, n_b: functions of the shells), the basis
/// gradient of an atom by at most twice that, and point_gradient[g] by less than 2 nbf^2 threshold in total (up
/// to the rounding of the bound, ~1e-16 relative). A whole block of 128 points is tested first with its bounding
/// sphere: skipped if the bound at the nearest distance times the block maxima of the factors is below the
/// threshold, kept whole (no per-point test) if the bound at the farthest distance times the block minima of the
/// per-point factors is not; a pair is dropped for all points if its bound at distance 0 times the maxima over all
/// points is below the threshold. A (pair, point) the rule would skip may thus be kept, never the reverse. The
/// plan overload uses the same rule (envelopes kept in the plan).
void contract_point_potential_gradient(const Basis& basis, std::span<const double> points,
                                       std::span<const double> left, std::span<const double> right,
                                       std::span<double> basis_gradient, std::span<double> point_gradient,
                                       const ExecOptions& opt = {});

/// ndens factor pairs in one call (issue #46): for s < ndens the gradient of sum_g left_s[g]^T A[g] right_s[g],
/// with the derivative integrals evaluated once per (shell pair, point block) and contracted with every pair.
/// left and right hold ndens [point][AO] matrices one after another (each npts * nbf), basis_gradient ndens
/// [atom][xyz] blocks (natom = basis_gradient.size() / (3 ndens)), point_gradient ndens [point][xyz] blocks
/// (ndens * 3 * npts). ndens = 0 requires empty factors and outputs. Screening: the rule above with lr the largest
/// over the factor pairs (a (pair, point) is skipped only if it would be skipped for every pair, the block tests
/// likewise), so each density keeps the per-element bounds above. ndens = 1 is bit-identical to the call above;
/// for ndens > 1 a density can gain (pair, point)s another density keeps (each such term below the threshold).
void contract_point_potential_gradient(const Basis& basis, std::span<const double> points, std::size_t ndens,
                                       std::span<const double> left, std::span<const double> right,
                                       std::span<double> basis_gradient, std::span<double> point_gradient,
                                       const ExecOptions& opt = {});

/// Potentials of one set of points kept between calls of contract_point_potential (ExecOptions::pp_store) while F changes:
/// the first call that stores keeps what it computes, up to max_bytes, the later ones compute only what is missing. The
/// pairs with the fewest functions come first; nothing is kept when less than a quarter would fit. 16-bit integers with
/// one scale per function pair and group of 8 points (error at most 1.6e-5 of the largest value in the group). Used with
/// single_below = infinity and a plan that holds the data of every pair; ignored otherwise (and in builds without the
/// single-precision kernel) or with workspace_bytes_max. A call with other points, another basis or another operator (omega,
/// full_part, omega_part) than the first one throws std::invalid_argument; one with a smaller screening threshold stores again. Not for concurrent calls.
class PointPotentialStore {
 public:
  explicit PointPotentialStore(std::size_t max_bytes);
  ~PointPotentialStore();
  PointPotentialStore(const PointPotentialStore&) = delete;
  PointPotentialStore& operator=(const PointPotentialStore&) = delete;
  std::size_t memory_bytes() const noexcept;
  /// Calls before this one only note the size of F, the next one stores: pairs complete for F up to 1.5 times the largest
  /// seen until then. A block that meets an F more than 5 times beyond that is stored again.
  void begin();
  struct Impl;
  std::unique_ptr<Impl> impl;
};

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
  std::shared_ptr<const Impl> impl_;  // shared with the PointPotentialGrids built from the plan
  friend const Impl& plan_impl(const PointPotentialPlan&);
  friend class PointPotentialGrid;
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
/// The ndens-density contract_point_potential with the plan's basis and pair data (same layout and results).
void contract_point_potential(const PointPotentialPlan& plan, std::size_t npts, const double* points,
                              std::size_t ndens, const double* F, double* G, const ExecOptions& opt = {});

/// Potentials of a FIXED point set kept for repeated contractions (W52 Q42): a COSX K build per SCF iteration
/// contracts the same grid batch with a new density every time, so the potentials of a (shell pair, point block)
/// never change. The grid evaluates the transposed potentials At[mu nu][point] of the (pair, block)s it selects once,
/// for every point of the block, and the overloads below take them from memory instead of evaluating the Boys
/// function, the Hermite integrals and their product with the pair data again; screening, schedule, contraction and
/// sums are those of contract_point_potential(plan, ...).
///
/// RESULTS. contract_point_potential(grid, F, G, opt) is BIT-IDENTICAL to
/// contract_point_potential(plan, grid.npts(), points, F, G, opt) (and the ndens overloads likewise) for every F,
/// screening threshold, thread count, hint and budget: an entry holds exactly the bits the call would evaluate (each
/// point's column of the Hermite integrals and of the product depends on that point only), and a kept (pair, block)
/// the grid does not hold is evaluated as without it. Hence the rules of the plan overloads hold unchanged
/// (thread-count independence, ndens = 1 equal to the single-density call, #46, NaN propagation).
///
/// SELECTION. The grid holds the (pair, block)s that contract_point_potential(plan, ..., factor_hint, opt) would
/// evaluate at one point or more (the screening of opt.screening with the hint's factor maxima; all points of such a
/// block are stored), restricted to the small-product path (K = nprim nherm <= 256, rows K <= 1024: every pair of
/// def2-SVP for H to Ne; larger products, evaluated by the BLAS whose bits may depend on the number of points, are
/// always evaluated per call). factor_hint is an npts x nbf matrix like F, e.g. the first SCF iteration's F
/// scaled up (x 10) to cover later factors that grow; nullptr takes factor 1 everywhere (covers calls whose
/// |F| <= 1; it builds a transient npts x nbf array of ones). A call whose factors keep a (pair, block) the grid does not hold evaluates it: only the time
/// changes. MEMORY: an entry holds n_a n_b x (block points rounded up to 8) doubles; at threshold 1e-12 most
/// (pair, point)s survive the screening, so a grid holds about 0.75 x npts x nbf^2 / 2 doubles (decane / def2-SVP,
/// nbf 250: 1.4 GB per 8192 points; audit/w52/Q42_COSX_RCACHE.md). budget_bytes caps the bytes of the entries (data
/// plus 16 bytes of index each; required: a grid without a cap grows as npts nbf^2); over the budget the entries are kept in order of decreasing evaluation cost per
/// byte (static estimate nprim_a nprim_b (24 + nherm (2 + n_a n_b)) / (n_a n_b): contracted pairs first), then pair
/// index, then block, while they fit (a prefix of that order; the rest is evaluated per call). memory_bytes() and the
/// selection depend on the inputs and the budget only, not on opt.nthreads. Construction costs about two calls (it
/// evaluates every point of a selected block).
///
/// opt of the construction: nthreads, screening (selection) and omega (the operator of the entries; every call must
/// use the same omega, else std::invalid_argument). The per-thread scratch of construction and calls is that of
/// contract_point_potential (Workload::PointPotential estimate, ExecOptions::workspace_bytes_max honoured).
/// The grid keeps a copy of the points and shares the plan's state (its pair data stay alive with the grid): the
/// plan may be destroyed or moved before the grid. Construction also holds 32 bytes per selected entry while it
/// runs. Immutable after construction (several threads may call with one grid). Move-only; a
/// moved-from grid is empty (npts() 0, the overloads throw std::invalid_argument). Gradient calls are not covered:
/// contract_point_potential_gradient uses integrals of one more order whose low orders round differently.
/// C ABI: bite_point_potential_grid_* (bite.h).
class PointPotentialGrid {
 public:
  PointPotentialGrid(const PointPotentialPlan& plan, std::size_t npts, const double* points,
                     std::size_t budget_bytes, const double* factor_hint = nullptr, const ExecOptions& opt = {});
  ~PointPotentialGrid();
  PointPotentialGrid(PointPotentialGrid&&) noexcept;
  PointPotentialGrid& operator=(PointPotentialGrid&&) noexcept;

  bool valid() const noexcept { return impl_ != nullptr; }
  explicit operator bool() const noexcept { return valid(); }
  /// Number of points and the grid's copy of them (3 npts); 0 / empty for a moved-from grid.
  std::size_t npts() const noexcept;
  std::span<const double> points() const noexcept;
  /// nbf of the plan's basis (the columns of F and G); 0 for a moved-from grid.
  std::size_t nbf() const noexcept;
  /// Bytes held: entries, their index, the point copy. 0 for a moved-from grid.
  std::size_t memory_bytes() const noexcept;
  /// (pair, block) entries held, and selected by the hint before the budget (num_entries() <= requested_entries()).
  std::size_t num_entries() const noexcept;
  std::size_t requested_entries() const noexcept;

  struct Impl;  ///< implementation detail (opaque)

 private:
  std::unique_ptr<const Impl> impl_;
  friend const Impl& grid_impl(const PointPotentialGrid&);
};

/// contract_point_potential on the grid's points with its plan and entries: F and G npts x nbf (G overwritten, must
/// not alias F). Bit-identical to contract_point_potential(plan, grid.npts(), points, F, G, opt).
void contract_point_potential(const PointPotentialGrid& grid, const double* F, double* G, const ExecOptions& opt = {});
/// ndens densities ([s][point][mu], as the ndens overload with a plan; bit-identical to it).
void contract_point_potential(const PointPotentialGrid& grid, std::size_t ndens, const double* F, double* G,
                              const ExecOptions& opt = {});

/// contract_point_potential_gradient with the plan's basis and pair data; the plan must have been built with
/// with_gradient = true (else std::invalid_argument). Same layout and results as the overload with a Basis.
void contract_point_potential_gradient(const PointPotentialPlan& plan, std::span<const double> points,
                                       std::span<const double> left, std::span<const double> right,
                                       std::span<double> basis_gradient, std::span<double> point_gradient,
                                       const ExecOptions& opt = {});
/// The ndens-factor-pair contract_point_potential_gradient with the plan's data (same layout and results).
void contract_point_potential_gradient(const PointPotentialPlan& plan, std::span<const double> points,
                                       std::size_t ndens, std::span<const double> left, std::span<const double> right,
                                       std::span<double> basis_gradient, std::span<double> point_gradient,
                                       const ExecOptions& opt = {});

}  // namespace bite
