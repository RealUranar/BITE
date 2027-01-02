// bite - density-contracted three-index drivers and density fitting (resolution of the identity).
//
// The three-index tensors (mu nu|P) / <mu nu P> are NEVER stored: every shell block is computed,
// contracted with the density matrix / fitting coefficients right away and dropped. Memory is O(nbf^2 +
// naux) per density, independent of the size of the tensor.
//
//   function                                  result                                      layout
//   contract_3c_density(orb, aux, m, D)       gamma[d][P] = sum_{mu nu} D[d][mu][nu] T[mu][nu][P]   ndens * naux
//   contract_3c_coefficients(orb, aux, m, c)  J[d][mu][nu] = sum_P c[d][P] T[mu][nu][P]             nvec * nbf^2
//   function_integrals(b)                     n[mu] = int chi_mu(r) d^3r                            nbf
//   DensityFitter::fit(orb, D)                c[d] = M^-1 gamma[d] (+ optional charge constraint)  ndens * naux
//   coulomb_matrix_ri(orb, aux, D)            J[d] = sum_P c_P (mu nu|P), c from the Coulomb fit    ndens * nbf^2
// with T = (mu nu|P) (FitMetric::Coulomb; operator selected by ExecOptions::omega exactly as for
// coulomb_3c) or T = <mu nu P> (FitMetric::Overlap), and M = (P|Q) (Coulomb, same omega) or <P|Q>
// (Overlap). Matrices are row-major, several densities / vectors are stored one after another.
//
// DENSITY MATRICES. gamma depends only on the symmetric part of D (T is symmetric in mu, nu), so a
// non-symmetric D is accepted and gives exactly the result of (D + D^T)/2; nothing is required of the
// caller. J is exactly symmetric (mirror elements bit-identical).
//
// SCREENING (ExecOptions::screening; Estimate mode is treated as Rigorous here). A block (shell pair ab,
// auxiliary shell P) is skipped if
//     B_abP < threshold                    (the rigorous bound of the dense drivers: Q_ab Q_P for the
//                                            Coulomb metric, the Gaussian-envelope bound for overlap)
//  or B_abP * w < threshold                 (density / coefficient weighted)
// with w = max |D_mu nu + D_nu mu| over the pair block (gamma; max |D_mu mu'| for diagonal pairs) and all
// densities, or w = max |c_P| over the auxiliary shell and all vectors (J). Each skipped block changes an
// element of gamma / J by at most nfunc(ab or P) * threshold * max(1, w). Default threshold 1e-14:
// measured deviation from the unscreened contraction relative to max|result| (tests/ref/
// test_contracted_3c.cpp: water, benzene, decane, Fe(CO)5, water dimer 10 A; SVP/TZVP + jkfit):
// Coulomb <= 3e-15, overlap <= 2.2e-14 (decane); at threshold 1e-12 / 1e-9 the absolute error is
// <= 5e-12 / 6e-9. Screening::off() is exact (every block computed).
//
// IMPLEMENTATION. Unique orbital shell pairs. Coulomb metric: J-engine, i.e. the density (or the
// coefficients) is folded into the Hermite expansion of the pair and contracted with the Hermite integrals;
// (ab|P) blocks are never formed. Overlap metric: batched <abP> blocks, contracted immediately.
//
// REPRODUCIBILITY. Work is split into chunks whose boundaries and summation order do not depend on the
// number of threads; partial results are folded in chunk order: results are BIT-IDENTICAL for every
// thread count.
//
// Bases combined in one call must have the same Angular (std::invalid_argument otherwise).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite {

/// Metric of a three-index contraction / density fit.
enum class FitMetric : std::uint8_t {
  Coulomb,  ///< (mu nu|P), (P|Q) with the operator of ExecOptions::omega
  Overlap   ///< <mu nu P>, <P|Q>
};

// ---- three-index contractions --------------------------------------------------------------------

/// gamma[d][P] = sum_{mu nu} D[d][mu][nu] T[mu][nu][P] for d < ndens. D: ndens * nbf_orb^2 doubles,
/// gamma: ndens * nbf_aux doubles (overwritten).
void contract_3c_density(const Basis& orb, const Basis& aux, FitMetric metric, std::size_t ndens, const double* D,
                         double* gamma, const ExecOptions& opt = {});
/// ndens = D.size() / nbf_orb^2 (must divide exactly).
std::vector<double> contract_3c_density(const Basis& orb, const Basis& aux, FitMetric metric,
                                        std::span<const double> D, const ExecOptions& opt = {});

/// J[d][mu][nu] = sum_P c[d][P] T[mu][nu][P] for d < nvec. c: nvec * nbf_aux, J: nvec * nbf_orb^2.
void contract_3c_coefficients(const Basis& orb, const Basis& aux, FitMetric metric, std::size_t nvec, const double* c,
                              double* J, const ExecOptions& opt = {});
/// nvec = c.size() / nbf_aux (must divide exactly).
std::vector<double> contract_3c_coefficients(const Basis& orb, const Basis& aux, FitMetric metric,
                                             std::span<const double> c, const ExecOptions& opt = {});

/// int chi_mu(r) d^3r for every basis function (analytic). Spherical bases: only l = 0 functions are
/// non-zero; cartesian bases: every component with even powers contributes. out: nbf doubles.
void function_integrals(const Basis& basis, double* out);
std::vector<double> function_integrals(const Basis& basis);

// ---- density fitting -----------------------------------------------------------------------------

struct FitOptions {
  FitMetric metric = FitMetric::Coulomb;
  ExecOptions exec{};  ///< threads, omega (Coulomb metric and three-index integrals), screening
  /// Exact charge conservation: minimise the fit functional subject to sum_P c_P int chi_P = Tr(D S)
  /// (Lagrange multiplier; the number of electrons of the density, S = orbital overlap).
  bool conserve_charge = false;
  enum class Solver : std::uint8_t {
    Auto,      ///< Cholesky; eigen-decomposition if Cholesky fails or condition > max_condition
    Cholesky,  ///< Cholesky only: std::runtime_error if the metric is not numerically positive definite
    Eigen      ///< always the eigen-decomposition (pseudo-inverse)
  };
  Solver solver = Solver::Auto;
  /// Pseudo-inverse cut: eigenvalues below lambda_max / max_condition are dropped (and Auto switches from
  /// Cholesky to the eigen-decomposition when the Cholesky 1-norm condition estimate exceeds it).
  double max_condition = 1e12;
};

/// How the metric was factorised.
struct FitInfo {
  enum class Method : std::uint8_t { Cholesky, EigenPseudoInverse };
  Method method = Method::Cholesky;
  double condition = 0.0;   ///< Cholesky: 1-norm condition estimate; Eigen: lambda_max / lambda_min (all eigenvalues)
  double lambda_min = 0.0;  ///< Eigen only: smallest / largest eigenvalue of M (0 for Cholesky)
  double lambda_max = 0.0;
  std::size_t ndropped = 0;  ///< eigenvectors dropped by the pseudo-inverse
  std::string note;          ///< why the eigen path was taken ("" for Cholesky)
};

/// Diagnostics of one fitted density (filled on request).
struct FitResult {
  double charge_target = 0.0;  ///< Tr(D S) (only computed with conserve_charge; else 0)
  double charge_fit = 0.0;     ///< sum_P c_P int chi_P
  double lagrange = 0.0;       ///< Lagrange multiplier of the charge constraint (0 without it)
  double projection = 0.0;     ///< c^T gamma
  double metric_norm = 0.0;    ///< c^T M c: Coulomb metric = (rho_fit|rho_fit), overlap metric = <rho_fit|rho_fit>
  double residual = 0.0;       ///< max|M c - gamma - lagrange n| / max(max|gamma|, 1e-300)
  /// Metric norm of the fit error, ||rho - rho_fit||_M^2 = exact - 2 projection + metric_norm, given the
  /// exact ||rho||_M^2 (Coulomb metric: (rho|rho) = Tr(D J[D]), e.g. from build_jk).
  double error_norm(double exact) const noexcept { return exact - 2.0 * projection + metric_norm; }
};

/// Factorised metric of an auxiliary basis, reusable for any number of densities and orbital bases.
/// Construction computes M (coulomb_2c or overlap of the auxiliary basis with fit options' exec) and
/// factorises it once using LAPACK or the built-in routines.
/// Thread-safe for concurrent const use.
///
/// Reproducibility: gamma is bit-identical for every thread count and the solves are done per vector
/// (independent of how many densities are fitted together). The Cholesky factorisation and the inverse
/// root X = L^-T run in fixed tiles (single-threaded BLAS per tile), so on the Cholesky path X and the
/// B tensor are bit-identical for every thread count and every metric_threads, and so is the condition
/// estimate (BITE's own blocked solves, also with MKL). The eigen path (LAPACK dsyevd) may still differ in
/// the last bits between MKL thread counts; setting metric_threads to 1 fixes it to one thread while
/// leaving the integrals and tensor transforms free to use exec.nthreads. Without BLAS the built-in
/// eigen-decomposition is bit-identical for every thread count.
/// Robustness: Cholesky failure or a condition estimate above max_condition switches (Solver::Auto) to
/// the eigen-decomposition pseudo-inverse; info() reports method, condition, dropped eigenvectors, reason.
class DensityFitter {
 public:
  explicit DensityFitter(const Basis& aux, const FitOptions& opt = {});
  /// Thread count for metric factorisation, inverse-root construction, and fit diagnostics.
  /// Zero follows opt.exec.nthreads. Negative values and values above max_nthreads (4096) are invalid
  /// (std::invalid_argument). BLAS backends without per-call thread control use their configured thread count.
  DensityFitter(const Basis& aux, const FitOptions& opt, int metric_threads);
  ~DensityFitter();
  DensityFitter(DensityFitter&&) noexcept;
  DensityFitter& operator=(DensityFitter&&) noexcept;
  DensityFitter(const DensityFitter&) = delete;
  DensityFitter& operator=(const DensityFitter&) = delete;

  const Basis& aux() const noexcept;
  std::size_t naux() const noexcept;
  const FitOptions& options() const noexcept;
  const FitInfo& info() const noexcept;
  /// The metric matrix M (naux x naux, row-major).
  std::span<const double> metric() const noexcept;
  /// int chi_P d^3r of the auxiliary functions.
  std::span<const double> aux_integrals() const noexcept;

  /// Fits ndens densities: gamma = contract_3c_density(orb, aux, metric, D), then solve(). c: ndens * naux.
  /// results: ndens entries or null.
  void fit(const Basis& orb, std::size_t ndens, const double* D, double* c, FitResult* results = nullptr) const;
  std::vector<double> fit(const Basis& orb, std::span<const double> D, std::vector<FitResult>* results = nullptr) const;

  /// c = M^-1 gamma for nvec right-hand sides (pseudo-inverse on the eigen path). With conserve_charge
  /// the constraint sum_P c_P n_P = charges[v] is imposed when `charges` is given (nvec values); without
  /// `charges` the plain solution is returned.
  void solve(std::size_t nvec, const double* gamma, double* c, const double* charges = nullptr,
             FitResult* results = nullptr) const;

  /// RI-J with this fit: J[d] = sum_P c[d]_P (mu nu|P) (always the COULOMB three-index integrals with
  /// exec.omega, whatever the metric), c = fit(orb, D). J: ndens * nbf^2.
  void coulomb_matrix(const Basis& orb, std::size_t ndens, const double* D, double* J) const;

  // ---- RI-JK building block: the three-index tensor with the metric folded in -----------------------
  //   B[row][Q] = sum_P (mu nu|P) X[P][Q],   X X^T = M^-1   =>   (mu nu|la si) ~= sum_Q B[mu nu][Q] B[la si][Q]
  // (Coulomb metric and Coulomb three-index integrals, BOTH with the operator of exec.omega, so omega != 0
  // gives the range-separated integrals; std::invalid_argument for FitMetric::Overlap). The Q dimension is
  // always naux. X = L^-T on the Cholesky path. On the eigen path (ill-conditioned metric, see
  // FitOptions::solver and max_condition) X = V diag(l^-1/2) with the columns of dropped eigenvalues ZERO:
  // B then has info().ndropped zero columns (naux - info().ndropped carry the tensor) and B B^T uses the
  // pseudo-inverse. The three-index integrals are screened as coulomb_3c_packed / coulomb_3c_pairs
  // (exec.screening). Thread count: integrals and transformation are bit-identical for every thread count
  // given X. On the Cholesky path X is too (see the class comment); on the eigen path X comes from LAPACK
  // dsyevd, which may differ in the last bits between thread counts and may then be a different basis of
  // the kept space (metric_threads = 1 holds it fixed).
  // B B^T is unaffected to rounding times the condition number. Note that the long-range metric
  // (omega > 0) is ill-conditioned by nature: expect the eigen path and dropped columns there.
  // Cost: the integrals plus nrow * naux^2 multiply-adds; memory: the output and naux^2 doubles for X.

  /// X[P][Q], naux x naux row-major (computed on first use, then kept).
  std::span<const double> inverse_root() const;
  /// In place T[row][P] -> sum_P T[row][P] X[P][Q] for nrow rows of length naux (any row meaning). Rows that
  /// are all zeros (screened orbital pairs) are skipped and stay exact zeros.
  void apply_inverse_root(std::size_t nrow, double* T) const;
  /// Full tensor over function pairs mu >= nu: out[packed_pair_index(mu, nu)][Q] with
  /// packed_pair_index(mu, nu) = mu (mu + 1) / 2 + nu (bite/drivers.hpp);
  /// nbf (nbf + 1) / 2 * naux doubles.
  /// b_tensor_packed and b_tensor_pairs without Q bounds compute the integrals, then call
  /// apply_inverse_root (zero rows skipped).
  void b_tensor_packed(const Basis& orb, double* out) const;
  std::vector<double> b_tensor_packed(const Basis& orb) const;
  /// Blocked form for memory-limited use: B for a list of shell pairs in the layout of coulomb_3c_pairs
  /// (per listed pair (i, j), j <= i, one block [mu in i][nu in j][Q]; blocks in list order;
  /// pair_blocks_size(orb, aux(), pairs) doubles). Call it for one batch of shell pairs after another.
  void b_tensor_pairs(const Basis& orb, std::span<const ShellPair> pairs, double* out) const;
  /// Q slice [q0, q1) of b_tensor_pairs (q0 <= q1 <= naux, else std::invalid_argument): the layout is
  /// [mu in i][nu in j][Q - q0], pair_blocks_size(orb, aux(), pairs) / naux * (q1 - q0) doubles, equal to the
  /// columns q0..q1 of an explicit [0, naux) call bit for bit given the same inverse root. Each thread
  /// computes and transforms batches of consecutive shell pairs. On large MKL Cholesky problems only
  /// transform tiles intersecting the slice are computed. Every slice still builds the full integral rows.
  void b_tensor_pairs(const Basis& orb, std::span<const ShellPair> pairs, std::size_t q0, std::size_t q1,
                      double* out) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// One-shot fit: DensityFitter(aux, opt).fit(orb, D).
std::vector<double> fit_density(const Basis& orb, const Basis& aux, std::span<const double> D,
                                const FitOptions& opt = {}, std::vector<FitResult>* results = nullptr);

/// RI-J (Coulomb-metric fit, Cholesky / Auto solver): J[d] = sum_P c_P (mu nu|P), c = (P|Q)^-1 gamma[d].
/// D: ndens * nbf^2, J: ndens * nbf^2.
void coulomb_matrix_ri(const Basis& orb, const Basis& aux, std::size_t ndens, const double* D, double* J,
                       const ExecOptions& opt = {});
std::vector<double> coulomb_matrix_ri(const Basis& orb, const Basis& aux, std::span<const double> D,
                                      const ExecOptions& opt = {});

/// 1/2 (d|d) of d(r) = sum_mn D_mn chi_m chi_n - sum_P c_P chi_P (aux, c null: of the orbital density alone), without any
/// matrix. D: nbf x nbf, symmetrised. With the coefficients of a Coulomb fit it is what the fitted energy lacks:
/// 1/2 (rho|rho) = c^T gamma - 1/2 c^T M c + coulomb_energy(orb, D, &aux, c). d has hardly any multipoles then, and with
/// erfc(0.3 r)/r instead of 1/r the result is the same to 1e-3 of itself at a cost linear in the size.
/// opt.screening.threshold: pairs of primitive charges (a primitive pair with its density, an auxiliary primitive) whose
/// contribution to the energy is below it are left out, for erfc by an estimate of the decay with the distance.
/// Only one of aux and c: std::invalid_argument.
double coulomb_energy(const Basis& orb, const double* D, const Basis* aux, const double* c, const ExecOptions& opt = {});

// ---- RI-J/K nuclear gradient at fixed densities ------------------------------------------------------
// out[3 A + x] = sum_t cj[t] d/dR_{A,x} Tr(D_t J[D_t]) + ck[t] d/dR_{A,x} Tr(D_t K[D_t])
// with J, K from the RI integrals (mn|ls) ~= sum_PQ (mn|P) [M^-1]_PQ (Q|ls), M = (P|Q), auxiliary basis fit.aux()
// and the fitter's (pseudo-)inverse; the RI analogue of coulomb_4c_gradient (bite/derivatives.hpp) with
// Da = Db = D. Total derivative w.r.t. atom A: orbital AND auxiliary functions on A (Shell::atom; every shell of
// both bases needs 0 <= atom < natom). D: nterm x nbf x nbf row-major, symmetrised first; cj, ck: nterm entries
// or nullptr (all zero). out ([natom][3]) is overwritten. Examples: RHF: one term cj = 1/2, ck = -ax/4; UHF:
// Dtot with cj = 1/2, Dalpha and Dbeta with ck = -ax/2; a range-separated exchange part is a second call with a
// fitter of that omega.
// Operator: opt.omega as for every Coulomb class (0: 1/r; > 0: erf(w r)/r; < 0: erfc(|w| r)/r), for (mn|P),
// (P|Q) and their derivatives; it must equal fit.options().exec.omega, which fixed the metric.
// std::invalid_argument: metric not FitMetric::Coulomb, conserve_charge set, opt.omega != the fitter's omega,
// orb / aux Angular differ, a shell atom outside [0, natom), l > 9 of a differentiated shell, null pointers.
// Eigen path of the fitter (info().ndropped > 0; expected for omega > 0): the result is the derivative with the
// kept eigen-space held fixed, not the exact derivative of the pseudo-inverse energy.
// J part: coulomb_3c_gradient and coulomb_2c_gradient with c = fit.fit(D_t) (identical to calling them). K part:
// D_t = C diag(s) C^T by eigen-decomposition (|lambda| > 1e-12 max|lambda| kept, rank r_t), half-transformed
// three-index integrals, Z = (ij|.) M^-1, then one three-index derivative pass with the weight
// Gamma_mnP = sum ck s_i s_j C_mi C_nj Z_ij,P formed per shell pair and one two-index pass with
// G = sum ck s_i s_j Z_ij Z_ij^T. Memory: R nbf naux + 2 max r_t^2 naux + naux^2 doubles (R = sum of r_t).
// Screening (opt.screening) as coulomb_3c_gradient for the three-index pass; the two-index pass is exact.
// A NaN or inf in D_t of a term with ck[t] != 0 gives an all-NaN result without an error (no eigen-decomposition).
void ri_jk_gradient(const Basis& orb, const DensityFitter& fit, std::size_t nterm, const double* D, const double* cj,
                    const double* ck, int natom, double* out, const ExecOptions& opt = {});
/// nterm = D.size() / nbf^2; cj, ck empty (all zero) or nterm entries; natom = 1 + max atom index of both bases.
std::vector<double> ri_jk_gradient(const Basis& orb, const DensityFitter& fit, std::span<const double> D,
                                   std::span<const double> cj, std::span<const double> ck,
                                   const ExecOptions& opt = {});

}  // namespace bite
