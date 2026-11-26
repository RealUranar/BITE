// Density fitting (gtoint/density_fitting.hpp): metric factorisation, fit, charge constraint, RI-J; and
// the analytic function integrals int chi d^3r.
//
// Metric factorisation (once per DensityFitter):
//   Auto      Cholesky M = L L^T; accepted if it succeeds and the 1-norm condition estimate (Hager/Higham,
//             a few extra solves) is <= max_condition; otherwise the eigen-decomposition M = V diag(l) V^T
//             with the pseudo-inverse M+ = V diag(1/l_k [l_k > l_max / max_condition]) V^T.
//   Cholesky  Cholesky only; std::runtime_error naming the failing column if M is not positive definite.
//   Eigen     always the pseudo-inverse.
// Charge constraint (Lagrange): minimise ||rho - rho_fit||_M subject to n^T c = N:
//   c = M+ (gamma + lambda n),  lambda = (N - n^T M+ gamma) / (n^T M+ n).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "drivers/contracted_detail.hpp"
#include "drivers/linalg.hpp"
#include "gtoint/density_fitting.hpp"
#include "gtoint/drivers.hpp"
#include "integrals/kernels.hpp"

namespace gtoint {
namespace {

using std::size_t;

int to_int(size_t n, const char* what) {
  if (n > static_cast<size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument(std::string("gtoint: ") + what + " too large for the linear-algebra layer");
  return static_cast<int>(n);
}

/// int x^i exp(-a x^2) dx over the real line
double gauss_moment_1d(int i, double a) {
  if (i % 2) return 0.0;
  double df = 1.0;  // (i-1)!!
  for (int k = i - 1; k > 1; k -= 2) df *= k;
  return df / std::pow(2.0 * a, 0.5 * i) * std::sqrt(std::acos(-1.0) / a);
}

}  // namespace

// =================================================================================================
// function integrals
// =================================================================================================

void function_integrals(const Basis& basis, double* out) {
  drv::ctr::require_ptr(out, basis.nbf(), "output");
  kernel::Workspace ws;
  std::vector<double> cart, sph;
  for (size_t s = 0; s < basis.nshell(); ++s) {
    const ShellView v = basis.shell(s);
    const int nc = ncart(v.l);
    cart.assign(static_cast<size_t>(v.ncontr) * static_cast<size_t>(nc), 0.0);
    for (int c = 0; c < nc; ++c) {
      int i, j, k;
      cart_powers(v.l, c, i, j, k);
      if ((i | j | k) & 1) continue;
      for (int p = 0; p < v.nprim; ++p) {
        const double a = v.exps[p];
        const double val = gauss_moment_1d(i, a) * gauss_moment_1d(j, a) * gauss_moment_1d(k, a);
        for (int kc = 0; kc < v.ncontr; ++kc)
          cart[static_cast<size_t>(kc) * static_cast<size_t>(nc) + static_cast<size_t>(c)] +=
              v.coefs[static_cast<size_t>(kc) * static_cast<size_t>(v.nprim) + static_cast<size_t>(p)] * val;
      }
    }
    double* o = out + v.offset;
    if (basis.angular() == Angular::Spherical && v.l > 0) {
      std::fill(o, o + v.nfunc, 0.0);  // r^l Y_lm integrates to exactly zero (no round-off residue)
    } else if (basis.angular() == Angular::Cartesian) {
      std::copy(cart.begin(), cart.end(), o);
    } else {
      sph.assign(static_cast<size_t>(v.nfunc), 0.0);
      const int l[1] = {v.l}, ncontr[1] = {v.ncontr};
      kernel::cart_to_sph(1, l, ncontr, cart.data(), sph.data(), ws);
      std::copy(sph.begin(), sph.end(), o);
    }
  }
}

std::vector<double> function_integrals(const Basis& basis) {
  std::vector<double> r(basis.nbf());
  function_integrals(basis, r.data());
  return r;
}

// =================================================================================================
// DensityFitter
// =================================================================================================

struct DensityFitter::Impl {
  Basis aux;
  FitOptions opt;
  FitInfo info;
  size_t n = 0;
  std::vector<double> M;     // metric
  std::vector<double> L;     // Cholesky factor (method Cholesky)
  std::vector<double> V;     // eigenvectors as columns (method Eigen)
  std::vector<double> winv;  // 1/lambda for kept eigenvalues, 0 for dropped ones
  std::vector<double> nP;    // int chi_P
  std::vector<double> Mn;    // M+ n (charge constraint)
  double nMn = 0.0;          // n^T M+ n
  mutable std::once_flag root_once;
  mutable std::vector<double> X;  // inverse square root, built on first use (root())

  /// X[P][Q] with M+ = X X^T. Cholesky: X = L^-T (upper triangular); eigen path: X[P][k] = V[P][k] / sqrt(l_k),
  /// zero columns for dropped eigenvalues.
  const std::vector<double>& root() const {
    std::call_once(root_once, [&] {
      X.assign(n * n, 0.0);
      if (info.method == FitInfo::Method::Cholesky) {
        // Y = L^-1 row by row (forward substitution on contiguous rows): Y_i = (e_i - sum_{k<i} L_ik Y_k) / L_ii
        std::vector<double> Y(n * n, 0.0);
        for (size_t i = 0; i < n; ++i) {
          double* yi = Y.data() + i * n;
          yi[i] = 1.0;
          for (size_t k = 0; k < i; ++k) {
            const double lik = L[i * n + k];
            const double* yk = Y.data() + k * n;
            for (size_t j = 0; j <= k; ++j) yi[j] -= lik * yk[j];
          }
          const double inv = 1.0 / L[i * n + i];
          for (size_t j = 0; j <= i; ++j) yi[j] *= inv;
        }
        for (size_t P = 0; P < n; ++P)
          for (size_t Q = P; Q < n; ++Q) X[P * n + Q] = Y[Q * n + P];
      } else {
        for (size_t k = 0; k < n; ++k) {
          const double f = std::sqrt(winv[k]);
          if (f != 0.0)
            for (size_t P = 0; P < n; ++P) X[P * n + k] = V[P * n + k] * f;
        }
      }
    });
    return X;
  }

  Impl(const Basis& a, const FitOptions& o) : aux(a), opt(o), n(a.nbf()) {
    if (!(opt.max_condition > 1.0)) throw std::invalid_argument("gtoint::DensityFitter: max_condition must be > 1");
    const int ni = to_int(n, "auxiliary basis");
    const int nt = opt.exec.nthreads;
    M.resize(n * n);
    nP = function_integrals(aux);
    if (n == 0) return;
    if (opt.metric == FitMetric::Coulomb)
      coulomb_2c(aux, M.data(), opt.exec);
    else
      overlap(aux, M.data(), opt.exec);
    bool done = false;
    if (opt.solver != FitOptions::Solver::Eigen) {
      L = M;
      const int fail = la::cholesky(ni, L.data(), nt);
      if (fail == 0) {
        info.method = FitInfo::Method::Cholesky;
        info.condition = la::cholesky_condition(ni, L.data(), la::norm1(ni, M.data()), nt);
        if (opt.solver == FitOptions::Solver::Cholesky || info.condition <= opt.max_condition) {
          done = true;
        } else {
          std::ostringstream os;
          os << "Cholesky condition estimate " << info.condition << " > max_condition " << opt.max_condition;
          info.note = os.str();
        }
      } else {
        std::ostringstream os;
        os << "metric not positive definite: Cholesky failed at column " << fail << " of " << n;
        if (opt.solver == FitOptions::Solver::Cholesky)
          throw std::runtime_error("gtoint::DensityFitter: " + os.str() + " (use Solver::Auto or Solver::Eigen)");
        info.note = os.str();
      }
      if (!done) L.clear();
    } else {
      info.note = "Solver::Eigen requested";
    }
    if (!done) {
      V = M;
      std::vector<double> w(n);
      if (la::eigh(ni, V.data(), w.data(), nt) != 0)
        throw std::runtime_error("gtoint::DensityFitter: eigen-decomposition of the metric did not converge");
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
    if (opt.conserve_charge) {
      Mn = nP;
      apply_inverse(1, Mn.data());
      for (size_t P = 0; P < n; ++P) nMn += nP[P] * Mn[P];
      if (!(nMn > 0.0))
        throw std::invalid_argument(
            "gtoint::DensityFitter: charge conservation needs auxiliary functions with a non-zero integral (s functions)");
    }
  }

  /// x <- M+ x for nvec vectors of length n
  void apply_inverse(size_t nvec, double* x) const {
    if (n == 0 || nvec == 0) return;
    const int ni = static_cast<int>(n), nv = to_int(nvec, "number of vectors");
    const int nt = opt.exec.nthreads;
    if (info.method == FitInfo::Method::Cholesky) {
      // per-vector triangular solves (O(n^2) each, negligible next to the integrals): the result of one
      // vector does not depend on how many are solved together (a blocked multi-RHS solve would)
      for (size_t v = 0; v < nvec; ++v) {
        la::trsv_lower(ni, L.data(), false, x + v * n);
        la::trsv_lower(ni, L.data(), true, x + v * n);
      }
      (void)nv;
    } else {
      // per vector, plain C++ (deterministic, independent of the batch size): x <- V diag(winv) V^T x
      std::vector<double> y(n);
      for (size_t v = 0; v < nvec; ++v) {
        la::fallback::gemv(true, ni, ni, 1.0, V.data(), ni, x + v * n, 0.0, y.data());
        for (size_t k = 0; k < n; ++k) y[k] *= winv[k];
        la::fallback::gemv(false, ni, ni, 1.0, V.data(), ni, y.data(), 0.0, x + v * n);
      }
      (void)nt;
    }
  }

  void solve(size_t nvec, const double* gamma, double* c, const double* charges, FitResult* res) const {
    drv::ctr::require_ptr(gamma, nvec * n, "gamma");
    drv::ctr::require_ptr(c, nvec * n, "coefficient");
    std::copy(gamma, gamma + nvec * n, c);
    apply_inverse(nvec, c);
    const bool constrain = opt.conserve_charge && charges != nullptr;
    std::vector<double> lam(nvec, 0.0);
    if (constrain)
      for (size_t v = 0; v < nvec; ++v) {
        double nc = 0.0;
        for (size_t P = 0; P < n; ++P) nc += nP[P] * c[v * n + P];
        lam[v] = (charges[v] - nc) / nMn;
        for (size_t P = 0; P < n; ++P) c[v * n + P] += lam[v] * Mn[P];
      }
    if (!res) return;
    std::vector<double> Mc(n);
    const int ni = static_cast<int>(n);
    for (size_t v = 0; v < nvec; ++v) {
      FitResult& r = res[v];
      r = FitResult{};
      const double* cv = c + v * n;
      const double* gv = gamma + v * n;
      if (n) la::gemv(false, ni, ni, 1.0, M.data(), ni, cv, 0.0, Mc.data(), opt.exec.nthreads);
      double gmax = 0.0, rmax = 0.0;
      for (size_t P = 0; P < n; ++P) {
        r.projection += cv[P] * gv[P];
        r.metric_norm += cv[P] * Mc[P];
        r.charge_fit += nP[P] * cv[P];
        gmax = std::max(gmax, std::fabs(gv[P]));
        rmax = std::max(rmax, std::fabs(Mc[P] - gv[P] - lam[v] * nP[P]));
      }
      r.residual = rmax / std::max(gmax, 1e-300);
      r.lagrange = lam[v];
      r.charge_target = constrain ? charges[v] : 0.0;
    }
  }
};

DensityFitter::DensityFitter(const Basis& aux, const FitOptions& opt) : impl_(std::make_unique<Impl>(aux, opt)) {}
DensityFitter::~DensityFitter() = default;
DensityFitter::DensityFitter(DensityFitter&&) noexcept = default;
DensityFitter& DensityFitter::operator=(DensityFitter&&) noexcept = default;

const Basis& DensityFitter::aux() const noexcept { return impl_->aux; }
std::size_t DensityFitter::naux() const noexcept { return impl_->n; }
const FitOptions& DensityFitter::options() const noexcept { return impl_->opt; }
const FitInfo& DensityFitter::info() const noexcept { return impl_->info; }
std::span<const double> DensityFitter::metric() const noexcept { return impl_->M; }
std::span<const double> DensityFitter::aux_integrals() const noexcept { return impl_->nP; }

void DensityFitter::solve(std::size_t nvec, const double* gamma, double* c, const double* charges,
                          FitResult* results) const {
  impl_->solve(nvec, gamma, c, charges, results);
}

void DensityFitter::fit(const Basis& orb, std::size_t ndens, const double* D, double* c, FitResult* results) const {
  const Impl& im = *impl_;
  const size_t nb = orb.nbf();
  drv::ctr::require_ptr(D, ndens * nb * nb, "density");
  drv::ctr::require_ptr(c, ndens * im.n, "coefficient");
  std::vector<double> gamma(ndens * im.n);
  contract_3c_density(orb, im.aux, im.opt.metric, ndens, D, gamma.data(), im.opt.exec);
  std::vector<double> charges;
  if (im.opt.conserve_charge) {
    const std::vector<double> S = overlap(orb, im.opt.exec);
    charges.assign(ndens, 0.0);
    for (size_t d = 0; d < ndens; ++d) {
      double s = 0.0;
      for (size_t i = 0; i < nb * nb; ++i) s += D[d * nb * nb + i] * S[i];
      charges[d] = s;
    }
  }
  im.solve(ndens, gamma.data(), c, charges.empty() ? nullptr : charges.data(), results);
}

std::vector<double> DensityFitter::fit(const Basis& orb, std::span<const double> D,
                                       std::vector<FitResult>* results) const {
  const size_t n2 = orb.nbf() * orb.nbf();
  if (n2 == 0 ? !D.empty() : D.size() % n2 != 0)
    throw std::invalid_argument("gtoint::DensityFitter::fit: D.size() is not a multiple of nbf^2");
  const size_t nd = n2 == 0 ? 0 : D.size() / n2;
  std::vector<double> c(nd * impl_->n);
  if (results) results->assign(nd, FitResult{});
  fit(orb, nd, D.data(), c.data(), results ? results->data() : nullptr);
  return c;
}

void DensityFitter::coulomb_matrix(const Basis& orb, std::size_t ndens, const double* D, double* J) const {
  const size_t nb = orb.nbf();
  drv::ctr::require_ptr(J, ndens * nb * nb, "J");
  std::vector<double> c(ndens * impl_->n);
  fit(orb, ndens, D, c.data());
  contract_3c_coefficients(orb, impl_->aux, FitMetric::Coulomb, ndens, c.data(), J, impl_->opt.exec);
}

std::span<const double> DensityFitter::inverse_root() const { return impl_->root(); }

void DensityFitter::apply_inverse_root(std::size_t nrow, double* T) const {
  const Impl& im = *impl_;
  const size_t n = im.n;
  if (n == 0 || nrow == 0) return;
  drv::ctr::require_ptr(T, nrow * n, "tensor");
  const std::vector<double>& X = im.root();
  const int ni = static_cast<int>(n);
  // fixed blocks of rows, one single-threaded product each: the result does not depend on the thread count.
  // Cholesky path: X is upper triangular, so a triangular product in place (half the work, no copy).
  const bool tri = im.info.method == FitInfo::Method::Cholesky;
  constexpr size_t bs = 64;
  drv::parallel_for((nrow + bs - 1) / bs, im.opt.exec.nthreads, [&](size_t b, drv::ThreadState& st) {
    const size_t r0 = b * bs, nr = std::min(bs, nrow - r0);
    if (tri) {
      la::trmm_right_upper(static_cast<int>(nr), ni, X.data(), T + r0 * n, 1);
      return;
    }
    st.tmp.assign(T + r0 * n, T + (r0 + nr) * n);
    la::gemm(false, false, static_cast<int>(nr), ni, ni, 1.0, st.tmp.data(), ni, X.data(), ni, 0.0, T + r0 * n, ni, 1);
  });
}

namespace {
void require_coulomb(const FitOptions& o) {
  if (o.metric != FitMetric::Coulomb)
    throw std::invalid_argument("gtoint::DensityFitter::b_tensor: needs FitMetric::Coulomb");
}
}  // namespace

void DensityFitter::b_tensor_packed(const Basis& orb, double* out) const {
  require_coulomb(impl_->opt);
  coulomb_3c_packed(orb, impl_->aux, out, impl_->opt.exec);
  apply_inverse_root(orb.nbf() * (orb.nbf() + 1) / 2, out);
}

std::vector<double> DensityFitter::b_tensor_packed(const Basis& orb) const {
  std::vector<double> B(orb.nbf() * (orb.nbf() + 1) / 2 * impl_->n);
  b_tensor_packed(orb, B.data());
  return B;
}

void DensityFitter::b_tensor_pairs(const Basis& orb, std::span<const ShellPair> pairs, double* out) const {
  require_coulomb(impl_->opt);
  const size_t len = pair_blocks_size(orb, impl_->aux, pairs);
  coulomb_3c_pairs(orb, impl_->aux, pairs, out, impl_->opt.exec);
  if (impl_->n) apply_inverse_root(len / impl_->n, out);
}

std::vector<double> fit_density(const Basis& orb, const Basis& aux, std::span<const double> D, const FitOptions& opt,
                                std::vector<FitResult>* results) {
  return DensityFitter(aux, opt).fit(orb, D, results);
}

void coulomb_matrix_ri(const Basis& orb, const Basis& aux, std::size_t ndens, const double* D, double* J,
                       const ExecOptions& opt) {
  FitOptions fo;
  fo.exec = opt;
  DensityFitter(aux, fo).coulomb_matrix(orb, ndens, D, J);
}

std::vector<double> coulomb_matrix_ri(const Basis& orb, const Basis& aux, std::span<const double> D,
                                      const ExecOptions& opt) {
  const size_t n2 = orb.nbf() * orb.nbf();
  if (n2 == 0 ? !D.empty() : D.size() % n2 != 0)
    throw std::invalid_argument("gtoint::coulomb_matrix_ri: D.size() is not a multiple of nbf^2");
  const size_t nd = n2 == 0 ? 0 : D.size() / n2;
  std::vector<double> J(nd * n2);
  coulomb_matrix_ri(orb, aux, nd, D.data(), J.data(), opt);
  return J;
}

}  // namespace gtoint
