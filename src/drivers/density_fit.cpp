// Density fitting (bite/density_fitting.hpp): metric factorisation, fit, charge constraint, RI-J; and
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
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "drivers/contracted_detail.hpp"
#include "drivers/linalg.hpp"
#include "bite/density_fitting.hpp"
#include "bite/drivers.hpp"
#include "integrals/kernels.hpp"

namespace bite {
namespace {

using std::size_t;

int to_int(size_t n, const char* what) {
  if (n > static_cast<size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument(std::string("bite: ") + what + " too large for the linear-algebra layer");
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
        // Y = L^-1 (LAPACK dtrtri with MKL, else forward substitution), X = Y^T
        std::vector<double> Y = L;
        if (la::invert_lower(static_cast<int>(n), Y.data(), opt.exec.nthreads) != 0)
          throw std::runtime_error("bite::DensityFitter: singular Cholesky factor");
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
    if (!(opt.max_condition > 1.0)) throw std::invalid_argument("bite::DensityFitter: max_condition must be > 1");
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
          throw std::runtime_error("bite::DensityFitter: " + os.str() + " (use Solver::Auto or Solver::Eigen)");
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
        throw std::runtime_error("bite::DensityFitter: eigen-decomposition of the metric did not converge");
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
            "bite::DensityFitter: charge conservation needs auxiliary functions with a non-zero integral (s functions)");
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
    throw std::invalid_argument("bite::DensityFitter::fit: D.size() is not a multiple of nbf^2");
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
  // shortcut: column tile of the triangular product fixed at 256 (measured on one CPU, MKL), upgrade to a per-machine choice if the quiet run says so
  constexpr int kTile = 256;
  // Rows that are exact zeros (screened orbital pairs) stay zeros (0 X = 0) and are skipped: blocks are bs
  // NONZERO rows, gathered into a contiguous buffer where they are not consecutive. The blocks depend only on
  // which rows are zero, so the result is the same for every thread count.
  std::vector<std::uint8_t> nz(nrow);
  drv::parallel_for((nrow + 1023) / 1024, im.opt.exec.nthreads, [&](size_t b, drv::ThreadState&) {
    for (size_t r = b * 1024, re = std::min(nrow, r + 1024); r < re; ++r)
      nz[r] = std::any_of(T + r * n, T + (r + 1) * n, [](double v) { return v != 0.0; });
  });
  std::vector<size_t> rows;
  rows.reserve(nrow);
  for (size_t r = 0; r < nrow; ++r)
    if (nz[r]) rows.push_back(r);
  const size_t nnz = rows.size();
  drv::parallel_for((nnz + bs - 1) / bs, im.opt.exec.nthreads, [&](size_t b, drv::ThreadState& st) {
    const size_t k0 = b * bs, nr = std::min(bs, nnz - k0);
    const int nri = static_cast<int>(nr);
    const bool run = rows[k0 + nr - 1] - rows[k0] == nr - 1;  // consecutive rows: in place
    if (tri && run) {
      la::trmm_right_upper_tiled(nri, ni, X.data(), T + rows[k0] * n, kTile, 1);
      return;
    }
    st.tmp.resize(nr * n);
    for (size_t k = 0; k < nr; ++k) std::copy(T + rows[k0 + k] * n, T + (rows[k0 + k] + 1) * n, st.tmp.data() + k * n);
    if (tri) {
      la::trmm_right_upper_tiled(nri, ni, X.data(), st.tmp.data(), kTile, 1);
      for (size_t k = 0; k < nr; ++k) std::copy(st.tmp.data() + k * n, st.tmp.data() + (k + 1) * n, T + rows[k0 + k] * n);
      return;
    }
    if (run) {
      la::gemm(false, false, nri, ni, ni, 1.0, st.tmp.data(), ni, X.data(), ni, 0.0, T + rows[k0] * n, ni, 1);
      return;
    }
    std::vector<double> R(nr * n);
    la::gemm(false, false, nri, ni, ni, 1.0, st.tmp.data(), ni, X.data(), ni, 0.0, R.data(), ni, 1);
    for (size_t k = 0; k < nr; ++k) std::copy(R.data() + k * n, R.data() + (k + 1) * n, T + rows[k0 + k] * n);
  });
}

namespace {
void require_coulomb(const FitOptions& o) {
  if (o.metric != FitMetric::Coulomb)
    throw std::invalid_argument("bite::DensityFitter::b_tensor: needs FitMetric::Coulomb");
}

// shortcut: batched path is not faster than two passes (docs/optimization-backlog.md, entries 4 and 6), revisit with a batched 3c entry point
// ---- batched integrals + transformation ------------------------------------------------------------
constexpr size_t kBatchDoubles = size_t{1} << 17;  // integrals per batch (1 MiB): batch (+ result) stay in the L2 cache

struct Plan {
  std::vector<size_t> pb;    // batch b = pairs [pb[b], pb[b+1])
  std::vector<size_t> rowb;  // first row (function pair) of batch b; rowb.back() = total rows
};

Plan plan_batches(const Basis& orb, std::span<const ShellPair> pairs, size_t n) {
  Plan pl;
  pl.pb.push_back(0);
  pl.rowb.push_back(0);
  size_t rows = 0, acc = 0, first = 0;
  for (size_t p = 0; p < pairs.size(); ++p) {
    const size_t r = static_cast<size_t>(orb.shell(pairs[p].i).nfunc) * static_cast<size_t>(orb.shell(pairs[p].j).nfunc);
    rows += r;
    acc += r * n;
    if (acc >= kBatchDoubles) {
      pl.pb.push_back(p + 1);
      pl.rowb.push_back(rows);
      acc = 0;
      first = p + 1;
    }
  }
  if (first < pairs.size()) {
    pl.pb.push_back(pairs.size());
    pl.rowb.push_back(rows);
  }
  return pl;
}

struct Bufs {
  std::vector<double> T, R;
};

/// f(batch, bufs) for every batch, dynamic schedule in batch order (a started batch never waits for a later
/// one). `failed` is set when one throws (waiting batches must look at it); the first exception is rethrown.
template <class F>
void run_batches(size_t nb, int nthreads, std::atomic<bool>& failed, F&& f) {
  if (nb == 0) return;
  const int nt = static_cast<int>(std::min<size_t>(static_cast<size_t>(drv::resolve_threads(nthreads)), nb));
  std::atomic<size_t> next{0};
  std::exception_ptr err;
  std::mutex mx;
  auto work = [&]() {
    try {
      Bufs bufs;
      while (!failed.load(std::memory_order_relaxed)) {
        const size_t t = next.fetch_add(1, std::memory_order_relaxed);
        if (t >= nb) break;
        f(t, bufs);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lk(mx);
      if (!err) err = std::current_exception();
      failed.store(true);
    }
  };
#if BITE_HAVE_OPENMP
  if (nt > 1) {
#pragma omp parallel num_threads(nt)
    work();
  } else {
    work();
  }
#else
  (void)nt;
  work();
#endif
  if (err) std::rethrow_exception(err);
}

/// Integrals of batch b (single-threaded: the threads are the batches), transformed while in cache. Returns
/// rows (function pairs of the batch) x naux of B, row stride naux. The whole row is always transformed (a column
/// Q needs all P), so a Q slice is the same numbers as the full tensor, bit for bit.
const double* batch_transform(const DensityFitter& df, const Basis& orb, std::span<const ShellPair> pairs, const Plan& pl,
                              size_t b, Bufs& bufs) {
  const size_t n = df.naux();
  const size_t nr = pl.rowb[b + 1] - pl.rowb[b];
  ExecOptions ex = df.options().exec;
  ex.nthreads = 1;
  bufs.T.resize(nr * n);
  coulomb_3c_pairs(orb, df.aux(), pairs.subspan(pl.pb[b], pl.pb[b + 1] - pl.pb[b]), bufs.T.data(), ex);
  const double* X = df.inverse_root().data();
  if (df.info().method == FitInfo::Method::Cholesky) {  // X upper triangular: in place, half the work
    la::trmm_right_upper(static_cast<int>(nr), static_cast<int>(n), X, bufs.T.data(), 1);
    return bufs.T.data();
  }
  bufs.R.resize(nr * n);
  la::gemm(false, false, static_cast<int>(nr), static_cast<int>(n), static_cast<int>(n), 1.0, bufs.T.data(),
           static_cast<int>(n), X, static_cast<int>(n), 0.0, bufs.R.data(), static_cast<int>(n), 1);
  return bufs.R.data();
}
}  // namespace

void DensityFitter::b_tensor_packed(const Basis& orb, double* out) const {
  require_coulomb(impl_->opt);
  const size_t n = impl_->n, nb = orb.nbf();
  drv::ctr::require_ptr(out, nb * (nb + 1) / 2 * n, "output");
  if (n == 0 || nb == 0) return;
  coulomb_3c_packed(orb, impl_->aux, out, impl_->opt.exec);
  apply_inverse_root(nb * (nb + 1) / 2, out);
}

std::vector<double> DensityFitter::b_tensor_packed(const Basis& orb) const {
  std::vector<double> B(orb.nbf() * (orb.nbf() + 1) / 2 * impl_->n);
  b_tensor_packed(orb, B.data());
  return B;
}

void DensityFitter::b_tensor_pairs(const Basis& orb, std::span<const ShellPair> pairs, double* out) const {
  require_coulomb(impl_->opt);
  const size_t n = impl_->n;
  const size_t len = pair_blocks_size(orb, impl_->aux, pairs);  // also validates the list
  if (n == 0 || len == 0) return;
  drv::ctr::require_ptr(out, len, "output");
  coulomb_3c_pairs(orb, impl_->aux, pairs, out, impl_->opt.exec);
  apply_inverse_root(len / n, out);
}

// ---- old path (before the zero rows were skipped), kept for the same-binary A/B in bench/scf_cases_btensor.hpp --
// shortcut: duplicate of the transformation before 2026-11-29, delete after the quiet night run repeated the A/B
namespace drv {
void b_tensor_packed_v0(const DensityFitter& df, const Basis& orb, double* out);
void b_tensor_pairs_v0(const DensityFitter& df, const Basis& orb, std::span<const ShellPair> pairs, double* out);
void b_tensor_packed_v1(const DensityFitter& df, const Basis& orb, double* out);
void b_tensor_pairs_v1(const DensityFitter& df, const Basis& orb, std::span<const ShellPair> pairs, double* out);

namespace {
void apply_inverse_root_v0(const DensityFitter& df, size_t nrow, double* T) {
  const size_t n = df.naux();
  const std::span<const double> X = df.inverse_root();
  const int ni = static_cast<int>(n);
  const bool tri = df.info().method == FitInfo::Method::Cholesky;
  constexpr size_t bs = 64;
  parallel_for((nrow + bs - 1) / bs, df.options().exec.nthreads, [&](size_t b, ThreadState& st) {
    const size_t r0 = b * bs, nr = std::min(bs, nrow - r0);
    if (tri) {
      la::trmm_right_upper(static_cast<int>(nr), ni, X.data(), T + r0 * n, 1);
      return;
    }
    st.tmp.assign(T + r0 * n, T + (r0 + nr) * n);
    la::gemm(false, false, static_cast<int>(nr), ni, ni, 1.0, st.tmp.data(), ni, X.data(), ni, 0.0, T + r0 * n, ni, 1);
  });
}

// v1: zero rows skipped, 64-row dtrmm blocks (the code before the tiled product)
void apply_inverse_root_v1(const DensityFitter& df, size_t nrow, double* T) {
  const size_t n = df.naux();
  if (n == 0 || nrow == 0) return;
  ctr::require_ptr(T, nrow * n, "tensor");
  const std::span<const double> X = df.inverse_root();
  const int ni = static_cast<int>(n);
  // fixed blocks of rows, one single-threaded product each: the result does not depend on the thread count.
  // Cholesky path: X is upper triangular, so a triangular product in place (half the work, no copy).
  const bool tri = df.info().method == FitInfo::Method::Cholesky;
  constexpr size_t bs = 64;
  // Rows that are exact zeros (screened orbital pairs) stay zeros (0 X = 0) and are skipped: blocks are bs
  // NONZERO rows, gathered into a contiguous buffer where they are not consecutive. The blocks depend only on
  // which rows are zero, so the result is the same for every thread count.
  std::vector<std::uint8_t> nz(nrow);
  parallel_for((nrow + 1023) / 1024, df.options().exec.nthreads, [&](size_t b, ThreadState&) {
    for (size_t r = b * 1024, re = std::min(nrow, r + 1024); r < re; ++r)
      nz[r] = std::any_of(T + r * n, T + (r + 1) * n, [](double v) { return v != 0.0; });
  });
  std::vector<size_t> rows;
  rows.reserve(nrow);
  for (size_t r = 0; r < nrow; ++r)
    if (nz[r]) rows.push_back(r);
  const size_t nnz = rows.size();
  parallel_for((nnz + bs - 1) / bs, df.options().exec.nthreads, [&](size_t b, ThreadState& st) {
    const size_t k0 = b * bs, nr = std::min(bs, nnz - k0);
    const int nri = static_cast<int>(nr);
    const bool run = rows[k0 + nr - 1] - rows[k0] == nr - 1;  // consecutive rows: in place
    if (tri && run) {
      la::trmm_right_upper(nri, ni, X.data(), T + rows[k0] * n, 1);
      return;
    }
    st.tmp.resize(nr * n);
    for (size_t k = 0; k < nr; ++k) std::copy(T + rows[k0 + k] * n, T + (rows[k0 + k] + 1) * n, st.tmp.data() + k * n);
    if (tri) {
      la::trmm_right_upper(nri, ni, X.data(), st.tmp.data(), 1);
      for (size_t k = 0; k < nr; ++k) std::copy(st.tmp.data() + k * n, st.tmp.data() + (k + 1) * n, T + rows[k0 + k] * n);
      return;
    }
    if (run) {
      la::gemm(false, false, nri, ni, ni, 1.0, st.tmp.data(), ni, X.data(), ni, 0.0, T + rows[k0] * n, ni, 1);
      return;
    }
    std::vector<double> R(nr * n);
    la::gemm(false, false, nri, ni, ni, 1.0, st.tmp.data(), ni, X.data(), ni, 0.0, R.data(), ni, 1);
    for (size_t k = 0; k < nr; ++k) std::copy(R.data() + k * n, R.data() + (k + 1) * n, T + rows[k0 + k] * n);
  });
}
}  // namespace

void b_tensor_packed_v0(const DensityFitter& df, const Basis& orb, double* out) {
  const size_t nb = orb.nbf();
  if (df.naux() == 0 || nb == 0) return;
  coulomb_3c_packed(orb, df.aux(), out, df.options().exec);
  apply_inverse_root_v0(df, nb * (nb + 1) / 2, out);
}

void b_tensor_pairs_v0(const DensityFitter& df, const Basis& orb, std::span<const ShellPair> pairs, double* out) {
  const size_t len = pair_blocks_size(orb, df.aux(), pairs);
  if (df.naux() == 0 || len == 0) return;
  coulomb_3c_pairs(orb, df.aux(), pairs, out, df.options().exec);
  apply_inverse_root_v0(df, len / df.naux(), out);
}
void b_tensor_packed_v1(const DensityFitter& df, const Basis& orb, double* out) {
  const size_t nb = orb.nbf();
  if (df.naux() == 0 || nb == 0) return;
  coulomb_3c_packed(orb, df.aux(), out, df.options().exec);
  apply_inverse_root_v1(df, nb * (nb + 1) / 2, out);
}

void b_tensor_pairs_v1(const DensityFitter& df, const Basis& orb, std::span<const ShellPair> pairs, double* out) {
  const size_t len = pair_blocks_size(orb, df.aux(), pairs);
  if (df.naux() == 0 || len == 0) return;
  coulomb_3c_pairs(orb, df.aux(), pairs, out, df.options().exec);
  apply_inverse_root_v1(df, len / df.naux(), out);
}
}  // namespace drv

void DensityFitter::b_tensor_pairs(const Basis& orb, std::span<const ShellPair> pairs, std::size_t q0, std::size_t q1,
                                   double* out) const {
  require_coulomb(impl_->opt);
  const size_t n = impl_->n;
  if (q0 > q1 || q1 > n) throw std::invalid_argument("bite::DensityFitter::b_tensor_pairs: needs q0 <= q1 <= naux");
  const size_t len = pair_blocks_size(orb, impl_->aux, pairs);  // also validates the list
  if (n == 0 || len == 0 || q0 == q1) return;
  drv::ctr::require_ptr(out, len / n * (q1 - q0), "output");
  const Plan pl = plan_batches(orb, pairs, n);
  std::atomic<bool> failed{false};
  run_batches(pl.pb.size() - 1, impl_->opt.exec.nthreads, failed, [&](size_t b, Bufs& bufs) {
    const double* R = batch_transform(*this, orb, pairs, pl, b, bufs);
    const size_t nq = q1 - q0, nr = pl.rowb[b + 1] - pl.rowb[b];
    for (size_t r = 0; r < nr; ++r) {
      const double* src = R + r * n + q0;
      std::copy(src, src + nq, out + (pl.rowb[b] + r) * nq);
    }
  });
}

// shortcut: about 6 times slower than b_tensor_pairs + one large gemm in the consumer (docs/optimization-backlog.md, entry 15), fix or delete before anyone uses it
void DensityFitter::half_transform_pairs(const Basis& orb, std::span<const ShellPair> pairs, std::size_t nvec,
                                         const double* C, double* Z) const {
  require_coulomb(impl_->opt);
  const size_t n = impl_->n, nb = orb.nbf();
  const size_t len = pair_blocks_size(orb, impl_->aux, pairs);
  drv::ctr::require_ptr(C, nb * nvec, "C");
  drv::ctr::require_ptr(Z, nb * nvec * n, "Z");
  if (n == 0 || len == 0 || nvec == 0) return;
  const Plan pl = plan_batches(orb, pairs, n);
  const size_t nbatch = pl.pb.size() - 1;
  // Z rows of a shell are updated by the batches touching it in batch order (a ticket per shell), so the
  // sums do not depend on the thread count; batches on disjoint shells update concurrently.
  const size_t ns = orb.nshell();
  std::vector<std::vector<std::uint32_t>> order(ns), touch(nbatch);
  for (size_t b = 0; b < nbatch; ++b) {
    for (size_t p = pl.pb[b]; p < pl.pb[b + 1]; ++p)
      for (const size_t s : {static_cast<size_t>(pairs[p].i), static_cast<size_t>(pairs[p].j)})
        if (std::find(touch[b].begin(), touch[b].end(), s) == touch[b].end()) touch[b].push_back(static_cast<std::uint32_t>(s));
    for (const std::uint32_t s : touch[b]) order[s].push_back(static_cast<std::uint32_t>(b));
  }
  const std::unique_ptr<std::atomic<size_t>[]> cursor(new std::atomic<size_t>[ns]);
  for (size_t s = 0; s < ns; ++s) cursor[s].store(0);
  std::atomic<bool> failed{false};
  run_batches(nbatch, impl_->opt.exec.nthreads, failed, [&](size_t b, Bufs& bufs) {
    const double* R = batch_transform(*this, orb, pairs, pl, b, bufs);
    const size_t ldr = n;
    for (const std::uint32_t s : touch[b])
      while (order[s][cursor[s].load(std::memory_order_acquire)] != b) {
        if (failed.load(std::memory_order_relaxed)) return;
        std::this_thread::yield();
      }
    const int nv = static_cast<int>(nvec), ni = static_cast<int>(n), li = static_cast<int>(ldr);
    size_t row = 0;
    for (size_t p = pl.pb[b]; p < pl.pb[b + 1]; ++p) {
      const ShellView a = orb.shell(pairs[p].i), c = orb.shell(pairs[p].j);
      const size_t da = static_cast<size_t>(a.nfunc), dc = static_cast<size_t>(c.nfunc);
      const double* Rb = R + row * ldr;
      // Z[mu in a][i][Q] += sum_{nu in c} C[nu][i] B[mu nu][Q]
      for (size_t x = 0; x < da; ++x)
        la::gemm(true, false, nv, ni, static_cast<int>(dc), 1.0, C + c.offset * nvec, nv, Rb + x * dc * ldr, li, 1.0,
                 Z + (a.offset + x) * nvec * n, ni, 1);
      // the transposed triangle: Z[nu in c][i][Q] += sum_{mu in a} C[mu][i] B[mu nu][Q]
      if (pairs[p].i != pairs[p].j)
        for (size_t y = 0; y < dc; ++y)
          la::gemm(true, false, nv, ni, static_cast<int>(da), 1.0, C + a.offset * nvec, nv, Rb + y * ldr,
                   static_cast<int>(dc * ldr), 1.0, Z + (c.offset + y) * nvec * n, ni, 1);
      row += da * dc;
    }
    for (const std::uint32_t s : touch[b]) cursor[s].fetch_add(1, std::memory_order_release);
  });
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
    throw std::invalid_argument("bite::coulomb_matrix_ri: D.size() is not a multiple of nbf^2");
  const size_t nd = n2 == 0 ? 0 : D.size() / n2;
  std::vector<double> J(nd * n2);
  coulomb_matrix_ri(orb, aux, nd, D.data(), J.data(), opt);
  return J;
}

}  // namespace bite
