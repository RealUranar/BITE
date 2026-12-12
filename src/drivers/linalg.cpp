// Dense linear algebra for the density-contracted drivers: MKL wrappers + plain C++ fallback
// (see drivers/linalg.hpp).
#include "drivers/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bite/config.hpp"
#include "drivers/parallel.hpp"

#if BITE_HAVE_MKL
#include <mkl_cblas.h>
#include <mkl_lapacke.h>
#include <mkl_service.h>
#elif BITE_HAVE_OPENBLAS
#include <cblas.h>
#include <lapacke.h>
static_assert(sizeof(blasint) == sizeof(int) && sizeof(lapack_int) == sizeof(int),
              "BITE needs LP64 OpenBLAS and LAPACKE");
#elif BITE_HAVE_ACCELERATE
#include <Accelerate/Accelerate.h>
#include <Availability.h>
#endif

namespace bite::la {
namespace {

using std::size_t;

#if BITE_HAVE_ACCELERATE
#if defined(ACCELERATE_NEW_LAPACK) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 130300
using AccelerateInt = __LAPACK_int;
#else
using AccelerateInt = __CLPK_integer;
#endif
static_assert(sizeof(AccelerateInt) == sizeof(int), "BITE needs LP64 Accelerate");
#endif

void require_size(int n) {
  if (n < 0) throw std::invalid_argument("bite::la: negative matrix dimension");
}

inline size_t at(int i, int j, int ld) { return static_cast<size_t>(i) * static_cast<size_t>(ld) + static_cast<size_t>(j); }

/// dot product with four independent accumulators (vectorisable without reassociation flags)
inline double dot(const double* x, const double* y, int n) {
  double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  int k = 0;
  for (; k + 4 <= n; k += 4) {
    s0 += x[k] * y[k];
    s1 += x[k + 1] * y[k + 1];
    s2 += x[k + 2] * y[k + 2];
    s3 += x[k + 3] * y[k + 3];
  }
  for (; k < n; ++k) s0 += x[k] * y[k];
  return (s0 + s1) + (s2 + s3);
}

#if BITE_HAVE_MKL
/// MKL threads for the current thread during one call (thread-local setting, restored afterwards).
struct BlasThreads {
  int old = -1;
  explicit BlasThreads(int nt) {
    if (nt > 0) old = mkl_set_num_threads_local(nt);
  }
  ~BlasThreads() {
    if (old >= 0) mkl_set_num_threads_local(old);
  }
  BlasThreads(const BlasThreads&) = delete;
  BlasThreads& operator=(const BlasThreads&) = delete;
};
#elif BITE_HAVE_ACCELERATE && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
class BlasThreads {
 public:
  explicit BlasThreads(int nt) noexcept {
    if (nt == 1) {
      if (__builtin_available(macOS 15.0, *)) {
        old_ = BLASGetThreading();
        changed_ = old_ != BLAS_THREADING_SINGLE_THREADED && BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) == 0;
      }
    }
  }
  ~BlasThreads() {
    if (__builtin_available(macOS 15.0, *)) {
      if (changed_) BLASSetThreading(old_);
    }
  }
  BlasThreads(const BlasThreads&) = delete;
  BlasThreads& operator=(const BlasThreads&) = delete;

 private:
  BLAS_THREADING old_{};
  bool changed_ = false;
};
#elif BITE_HAVE_ACCELERATE || BITE_HAVE_OPENBLAS
// Use the caller's BLAS configuration where no per-thread setting is available.
struct BlasThreads {
  explicit BlasThreads(int) noexcept {}
};
#endif

double pythag(double a, double b) {
  const double x = std::fabs(a), y = std::fabs(b);
  if (x > y) return x * std::sqrt(1.0 + (y / x) * (y / x));
  return y == 0.0 ? 0.0 : y * std::sqrt(1.0 + (x / y) * (x / y));
}

/// Hager / Higham 1-norm estimate of ||A^-1||_1 for a symmetric A given a solver solve(x) (in place).
template <class Solve>
double inverse_norm1_estimate(int n, Solve&& solve) {
  if (n == 0) return 0.0;
  const size_t un = static_cast<size_t>(n);
  std::vector<double> x(un, 1.0 / n), y(un), z(un);
  double est = 0.0;
  int jlast = -1;
  for (int it = 0; it < 5; ++it) {
    y = x;
    solve(y.data());
    double ny = 0.0;
    for (double v : y) ny += std::fabs(v);
    if (it > 0 && ny <= est) break;
    est = ny;
    for (size_t i = 0; i < un; ++i) z[i] = y[i] >= 0.0 ? 1.0 : -1.0;
    solve(z.data());  // A symmetric: A^-T = A^-1
    int j = 0;
    double zmax = -1.0, ztx = 0.0;
    for (size_t i = 0; i < un; ++i) {
      ztx += z[i] * x[i];
      if (std::fabs(z[i]) > zmax) {
        zmax = std::fabs(z[i]);
        j = static_cast<int>(i);
      }
    }
    if (zmax <= ztx || j == jlast) break;
    std::fill(x.begin(), x.end(), 0.0);
    x[static_cast<size_t>(j)] = 1.0;
    jlast = j;
  }
  // Higham's extra vector guards against the estimator's known failure cases
  for (size_t i = 0; i < un; ++i)
    x[i] = ((i % 2) ? -1.0 : 1.0) * (1.0 + (n > 1 ? static_cast<double>(i) / (n - 1) : 0.0));
  solve(x.data());
  double nx = 0.0;
  for (double v : x) nx += std::fabs(v);
  return std::max(est, 2.0 * nx / (3.0 * n));
}

}  // namespace

// =================================================================================================
// fallback (plain C++)
// =================================================================================================
namespace fallback {

int cholesky(int n, double* A) {
  require_size(n);
  for (int i = 0; i < n; ++i) {
    double* Li = A + at(i, 0, n);
    for (int j = 0; j <= i; ++j) {
      const double* Lj = A + at(j, 0, n);
      const double s = Li[j] - dot(Li, Lj, j);
      if (i == j) {
        if (!(s > 0.0) || !std::isfinite(s)) return i + 1;
        Li[i] = std::sqrt(s);
      } else {
        Li[j] = s / Lj[j];
      }
    }
  }
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) A[at(i, j, n)] = 0.0;
  return 0;
}

void cholesky_solve(int n, int nrhs, const double* L, double* B) {
  require_size(n);
  require_size(nrhs);
  for (int r = 0; r < nrhs; ++r) {
    double* b = B + static_cast<size_t>(r) * static_cast<size_t>(n);
    trsv_lower(n, L, false, b);
    trsv_lower(n, L, true, b);
  }
}

void gemm(bool transA, bool transB, int m, int n, int k, double alpha, const double* A, int lda, const double* B,
          int ldb, double beta, double* C, int ldc) {
  require_size(m);
  require_size(n);
  require_size(k);
  for (int i = 0; i < m; ++i) {
    double* c = C + at(i, 0, ldc);
    if (beta == 0.0)
      std::fill(c, c + n, 0.0);
    else if (beta != 1.0)
      for (int j = 0; j < n; ++j) c[j] *= beta;
  }
  if (alpha == 0.0 || k == 0) return;
  // op(B) as a contiguous k x n row-major block
  std::vector<double> bt;
  const double* Bk = B;
  int ldbk = ldb;
  if (transB) {
    bt.resize(static_cast<size_t>(k) * static_cast<size_t>(n));
    for (int p = 0; p < k; ++p)
      for (int j = 0; j < n; ++j) bt[at(p, j, n)] = B[at(j, p, ldb)];
    Bk = bt.data();
    ldbk = n;
  }
  constexpr int kb = 256;  // k blocking keeps a slab of op(B) in cache
  for (int p0 = 0; p0 < k; p0 += kb) {
    const int p1 = std::min(k, p0 + kb);
    for (int i = 0; i < m; ++i) {
      double* c = C + at(i, 0, ldc);
      for (int p = p0; p < p1; ++p) {
        const double a = alpha * (transA ? A[at(p, i, lda)] : A[at(i, p, lda)]);
        if (a == 0.0) continue;
        const double* b = Bk + at(p, 0, ldbk);
        for (int j = 0; j < n; ++j) c[j] += a * b[j];
      }
    }
  }
}

void gemv(bool trans, int m, int n, double alpha, const double* A, int lda, const double* x, double beta, double* y) {
  require_size(m);
  require_size(n);
  if (!trans) {
    for (int i = 0; i < m; ++i) {
      const double s = alpha * dot(A + at(i, 0, lda), x, n);
      y[i] = beta == 0.0 ? s : beta * y[i] + s;
    }
  } else {
    for (int j = 0; j < n; ++j) y[j] = beta == 0.0 ? 0.0 : beta * y[j];
    for (int i = 0; i < m; ++i) {
      const double a = alpha * x[i];
      if (a == 0.0) continue;
      const double* r = A + at(i, 0, lda);
      for (int j = 0; j < n; ++j) y[j] += a * r[j];
    }
  }
}

int eigh(int n, double* A, double* w) {
  require_size(n);
  if (n == 0) return 0;
  const size_t un = static_cast<size_t>(n);
  auto z = [&](int i, int j) -> double& { return A[at(i, j, n)]; };
  std::vector<double> d(un), e(un);
  // ---- Householder reduction to tridiagonal form, accumulating the transformation in A ----
  for (int i = n - 1; i > 0; --i) {
    const int l = i - 1;
    double h = 0.0, scale = 0.0;
    if (l > 0) {
      for (int k = 0; k < i; ++k) scale += std::fabs(z(i, k));
      if (scale == 0.0) {
        e[static_cast<size_t>(i)] = z(i, l);
      } else {
        for (int k = 0; k < i; ++k) {
          z(i, k) /= scale;
          h += z(i, k) * z(i, k);
        }
        double f = z(i, l);
        double g = f >= 0.0 ? -std::sqrt(h) : std::sqrt(h);
        e[static_cast<size_t>(i)] = scale * g;
        h -= f * g;
        z(i, l) = f - g;
        f = 0.0;
        for (int j = 0; j < i; ++j) {
          z(j, i) = z(i, j) / h;
          g = 0.0;
          for (int k = 0; k <= j; ++k) g += z(j, k) * z(i, k);
          for (int k = j + 1; k < i; ++k) g += z(k, j) * z(i, k);
          e[static_cast<size_t>(j)] = g / h;
          f += e[static_cast<size_t>(j)] * z(i, j);
        }
        const double hh = f / (h + h);
        for (int j = 0; j < i; ++j) {
          f = z(i, j);
          g = e[static_cast<size_t>(j)] - hh * f;
          e[static_cast<size_t>(j)] = g;
          for (int k = 0; k <= j; ++k) z(j, k) -= (f * e[static_cast<size_t>(k)] + g * z(i, k));
        }
      }
    } else {
      e[static_cast<size_t>(i)] = z(i, l);
    }
    d[static_cast<size_t>(i)] = h;
  }
  d[0] = 0.0;
  e[0] = 0.0;
  for (int i = 0; i < n; ++i) {
    if (d[static_cast<size_t>(i)] != 0.0) {
      for (int j = 0; j < i; ++j) {
        double g = 0.0;
        for (int k = 0; k < i; ++k) g += z(i, k) * z(k, j);
        for (int k = 0; k < i; ++k) z(k, j) -= g * z(k, i);
      }
    }
    d[static_cast<size_t>(i)] = z(i, i);
    z(i, i) = 1.0;
    for (int j = 0; j < i; ++j) z(j, i) = z(i, j) = 0.0;
  }
  // ---- implicit QL iteration on the tridiagonal matrix ----
  for (int i = 1; i < n; ++i) e[static_cast<size_t>(i - 1)] = e[static_cast<size_t>(i)];
  e[un - 1] = 0.0;
  const double eps = std::numeric_limits<double>::epsilon();
  for (int l = 0; l < n; ++l) {
    int iter = 0;
    int m;
    do {
      for (m = l; m < n - 1; ++m) {
        const double dd = std::fabs(d[static_cast<size_t>(m)]) + std::fabs(d[static_cast<size_t>(m + 1)]);
        if (std::fabs(e[static_cast<size_t>(m)]) <= eps * dd) break;
      }
      if (m != l) {
        if (iter++ == 60) return l + 1;
        double g = (d[static_cast<size_t>(l + 1)] - d[static_cast<size_t>(l)]) / (2.0 * e[static_cast<size_t>(l)]);
        double r = pythag(g, 1.0);
        g = d[static_cast<size_t>(m)] - d[static_cast<size_t>(l)] + e[static_cast<size_t>(l)] / (g + (g >= 0.0 ? std::fabs(r) : -std::fabs(r)));
        double s = 1.0, c = 1.0, p = 0.0;
        int i;
        for (i = m - 1; i >= l; --i) {
          double f = s * e[static_cast<size_t>(i)];
          const double b = c * e[static_cast<size_t>(i)];
          r = pythag(f, g);
          e[static_cast<size_t>(i + 1)] = r;
          if (r == 0.0) {
            d[static_cast<size_t>(i + 1)] -= p;
            e[static_cast<size_t>(m)] = 0.0;
            break;
          }
          s = f / r;
          c = g / r;
          g = d[static_cast<size_t>(i + 1)] - p;
          r = (d[static_cast<size_t>(i)] - g) * s + 2.0 * c * b;
          p = s * r;
          d[static_cast<size_t>(i + 1)] = g + p;
          g = c * r - b;
          for (int k = 0; k < n; ++k) {
            f = z(k, i + 1);
            z(k, i + 1) = s * z(k, i) + c * f;
            z(k, i) = c * z(k, i) - s * f;
          }
        }
        if (r == 0.0 && i >= l) continue;
        d[static_cast<size_t>(l)] -= p;
        e[static_cast<size_t>(l)] = g;
        e[static_cast<size_t>(m)] = 0.0;
      }
    } while (m != l);
  }
  // ---- ascending order ----
  std::vector<int> order(un);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return d[static_cast<size_t>(a)] < d[static_cast<size_t>(b)]; });
  std::vector<double> v(un * un);
  for (int k = 0; k < n; ++k) {
    w[k] = d[static_cast<size_t>(order[static_cast<size_t>(k)])];
    for (int i = 0; i < n; ++i) v[at(i, k, n)] = z(i, order[static_cast<size_t>(k)]);
  }
  std::copy(v.begin(), v.end(), A);
  return 0;
}

double cholesky_condition(int n, const double* L, double anorm1) {
  require_size(n);
  return anorm1 * inverse_norm1_estimate(n, [&](double* x) { cholesky_solve(n, 1, L, x); });
}

int invert_lower(int n, double* A) {
  require_size(n);
  // rows by forward substitution, Y_i = (e_i - sum_{k<i} L_ik Y_k) / L_ii; rows k < i already hold Y_k
  std::vector<double> y(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const double d = A[at(i, i, n)];
    if (d == 0.0 || !std::isfinite(d)) return i + 1;
    std::fill(y.begin(), y.begin() + i + 1, 0.0);
    y[static_cast<size_t>(i)] = 1.0;
    for (int k = 0; k < i; ++k) {
      const double lik = A[at(i, k, n)];
      const double* yk = A + at(k, 0, n);
      for (int j = 0; j <= k; ++j) y[static_cast<size_t>(j)] -= lik * yk[j];
    }
    const double inv = 1.0 / d;
    for (int j = 0; j <= i; ++j) A[at(i, j, n)] = y[static_cast<size_t>(j)] * inv;
  }
  return 0;
}

void trmm_right_upper(int m, int n, const double* U, double* B) {
  require_size(m);
  require_size(n);
  // row by row: out[Q] = sum_{P <= Q} b[P] U[P][Q], as axpys along the rows of U (contiguous)
  std::vector<double> tmp(static_cast<size_t>(n));
  for (int i = 0; i < m; ++i) {
    double* b = B + at(i, 0, n);
    std::copy(b, b + n, tmp.begin());
    std::fill(b, b + n, 0.0);
    for (int p = 0; p < n; ++p) {
      const double a = tmp[static_cast<size_t>(p)];
      const double* u = U + at(p, 0, n);
      for (int q = p; q < n; ++q) b[q] += a * u[q];
    }
  }
}

}  // namespace fallback

// =================================================================================================
// dispatching front end
// =================================================================================================

bool have_mkl() noexcept { return BITE_HAVE_MKL != 0; }

void release_buffers() noexcept {
#if BITE_HAVE_MKL
  mkl_free_buffers();
#endif
}

void trsv_lower(int n, const double* L, bool trans, double* b) {
  require_size(n);
  if (!trans) {
    for (int i = 0; i < n; ++i) b[i] = (b[i] - dot(L + at(i, 0, n), b, i)) / L[at(i, i, n)];
  } else {
    for (int i = n - 1; i >= 0; --i) {
      const double xi = b[i] / L[at(i, i, n)];
      b[i] = xi;
      const double* r = L + at(i, 0, n);
      for (int k = 0; k < i; ++k) b[k] -= r[k] * xi;
    }
  }
}

double norm1(int n, const double* A) {
  require_size(n);
  std::vector<double> col(static_cast<size_t>(n), 0.0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) col[static_cast<size_t>(j)] += std::fabs(A[at(i, j, n)]);
  double m = 0.0;
  for (double c : col) m = std::max(m, c);
  return m;
}

#if BITE_HAVE_MKL || BITE_HAVE_OPENBLAS || BITE_HAVE_ACCELERATE

int cholesky(int n, double* A, int nthreads) {
  require_size(n);
  if (n == 0) return 0;
  // a NaN / Inf input must not reach LAPACK as "positive definite"
  for (int i = 0; i < n; ++i)
    if (!std::isfinite(A[at(i, i, n)])) return i + 1;
  BlasThreads g(nthreads);
#if BITE_HAVE_ACCELERATE
  char upper = 'U';
  AccelerateInt dim = n, info = 0;
  dpotrf_(&upper, &dim, A, &dim, &info);
#else
  const lapack_int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'L', n, A, n);
#endif
  if (info < 0) throw std::invalid_argument("bite::la::cholesky: invalid argument to dpotrf");
  if (info > 0) return static_cast<int>(info);
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(A[at(i, i, n)])) return i + 1;
    for (int j = i + 1; j < n; ++j) A[at(i, j, n)] = 0.0;
  }
  return 0;
}

void cholesky_solve(int n, int nrhs, const double* L, double* B, int nthreads) {
  require_size(n);
  require_size(nrhs);
  if (n == 0 || nrhs == 0) return;
  BlasThreads g(nthreads);
  // row-major lower L == column-major upper U = L^T; B = column-major n x nrhs
#if BITE_HAVE_ACCELERATE
  char upper = 'U';
  AccelerateInt dim = n, rhs = nrhs, info = 0;
  // The legacy Accelerate interface takes a mutable pointer for the read-only factor.
  dpotrs_(&upper, &dim, &rhs, const_cast<double*>(L), &dim, B, &dim, &info);
#else
  const lapack_int info = LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', n, nrhs, L, n, B, n);
#endif
  if (info != 0) throw std::invalid_argument("bite::la::cholesky_solve: dpotrs failed");
}

void gemm(bool transA, bool transB, int m, int n, int k, double alpha, const double* A, int lda, const double* B,
          int ldb, double beta, double* C, int ldc, int nthreads) {
  require_size(m);
  require_size(n);
  require_size(k);
  if (m == 0 || n == 0) return;
  if (k == 0 || alpha == 0.0) {
    fallback::gemm(transA, transB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    return;
  }
  BlasThreads g(nthreads);
  cblas_dgemm(CblasRowMajor, transA ? CblasTrans : CblasNoTrans, transB ? CblasTrans : CblasNoTrans, m, n, k, alpha, A,
              lda, B, ldb, beta, C, ldc);
}

int invert_lower(int n, double* A, int nthreads) {
  require_size(n);
  if (n == 0) return 0;
  BlasThreads g(nthreads);
#if BITE_HAVE_ACCELERATE
  char upper = 'U', nonunit = 'N';
  AccelerateInt dim = n, info = 0;
  dtrtri_(&upper, &nonunit, &dim, A, &dim, &info);
  return static_cast<int>(info);
#else
  return static_cast<int>(LAPACKE_dtrtri(LAPACK_ROW_MAJOR, 'L', 'N', n, A, n));
#endif
}

void trmm_right_upper(int m, int n, const double* U, double* B, int nthreads) {
  require_size(m);
  require_size(n);
  if (m == 0 || n == 0) return;
  BlasThreads g(nthreads);
  cblas_dtrmm(CblasRowMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, m, n, 1.0, U, n, B, n);
}

void trmm_right_upper_tiled(int m, int n, const double* U, double* B, int tile, int nthreads) {
  trmm_right_upper_tiled_range(m, n, U, B, tile, 0, n, nthreads);
}

void trmm_right_upper_tiled_range(int m, int n, const double* U, double* B, int tile, int q0, int q1,
                                 int nthreads) {
  require_size(m);
  require_size(n);
  if (q0 < 0 || q0 > q1 || q1 > n) throw std::invalid_argument("bite::la: invalid triangular product column range");
  if (m == 0 || q0 == q1) return;
  if (tile <= 0 || tile >= n) {
    trmm_right_upper(m, n, U, B, nthreads);
    return;
  }
  BlasThreads g(nthreads);
  // column tiles right to left: B[:,J] <- B[:,J] U[J,J] (dtrmm) + B[:,0:j0] U[0:j0,J] (one dgemm). The tiles to the
  // left are still the input when tile J is written, so the product is in place without a buffer.
  for (int t = (q1 - 1) / tile; t >= q0 / tile; --t) {
    const int j0 = t * tile, w = std::min(tile, n - j0);
    cblas_dtrmm(CblasRowMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, m, w, 1.0, U + at(j0, j0, n), n,
                B + j0, n);
    if (j0 > 0)
      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, w, j0, 1.0, B, n, U + j0, n, 1.0, B + j0, n);
  }
}

void gemv(bool trans, int m, int n, double alpha, const double* A, int lda, const double* x, double beta, double* y,
          int nthreads) {
  require_size(m);
  require_size(n);
  if (m == 0 || n == 0) {
    fallback::gemv(trans, m, n, alpha, A, lda, x, beta, y);  // empty product: only the beta scaling
    return;
  }
  BlasThreads g(nthreads);
  cblas_dgemv(CblasRowMajor, trans ? CblasTrans : CblasNoTrans, m, n, alpha, A, lda, x, 1, beta, y, 1);
}

int eigh(int n, double* A, double* w, int nthreads) {
  require_size(n);
  if (n == 0) return 0;
  BlasThreads g(nthreads);
#if BITE_HAVE_ACCELERATE
  char vectors = 'V', upper = 'U';
  AccelerateInt dim = n, info = 0, lwork = -1, liwork = -1, iquery = 0;
  double query = 0.0;
  dsyevd_(&vectors, &upper, &dim, A, &dim, w, &query, &lwork, &iquery, &liwork, &info);
  if (info != 0) throw std::invalid_argument("bite::la::eigh: dsyevd workspace query failed");
  if (!(query >= 1.0 && query <= std::numeric_limits<AccelerateInt>::max()) || iquery < 1)
    throw std::length_error("bite::la::eigh: dsyevd workspace exceeds LAPACK limits");
  lwork = static_cast<AccelerateInt>(query);
  liwork = iquery;
  std::vector<double> work(static_cast<size_t>(lwork));
  std::vector<AccelerateInt> iwork(static_cast<size_t>(liwork));
  dsyevd_(&vectors, &upper, &dim, A, &dim, w, work.data(), &lwork, iwork.data(), &liwork, &info);
  if (info == 0) {
    // LAPACK returns column-major eigenvectors. Expose them as columns in a row-major matrix.
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < i; ++j) std::swap(A[at(i, j, n)], A[at(j, i, n)]);
  }
#else
  const lapack_int info = LAPACKE_dsyevd(LAPACK_ROW_MAJOR, 'V', 'L', n, A, n, w);
#endif
  if (info < 0) throw std::invalid_argument("bite::la::eigh: invalid argument to dsyevd");
  return static_cast<int>(info);
}

double cholesky_condition(int n, const double* L, double anorm1, int nthreads) {
  require_size(n);
  return anorm1 * inverse_norm1_estimate(n, [&](double* x) { cholesky_solve(n, 1, L, x, nthreads); });
}

namespace {
// shortcut: tile sizes of the thread-count independent factorisation and inversion from one sweep on one CPU type
// (AKL007 Xeon 8160, docs/benchmarks.md "fixed-tile metric factorisation"); any value keeps the bits independent of
// the thread count, they only have to depend on n alone
constexpr int kFixedTile = 256;    // cholesky_fixed_tiles: square tiles
constexpr int kFixedRows = 64;     // cholesky_fixed_tiles: rows per panel solve
constexpr int kInverseRows = 64;   // inverse_transpose_lower_fixed: rows of X per solve
}  // namespace

int cholesky_fixed_tiles(int n, double* A, int nthreads) {
  require_size(n);
  const int nb = kFixedTile, pr = kFixedRows;
  if (n <= nb) return cholesky(n, A, 1);
  for (int i = 0; i < n; ++i)
    if (!std::isfinite(A[at(i, i, n)])) return i + 1;
#if !BITE_HAVE_ACCELERATE
  // as cholesky(): LAPACKE_dpotrf rejects a NaN anywhere in the lower triangle with an argument error, which the
  // tiles below would only see for the diagonal tiles
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < i; ++j)
      if (std::isnan(A[at(i, j, n)])) throw std::invalid_argument("bite::la::cholesky: invalid argument to dpotrf");
#endif
  const int nt = (n + nb - 1) / nb;
  std::vector<double> D;
  std::vector<std::pair<int, int>> upd;
  for (int k = 0; k < nt; ++k) {
    const int k0 = k * nb, kw = std::min(nb, n - k0);
    // diagonal tile: sequential dpotrf on a contiguous copy
    D.assign(static_cast<size_t>(kw) * static_cast<size_t>(kw), 0.0);
    for (int i = 0; i < kw; ++i) std::copy(A + at(k0 + i, k0, n), A + at(k0 + i, k0 + i + 1, n), D.data() + at(i, 0, kw));
    if (const int info = cholesky(kw, D.data(), 1); info != 0) return k0 + info;
    for (int i = 0; i < kw; ++i) std::copy(D.data() + at(i, 0, kw), D.data() + at(i, i + 1, kw), A + at(k0 + i, k0, n));
    if (k + 1 == nt) break;
    // tiles below: A[i,k] <- A[i,k] L_kk^-T, in fixed pieces of pr rows
    const double* Lkk = A + at(k0, k0, n);
    const int r0 = k0 + kw, npiece = (n - r0 + pr - 1) / pr;
    drv::parallel_tasks(static_cast<size_t>(npiece), nthreads, [&](size_t p, drv::ThreadState&) {
      const int i0 = r0 + static_cast<int>(p) * pr, iw = std::min(pr, n - i0);
      BlasThreads g(1);
      cblas_dtrsm(CblasRowMajor, CblasRight, CblasLower, CblasTrans, CblasNonUnit, iw, kw, 1.0, Lkk, n, A + at(i0, k0, n),
                  n);
    });
    // trailing tiles (i, j), k < j <= i: A[i,j] -= A[i,k] A[j,k]^T (each tile by one call, updates in k order)
    upd.clear();
    for (int i = k + 1; i < nt; ++i)
      for (int j = k + 1; j <= i; ++j) upd.emplace_back(i, j);
    drv::parallel_tasks(upd.size(), nthreads, [&](size_t t, drv::ThreadState&) {
      const int i0 = upd[t].first * nb, j0 = upd[t].second * nb;
      const int iw = std::min(nb, n - i0), jw = std::min(nb, n - j0);
      BlasThreads g(1);
      if (i0 == j0)
        cblas_dsyrk(CblasRowMajor, CblasLower, CblasNoTrans, iw, kw, -1.0, A + at(i0, k0, n), n, 1.0, A + at(i0, i0, n), n);
      else
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, iw, jw, kw, -1.0, A + at(i0, k0, n), n, A + at(j0, k0, n), n,
                    1.0, A + at(i0, j0, n), n);
    });
  }
  for (int i = 0; i + 1 < n; ++i) std::fill(A + at(i, i + 1, n), A + at(i + 1, 0, n), 0.0);
  return 0;
}

int inverse_transpose_lower_fixed(int n, const double* L, double* X, int nthreads) {
  require_size(n);
  for (int i = 0; i < n; ++i) {
    const double d = L[at(i, i, n)];
    if (d == 0.0 || !std::isfinite(d)) return i + 1;
  }
  const int rb = kInverseRows, nblk = (n + rb - 1) / rb;
  // rows J = [j0, j0 + jw) of X: X[J, j0:] L[j0:, j0:]^T = I[J, j0:] (X[J, :j0] = 0); largest blocks first
  drv::parallel_tasks(static_cast<size_t>(nblk), nthreads, [&](size_t b, drv::ThreadState&) {
    const int j0 = static_cast<int>(b) * rb, jw = std::min(rb, n - j0);
    double* Xb = X + at(j0, 0, n);
    std::fill(Xb, Xb + static_cast<size_t>(jw) * static_cast<size_t>(n), 0.0);
    for (int r = 0; r < jw; ++r) Xb[at(r, j0 + r, n)] = 1.0;
    {
      BlasThreads g(1);
      cblas_dtrsm(CblasRowMajor, CblasRight, CblasLower, CblasTrans, CblasNonUnit, jw, n - j0, 1.0, L + at(j0, j0, n), n,
                  Xb + j0, n);
    }
    for (int r = 1; r < jw; ++r) std::fill(Xb + at(r, j0, n), Xb + at(r, j0 + r, n), 0.0);
  });
  return 0;
}

#else  // Built-in implementation

int cholesky(int n, double* A, int) { return fallback::cholesky(n, A); }
void cholesky_solve(int n, int nrhs, const double* L, double* B, int) { fallback::cholesky_solve(n, nrhs, L, B); }
void gemm(bool transA, bool transB, int m, int n, int k, double alpha, const double* A, int lda, const double* B,
          int ldb, double beta, double* C, int ldc, int) {
  fallback::gemm(transA, transB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
void gemv(bool trans, int m, int n, double alpha, const double* A, int lda, const double* x, double beta, double* y,
          int) {
  fallback::gemv(trans, m, n, alpha, A, lda, x, beta, y);
}
void trmm_right_upper(int m, int n, const double* U, double* B, int) { fallback::trmm_right_upper(m, n, U, B); }
void trmm_right_upper_tiled(int m, int n, const double* U, double* B, int, int) { fallback::trmm_right_upper(m, n, U, B); }
void trmm_right_upper_tiled_range(int m, int n, const double* U, double* B, int, int q0, int q1, int) {
  require_size(m);
  require_size(n);
  if (q0 < 0 || q0 > q1 || q1 > n) throw std::invalid_argument("bite::la: invalid triangular product column range");
  if (q0 != q1) fallback::trmm_right_upper(m, n, U, B);
}
int invert_lower(int n, double* A, int) { return fallback::invert_lower(n, A); }
int cholesky_fixed_tiles(int n, double* A, int) { return fallback::cholesky(n, A); }
int inverse_transpose_lower_fixed(int n, const double* L, double* X, int) {
  require_size(n);
  std::vector<double> Y(L, L + static_cast<size_t>(n) * static_cast<size_t>(n));
  if (const int info = fallback::invert_lower(n, Y.data()); info != 0) return info;
  for (int P = 0; P < n; ++P)
    for (int Q = 0; Q < n; ++Q) X[at(P, Q, n)] = Q >= P ? Y[at(Q, P, n)] : 0.0;
  return 0;
}
int eigh(int n, double* A, double* w, int) { return fallback::eigh(n, A, w); }
double cholesky_condition(int n, const double* L, double anorm1, int) {
  return fallback::cholesky_condition(n, L, anorm1);
}

#endif

}  // namespace bite::la
