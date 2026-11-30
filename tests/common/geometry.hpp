// Geometry / dense-algebra / kernel-dispatch helpers for the libcint-independent property tests
// (header-only, tests/properties). Nothing here depends on libcint or on the public Engine API.
#pragma once

#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <map>
#include <random>
#include "common/portable_random.hpp"
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/random_shells.hpp"
#include "bite/basis.hpp"
#include "integrals/kernels.hpp"

namespace bite::testing {

using DVec = std::vector<double>;
using Vec3 = std::array<double, 3>;
using Mat3 = std::array<std::array<double, 3>, 3>;

inline constexpr double kPi = 3.14159265358979323846;

// ---- small 3D geometry ---------------------------------------------------------------------------

inline Mat3 identity3() { return {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}; }

inline Vec3 rotate_vec(const Mat3& R, const Vec3& v) {
  Vec3 r{};
  for (int i = 0; i < 3; ++i) r[i] = R[i][0] * v[0] + R[i][1] * v[1] + R[i][2] * v[2];
  return r;
}

/// Uniformly distributed proper rotation (det = +1) from a random unit quaternion.
inline Mat3 random_rotation(std::mt19937_64& rng) {
  bite::testing::normal_distribution<double> n01(0.0, 1.0);
  double q[4], nrm = 0.0;
  do {
    nrm = 0.0;
    for (double& x : q) { x = n01(rng); nrm += x * x; }
  } while (nrm < 1e-6);
  nrm = std::sqrt(nrm);
  for (double& x : q) x /= nrm;
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  return {{{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
           {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
           {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}}};
}

inline Vec3 random_vec(std::mt19937_64& rng, double scale) {
  bite::testing::uniform_real_distribution<double> u(-scale, scale);
  return {u(rng), u(rng), u(rng)};
}

/// max |R R^T - 1| (sanity check of the generator)
inline double orthogonality_error(const Mat3& R) {
  double e = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) s += R[i][k] * R[j][k];
      e = std::max(e, std::abs(s - (i == j ? 1.0 : 0.0)));
    }
  return e;
}

inline double determinant(const Mat3& R) {
  return R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0]) +
         R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]);
}

/// Shell with centre -> R c + t (exponents / coefficients untouched).
inline Shell transformed(Shell s, const Mat3& R, const Vec3& t) {
  const Vec3 c = rotate_vec(R, s.center);
  for (int i = 0; i < 3; ++i) s.center[i] = c[i] + t[i];
  return s;
}
inline Shell translated(const Shell& s, const Vec3& t) { return transformed(s, identity3(), t); }

inline std::vector<Shell> transformed(const std::vector<Shell>& v, const Mat3& R, const Vec3& t) {
  std::vector<Shell> r;
  for (const Shell& s : v) r.push_back(transformed(s, R, t));
  return r;
}

inline std::vector<PointCharge> transformed(std::vector<PointCharge> q, const Mat3& R, const Vec3& t) {
  for (PointCharge& c : q) {
    const Vec3 p = rotate_vec(R, c.position);
    for (int i = 0; i < 3; ++i) c.position[i] = p[i] + t[i];
  }
  return q;
}

// ---- dense symmetric linear algebra for tiny matrices (row-major n x n) --------------------------

/// Cholesky factorisation test: true iff A (symmetric, row-major n x n) is numerically positive
/// definite; min_pivot receives the smallest squared pivot ratio (diagnostic).
inline bool cholesky_pd(const DVec& A, int n, double* min_pivot = nullptr) {
  DVec L(A.size(), 0.0);
  double minp = std::numeric_limits<double>::infinity();
  const auto at = [n](int i, int j) { return static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j); };
  for (int j = 0; j < n; ++j) {
    double d = A[at(j, j)];
    for (int k = 0; k < j; ++k) d -= L[at(j, k)] * L[at(j, k)];
    minp = std::min(minp, d / A[at(j, j)]);
    if (!(d > 0.0)) {
      if (min_pivot) *min_pivot = minp;
      return false;
    }
    L[at(j, j)] = std::sqrt(d);
    for (int i = j + 1; i < n; ++i) {
      double s = A[at(i, j)];
      for (int k = 0; k < j; ++k) s -= L[at(i, k)] * L[at(j, k)];
      L[at(i, j)] = s / L[at(j, j)];
    }
  }
  if (min_pivot) *min_pivot = minp;
  return true;
}

/// Eigenvalues (ascending) of a symmetric matrix by cyclic Jacobi rotations. A is taken by value.
inline DVec sym_eigenvalues(DVec A, int n) {
  const auto at = [n](int i, int j) { return static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j); };
  double total = 0.0;
  for (double v : A) total += v * v;
  for (int sweep = 0; sweep < 60; ++sweep) {
    double off = 0.0;
    for (int i = 0; i < n; ++i)
      for (int j = i + 1; j < n; ++j) off += A[at(i, j)] * A[at(i, j)];
    if (off <= 1e-30 * total) break;
    for (int p = 0; p < n - 1; ++p)
      for (int q = p + 1; q < n; ++q) {
        const double apq = A[at(p, q)];
        if (std::abs(apq) < 1e-300) continue;
        const double theta = (A[at(q, q)] - A[at(p, p)]) / (2.0 * apq);
        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < n; ++k) {
          const double akp = A[at(k, p)], akq = A[at(k, q)];
          A[at(k, p)] = c * akp - s * akq;
          A[at(k, q)] = s * akp + c * akq;
        }
        for (int k = 0; k < n; ++k) {
          const double apk = A[at(p, k)], aqk = A[at(q, k)];
          A[at(p, k)] = c * apk - s * aqk;
          A[at(q, k)] = s * apk + c * aqk;
        }
      }
  }
  DVec ev(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) ev[static_cast<std::size_t>(i)] = A[at(i, i)];
  std::sort(ev.begin(), ev.end());
  return ev;
}

// ---- tensor helpers ------------------------------------------------------------------------------

inline double max_abs(const DVec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

inline bool all_finite(const DVec& v) {
  for (double x : v)
    if (!std::isfinite(x)) return false;
  return true;
}

/// max |x - ref| / max(max|ref|, floor)
inline double rel_dev(const DVec& x, const DVec& ref, double floor = 1e-300) {
  if (x.size() != ref.size()) return std::numeric_limits<double>::infinity();
  double d = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (!std::isfinite(x[i]) || !std::isfinite(ref[i])) return std::numeric_limits<double>::infinity();
    d = std::max(d, std::abs(x[i] - ref[i]));
  }
  return d / std::max(max_abs(ref), floor);
}

inline double frobenius(const DVec& v) {
  double s = 0.0;
  for (double x : v) s += x * x;
  return std::sqrt(s);
}

/// out[y] = in[x] with y[k] = x[perm[k]] (so out has extents dims[perm[k]]).
inline DVec permute_axes(const DVec& in, const std::vector<std::size_t>& dims, const std::vector<int>& perm) {
  const std::size_t r = dims.size();
  std::vector<std::size_t> od(r), istride(r, 1);
  for (std::size_t k = r - 1; k-- > 0;) istride[k] = istride[k + 1] * dims[k + 1];
  for (std::size_t k = 0; k < r; ++k) od[k] = dims[static_cast<std::size_t>(perm[k])];
  DVec out(in.size());
  std::vector<std::size_t> y(r, 0);
  for (std::size_t o = 0; o < out.size(); ++o) {
    std::size_t src = 0;
    for (std::size_t k = 0; k < r; ++k) src += y[k] * istride[static_cast<std::size_t>(perm[k])];
    out[o] = in[src];
    for (std::size_t k = r; k-- > 0;) {
      if (++y[k] < od[k]) break;
      y[k] = 0;
    }
  }
  return out;
}

/// Applies the square matrix U (row-major, d x d) along tensor axis `axis` of a row-major tensor.
inline DVec apply_along_axis(const DVec& t, const std::vector<std::size_t>& dims, std::size_t axis, const DVec& U) {
  const std::size_t d = dims[axis];
  std::size_t outer = 1, inner = 1;
  for (std::size_t k = 0; k < axis; ++k) outer *= dims[k];
  for (std::size_t k = axis + 1; k < dims.size(); ++k) inner *= dims[k];
  DVec out(t.size(), 0.0);
  for (std::size_t o = 0; o < outer; ++o)
    for (std::size_t i = 0; i < d; ++i)
      for (std::size_t j = 0; j < d; ++j) {
        const double u = U[i * d + j];
        if (u == 0.0) continue;
        const double* src = &t[(o * d + j) * inner];
        double* dst = &out[(o * d + i) * inner];
        for (std::size_t x = 0; x < inner; ++x) dst[x] += u * src[x];
      }
  return out;
}

// ---- kernel dispatch -----------------------------------------------------------------------------

enum class Op { Overlap, Kinetic, Nuclear, Multipole, Coulomb2c, Coulomb3c, Overlap3c, Coulomb4c };

struct OpSpec {
  Op op = Op::Overlap;
  int order = 0;                     ///< Multipole order
  double omega = 0.0;                ///< Coulomb2c/3c/4c
  std::vector<PointCharge> charges;  ///< Nuclear
  Vec3 origin{};                     ///< Multipole

  int nshells() const {
    switch (op) {
      case Op::Overlap: case Op::Kinetic: case Op::Nuclear: case Op::Multipole: case Op::Coulomb2c: return 2;
      case Op::Coulomb3c: case Op::Overlap3c: return 3;
      case Op::Coulomb4c: return 4;
    }
    return 0;
  }
  int ncomp() const { return op == Op::Multipole ? kernel::multipole_ncomp(order) : 1; }
  std::string name() const {
    std::ostringstream os;
    switch (op) {
      case Op::Overlap: os << "overlap"; break;
      case Op::Kinetic: os << "kinetic"; break;
      case Op::Nuclear: os << "nuclear"; break;
      case Op::Multipole: os << "multipole" << order; break;
      case Op::Coulomb2c: os << "coulomb_2c w=" << omega; break;
      case Op::Coulomb3c: os << "coulomb_3c w=" << omega; break;
      case Op::Overlap3c: os << "overlap_3c"; break;
      case Op::Coulomb4c: os << "coulomb_4c w=" << omega; break;
    }
    return os.str();
  }
};

inline OpSpec transformed(OpSpec s, const Mat3& R, const Vec3& t) {
  s.charges = transformed(std::move(s.charges), R, t);
  const Vec3 o = rotate_vec(R, s.origin);
  for (int i = 0; i < 3; ++i) s.origin[i] = o[i] + t[i];
  return s;
}

inline std::size_t bdim(const ShellView& s, Angular ang) { return static_cast<std::size_t>(kernel::block_dim(s, ang)); }

/// Extents of the output tensor (operator components first for multipoles).
inline std::vector<std::size_t> op_dims(const OpSpec& op, std::span<const ShellView> sh, Angular ang) {
  std::vector<std::size_t> d;
  if (op.op == Op::Multipole) d.push_back(static_cast<std::size_t>(op.ncomp()));
  for (int i = 0; i < op.nshells(); ++i) d.push_back(bdim(sh[static_cast<std::size_t>(i)], ang));
  return d;
}

/// Evaluates one shell block (output pre-filled with NaN so unwritten elements are detected).
inline DVec evaluate(kernel::Workspace& ws, const OpSpec& op, std::span<const ShellView> sh, Angular ang) {
  std::size_t n = 1;
  for (std::size_t d : op_dims(op, sh, ang)) n *= d;
  DVec out(n, std::numeric_limits<double>::quiet_NaN());
  double* o = out.data();
  switch (op.op) {
    case Op::Overlap: kernel::overlap(sh[0], sh[1], ang, ws, o); break;
    case Op::Kinetic: kernel::kinetic(sh[0], sh[1], ang, ws, o); break;
    case Op::Nuclear: kernel::nuclear(sh[0], sh[1], op.charges, ang, ws, o); break;
    case Op::Multipole: kernel::multipole(sh[0], sh[1], op.origin.data(), op.order, ang, ws, o); break;
    case Op::Coulomb2c: kernel::coulomb_2c(sh[0], sh[1], op.omega, ang, ws, o); break;
    case Op::Coulomb3c: kernel::coulomb_3c(sh[0], sh[1], sh[2], op.omega, ang, ws, o); break;
    case Op::Overlap3c: kernel::overlap_3c(sh[0], sh[1], sh[2], ang, ws, o); break;
    case Op::Coulomb4c: kernel::coulomb_4c(sh[0], sh[1], sh[2], sh[3], op.omega, ang, ws, o); break;
  }
  return out;
}

/// Convenience: evaluates the operator on shells `idx` (in that order) of a Basis.
inline DVec evaluate(kernel::Workspace& ws, const OpSpec& op, const Basis& b, std::initializer_list<std::size_t> idx) {
  std::vector<ShellView> v;
  for (std::size_t i : idx) v.push_back(b.shell(i));
  return evaluate(ws, op, std::span<const ShellView>(v), b.angular());
}

/// Per-axis rotation matrices (row-major) such that the rotated-geometry block equals the original
/// block transformed along every axis. Only shells with l <= 1 (and multipole order <= 2) supported.
///   l = 1 cartesian: R in (x,y,z); l = 1 spherical (real Y_1m, m=-1,0,1 = y,z,x): R permuted to (y,z,x).
inline std::vector<DVec> rotation_factors(const OpSpec& op, std::span<const ShellView> sh, Angular ang, const Mat3& R) {
  std::vector<DVec> U;
  if (op.op == Op::Multipole) {
    if (op.order == 0) U.push_back({1.0});
    else if (op.order == 1) {
      DVec m(9);
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) m[static_cast<std::size_t>(3 * i + j)] = R[i][j];
      U.push_back(m);
    } else if (op.order == 2) {
      // components xx xy xz yy yz zz -> (a,b) pairs
      constexpr int pa[6] = {0, 0, 0, 1, 1, 2}, pb[6] = {0, 1, 2, 1, 2, 2};
      DVec m(36, 0.0);
      for (int u = 0; u < 6; ++u)
        for (int v = 0; v < 6; ++v) {
          const int c = pa[v], d = pb[v];
          double x = R[pa[u]][c] * R[pb[u]][d];
          if (c != d) x += R[pa[u]][d] * R[pb[u]][c];
          m[static_cast<std::size_t>(6 * u + v)] = x;
        }
      U.push_back(m);
    } else {
      throw std::invalid_argument("rotation_factors: multipole order > 2");
    }
  }
  for (int i = 0; i < op.nshells(); ++i) {
    const ShellView& s = sh[static_cast<std::size_t>(i)];
    if (s.l > 1) throw std::invalid_argument("rotation_factors: l > 1");
    const std::size_t nang = s.l == 0 ? 1 : 3, d = bdim(s, ang);
    DVec m(d * d, 0.0);
    int ax[3] = {0, 1, 2};
    if (s.l == 1 && ang == Angular::Spherical) { ax[0] = 1; ax[1] = 2; ax[2] = 0; }  // (y,z,x)
    for (std::size_t k = 0; k < static_cast<std::size_t>(s.ncontr); ++k)
      for (std::size_t a = 0; a < nang; ++a)
        for (std::size_t b = 0; b < nang; ++b)
          m[(k * nang + a) * d + k * nang + b] = s.l == 0 ? 1.0 : R[ax[a]][ax[b]];
    U.push_back(m);
  }
  return U;
}

// ---- tolerance bookkeeping and checks ------------------------------------------------------------

/// Largest relative deviation seen per named group (printed by report_worst()).
inline std::map<std::string, double>& worst_table() {
  static std::map<std::string, double> t;
  return t;
}
inline void note_worst(const std::string& group, double v) {
  double& w = worst_table()[group];
  w = std::max(w, v);
}
inline void report_worst(const char* file) {
  for (const auto& [k, v] : worst_table()) std::printf("[props:%s] %-40s worst rel dev = %.3e\n", file, k.c_str(), v);
  std::fflush(stdout);
  worst_table().clear();
}

/// Checks max|x-ref| <= tol * max(max|ref|, floor) and finiteness; records the deviation in `group`.
/// The default floor 1e-2 is the natural scale of integrals over unit-normalised shells: a block whose
/// maximum is exponentially small (distant, strongly oscillating shells) still carries rounding noise
/// of ~1e-16 times the O(1) intermediate quantities, so the tolerance is relative to max(block max, floor).
inline void expect_close(const std::string& group, const std::string& what, const DVec& x, const DVec& ref,
                         double tol, double floor = 1e-2) {
  const double d = rel_dev(x, ref, floor);
  note_worst(group, std::isfinite(d) ? d : 1e300);
  INFO(group << " | " << what << ": rel dev (of block max " << max_abs(ref) << ") = " << d << ", tol " << tol);
  CHECK(d <= tol);
}

/// Scalar version: |x - ref| <= tol * |ref| + abs_tol.
inline void expect_close_scalar(const std::string& group, const std::string& what, double x, double ref, double tol,
                                double abs_tol = 0.0) {
  const double d = std::abs(x - ref);
  const double den = std::max(std::abs(ref), 1e-300);
  note_worst(group, std::isfinite(d) ? std::max(0.0, d - abs_tol) / den : 1e300);
  INFO(group << " | " << what << ": x=" << x << " ref=" << ref << " |d|=" << d);
  CHECK(std::isfinite(x));
  CHECK(d <= tol * std::abs(ref) + abs_tol);
}

}  // namespace bite::testing
