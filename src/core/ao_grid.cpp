// Basis-function values and derivatives on grid points (bite/grid.hpp).
//
// chi = S(x,y,z) g(r^2): S = angular polynomial (monomial or solid harmonic), g = sum_p c_p exp(-a_p r^2).
// With R0 = g, R1 = sum_p c_p (-2 a_p) e_p, R2 = sum_p c_p (4 a_p^2) e_p (so dg/dx = x R1):
//   d_x chi  = S_x R0 + S x R1
//   d_xy chi = S_xy R0 + (S_x y + S_y x) R1 + S x y R2
//   d_xx chi = S_xx R0 + 2 S_x x R1 + S (R1 + x^2 R2)
// Third derivatives (deriv 3) also use R3 = sum_p c_p (-8 a_p^3) e_p; for axes i, j, k (u = x, y, z, d = Kronecker):
//   d_ijk chi = S_ijk R0 + (S_ij u_k + S_ik u_j + S_jk u_i + S_i d_jk + S_j d_ik + S_k d_ij) R1
//             + (S_i u_j u_k + S_j u_i u_k + S_k u_i u_j + S (d_ij u_k + d_ik u_j + d_jk u_i)) R2 + S u_i u_j u_k R3
// (d3_out below). The polynomial and its derivatives are transformed to spherical once per point and shell; the
// contractions then only differ in R0 .. R3. Orders 0 to 2 are compiled without any of the deriv-3 code
// (if constexpr; the radial sums keep three entries per contraction there), so their results and code are
// those of before deriv 3 existed.
//
// Vectorised over points: batches of simd::width points in the outer loop (the output rows of a batch are
// written front to back), shells inner, exp by the vector exp of simd_exp.hpp. Every output element is the
// same sequence of operations as the scalar formulas above (no contraction, same association), so results
// differ from a scalar evaluation only through exp (<= 2 ulp), and component c does not depend on the
// derivative order requested. A tail batch repeats the last point in its unused lanes (computed, not
// stored). The values of a batch are written straight into a per-thread [comp][column] buffer of vectors
// and leave it once per batch, row by row, through 4 x 4 register transposes (store_block). Writing the
// per-shell results to a stack array and extracting them lane by lane into the rows was half the run time
// at deriv 1 and 2 (sections switched off in turn, 2026-11-28); the transposes alone, without writing
// straight into the buffer, were neutral (2026-11-26 and 2026-11-28). Also measured neutral: skipping
// primitives whose exponential underflows in every lane.
// ANGULAR PART, l <= kLt = 6 (shell_ang<D, L>): compiled per l, so the cartesian polynomial and its
// derivatives are straight-line code (exponents i, j, k known at compile time, no branches), and cart->sph is
// unrolled from compile-time sparse rows of math/cart2sph_tables.inc (sph_ct: the non-zeros of each row in
// column order, accumulated left to right). Same operations in the same order as the runtime-l loop
// (shell_ang_rt), so every value equals it up to the sign of zero (the runtime loop starts its sums at 0.0).
// The runtime loop was the l >= 4 path until 2026-12-10 (hard-coded cart->sph existed for l <= 3 only); with
// it, g functions cost about twice as much per function as f functions.
// EXPONENTIALS: one vector exp per (centre, exponent) and batch. Basis sets written as separate segmented
// shells that repeat primitives (Dunning's cc-pVXZ in Gaussian94 files: cc-pVQZ benzene has 816 primitives per
// point but 216 distinct (centre, exponent) pairs) evaluated the same exp several times. Per call, plan_exp
// maps every primitive of the shell list to its first occurrence (same centre and exponent bit for bit, so the
// same x, y, z, r^2 and a r^2): the first one computes and keeps it, the later ones load it. Bit-identical to
// computing it again; a list without any repeat runs the plain loop. Profile before (2026-12-11, gperftools,
// 1 thread, deriv 2): exp 19 % (benzene def2-TZVP, no repeats) and 27 % (benzene cc-pVQZ) of the ao_values
// time; stores 39 / 33 %, shell_out 19 / 16 %, the other radial work about 15 %, cart->sph 4.5 / 5.8 %,
// cartesian polynomial 3 / 4 %.
// shortcut: l > 6 (k functions and up) keeps the runtime-l loop; cart->sph at deriv 2 (about 5 %) is not
// specialised further (no skipping of the known-zero cartesian derivative components).
// shortcut: deriv 3 (third derivatives, 2026-12-12, for a GGA XC Hessian) shares the d0-d2 machinery and had no
// speed pass of its own: known-zero cartesian third derivatives (l < 3) are multiplied out, cart->sph runs over all
// 20 components, d3_out recomputes the Kronecker sums per function.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>

#include "bite/grid.hpp"
#include "drivers/parallel.hpp"
#include "integrals/simd_exp.hpp"
#include "math/cart2sph.hpp"
#include "math/simd.hpp"

namespace bite {
namespace {

using simd::vd;
constexpr int W = simd::width;
constexpr int kMaxCart = ncart(max_angular_momentum);
constexpr int kMaxSph = 2 * max_angular_momentum + 1;

/// Stores lanes 0..nv-1 of v[0..n) to the rows dst + lane * stride (n consecutive doubles per row).
inline void store_rows(const vd* v, int n, int nv, double* dst, std::size_t stride) {
  for (int l = 0; l < nv; ++l) {
    double* d = dst + static_cast<std::size_t>(l) * stride;
    for (int m = 0; m < n; ++m) d[m] = simd::lane(v[m], l);
  }
}

/// Stores lanes 0..nv-1 of v[0..n) (lane = point) to the rows dst + lane * stride: for full batches
/// 4 x 4 register transposes, so that every row receives whole vectors.
inline void store_block(const vd* v, std::size_t n, int nv, double* dst, std::size_t stride) {
  std::size_t m = 0;
#if BITE_SIMD_WIDTH == 4  // BITE_SHUF4: __builtin_shufflevector (clang), __builtin_shuffle (GCC 11)
  if (nv == 4)
    for (; m + 4 <= n; m += 4) {
      const vd a = v[m], b = v[m + 1], c = v[m + 2], d = v[m + 3];
      const vd t0 = BITE_SHUF4(a, b, 0, 4, 2, 6), t1 = BITE_SHUF4(a, b, 1, 5, 3, 7);
      const vd t2 = BITE_SHUF4(c, d, 0, 4, 2, 6), t3 = BITE_SHUF4(c, d, 1, 5, 3, 7);
      simd::store(dst + m, BITE_SHUF4(t0, t2, 0, 1, 4, 5));
      simd::store(dst + stride + m, BITE_SHUF4(t1, t3, 0, 1, 4, 5));
      simd::store(dst + 2 * stride + m, BITE_SHUF4(t0, t2, 2, 3, 6, 7));
      simd::store(dst + 3 * stride + m, BITE_SHUF4(t1, t3, 2, 3, 6, 7));
    }
#endif
  store_rows(v + m, static_cast<int>(n - m), nv, dst + m, stride);
}

// ---- compile-time angular part, l <= kLt ----------------------------------------------------------------
constexpr int kLt = 6;

constexpr double kSphDense[] = {
#include "math/cart2sph_tables.inc"
};

/// Sparse rows of the cart->sph block of one l (non-zeros of each row in column order), built at compile time
/// from the same table as math::cart2sph_sparse.
template <int L>
struct SphRows {
  static constexpr int ns = nsph(L), nc = ncart(L);
  int cnt[ns]{};
  int idx[ns][nc]{};
  double val[ns][nc]{};
  constexpr SphRows() {
    std::size_t off = 0;
    for (int k = 0; k < L; ++k) off += static_cast<std::size_t>(nsph(k) * ncart(k));
    for (int m = 0; m < ns; ++m)
      for (int c = 0; c < nc; ++c) {
        const double v = kSphDense[off + static_cast<std::size_t>(m * nc + c)];
        if (v != 0.0) {
          idx[m][cnt[m]] = c;
          val[m][cnt[m]] = v;
          ++cnt[m];
        }
      }
  }
};
template <int L>
inline constexpr SphRows<L> kSphRows{};

template <int L, int M, std::size_t... T>
inline vd sph_row(const vd* c, std::index_sequence<T...>) {
  constexpr const SphRows<L>& R = kSphRows<L>;
  vd v = simd::set1(R.val[M][0]) * c[R.idx[M][0]];
  ((v += simd::set1(R.val[M][T + 1]) * c[R.idx[M][T + 1]]), ...);
  return v;
}

/// Spherical components s[0..2L] (rows m = -L..L) of one shell from its cartesian ones c.
template <int L, std::size_t... M>
inline void sph_ct(const vd* c, vd* s, std::index_sequence<M...>) {
  ((s[M] = sph_row<L, static_cast<int>(M)>(c, std::make_index_sequence<kSphRows<L>.cnt[M] - 1>{})), ...);
}

struct Ijk {
  int i, j, k;
};
/// Exponents of cartesian component idx of shell l, lexicographic order (x^l first).
constexpr Ijk cart_ijk(int l, int idx) {
  for (int i = l; i >= 0; --i)
    for (int j = l - i; j >= 0; --j, --idx)
      if (idx == 0) return {i, j, l - i - j};
  return {0, 0, 0};
}

/// 1D factors of a monomial for deriv 3: f[n] = d^n/dx^n x^I = I!/(I-n)! x^(I-n), n = 0..3, zero vector for n > I.
/// fac1d_rt is the same with I known only at run time (same operations, so the same bits).
template <int I>
BITE_SIMD_INLINE void fac1d(const vd* p, vd* f) {
  const vd zero = simd::set1(0.0);
  f[0] = p[I];
  if constexpr (I > 0) f[1] = simd::set1(I) * p[I - 1];
  else f[1] = zero;
  if constexpr (I > 1) f[2] = simd::set1(I * (I - 1)) * p[I - 2];
  else f[2] = zero;
  if constexpr (I > 2) f[3] = simd::set1(I * (I - 1) * (I - 2)) * p[I - 3];
  else f[3] = zero;
}
BITE_SIMD_INLINE void fac1d_rt(int i, const vd* p, vd* f) {
  const vd zero = simd::set1(0.0);
  f[0] = p[i];
  f[1] = i > 0 ? simd::set1(i) * p[i - 1] : zero;
  f[2] = i > 1 ? simd::set1(i * (i - 1)) * p[i - 2] : zero;
  f[3] = i > 2 ? simd::set1(i * (i - 1) * (i - 2)) * p[i - 3] : zero;
}

/// Third derivatives of cartesian component idx (components 10..19: xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz) from
/// the 1D factors of fac1d. Shared by both angular paths.
template <int NC>
BITE_SIMD_INLINE void cart_d3(const vd* fx, const vd* fy, const vd* fz, vd (*cart)[NC], int idx) {
  cart[10][idx] = fx[3] * fy[0] * fz[0];
  cart[11][idx] = fx[2] * fy[1] * fz[0];
  cart[12][idx] = fx[2] * fy[0] * fz[1];
  cart[13][idx] = fx[1] * fy[2] * fz[0];
  cart[14][idx] = fx[1] * fy[1] * fz[1];
  cart[15][idx] = fx[1] * fy[0] * fz[2];
  cart[16][idx] = fx[0] * fy[3] * fz[0];
  cart[17][idx] = fx[0] * fy[2] * fz[1];
  cart[18][idx] = fx[0] * fy[1] * fz[2];
  cart[19][idx] = fx[0] * fy[0] * fz[3];
}

/// Component Idx of the cartesian polynomial and its derivatives up to D: the operations of shell_ang_rt
/// with i, j, k fixed.
template <int D, int L, int NC, int Idx>
inline void cart_one(const vd* px, const vd* py, const vd* pz, vd (*cart)[NC]) {
  constexpr Ijk q = cart_ijk(L, Idx);
  constexpr int i = q.i, j = q.j, k = q.k;
  cart[0][Idx] = px[i] * py[j] * pz[k];
  if constexpr (D >= 1) {
    const vd zero = simd::set1(0.0);
    vd dx = zero, dy = zero, dz = zero;
    if constexpr (i > 0) dx = simd::set1(i) * px[i - 1];
    if constexpr (j > 0) dy = simd::set1(j) * py[j - 1];
    if constexpr (k > 0) dz = simd::set1(k) * pz[k - 1];
    cart[1][Idx] = dx * py[j] * pz[k];
    cart[2][Idx] = px[i] * dy * pz[k];
    cart[3][Idx] = px[i] * py[j] * dz;
    if constexpr (D >= 2) {
      if constexpr (i > 1) cart[4][Idx] = simd::set1(i * (i - 1)) * px[i - 2] * py[j] * pz[k];
      else cart[4][Idx] = zero;
      cart[5][Idx] = dx * dy * pz[k];
      cart[6][Idx] = dx * py[j] * dz;
      if constexpr (j > 1) cart[7][Idx] = px[i] * simd::set1(j) * simd::set1(j - 1) * py[j - 2] * pz[k];
      else cart[7][Idx] = zero;
      cart[8][Idx] = px[i] * dy * dz;
      if constexpr (k > 1) cart[9][Idx] = px[i] * py[j] * simd::set1(k) * simd::set1(k - 1) * pz[k - 2];
      else cart[9][Idx] = zero;
      if constexpr (D >= 3) {
        vd fx[4], fy[4], fz[4];
        fac1d<i>(px, fx);
        fac1d<j>(py, fy);
        fac1d<k>(pz, fz);
        cart_d3<NC>(fx, fy, fz, cart, Idx);
      }
    }
  }
}
template <int D, int L, int NC, std::size_t... I>
inline void cart_all(const vd* px, const vd* py, const vd* pz, vd (*cart)[NC], std::index_sequence<I...>) {
  (cart_one<D, L, NC, static_cast<int>(I)>(px, py, pz, cart), ...);
}

/// Number of radial sums per contraction: R0, R1, R2 (and R3 for deriv 3).
template <int D>
inline constexpr int kNr = D >= 3 ? 4 : 3;

/// Component index of the second derivative along axes a and b (4 + xx xy xz yy yz zz).
constexpr int i2(int a, int b) { return a > b ? i2(b, a) : 4 + (a == 0 ? b : a == 1 ? 2 + b : 5); }

/// Third derivative along axes A <= B <= C of function m (the formula of the file header, Kronecker terms resolved
/// at compile time). S: angular part [comp][m], component S3 its third derivative; u = x, y, z; u2[i2(a, b) - 4] =
/// u_a u_b; u3 = u_A u_B u_C.
template <int A, int B, int C, int S3, int LD>
BITE_SIMD_INLINE vd d3_out(const vd (*S)[LD], int m, const vd* u, const vd* u2, vd u3, vd R0, vd R1, vd R2, vd R3) {
  static_assert(A <= B && B <= C);
  const vd s0 = S[0][m];
  vd t1 = S[i2(A, B)][m] * u[C] + S[i2(A, C)][m] * u[B] + S[i2(B, C)][m] * u[A];
  vd t2 = S[1 + A][m] * u2[i2(B, C) - 4] + S[1 + B][m] * u2[i2(A, C) - 4] + S[1 + C][m] * u2[i2(A, B) - 4];
  if constexpr (A == C) {  // xxx: 3 S_x (R1) and 3 S x (R2)
    t1 += simd::set1(3.0) * S[1 + A][m];
    t2 += simd::set1(3.0) * s0 * u[A];
  } else if constexpr (A == B) {  // xxy: S_y and S y
    t1 += S[1 + C][m];
    t2 += s0 * u[C];
  } else if constexpr (B == C) {  // xyy: S_x and S x
    t1 += S[1 + A][m];
    t2 += s0 * u[A];
  }
  return S[S3][m] * R0 + t1 * R1 + t2 * R2 + s0 * u3 * R3;
}

/// Value and derivatives of the contracted functions of one shell from the angular part S[comp][m]
/// (nf functions per contraction) and the radial sums R (kNr<D> per contraction: R0, R1, R2, R3), written to the
/// batch buffer obuf[comp][column] at column col.
template <int D, int LD>
inline void shell_out(const vd (*S)[LD], int nf, vd x, vd y, vd z, const vd* R, int ncontr, vd* obuf, std::size_t nbf_out,
                      std::size_t col) {
  constexpr int nc = ao_ncomp(D), nr = kNr<D>;
  [[maybe_unused]] vd u[3], u2[6], u3[10];
  if constexpr (D >= 3) {
    u[0] = x, u[1] = y, u[2] = z;
    u2[0] = x * x, u2[1] = x * y, u2[2] = x * z, u2[3] = y * y, u2[4] = y * z, u2[5] = z * z;
    u3[0] = u2[0] * x, u3[1] = u2[0] * y, u3[2] = u2[0] * z, u3[3] = u2[3] * x, u3[4] = u2[1] * z;
    u3[5] = u2[5] * x, u3[6] = u2[3] * y, u3[7] = u2[3] * z, u3[8] = u2[5] * y, u3[9] = u2[5] * z;
  }
  for (int k = 0; k < ncontr; ++k) {
    const std::size_t ck = col + static_cast<std::size_t>(k) * static_cast<std::size_t>(nf);
    vd* op[nc];  // writes straight into the batch buffer
    for (int c = 0; c < nc; ++c) op[c] = obuf + c * nbf_out + ck;
    const vd R0 = R[nr * k], R1 = R[nr * k + 1], R2 = R[nr * k + 2];
    [[maybe_unused]] vd R3;
    if constexpr (D >= 3) R3 = R[nr * k + 3];
    for (int m = 0; m < nf; ++m) {
      const vd s0 = S[0][m];
      op[0][m] = s0 * R0;
      if constexpr (D >= 1) {
        const vd sx = S[1][m], sy = S[2][m], sz = S[3][m];
        op[1][m] = sx * R0 + s0 * x * R1;
        op[2][m] = sy * R0 + s0 * y * R1;
        op[3][m] = sz * R0 + s0 * z * R1;
        if constexpr (D >= 2) {
          const vd two = simd::set1(2.0);
          op[4][m] = S[4][m] * R0 + two * sx * x * R1 + s0 * (R1 + x * x * R2);
          op[5][m] = S[5][m] * R0 + (sx * y + sy * x) * R1 + s0 * x * y * R2;
          op[6][m] = S[6][m] * R0 + (sx * z + sz * x) * R1 + s0 * x * z * R2;
          op[7][m] = S[7][m] * R0 + two * sy * y * R1 + s0 * (R1 + y * y * R2);
          op[8][m] = S[8][m] * R0 + (sy * z + sz * y) * R1 + s0 * y * z * R2;
          op[9][m] = S[9][m] * R0 + two * sz * z * R1 + s0 * (R1 + z * z * R2);
          if constexpr (D >= 3) {
            op[10][m] = d3_out<0, 0, 0, 10>(S, m, u, u2, u3[0], R0, R1, R2, R3);
            op[11][m] = d3_out<0, 0, 1, 11>(S, m, u, u2, u3[1], R0, R1, R2, R3);
            op[12][m] = d3_out<0, 0, 2, 12>(S, m, u, u2, u3[2], R0, R1, R2, R3);
            op[13][m] = d3_out<0, 1, 1, 13>(S, m, u, u2, u3[3], R0, R1, R2, R3);
            op[14][m] = d3_out<0, 1, 2, 14>(S, m, u, u2, u3[4], R0, R1, R2, R3);
            op[15][m] = d3_out<0, 2, 2, 15>(S, m, u, u2, u3[5], R0, R1, R2, R3);
            op[16][m] = d3_out<1, 1, 1, 16>(S, m, u, u2, u3[6], R0, R1, R2, R3);
            op[17][m] = d3_out<1, 1, 2, 17>(S, m, u, u2, u3[7], R0, R1, R2, R3);
            op[18][m] = d3_out<1, 2, 2, 18>(S, m, u, u2, u3[8], R0, R1, R2, R3);
            op[19][m] = d3_out<2, 2, 2, 19>(S, m, u, u2, u3[9], R0, R1, R2, R3);
          }
        }
      }
    }
  }
}

/// Angular part and output of one shell, l = L known at compile time. Always inlined: with two batch loops (with
/// and without exponential reuse) every instance has two call sites, and clang then kept them out of line.
template <int D, int L>
BITE_SIMD_INLINE void shell_ang(bool sph, vd x, vd y, vd z, const vd* R, int ncontr, vd* obuf, std::size_t nbf_out,
                                std::size_t col) {
  constexpr int nc = ao_ncomp(D), ncc = ncart(L), ns = nsph(L);
  vd px[L + 1], py[L + 1], pz[L + 1];
  px[0] = py[0] = pz[0] = simd::set1(1.0);
  for (int n = 1; n <= L; ++n) {
    px[n] = px[n - 1] * x;
    py[n] = py[n - 1] * y;
    pz[n] = pz[n - 1] * z;
  }
  vd cart[nc][ncc];
  cart_all<D, L, ncc>(px, py, pz, cart, std::make_index_sequence<ncc>{});
  if (sph) {
    vd sbuf[nc][ns];
    for (int c = 0; c < nc; ++c) sph_ct<L>(cart[c], sbuf[c], std::make_index_sequence<ns>{});
    shell_out<D, ns>(sbuf, ns, x, y, z, R, ncontr, obuf, nbf_out, col);
  } else {
    shell_out<D, ncc>(cart, ncc, x, y, z, R, ncontr, obuf, nbf_out, col);
  }
}

/// Angular part and output of one shell, any l (runtime loops, generic sparse cart->sph); used for l > kLt. Always
/// inlined, as shell_ang.
template <int D>
BITE_SIMD_INLINE void shell_ang_rt(int l, bool sph, vd x, vd y, vd z, const vd* R, int ncontr, vd* obuf,
                                   std::size_t nbf_out, std::size_t col) {
  constexpr int nc = ao_ncomp(D);
  const int nf = sph ? nsph(l) : ncart(l);
  vd cart[nc][kMaxCart], sbuf[nc][kMaxSph];
  vd px[max_angular_momentum + 1], py[max_angular_momentum + 1], pz[max_angular_momentum + 1];
  px[0] = py[0] = pz[0] = simd::set1(1.0);
  const vd zero = simd::set1(0.0);
  for (int n = 1; n <= l; ++n) {
    px[n] = px[n - 1] * x;
    py[n] = py[n - 1] * y;
    pz[n] = pz[n - 1] * z;
  }
  int idx = 0;
  for (int i = l; i >= 0; --i)
    for (int j = l - i; j >= 0; --j, ++idx) {
      const int k = l - i - j;
      cart[0][idx] = px[i] * py[j] * pz[k];
      if constexpr (D >= 1) {
        const vd dx = i ? simd::set1(i) * px[i - 1] : zero, dy = j ? simd::set1(j) * py[j - 1] : zero,
                 dz = k ? simd::set1(k) * pz[k - 1] : zero;
        cart[1][idx] = dx * py[j] * pz[k];
        cart[2][idx] = px[i] * dy * pz[k];
        cart[3][idx] = px[i] * py[j] * dz;
        if constexpr (D >= 2) {
          cart[4][idx] = i > 1 ? simd::set1(i * (i - 1)) * px[i - 2] * py[j] * pz[k] : zero;
          cart[5][idx] = dx * dy * pz[k];
          cart[6][idx] = dx * py[j] * dz;
          cart[7][idx] = j > 1 ? px[i] * simd::set1(j) * simd::set1(j - 1) * py[j - 2] * pz[k] : zero;
          cart[8][idx] = px[i] * dy * dz;
          cart[9][idx] = k > 1 ? px[i] * py[j] * simd::set1(k) * simd::set1(k - 1) * pz[k - 2] : zero;
          if constexpr (D >= 3) {
            vd fx[4], fy[4], fz[4];
            fac1d_rt(i, px, fx);
            fac1d_rt(j, py, fy);
            fac1d_rt(k, pz, fz);
            cart_d3<kMaxCart>(fx, fy, fz, cart, idx);
          }
        }
      }
    }
  if (sph) {
    const math::Cart2SphRow* srow = math::cart2sph_sparse(l);
    for (int c = 0; c < nc; ++c)
      for (int m = 0; m < nf; ++m) {
        vd v = zero;
        for (int t = 0; t < srow[m].count; ++t) v += simd::set1(srow[m].val[t]) * cart[c][srow[m].idx[t]];
        sbuf[c][m] = v;
      }
    shell_out<D, kMaxSph>(sbuf, nf, x, y, z, R, ncontr, obuf, nbf_out, col);
  } else {
    shell_out<D, kMaxCart>(cart, nf, x, y, z, R, ncontr, obuf, nbf_out, col);
  }
}

// The buffers of eval, kept in the calling thread's ThreadState so that release_memory() frees them.
struct AoWork final : drv::Retained {
  struct ExpKey {
    std::uint64_t k[4];  // centre x, y, z and exponent, bit patterns
    std::uint32_t pos, stamp;
  };
  std::vector<vd> radial, obuf, ecache;
  std::vector<int> eplan;             // per primitive of the shell list, see plan_exp
  std::vector<unsigned char> sreuse;  // per shell of the list: 1 if eplan has a non-zero entry for it
  std::vector<ExpKey> etab;           // open-addressing hash table of plan_exp, entries valid when stamp matches
  std::uint32_t stamp = 0;
  std::size_t doubles() const noexcept override {
    return (radial.capacity() + obuf.capacity() + ecache.capacity()) * W +
           (eplan.capacity() * sizeof(int) + sreuse.capacity() + etab.capacity() * sizeof(ExpKey) + sizeof(double) -
            1) / sizeof(double);
  }
};

/// Reuse plan of the exponentials of one shell list: w.eplan[q] for primitive q (shells in list order, primitives
/// in order) is 0 (compute), 2 * (slot + 1) (compute and keep in ecache[slot]) or 2 * (slot + 1) + 1 (load
/// ecache[slot]: an earlier primitive of the list has the same centre and exponent, bit for bit). Returns the
/// number of slots; if > 0, w.sreuse[s] tells whether shell s of the list has any non-zero entry. One pass over the
/// shells, O(primitives) per call; the hash table only grows (and the pass restarts) when a list is longer than any
/// before on this thread.
std::size_t plan_exp(const Basis& basis, const std::size_t* shells, std::size_t nsh, AoWork& w) {
  if (w.etab.empty()) w.etab.assign(256, AoWork::ExpKey{});
  if (++w.stamp == 0) {  // wrapped: clear the stale stamps
    for (AoWork::ExpKey& e : w.etab) e.stamp = 0;
    w.stamp = 1;
  }
  const std::size_t mask = w.etab.size() - 1;
  std::size_t nslot = 0, q = 0;
  w.eplan.clear();
  for (std::size_t s = 0; s < nsh; ++s) {
    const ShellView sh = basis.shell(shells ? shells[s] : s);
    if (2 * (q + static_cast<std::size_t>(sh.nprim)) > w.etab.size()) {  // load factor 1/2: grow, start again
      w.etab.assign(2 * w.etab.size(), AoWork::ExpKey{});
      w.stamp = 0;
      return plan_exp(basis, shells, nsh, w);
    }
    w.eplan.resize(q + static_cast<std::size_t>(sh.nprim), 0);
    const std::uint64_t c0 = std::bit_cast<std::uint64_t>(sh.center[0]);
    const std::uint64_t c1 = std::bit_cast<std::uint64_t>(sh.center[1]);
    const std::uint64_t c2 = std::bit_cast<std::uint64_t>(sh.center[2]);
    const std::uint64_t hc = (c0 * 0x9E3779B97F4A7C15ull) ^ (c1 * 0xC2B2AE3D27D4EB4Full) ^ (c2 * 0x165667B19E3779F9ull);
    for (int p = 0; p < sh.nprim; ++p, ++q) {
      const std::uint64_t a = std::bit_cast<std::uint64_t>(sh.exps[p]);
      std::uint64_t h = hc ^ (a * 0xFF51AFD7ED558CCDull);
      h ^= h >> 29;
      for (std::size_t i = static_cast<std::size_t>(h) & mask;; i = (i + 1) & mask) {
        AoWork::ExpKey& e = w.etab[i];
        if (e.stamp != w.stamp) {
          e = AoWork::ExpKey{{c0, c1, c2, a}, static_cast<std::uint32_t>(q), w.stamp};
          break;
        }
        if (e.k[0] == c0 && e.k[1] == c1 && e.k[2] == c2 && e.k[3] == a) {
          int& first = w.eplan[e.pos];
          if (first == 0) first = 2 * static_cast<int>(++nslot);
          w.eplan[q] = first + 1;
          break;
        }
      }
    }
  }
  if (nslot > 0) {  // the plain loop does not read sreuse
    w.sreuse.assign(nsh, 0);
    q = 0;
    for (std::size_t s = 0; s < nsh; ++s) {
      const int np_s = basis.shell(shells ? shells[s] : s).nprim;
      for (int p = 0; p < np_s; ++p, ++q) w.sreuse[s] |= w.eplan[q] != 0 ? 1 : 0;
    }
  }
  return nslot;
}

// The values of one batch go to a [comp][column] buffer of vectors first and leave it row by row with
// whole-vector stores (store_block). Reuse: the exponentials follow work.eplan / work.sreuse (plan_exp); without
// it every primitive computes its own.
template <int D, bool Reuse>
BITE_SIMD_INLINE void batch_loop(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out,
                                 std::size_t npts, const double* pts, double* out, AoWork& work) {
  constexpr int nc = ao_ncomp(D);
  const bool sph = basis.angular() == Angular::Spherical;
  const std::size_t plane = npts * nbf_out;
  std::vector<vd>& radial = work.radial;  // R0, R1, R2 (R3) per contraction
  std::vector<vd>& obuf = work.obuf;      // [comp][column] of one batch
  const int* const eplan = work.eplan.data();
  const unsigned char* const sreuse = work.sreuse.data();
  vd* const ecache = work.ecache.data();
  const vd zero = simd::set1(0.0);

  for (std::size_t g0 = 0; g0 < npts; g0 += W) {
    const int nv = static_cast<int>(std::min<std::size_t>(W, npts - g0));
    vd X, Y, Z;
    {
      alignas(64) double bx[W], by[W], bz[W];
      for (int l = 0; l < W; ++l) {
        const double* p = pts + 3 * (g0 + static_cast<std::size_t>(std::min(l, nv - 1)));
        bx[l] = p[0];
        by[l] = p[1];
        bz[l] = p[2];
      }
      X = simd::load(bx);
      Y = simd::load(by);
      Z = simd::load(bz);
    }
    double* rows = out + g0 * nbf_out;
    std::size_t col = 0;
    const int* ep = eplan;  // reuse plan of the primitives of shell s
    for (std::size_t s = 0; s < nsh; ++s) {
      const ShellView sh = basis.shell(shells ? shells[s] : s);
      const vd x = X - simd::set1(sh.center[0]), y = Y - simd::set1(sh.center[1]), z = Z - simd::set1(sh.center[2]);
      const vd r2 = x * x + y * y + z * z;

      // radial sums; exp_of(p, a) gives exp(-a r^2) of primitive p, computed or taken from ecache
      vd* R = radial.data();
      std::fill(R, R + kNr<D> * sh.ncontr, zero);
      const auto radial_sums = [&](auto exp_of) BITE_LAMBDA_INLINE {
        for (int p = 0; p < sh.nprim; ++p) {
          const double a = sh.exps[p];
          const vd e = exp_of(p, a);
          if constexpr (D == 0) {
            for (int k = 0; k < sh.ncontr; ++k) R[3 * k] += simd::set1(sh.coefs[k * sh.nprim + p]) * e;
          } else if constexpr (D >= 3) {
            const vd e1 = simd::set1(-2.0 * a) * e, e2 = simd::set1(4.0 * a * a) * e, e3 = simd::set1(-8.0 * a * a * a) * e;
            for (int k = 0; k < sh.ncontr; ++k) {
              const vd c = simd::set1(sh.coefs[k * sh.nprim + p]);
              R[4 * k] += c * e;
              R[4 * k + 1] += c * e1;
              R[4 * k + 2] += c * e2;
              R[4 * k + 3] += c * e3;
            }
          } else {
            const vd e1 = simd::set1(-2.0 * a) * e, e2 = simd::set1(4.0 * a * a) * e;
            for (int k = 0; k < sh.ncontr; ++k) {
              const vd c = simd::set1(sh.coefs[k * sh.nprim + p]);
              R[3 * k] += c * e;
              R[3 * k + 1] += c * e1;
              R[3 * k + 2] += c * e2;
            }
          }
        }
      };
      // shells without repeated primitives keep the plain loop (no per-primitive branch)
      if (Reuse && sreuse[s]) {
        radial_sums([&](int p, double a) BITE_LAMBDA_INLINE {
          const int code = ep[p];
          if (code & 1) return ecache[(code >> 1) - 1];
          const vd e = kernel::exp_neg(simd::set1(a) * r2);
          if (code != 0) ecache[(code >> 1) - 1] = e;
          return e;
        });
      } else {
        radial_sums([&](int, double a) BITE_LAMBDA_INLINE { return kernel::exp_neg(simd::set1(a) * r2); });
      }

      // angular polynomial, its derivatives, cart->sph and the output of every contraction
      vd* ob = obuf.data();
      switch (sh.l) {
        case 0: shell_ang<D, 0>(sph, x, y, z, R, sh.ncontr, ob, nbf_out, col); break;
        case 1: shell_ang<D, 1>(sph, x, y, z, R, sh.ncontr, ob, nbf_out, col); break;
        case 2: shell_ang<D, 2>(sph, x, y, z, R, sh.ncontr, ob, nbf_out, col); break;
        case 3: shell_ang<D, 3>(sph, x, y, z, R, sh.ncontr, ob, nbf_out, col); break;
        case 4: shell_ang<D, 4>(sph, x, y, z, R, sh.ncontr, ob, nbf_out, col); break;
        case 5: shell_ang<D, 5>(sph, x, y, z, R, sh.ncontr, ob, nbf_out, col); break;
        case 6: shell_ang<D, 6>(sph, x, y, z, R, sh.ncontr, ob, nbf_out, col); break;
        default: shell_ang_rt<D>(sh.l, sph, x, y, z, R, sh.ncontr, ob, nbf_out, col); break;
      }
      static_assert(kLt == 6, "the switch above covers l = 0..kLt");
      col += static_cast<std::size_t>(sh.nfunc);
      if constexpr (Reuse) ep += sh.nprim;
    }
    for (int c = 0; c < nc; ++c) store_block(obuf.data() + c * nbf_out, nbf_out, nv, rows + c * plane, nbf_out);
  }
}

/// The batch loop with exponential reuse, out of line: inlining it next to the plain loop changed what clang
/// inlines into eval<D> (shell_ang<D, L> no longer inlined) and made basis sets without repeats up to 3 %
/// slower at deriv 0.
template <int D>
[[gnu::noinline]] void batch_loop_reuse(const Basis& basis, const std::size_t* shells, std::size_t nsh,
                                        std::size_t nbf_out, std::size_t npts, const double* pts, double* out,
                                        AoWork& work) {
  batch_loop<D, true>(basis, shells, nsh, nbf_out, npts, pts, out, work);
}

template <int D>
void eval(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out, std::size_t npts,
          const double* pts, double* out) {
  constexpr int nc = ao_ncomp(D);
  drv::detail::StateLease lease;  // the calling thread's kept state (a fresh one inside a driver task)
  drv::ThreadState& st = lease.get();
  if (!st.ao) st.ao = std::make_unique<AoWork>();
  AoWork& work = static_cast<AoWork&>(*st.ao);
  work.radial.resize(kNr<D> * static_cast<std::size_t>(std::max(1, basis.max_ncontr())));
  work.obuf.resize(nc * nbf_out);
  const std::size_t nslot = plan_exp(basis, shells, nsh, work);
  if (nslot > 0) {
    work.ecache.resize(nslot);
    batch_loop_reuse<D>(basis, shells, nsh, nbf_out, npts, pts, out, work);
  } else {
    batch_loop<D, false>(basis, shells, nsh, nbf_out, npts, pts, out, work);
  }
}

void eval(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out, std::size_t npts,
          const double* pts, int deriv, double* out) {
  switch (deriv) {
    case 0: return eval<0>(basis, shells, nsh, nbf_out, npts, pts, out);
    case 1: return eval<1>(basis, shells, nsh, nbf_out, npts, pts, out);
    case 2: return eval<2>(basis, shells, nsh, nbf_out, npts, pts, out);
    case 3: return eval<3>(basis, shells, nsh, nbf_out, npts, pts, out);
    default: throw std::invalid_argument("bite::ao_values: deriv must be 0, 1, 2 or 3");
  }
}

}  // namespace

std::size_t ao_nbf(const Basis& basis, std::span<const std::size_t> shells) {
  std::size_t n = 0;
  for (std::size_t s : shells) {
    if (s >= basis.nshell()) throw std::out_of_range("bite::ao_nbf: shell index out of range");
    n += static_cast<std::size_t>(basis.shell(s).nfunc);
  }
  return n;
}

void ao_values(const Basis& basis, std::size_t npts, const double* points, int deriv, double* out) {
  eval(basis, nullptr, basis.nshell(), basis.nbf(), npts, points, deriv, out);
}

void ao_values(const Basis& basis, std::span<const std::size_t> shells, std::size_t npts, const double* points,
               int deriv, double* out) {
  eval(basis, shells.data(), shells.size(), ao_nbf(basis, shells), npts, points, deriv, out);
}

// Radius bound. chi = S g with g = sum_p c_p G_p, G_p = exp(-a_p r^2), S homogeneous of degree l. For a
// derivative alpha of order n (Leibniz, sum over beta <= alpha of C(alpha,beta) = C(n,k) for |beta| = k):
//   |d^alpha chi| <= sum_p |c_p| G_p sum_k C(n,k) Sb_k r^(l-k) q_(n-k)(a_p, r),
// where Sb_0 = angular factor of the value bound, Sb_k = Cabs l!/(l-k)! (k <= l; a monomial differentiated k times
// has a coefficient of at most l!/(l-k)! and is at most r^(l-k); Cabs = 1 cartesian, the largest row sum of |C| of
// the cart->sph table spherical), and q_m bounds every |d^gamma G / G|, |gamma| = m, with |x_i| <= r: the
// derivative of exp(-a x^2) is (-sqrt a)^k H_k(sqrt a x) G, and |H_k| is below the polynomial with absolute
// coefficients, giving q_0 = 1, q_1 = 2 a r, q_2 = 4 a^2 r^2 + 2 a, q_3 = 8 a^3 r^3 + 12 a^2 r (H_3 = 8t^3 - 12t; the
// mixed orders give products of lower ones, (4 a^2 r^2 + 2 a) 2 a r and (2 a r)^3, both below q_3). All terms are
// c a^j r^m G_p, which decrease beyond sqrt(m / 2a) <= sqrt((l + deriv) / 2 amin), and are at most
// c a^j (m/2a)^(m/2) e^(-m/2) everywhere. The terms of orders 0..2 are those of before deriv 3 (same radii).
std::vector<double> ao_shell_radii(const Basis& basis, double threshold, int deriv) {
  if (deriv < 0 || deriv > 3) throw std::invalid_argument("bite::ao_shell_radii: deriv must be 0, 1, 2 or 3");
  // the outward search below only ends once the bound drops under threshold
  if (!(threshold > 0.0) || !std::isfinite(threshold))
    throw std::invalid_argument("bite::ao_shell_radii: threshold must be finite and > 0");
  constexpr double four_pi = 12.566370614359172954;
  struct Term {
    double coef;
    int j, m;  // coef * a^j * r^m * G
  };
  std::vector<double> radii(basis.nshell());
  std::vector<double> cmax;
  std::vector<Term> terms[4];
  for (std::size_t s = 0; s < basis.nshell(); ++s) {
    const ShellView sh = basis.shell(s);
    cmax.assign(static_cast<std::size_t>(sh.nprim), 0.0);
    double amin = sh.exps[0];
    for (int p = 0; p < sh.nprim; ++p) {
      amin = std::min(amin, sh.exps[p]);
      for (int k = 0; k < sh.ncontr; ++k) cmax[p] = std::max(cmax[p], std::abs(sh.coefs[k * sh.nprim + p]));
    }
    // |Y_lm| <= sqrt((2l+1)/4pi); a cartesian monomial is at most r^l
    const bool sph = basis.angular() == Angular::Spherical;
    const double ang = sph ? std::sqrt((2 * sh.l + 1) / four_pi) : 1.0;
    double cabs = 1.0;
    if (sph) {
      const math::Cart2SphRow* rows = math::cart2sph_sparse(sh.l);
      cabs = 0.0;
      for (int m = 0; m < sh.nfunc_per_contr; ++m) {
        double sum = 0.0;
        for (int t = 0; t < rows[m].count; ++t) sum += std::abs(rows[m].val[t]);
        cabs = std::max(cabs, sum);
      }
    }
    for (int n = 0; n <= deriv; ++n) {
      terms[n].clear();
      double binom = 1.0, fall = 1.0;  // C(n,k), l!/(l-k)!
      for (int k = 0; k <= std::min(n, sh.l); ++k) {
        if (k > 0) {
          binom = binom * (n - k + 1) / k;
          fall *= sh.l - k + 1;
        }
        const double sk = k == 0 ? ang : cabs * fall;
        const int mq = n - k;  // order of the Gaussian derivative
        if (mq == 0) terms[n].push_back({binom * sk, 0, sh.l - k});
        else if (mq == 1) terms[n].push_back({binom * sk * 2.0, 1, sh.l - k + 1});
        else if (mq == 2) {
          terms[n].push_back({binom * sk * 4.0, 2, sh.l - k + 2});
          terms[n].push_back({binom * sk * 2.0, 1, sh.l - k});
        } else {
          terms[n].push_back({binom * sk * 8.0, 3, sh.l - k + 3});
          terms[n].push_back({binom * sk * 12.0, 2, sh.l - k + 1});
        }
      }
    }
    const auto bound = [&](double r) {
      double V[4] = {0.0, 0.0, 0.0, 0.0};  // sum_p cmax a^j exp(-a r^2)
      for (int p = 0; p < sh.nprim; ++p) {
        const double e = std::exp(-sh.exps[p] * r * r), a = sh.exps[p], pa[4] = {1.0, a, a * a, a * a * a};
        for (int j = 0; j <= 3; ++j) V[j] += cmax[p] * pa[j] * e;
      }
      double best = 0.0;
      for (int n = 0; n <= deriv; ++n) {
        double acc = 0.0;
        for (const Term& t : terms[n]) acc += t.coef * std::pow(r, t.m) * V[t.j];
        best = std::max(best, acc);
      }
      return best;
    };
    // every term decreases beyond sqrt(m/2a), so the bound decreases beyond r0
    const double r0 = std::sqrt((sh.l + deriv) / (2.0 * amin));
    if (!(bound(r0) >= threshold)) {
      // below threshold from r0 on; inside r0 each term is at most its value at its own maximum
      double peak = 0.0;
      for (int n = 0; n <= deriv; ++n) {
        double acc = 0.0;
        for (const Term& t : terms[n]) {
          double v = 0.0;
          for (int p = 0; p < sh.nprim; ++p) {
            const double a = sh.exps[p], pa[4] = {1.0, a, a * a, a * a * a};
            v += cmax[p] * pa[t.j] * std::pow(std::sqrt(t.m / (2.0 * a)), t.m) * std::exp(-0.5 * t.m);
          }
          acc += t.coef * v;
        }
        peak = std::max(peak, acc);
      }
      radii[s] = peak < threshold ? 0.0 : r0;
      continue;
    }
    double lo = r0, hi = std::max(2.0 * r0, 1.0);
    while (bound(hi) >= threshold) { lo = hi; hi *= 2.0; }
    for (int it = 0; it < 60; ++it) {
      const double mid = 0.5 * (lo + hi);
      (bound(mid) >= threshold ? lo : hi) = mid;
    }
    radii[s] = hi;
  }
  return radii;
}

}  // namespace bite
