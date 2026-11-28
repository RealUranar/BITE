// Basis-function values and derivatives on grid points (bite/grid.hpp).
//
// chi = S(x,y,z) g(r^2): S = angular polynomial (monomial or solid harmonic), g = sum_p c_p exp(-a_p r^2).
// With R0 = g, R1 = sum_p c_p (-2 a_p) e_p, R2 = sum_p c_p (4 a_p^2) e_p (so dg/dx = x R1):
//   d_x chi  = S_x R0 + S x R1
//   d_xy chi = S_xy R0 + (S_x y + S_y x) R1 + S x y R2
//   d_xx chi = S_xx R0 + 2 S_x x R1 + S (R1 + x^2 R2)
// The polynomial and its derivatives are transformed to spherical once per point and shell; the
// contractions then only differ in R0, R1, R2.
//
// Vectorised over points: batches of simd::width points in the outer loop (the output rows of a batch are
// written front to back), shells inner, exp by the vector exp of simd_exp.hpp. Every output element is the
// same sequence of operations as the scalar formulas above (no contraction, same association), so results
// differ from a scalar evaluation only through exp (<= 2 ulp), and component c does not depend on the
// derivative order requested. A tail batch repeats the last point in its unused lanes (computed, not
// stored). The values of a batch are written straight into a thread_local [comp][column] buffer of vectors
// and leave it once per batch, row by row, through 4 x 4 register transposes (store_block). Writing the
// per-shell results to a stack array and extracting them lane by lane into the rows was half the run time
// at deriv 1 and 2 (sections switched off in turn, 2026-11-28); the transposes alone, without writing
// straight into the buffer, were neutral (2026-11-26 and 2026-11-28). Also measured neutral: skipping
// primitives whose exponential underflows in every lane.
// shortcut: cart->sph is the generic sparse-table loop per component (about 8 % at deriv 2 after the store
// change, exponentials about 10 %); hard-coded transforms for small l might gain a few per cent.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bite/grid.hpp"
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
#if BITE_SIMD_WIDTH == 4 && defined(__clang__)
  if (nv == 4)
    for (; m + 4 <= n; m += 4) {
      const vd a = v[m], b = v[m + 1], c = v[m + 2], d = v[m + 3];
      const vd t0 = __builtin_shufflevector(a, b, 0, 4, 2, 6), t1 = __builtin_shufflevector(a, b, 1, 5, 3, 7);
      const vd t2 = __builtin_shufflevector(c, d, 0, 4, 2, 6), t3 = __builtin_shufflevector(c, d, 1, 5, 3, 7);
      simd::store(dst + m, __builtin_shufflevector(t0, t2, 0, 1, 4, 5));
      simd::store(dst + stride + m, __builtin_shufflevector(t1, t3, 0, 1, 4, 5));
      simd::store(dst + 2 * stride + m, __builtin_shufflevector(t0, t2, 2, 3, 6, 7));
      simd::store(dst + 3 * stride + m, __builtin_shufflevector(t1, t3, 2, 3, 6, 7));
    }
#endif
  store_rows(v + m, static_cast<int>(n - m), nv, dst + m, stride);
}

// V0: the store path before 2026-11-28 (per shell, lane by lane); otherwise the values of one batch go to a
// [comp][column] buffer of vectors first and leave it row by row with whole-vector stores (store_block).
template <int D, bool V0>
void eval(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out, std::size_t npts,
          const double* pts, double* out) {
  constexpr int nc = ao_ncomp(D);
  const bool sph = basis.angular() == Angular::Spherical;
  const std::size_t plane = npts * nbf_out;
  thread_local std::vector<vd> radial;  // R0, R1, R2 per contraction
  radial.resize(3 * static_cast<std::size_t>(std::max(1, basis.max_ncontr())));
  thread_local std::vector<vd> obuf;  // [comp][column] of one batch (new path)
  if constexpr (!V0) obuf.resize(nc * nbf_out);
  vd cart[nc][kMaxCart], sbuf[nc][kMaxSph], o[nc][kMaxCart];
  vd px[max_angular_momentum + 1], py[max_angular_momentum + 1], pz[max_angular_momentum + 1];
  px[0] = py[0] = pz[0] = simd::set1(1.0);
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
    for (std::size_t s = 0; s < nsh; ++s) {
      const ShellView sh = basis.shell(shells ? shells[s] : s);
      const int l = sh.l, nf = sh.nfunc_per_contr;
      const vd x = X - simd::set1(sh.center[0]), y = Y - simd::set1(sh.center[1]), z = Z - simd::set1(sh.center[2]);
      const vd r2 = x * x + y * y + z * z;

      // radial sums
      vd* R = radial.data();
      std::fill(R, R + 3 * sh.ncontr, zero);
      for (int p = 0; p < sh.nprim; ++p) {
        const double a = sh.exps[p];
        const vd e = kernel::exp_neg(simd::set1(a) * r2);
        if constexpr (D == 0) {
          for (int k = 0; k < sh.ncontr; ++k) R[3 * k] += simd::set1(sh.coefs[k * sh.nprim + p]) * e;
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

      // angular polynomial and its derivatives, cartesian components in lexicographic order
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
      }
      const auto S = [&](int c, int m) { return sph ? sbuf[c][m] : cart[c][m]; };

      for (int k = 0; k < sh.ncontr; ++k) {
        const std::size_t ck = col + static_cast<std::size_t>(k) * static_cast<std::size_t>(nf);
        vd* op[nc];  // the new path writes straight into the batch buffer
        for (int c = 0; c < nc; ++c) op[c] = V0 ? o[c] : obuf.data() + c * nbf_out + ck;
        const vd R0 = R[3 * k], R1 = R[3 * k + 1], R2 = R[3 * k + 2];
        for (int m = 0; m < nf; ++m) {
          const vd s0 = S(0, m);
          op[0][m] = s0 * R0;
          if constexpr (D >= 1) {
            const vd sx = S(1, m), sy = S(2, m), sz = S(3, m);
            op[1][m] = sx * R0 + s0 * x * R1;
            op[2][m] = sy * R0 + s0 * y * R1;
            op[3][m] = sz * R0 + s0 * z * R1;
            if constexpr (D >= 2) {
              const vd two = simd::set1(2.0);
              op[4][m] = S(4, m) * R0 + two * sx * x * R1 + s0 * (R1 + x * x * R2);
              op[5][m] = S(5, m) * R0 + (sx * y + sy * x) * R1 + s0 * x * y * R2;
              op[6][m] = S(6, m) * R0 + (sx * z + sz * x) * R1 + s0 * x * z * R2;
              op[7][m] = S(7, m) * R0 + two * sy * y * R1 + s0 * (R1 + y * y * R2);
              op[8][m] = S(8, m) * R0 + (sy * z + sz * y) * R1 + s0 * y * z * R2;
              op[9][m] = S(9, m) * R0 + two * sz * z * R1 + s0 * (R1 + z * z * R2);
            }
          }
        }
        if constexpr (V0)
          for (int c = 0; c < nc; ++c) store_rows(o[c], nf, nv, rows + c * plane + ck, nbf_out);
      }
      col += static_cast<std::size_t>(sh.nfunc);
    }
    if constexpr (!V0)
      for (int c = 0; c < nc; ++c) store_block(obuf.data() + c * nbf_out, nbf_out, nv, rows + c * plane, nbf_out);
  }
}

template <bool V0>
void eval(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out, std::size_t npts,
          const double* pts, int deriv, double* out) {
  switch (deriv) {
    case 0: return eval<0, V0>(basis, shells, nsh, nbf_out, npts, pts, out);
    case 1: return eval<1, V0>(basis, shells, nsh, nbf_out, npts, pts, out);
    case 2: return eval<2, V0>(basis, shells, nsh, nbf_out, npts, pts, out);
    default: throw std::invalid_argument("bite::ao_values: deriv must be 0, 1 or 2");
  }
}

}  // namespace

namespace drv {
// shortcut: old path kept for the same-binary A/B in bite_bench; remove after the quiet timing run
void ao_values_v0(const Basis& basis, std::span<const std::size_t> shells, std::size_t npts, const double* points,
                  int deriv, double* out);
void ao_values_v0(const Basis& basis, std::span<const std::size_t> shells, std::size_t npts, const double* points,
                  int deriv, double* out) {
  eval<true>(basis, shells.data(), shells.size(), ao_nbf(basis, shells), npts, points, deriv, out);
}
}  // namespace drv

std::size_t ao_nbf(const Basis& basis, std::span<const std::size_t> shells) {
  std::size_t n = 0;
  for (std::size_t s : shells) {
    if (s >= basis.nshell()) throw std::out_of_range("bite::ao_nbf: shell index out of range");
    n += static_cast<std::size_t>(basis.shell(s).nfunc);
  }
  return n;
}

void ao_values(const Basis& basis, std::size_t npts, const double* points, int deriv, double* out) {
  eval<false>(basis, nullptr, basis.nshell(), basis.nbf(), npts, points, deriv, out);
}

void ao_values(const Basis& basis, std::span<const std::size_t> shells, std::size_t npts, const double* points,
               int deriv, double* out) {
  eval<false>(basis, shells.data(), shells.size(), ao_nbf(basis, shells), npts, points, deriv, out);
}

std::vector<double> ao_shell_radii(const Basis& basis, double threshold) {
  constexpr double four_pi = 12.566370614359172954;
  std::vector<double> radii(basis.nshell());
  std::vector<double> cmax;
  for (std::size_t s = 0; s < basis.nshell(); ++s) {
    const ShellView sh = basis.shell(s);
    cmax.assign(static_cast<std::size_t>(sh.nprim), 0.0);
    double amin = sh.exps[0];
    for (int p = 0; p < sh.nprim; ++p) {
      amin = std::min(amin, sh.exps[p]);
      for (int k = 0; k < sh.ncontr; ++k) cmax[p] = std::max(cmax[p], std::abs(sh.coefs[k * sh.nprim + p]));
    }
    // |Y_lm| <= sqrt((2l+1)/4pi); a cartesian monomial is at most r^l
    const double ang = basis.angular() == Angular::Spherical ? std::sqrt((2 * sh.l + 1) / four_pi) : 1.0;
    const auto bound = [&](double r) {
      double v = 0.0;
      for (int p = 0; p < sh.nprim; ++p) v += cmax[p] * std::exp(-sh.exps[p] * r * r);
      return ang * std::pow(r, sh.l) * v;
    };
    // every term r^l exp(-a r^2) decreases beyond sqrt(l/2a), so the bound decreases beyond r0
    const double r0 = std::sqrt(sh.l / (2.0 * amin));
    if (!(bound(r0) >= threshold)) {
      // below threshold from r0 on; inside r0 each term is at most its value at its own maximum
      double peak = 0.0;
      for (int p = 0; p < sh.nprim; ++p) {
        const double rp = std::sqrt(sh.l / (2.0 * sh.exps[p]));
        peak += cmax[p] * std::pow(rp, sh.l) * std::exp(-0.5 * sh.l);
      }
      radii[s] = ang * peak < threshold ? 0.0 : r0;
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
