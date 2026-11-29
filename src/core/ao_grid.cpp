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
// stored). The values of a batch are written straight into a per-thread [comp][column] buffer of vectors
// and leave it once per batch, row by row, through 4 x 4 register transposes (store_block). Writing the
// per-shell results to a stack array and extracting them lane by lane into the rows was half the run time
// at deriv 1 and 2 (sections switched off in turn, 2026-11-28); the transposes alone, without writing
// straight into the buffer, were neutral (2026-11-26 and 2026-11-28). Also measured neutral: skipping
// primitives whose exponential underflows in every lane.
// CART->SPH. For l <= 3 (spherical basis) the transform is hard-coded (sph_hc): the same non-zeros of
// math/cart2sph_tables.inc, in the same order, accumulated left to right, so every value equals the generic
// sparse-table loop of drv::ao_values_v0 bit for bit (the generic loop starts from +0, so a result that is
// -0 here is +0 there; no other difference). l >= 4 and cartesian shells use the generic loop.
// shortcut: l >= 4 cart->sph is the generic sparse-table loop, exponentials are about 10 % at deriv 2;
// extend sph_hc to l = 4 if g functions become common in the target basis sets.
#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>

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

/// Spherical components of one shell from its cartesian ones, l = 0..3, constants and order of
/// math/cart2sph_tables.inc (rows m = -l..l, non-zeros in column order).
template <int L>
inline void sph_hc(const vd* c, vd* s) {
  const auto K = [](double v) { return simd::set1(v); };
  if constexpr (L == 0) {
    s[0] = K(0.28209479177387814) * c[0];
  } else if constexpr (L == 1) {
    s[0] = K(0.48860251190291992) * c[1];
    s[1] = K(0.48860251190291992) * c[2];
    s[2] = K(0.48860251190291992) * c[0];
  } else if constexpr (L == 2) {
    s[0] = K(1.0925484305920792) * c[1];
    s[1] = K(1.0925484305920792) * c[4];
    s[2] = K(-0.31539156525251999) * c[0] + K(-0.31539156525251999) * c[3] + K(0.63078313050503998) * c[5];
    s[3] = K(1.0925484305920792) * c[2];
    s[4] = K(0.54627421529603959) * c[0] + K(-0.54627421529603959) * c[3];
  } else {
    s[0] = K(1.7701307697799304) * c[1] + K(-0.59004358992664352) * c[6];
    s[1] = K(2.8906114426405543) * c[4];
    s[2] = K(-0.45704579946446572) * c[1] + K(-0.45704579946446572) * c[6] + K(1.8281831978578629) * c[8];
    s[3] = K(-1.1195289977703462) * c[2] + K(-1.1195289977703462) * c[7] + K(0.7463526651802308) * c[9];
    s[4] = K(-0.45704579946446572) * c[0] + K(-0.45704579946446572) * c[3] + K(1.8281831978578629) * c[5];
    s[5] = K(1.4453057213202771) * c[2] + K(-1.4453057213202771) * c[7];
    s[6] = K(0.59004358992664352) * c[0] + K(-1.7701307697799304) * c[3];
  }
}

// The two buffers of eval, kept in the calling thread's ThreadState so that release_memory() frees them.
struct AoWork final : drv::Retained {
  std::vector<vd> radial, obuf;
  std::size_t doubles() const noexcept override { return (radial.capacity() + obuf.capacity()) * W; }
};

// The values of one batch go to a [comp][column] buffer of vectors first and leave it row by row with
// whole-vector stores (store_block).
template <int D, bool HC>
void eval(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out, std::size_t npts,
          const double* pts, double* out) {
  constexpr int nc = ao_ncomp(D);
  const bool sph = basis.angular() == Angular::Spherical;
  const std::size_t plane = npts * nbf_out;
  drv::detail::StateLease lease;  // the calling thread's kept state (a fresh one inside a driver task)
  drv::ThreadState& st = lease.get();
  if (!st.ao) st.ao = std::make_unique<AoWork>();
  AoWork& work = static_cast<AoWork&>(*st.ao);
  std::vector<vd>& radial = work.radial;  // R0, R1, R2 per contraction
  radial.resize(3 * static_cast<std::size_t>(std::max(1, basis.max_ncontr())));
  std::vector<vd>& obuf = work.obuf;  // [comp][column] of one batch
  obuf.resize(nc * nbf_out);
  vd cart[nc][kMaxCart], sbuf[nc][kMaxSph];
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
      if (sph && HC && l <= 3) {
        for (int c = 0; c < nc; ++c) switch (l) {
            case 0: sph_hc<0>(cart[c], sbuf[c]); break;
            case 1: sph_hc<1>(cart[c], sbuf[c]); break;
            case 2: sph_hc<2>(cart[c], sbuf[c]); break;
            default: sph_hc<3>(cart[c], sbuf[c]); break;
          }
      } else if (sph) {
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
        vd* op[nc];  // writes straight into the batch buffer
        for (int c = 0; c < nc; ++c) op[c] = obuf.data() + c * nbf_out + ck;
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
      }
      col += static_cast<std::size_t>(sh.nfunc);
    }
    for (int c = 0; c < nc; ++c) store_block(obuf.data() + c * nbf_out, nbf_out, nv, rows + c * plane, nbf_out);
  }
}

void eval(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out, std::size_t npts,
          const double* pts, int deriv, double* out, bool hc = true) {
  switch (deriv) {
    case 0: return hc ? eval<0, true>(basis, shells, nsh, nbf_out, npts, pts, out) : eval<0, false>(basis, shells, nsh, nbf_out, npts, pts, out);
    case 1: return hc ? eval<1, true>(basis, shells, nsh, nbf_out, npts, pts, out) : eval<1, false>(basis, shells, nsh, nbf_out, npts, pts, out);
    case 2: return hc ? eval<2, true>(basis, shells, nsh, nbf_out, npts, pts, out) : eval<2, false>(basis, shells, nsh, nbf_out, npts, pts, out);
    default: throw std::invalid_argument("bite::ao_values: deriv must be 0, 1 or 2");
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

namespace drv {
/// The generic sparse-table cart->sph loop for every l (the code before sph_hc); for the old/new bench cases.
void ao_values_v0(const Basis& basis, std::span<const std::size_t> shells, std::size_t npts, const double* points,
                  int deriv, double* out);
void ao_values_v0(const Basis& basis, std::span<const std::size_t> shells, std::size_t npts, const double* points,
                  int deriv, double* out) {
  eval(basis, shells.data(), shells.size(), ao_nbf(basis, shells), npts, points, deriv, out, false);
}
}  // namespace drv

// Radius bound. chi = S g with g = sum_p c_p G_p, G_p = exp(-a_p r^2), S homogeneous of degree l. For a
// derivative alpha of order n (Leibniz, sum over beta <= alpha of C(alpha,beta) = C(n,k) for |beta| = k):
//   |d^alpha chi| <= sum_p |c_p| G_p sum_k C(n,k) Sb_k r^(l-k) q_(n-k)(a_p, r),
// where Sb_0 = angular factor of the value bound, Sb_k = Cabs l!/(l-k)! (k <= l; a monomial differentiated k times
// has a coefficient of at most l!/(l-k)! and is at most r^(l-k); Cabs = 1 cartesian, the largest row sum of |C| of
// the cart->sph table spherical), and q_m bounds every |d^gamma G / G|, |gamma| = m, with |x_i| <= r: the
// derivative of exp(-a x^2) is (-sqrt a)^k H_k(sqrt a x) G, and |H_k| is below the polynomial with absolute
// coefficients, giving q_0 = 1, q_1 = 2 a r, q_2 = 4 a^2 r^2 + 2 a. All terms are c a^j r^m G_p, which decrease
// beyond sqrt(m / 2a) <= sqrt((l + deriv) / 2 amin), and are at most c a^j (m/2a)^(m/2) e^(-m/2) everywhere.
std::vector<double> ao_shell_radii(const Basis& basis, double threshold, int deriv) {
  if (deriv < 0 || deriv > 2) throw std::invalid_argument("bite::ao_shell_radii: deriv must be 0, 1 or 2");
  constexpr double four_pi = 12.566370614359172954;
  struct Term {
    double coef;
    int j, m;  // coef * a^j * r^m * G
  };
  std::vector<double> radii(basis.nshell());
  std::vector<double> cmax;
  std::vector<Term> terms[3];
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
        else {
          terms[n].push_back({binom * sk * 4.0, 2, sh.l - k + 2});
          terms[n].push_back({binom * sk * 2.0, 1, sh.l - k});
        }
      }
    }
    const auto bound = [&](double r) {
      double V[3] = {0.0, 0.0, 0.0};  // sum_p cmax a^j exp(-a r^2)
      for (int p = 0; p < sh.nprim; ++p) {
        const double e = std::exp(-sh.exps[p] * r * r), a = sh.exps[p], pa[3] = {1.0, a, a * a};
        for (int j = 0; j <= 2; ++j) V[j] += cmax[p] * pa[j] * e;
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
            const double a = sh.exps[p], pa[3] = {1.0, a, a * a};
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
