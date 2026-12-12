// Four-centre electron-repulsion integrals (ab|cd): McMurchie-Davidson on shell-pair data
// (integrals/pair_data.hpp), early contraction in the Hermite basis, GEMM-shaped inner steps.
//
// Formula (exact prefactors; alpha = p q / (p + q); P from the bra pair ab, Q from the ket pair cd):
//   (ab|cd)[r_ab][r_cd] = sum_{k in ab, l in cd} 2 pi^(5/2) / (p_k q_l sqrt(p_k + q_l))
//        sum_{h, h'} E_ab[k][h][r_ab] (-1)^{|h_cd|} E_cd[l][h'][r_cd] R_{h+h'}(alpha_kl, P_k - Q_l)
// E_ab / E_cd carry the contraction coefficients (general contractions included) and cart->sph of both
// shells of each pair, so no later transformation or contraction step exists.
//
// Algorithm (one pair is the "outer" pair X, the other the "inner" pair Y; the choice minimises the
// flop count of the two products below; the block is transposed at the end where needed):
//   1. primitive-quartet screening: est_kl = bound_k bound_l sqrt(alpha_kl) (pair bounds: charge-like
//      size with Hermite weights, see pair_data.hpp; sqrt(alpha) ~ the largest Coulomb potential of
//      the smeared charge); quartets with est_kl < threshold * max est are skipped. An O(nX + nY)
//      pre-test (extreme bounds and exponents) skips the per-quartet test when nothing can be removed.
//   2. surviving (k, l) are batched (several outer primitives per batch when Y has few primitives):
//      R_{tuv}(alpha_kl, P_Y - P_X) for all of them with md::hermite_r_batch[_scaled] (SIMD over the batch;
//      scalar recursion for <= 3 lanes), then scaled per lane by the prefactor. Evaluating R at
//      P_Y - P_X gives (-1)^{|h+h'|} R(P_X - P_Y), so the ket sign reduces to (-1)^{|h|} on the outer
//      index h for either orientation (applied to the rows of W).
//   3. per outer primitive k (early contraction of the inner pair in the Hermite basis):
//        W_k[h][r_Y] = (-1)^{|h|} sum_{l, h'} R~_kl[h + h'] E_Y[l][h'][r_Y]
//      small blocks: a register-tiled kernel that reads R~ through a cached index plan directly (no
//      gathered matrix); large blocks (nherm_X * nherm_Y >= 700): explicit gather T_k[h][(l, h')] + dense
//      segmented GEMM (each gathered value reused for all column tiles); s-type single-row inner pair:
//      E_Y folded into the lane scale, W_k = sums over lanes; large blocks of generally contracted
//      inner pairs: the product runs over the coefficient-free E (ShellPairData::Eu) per lane and the
//      contraction weights are applied afterwards (ncontr_c * ncontr_d times fewer flops).
//   4. C[r_X][r_Y] += sum_{k, h} E_X[k][h][r_X] W_k[h][r_Y]   (one segmented GEMM over all outer
//      primitives of a batch, vectorised over r_Y or, transposed, over r_X; generally contracted large
//      outer pairs again through Eu_X and the weights).
//   The GEMMs use one register-tiled kernel (CW rows x 8 or 4 columns, math/simd.hpp vectors) that runs over
//   a list of (A, B) segments, so skipped primitives cost nothing and consecutive ones merge. Rows go in
//   near-equal blocks of up to 5 (8 columns) or 10 (4 columns) so that a tile has enough independent FMA chains.
//   The pre-test of step 1 reads the extremes the pair builder stored; StoredJK's orbit factor is applied
//   as the output scale when the block is written out.
//   Classes with L = 0 ((ss|ss), any contraction) use a direct path (Boys F_0 only, batched).
// Note: hot loops keep bounds in locals and use __restrict (clang-cl compiles with -fno-strict-aliasing).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "integrals/kernels.hpp"
#include "integrals/pair_data.hpp"
#include "math/boys.hpp"
#include "math/boys_simd.hpp"
#include "math/simd.hpp"
#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"
#include "md/hermite_box.hpp"
#include "md/hermite_scaled_batch.hpp"

namespace bite::kernel {

namespace {

constexpr double kTwoPi52 = 34.986836655249725693;  // 2 pi^(5/2)
constexpr int kMaxL = 10;                           // per shell
constexpr int kMaxLTotal = 40;                      // Boys function limit for la+lb+lc+ld
constexpr int kMaxLPair = 2 * kMaxL;
constexpr int kScalarLanes = 3;                    // batches with at most this many lanes: scalar R

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }
inline std::size_t r8(std::size_t n) noexcept { return (n + 7) & ~std::size_t{7}; }

// ---- 4-wide tiles on top of math/simd.hpp ---------------------------------------------------------
#if BITE_SIMD_WIDTH <= 4
constexpr int kNV = 4 / simd::width;
struct T4 {
  simd::vd v[kNV];
};
BITE_SIMD_INLINE T4 t4_load(const double* p) noexcept {
  T4 r;
  for (int i = 0; i < kNV; ++i) r.v[i] = simd::load(p + i * simd::width);
  return r;
}
BITE_SIMD_INLINE void t4_store(double* p, const T4& x) noexcept {
  for (int i = 0; i < kNV; ++i) simd::store(p + i * simd::width, x.v[i]);
}
BITE_SIMD_INLINE T4 t4_zero() noexcept {
  T4 r;
  for (int i = 0; i < kNV; ++i) r.v[i] = simd::set1(0.0);
  return r;
}
BITE_SIMD_INLINE void t4_fma(double a, const T4& b, T4& c) noexcept {
  const simd::vd va = simd::set1(a);
  for (int i = 0; i < kNV; ++i) c.v[i] = simd::fmadd(va, b.v[i], c.v[i]);
}
#else  // forced width 8: plain 4-wide arrays
struct T4 {
  double v[4];
};
inline T4 t4_load(const double* p) noexcept {
  T4 r;
  std::memcpy(r.v, p, sizeof r.v);
  return r;
}
inline void t4_store(double* p, const T4& x) noexcept { std::memcpy(p, x.v, sizeof x.v); }
inline T4 t4_zero() noexcept { return T4{{0.0, 0.0, 0.0, 0.0}}; }
inline void t4_fma(double a, const T4& b, T4& c) noexcept {
  for (int i = 0; i < 4; ++i) c.v[i] += a * b.v[i];
}
#endif

// ---- segmented GEMM ---------------------------------------------------------------------------------
// C[i][j] (+)= sum_s sum_{k < kn_s} A_s[i*ais + k*aks] B_s[k*ldb + j],  i < M, j < N (N % 4 == 0).
struct Seg {
  const double* a;
  const double* b;
  int kn;
};

template <int CW, int RW>
void gemm_tile(int nseg, const Seg* __restrict seg, std::size_t ais, std::size_t aks, std::size_t ldb,
               std::size_t i0, std::size_t j0, double* __restrict C, std::size_t ldc, bool acc) noexcept {
  T4 c[CW][RW];
  if (acc) {
    BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
      BITE_UNROLL_FULL for (int r = 0; r < RW; ++r) c[x][r] = t4_load(C + (i0 + sz(x)) * ldc + j0 + 4 * sz(r));
  } else {
    BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
      BITE_UNROLL_FULL for (int r = 0; r < RW; ++r) c[x][r] = t4_zero();
  }
  for (int s = 0; s < nseg; ++s) {
    const double* __restrict A = seg[s].a + i0 * ais;
    const double* __restrict B = seg[s].b + j0;
    const int kn = seg[s].kn;
    for (int k = 0; k < kn; ++k) {
      T4 b[RW];
      BITE_UNROLL_FULL for (int r = 0; r < RW; ++r) b[r] = t4_load(B + sz(k) * ldb + 4 * sz(r));
      BITE_UNROLL_FULL for (int x = 0; x < CW; ++x) {
        const double a = A[sz(x) * ais + sz(k) * aks];
        BITE_UNROLL_FULL for (int r = 0; r < RW; ++r) t4_fma(a, b[r], c[x][r]);
      }
    }
  }
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
    BITE_UNROLL_FULL for (int r = 0; r < RW; ++r) t4_store(C + (i0 + sz(x)) * ldc + j0 + 4 * sz(r), c[x][r]);
}

// Row blocking of the register tiles. Each accumulator is one FMA chain (4 cycles latency on current x86), so a tile
// keeps the FMA units busy only with about 8 of them, and the loads (CW broadcasts + RW vectors per step) must not
// exceed what the step issues. Rows go in near-equal blocks of at most 10 (4-column tiles, RW = 1) or 5 (8-column
// tiles, RW = 2) instead of blocks of 4 plus a 1-3 row remainder (1-3 chains). Each C element keeps its own FMA
// sequence, so the blocking does not change any result.
template <int RW>
constexpr int kRowCap = RW == 1 ? 10 : 5;
/// f(std::integral_constant<int, CW>, i0) for the row blocks of M rows
template <int RW, class F>
BITE_SIMD_INLINE void row_blocks(int M, F&& f) {
  constexpr int cap = kRowCap<RW>;
  const int nb = (M + cap - 1) / cap;
  for (int b = 0, i0 = 0; b < nb; ++b) {
    const int h = (M - i0 + (nb - b) - 1) / (nb - b);
    switch (h) {
      case 1: f(std::integral_constant<int, 1>{}, i0); break;
      case 2: f(std::integral_constant<int, 2>{}, i0); break;
      case 3: f(std::integral_constant<int, 3>{}, i0); break;
      case 4: f(std::integral_constant<int, 4>{}, i0); break;
      case 5: f(std::integral_constant<int, 5>{}, i0); break;
      default:
        if constexpr (cap > 5) {
          switch (h) {
            case 6: f(std::integral_constant<int, 6>{}, i0); break;
            case 7: f(std::integral_constant<int, 7>{}, i0); break;
            case 8: f(std::integral_constant<int, 8>{}, i0); break;
            case 9: f(std::integral_constant<int, 9>{}, i0); break;
            default: f(std::integral_constant<int, 10>{}, i0); break;
          }
        }
        break;
    }
    i0 += h;
  }
}

void gemm_seg(int M, int N, int nseg, const Seg* seg, std::size_t ais, std::size_t aks, std::size_t ldb, double* C,
              std::size_t ldc, bool acc) noexcept {
  const int N8 = N & ~7;
  for (int j0 = 0; j0 < N8; j0 += 8)
    row_blocks<2>(M, [&](auto cw, int i0) {
      gemm_tile<decltype(cw)::value, 2>(nseg, seg, ais, aks, ldb, sz(i0), sz(j0), C, ldc, acc);
    });
  if (N8 < N)
    row_blocks<1>(M, [&](auto cw, int i0) {
      gemm_tile<decltype(cw)::value, 1>(nseg, seg, ais, aks, ldb, sz(i0), sz(N8), C, ldc, acc);
    });
}

// ---- gather plans ---------------------------------------------------------------------------------
// For outer Hermite range box(LX) and inner box(LY):
//   idx[h*nhy + h'] = herm_index(t+t', u+u', v+v')   (h = (t,u,v) in box(LX), h' in box(LY))
//   sgn[h] = (-1)^(t+u+v)
// Built lazily per (LX, LY), cached for the process lifetime (lock-free lookup).
struct Plan4 {
  int nhx = 0, nhy = 0;
  std::vector<int> idx;
  std::vector<int> idxb;    // the same in box(LX + LY) layout (md/hermite_box.hpp; scalar R path)
  std::vector<double> sgn;  // (-1)^{|h|}, box(LX) order
};

std::atomic<const Plan4*> g_plans[kMaxLPair + 1][kMaxLPair + 1];
std::mutex g_plan_mutex;

const Plan4& plan4(int LX, int LY) {
  std::atomic<const Plan4*>& slot = g_plans[LX][LY];
  const Plan4* p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  std::lock_guard<std::mutex> lk(g_plan_mutex);
  p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  static std::vector<std::unique_ptr<Plan4>> storage;  // owns the plans (guarded by the mutex)
  storage.push_back(std::make_unique<Plan4>());
  Plan4* np = storage.back().get();
  np->nhx = md::nherm(LX);
  np->nhy = md::nherm(LY);
  np->idx.reserve(sz(np->nhx) * sz(np->nhy));
  for (int t = 0; t <= LX; ++t)
    for (int u = 0; u <= LX - t; ++u)
      for (int v = 0; v <= LX - t - u; ++v) {
        np->sgn.push_back(((t + u + v) & 1) ? -1.0 : 1.0);
        for (int t2 = 0; t2 <= LY; ++t2)
          for (int u2 = 0; u2 <= LY - t2; ++u2)
            for (int v2 = 0; v2 <= LY - t2 - u2; ++v2) {
              np->idx.push_back(md::herm_index(t + t2, u + u2, v + v2));
              np->idxb.push_back(md::box_index(LX + LY, t + t2, u + u2, v + v2));
            }
      }
  slot.store(np, std::memory_order_release);
  return *np;
}

static_assert(sizeof(Seg) % sizeof(double) == 0 && alignof(Seg) <= 64);

void check_pairs(const ShellPairData& ab, const ShellPairData& cd) {
  if (ab.one_centre || cd.one_centre)
    throw std::invalid_argument("bite::kernel::coulomb_4c: expects two-centre pair data (make_shell_pair_data)");
  if (ab.ang != cd.ang) throw std::invalid_argument("bite::kernel: pair data built for different Angular types");
  if (ab.L + cd.L > kMaxLTotal)
    throw std::invalid_argument("bite::kernel::coulomb_4c: la+lb+lc+ld exceeds the Boys function limit (40)");
}

// ---- primitive-quartet screening ----------------------------------------------------------------------
//   est_kl = bound_X[k] bound_Y[l] sqrt(alpha_kl); quartet kept iff est_kl >= thr * max_kl est_kl.
// Cheap pre-test (O(nX + nY)): with the extreme bounds and exponents of both pairs,
//   min est >= bmin_X bmin_Y sqrt(amin),  max est <= bmax_X bmax_Y sqrt(amax),
//   amin = pmin qmin / (pmin + qmin) (alpha grows with p and q), amax = min(pmax, qmax) (alpha < min(p, q)),
// so nothing can be removed if the lower bound already reaches thr times the upper one.
bool screening_needed(const ShellPairData& X, const ShellPairData& Y, double thr) noexcept {
  if (!(thr > 0.0) || sz(X.nprim) * sz(Y.nprim) <= 1) return false;
  auto ext = [](const ShellPairData& D, double& bmin, double& bmax, double& pmin, double& pmax) {
    if (D.ext_n == D.nprim && D.ext_p == D.p && D.ext_bound == D.bound) {  // stored by the pair builder
      bmin = D.ext_bmin;
      bmax = D.ext_bmax;
      pmin = D.ext_pmin;
      pmax = D.ext_pmax;
      return;
    }
    bmin = bmax = D.bound[0];
    pmin = pmax = D.p[0];
    for (int k = 1; k < D.nprim; ++k) {
      bmin = std::min(bmin, D.bound[k]);
      bmax = std::max(bmax, D.bound[k]);
      pmin = std::min(pmin, D.p[k]);
      pmax = std::max(pmax, D.p[k]);
    }
  };
  double bx0, bx1, px0, px1, by0, by1, py0, py1;
  ext(X, bx0, bx1, px0, px1);
  ext(Y, by0, by1, py0, py1);
  const double lower = bx0 * by0 * std::sqrt(px0 * py0 / (px0 + py0));
  const double upper = bx1 * by1 * std::sqrt(std::min(px1, py1));
  return lower < thr * upper * (1.0 + 1e-12);
}

// Survivor lists (X-major): cnt[k], list[k*nY + i]; est: scratch of nX*nY doubles. Returns the total.
int screen(const ShellPairData& X, const ShellPairData& Y, double thr, double* __restrict est, int* cnt,
           int* list) noexcept {
  const int nX = X.nprim, nY = Y.nprim;
  const double* __restrict q = Y.p;
  const double* __restrict bq = Y.bound;
  double emax = 0.0;
  for (int k = 0; k < nX; ++k) {
    const double p = X.p[k], bp = X.bound[k];
    double* __restrict e = est + sz(k) * sz(nY);
    for (int l = 0; l < nY; ++l) e[l] = bp * bq[l] * std::sqrt(p * q[l] / (p + q[l]));
    for (int l = 0; l < nY; ++l) emax = std::max(emax, e[l]);
  }
  const double cut = thr * emax;
  int total = 0;
  for (int k = 0; k < nX; ++k) {
    const double* e = est + sz(k) * sz(nY);
    int* li = list + sz(k) * sz(nY);
    int c = 0;
    for (int l = 0; l < nY; ++l)
      if (e[l] >= cut) li[c++] = l;
    cnt[k] = c;
    total += c;
  }
  return total;
}

// ---- (ss|ss) classes, any contraction ------------------------------------------------------------------
void coulomb_4c_ssss(const ShellPairData& ab, const ShellPairData& cd, double omega, double thr, Workspace& ws,
                     double* out) {
  const int nP = ab.nprim, nQ = cd.nprim;
  const int nab = ab.nrows, ncd = cd.nrows;
  const int nrpa = ab.nrows_pad, nrpc = cd.nrows_pad;
  if (nP == 1 && nQ == 1) {  // single primitive quartet: scalar, no workspace
    const double p = ab.p[0], q = cd.p[0];
    const double s = 1.0 / (p + q);
    const double x = ab.Px[0] - cd.Px[0], y = ab.Py[0] - cd.Py[0], z = ab.Pz[0] - cd.Pz[0];
    const double r2 = x * x + y * y + z * z;
    double f;
    if (omega == 0.0) {
      math::boys(0, p * q * s * r2, &f);
      f *= kTwoPi52 / (p * q) * std::sqrt(s);
    } else {
      md::hermite_seeds_scaled(0, p * q * s, r2, omega, kTwoPi52 / (p * q) * std::sqrt(s), &f);
    }
    for (int i = 0; i < nab; ++i) {
      const double ei = f * ab.E[i];
      for (int j = 0; j < ncd; ++j) out[sz(i) * sz(ncd) + sz(j)] = ei * cd.E[j];
    }
    return;
  }
  const bool scr = screening_needed(ab, cd, thr);
  const std::size_t nPQ = sz(nP) * sz(nQ);
  const std::size_t nn = r8(nPQ);
  Workspace::Scope scope(ws);
  double* base = ws.alloc(3 * nn + r8(sz(ncd)) + (scr ? nn + r8((sz(nP) + nPQ + 1) / 2) : 0));
  double* T = base;
  double* F = T + nn;
  double* F0 = F + nn;
  double* v = F0 + nn;
  double* est = v + r8(sz(ncd));
  int* cnt = scr ? reinterpret_cast<int*>(est + nn) : nullptr;
  int* list = scr ? cnt + nP : nullptr;
  const int n = scr ? screen(ab, cd, thr, est, cnt, list) : static_cast<int>(nPQ);
  // arguments: T = alpha |P - Q|^2, F = prefactor (omega = 0) or the scaled seed (omega != 0)
  {
    int i = 0;
    for (int k = 0; k < nP; ++k) {
      const double p = ab.p[k], Px = ab.Px[k], Py = ab.Py[k], Pz = ab.Pz[k];
      if (!scr && omega == 0.0) {
        double* __restrict t = T + i;
        double* __restrict f = F + i;
        const double* __restrict qq = cd.p;
        const double* __restrict qx = cd.Px;
        const double* __restrict qy = cd.Py;
        const double* __restrict qz = cd.Pz;
        for (int l = 0; l < nQ; ++l) {
          const double q = qq[l];
          const double s = 1.0 / (p + q);
          const double x = Px - qx[l], y = Py - qy[l], z = Pz - qz[l];
          t[l] = p * q * s * (x * x + y * y + z * z);
          f[l] = kTwoPi52 / (p * q) * std::sqrt(s);
        }
        i += nQ;
        continue;
      }
      const int c = scr ? cnt[k] : nQ;
      for (int j = 0; j < c; ++j, ++i) {
        const int l = scr ? list[sz(k) * sz(nQ) + sz(j)] : j;
        const double q = cd.p[l];
        const double s = 1.0 / (p + q);
        const double x = Px - cd.Px[l], y = Py - cd.Py[l], z = Pz - cd.Pz[l];
        const double r2 = x * x + y * y + z * z;
        if (omega == 0.0) {
          T[i] = p * q * s * r2;
          F[i] = kTwoPi52 / (p * q) * std::sqrt(s);
        } else {
          md::hermite_seeds_scaled(0, p * q * s, r2, omega, kTwoPi52 / (p * q) * std::sqrt(s), F + i);
        }
      }
    }
  }
  if (omega == 0.0) {
    if (n >= 4)
      math::boys_batch_simd(0, T, sz(n), F0, nn);
    else
      for (int i = 0; i < n; ++i) math::boys(0, T[i], F0 + i);
    for (int i = 0; i < n; ++i) F[i] *= F0[i];
  }
  const double* __restrict Ea = ab.E;
  const double* __restrict Ec = cd.E;
  if (nab == 1 && ncd == 1) {
    double acc = 0.0;
    int i = 0;
    for (int k = 0; k < nP; ++k) {
      const int c = scr ? cnt[k] : nQ;
      double sk = 0.0;
      for (int j = 0; j < c; ++j, ++i) sk += F[i] * Ec[sz(scr ? list[sz(k) * sz(nQ) + sz(j)] : j) * sz(nrpc)];
      acc += Ea[sz(k) * sz(nrpa)] * sk;
    }
    out[0] = acc;
    return;
  }
  std::memset(out, 0, sz(nab) * sz(ncd) * sizeof(double));
  int i = 0;
  for (int k = 0; k < nP; ++k) {
    const int c = scr ? cnt[k] : nQ;
    if (c == 0) continue;
    double* __restrict vv = v;
    for (int j = 0; j < ncd; ++j) vv[j] = 0.0;
    for (int jj = 0; jj < c; ++jj, ++i) {
      const double f = F[i];
      const double* __restrict e = Ec + sz(scr ? list[sz(k) * sz(nQ) + sz(jj)] : jj) * sz(nrpc);
      for (int j = 0; j < ncd; ++j) vv[j] += f * e[j];
    }
    const double* __restrict ea = Ea + sz(k) * sz(nrpa);
    for (int r = 0; r < nab; ++r) {
      const double w = ea[r];
      double* __restrict o = out + sz(r) * sz(ncd);
      for (int j = 0; j < ncd; ++j) o[j] += w * vv[j];
    }
  }
}

// ---- general classes ------------------------------------------------------------------------------
// Inner product with the R gather folded into the A operand (no explicit T matrix):
//   W[h][j] = sgn[h] sum_{h' < nhy} sum_{s < nl} R[idx[h*nhy + h']*ldr + s] * B_s[h'*nrp + j],
//   B_s = E_Y[l_s] (the inner primitive pair of lane s), R = scaled batch R tables (lanes contiguous).
template <int CW, int RW>
void gemm1_tile(int nl, const double* __restrict R, std::size_t ldr, const int* __restrict ls,
                const double* __restrict EY, std::size_t estride, const int* __restrict idx, int nhy,
                const double* __restrict sgn, std::size_t nrp, int h0, std::size_t j0, double* __restrict Wt) noexcept {
  T4 c[CW][RW];
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
    BITE_UNROLL_FULL for (int r = 0; r < RW; ++r) c[x][r] = t4_zero();
  for (int h2 = 0; h2 < nhy; ++h2) {
    const double* __restrict rx[CW];
    BITE_UNROLL_FULL for (int x = 0; x < CW; ++x) rx[x] = R + sz(idx[sz(h0 + x) * sz(nhy) + sz(h2)]) * ldr;
    const double* __restrict Bh = EY + sz(h2) * nrp + j0;
    for (int s = 0; s < nl; ++s) {
      const double* __restrict B = Bh + sz(ls[s]) * estride;
      T4 b[RW];
      BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) b[q] = t4_load(B + 4 * sz(q));
      BITE_UNROLL_FULL for (int x = 0; x < CW; ++x) {
        const double a = rx[x][s];
        BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_fma(a, b[q], c[x][q]);
      }
    }
  }
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x) {
    if (sgn[h0 + x] < 0.0) {
      BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) {
        T4 z = t4_zero();
        t4_fma(-1.0, c[x][q], z);
        c[x][q] = z;
      }
    }
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_store(Wt + sz(h0 + x) * nrp + j0 + 4 * sz(q), c[x][q]);
  }
}

void gemm1(int nhx, int nl, const double* R, std::size_t ldr, const int* ls, const double* EY, std::size_t estride,
           const int* idx, int nhy, const double* sgn, int nrp, double* Wt) noexcept {
  const int n8 = nrp & ~7;
  for (int j0 = 0; j0 < n8; j0 += 8)
    row_blocks<2>(nhx, [&](auto cw, int h0) {
      gemm1_tile<decltype(cw)::value, 2>(nl, R, ldr, ls, EY, estride, idx, nhy, sgn, sz(nrp), h0, sz(j0), Wt);
    });
  if (n8 < nrp)
    row_blocks<1>(nhx, [&](auto cw, int h0) {
      gemm1_tile<decltype(cw)::value, 1>(nl, R, ldr, ls, EY, estride, idx, nhy, sgn, sz(nrp), h0, sz(n8), Wt);
    });
}

// Scaled Hermite integrals of a batch of nl lanes (alpha, PC, scale; the arrays hold r8(nl) entries):
//   R[n*ldr + s] = scale[s] R_n(alpha[s], PC[s]),  n < nherm(L)
// few lanes: scalar unrolled box recursion per lane (the 8-lane SIMD blocks would be mostly padding),
// rows then in box(L) layout; omega = 0: prescaled SIMD batch (scale in the seeds, one Boys call);
// omega != 0: md::hermite_r_batch, then the scale. Returns the matching gather plan (plan.idx or idxb).
// scratch: max(hermite_r_batch_scratch_size(L), hermite_r_batch_scaled_scratch(L, nl)) doubles.
const int* lane_r(int L, int nl, double* alpha, double* PCx, double* PCy, double* PCz, double* scale, double omega,
                  double* Rb, std::size_t ldr, double* scratch, const Plan4& plan) noexcept {
  const int nR = md::nherm(L);
  if (nl <= kScalarLanes) {
    double sd[kMaxLTotal + 1];
    double* Rt = scratch;
    double* St = scratch + nR;
    for (int s = 0; s < nl; ++s) {
      const double pcv[3] = {PCx[s], PCy[s], PCz[s]};
      md::hermite_seeds_scaled(L, alpha[s], pcv[0] * pcv[0] + pcv[1] * pcv[1] + pcv[2] * pcv[2], omega, scale[s], sd);
      md::hermite_r_box(L, sd, pcv, Rt, St);
      for (int n = 0; n < nR; ++n) Rb[sz(n) * ldr + sz(s)] = Rt[n];
    }
    return plan.idxb.data();
  }
  if (omega == 0.0) {
    for (std::size_t s = sz(nl); s < r8(sz(nl)); ++s) {  // lane padding of the prescaled batch
      alpha[s] = 1.0;
      PCx[s] = PCy[s] = PCz[s] = scale[s] = 0.0;
    }
    md::hermite_r_batch_scaled(L, sz(nl), alpha, PCx, PCy, PCz, scale, Rb, ldr, scratch);
    return plan.idx.data();
  }
  md::hermite_r_batch(L, sz(nl), alpha, PCx, PCy, PCz, omega, Rb, ldr, scratch);
  const double* __restrict sc = scale;
  for (int n = 0; n < nR; ++n) {
    double* __restrict r = Rb + sz(n) * ldr;
    for (int s = 0; s < nl; ++s) r[s] *= sc[s];
  }
  return plan.idx.data();
}

// ---- diagonal of (ab|ab) ----------------------------------------------------------------------------
//   diag[r] = (ab|ab)[r][r] = sum_{k,l} f_r(k,l),  f_r(k,l) = f_r(l,k)   (bra = ket)
// so only l >= k is evaluated (weight 2 for l > k, folded into the lane scale); per bra primitive k:
//   W_k[h][r] = (-1)^{|h|} sum_{l >= k} sum_{h'} w_kl R~_kl[h + h'] E[l][h'][r]   (gemm1, as coulomb_4c)
//   diag[r] += sum_h E[k][h][r] W_k[h][r]
// i.e. the second (outer) product of the full block is replaced by an elementwise one. No primitive
// screening (exact diagonal, the Schwarz-factor use).
void coulomb_4c_diag_core(const ShellPairData& ab, double omega, Workspace& ws, double* diag) {
  check_pairs(ab, ab);
  const int nr = ab.nrows, nrp = ab.nrows_pad, nP = ab.nprim, nh = ab.nherm;
  if (nP == 0) {
    std::memset(diag, 0, sz(nr) * sizeof(double));
    return;
  }
  const int L = 2 * ab.L, nR = md::nherm(L);
  const Plan4& plan = plan4(ab.L, ab.L);
  // lanes (k, l >= k) of all bra primitives at once (k-major), in batches of whole k ranges
  const int nall = nP * (nP + 1) / 2;
  const int maxlanes = std::min(nall, std::max(nP, static_cast<int>(std::max<std::size_t>(8, 16384 / sz(nR)))));
  const std::size_t ldr = r8(sz(maxlanes));
  const std::size_t n_lane = 5 * ldr, n_Rb = sz(nR) * ldr;
  const std::size_t n_scr = r8(std::max(md::hermite_r_batch_scratch_size(L), md::hermite_r_batch_scaled_scratch(L, ldr)));
  const std::size_t n_W = r8(sz(nh) * sz(nrp)), n_acc = r8(sz(nrp)), n_int = r8((ldr + 1) / 2);
  Workspace::Scope scope(ws);
  double* base = ws.alloc(n_lane + n_Rb + n_scr + n_W + n_acc + n_int);
  double* alpha = base;
  double* PCx = alpha + ldr;
  double* PCy = PCx + ldr;
  double* PCz = PCy + ldr;
  double* scale = PCz + ldr;
  double* Rb = base + n_lane;
  double* scratch = Rb + n_Rb;
  double* W = scratch + n_scr;
  double* acc = W + n_W;
  int* lane_l = reinterpret_cast<int*>(acc + n_acc);
  for (int j = 0; j < nrp; ++j) acc[j] = 0.0;
  const std::size_t estride = sz(nh) * sz(nrp);
  const double* sgn = plan.sgn.data();
  int k0 = 0;
  while (k0 < nP) {
    int k1 = k0, nl = 0;
    while (k1 < nP && (k1 == k0 || nl + (nP - k1) <= maxlanes)) nl += nP - k1++;
    int i = 0;
    for (int k = k0; k < k1; ++k) {
      const double pk = ab.p[k], xk = ab.Px[k], yk = ab.Py[k], zk = ab.Pz[k];
      for (int l = k; l < nP; ++l, ++i) {
        const double q = ab.p[l];
        const double s = 1.0 / (pk + q);
        alpha[i] = pk * q * s;
        PCx[i] = ab.Px[l] - xk;
        PCy[i] = ab.Py[l] - yk;
        PCz[i] = ab.Pz[l] - zk;
        scale[i] = (l > k ? 2.0 : 1.0) * (kTwoPi52 / (pk * q) * std::sqrt(s));
        lane_l[i] = l;
      }
    }
    const int* idx = lane_r(L, nl, alpha, PCx, PCy, PCz, scale, omega, Rb, ldr, scratch, plan);
    int off = 0;
    for (int k = k0; k < k1; ++k) {
      const int c = nP - k;
      gemm1(nh, c, Rb + off, ldr, lane_l + off, ab.E, estride, idx, nh, sgn, nrp, W);
      off += c;
      const double* __restrict ek = ab.E + sz(k) * estride;
      const double* __restrict w = W;
      double* __restrict a = acc;
      for (int h = 0; h < nh; ++h)
        for (int j = 0; j < nrp; ++j) a[j] += ek[sz(h) * sz(nrp) + sz(j)] * w[sz(h) * sz(nrp) + sz(j)];
    }
    k0 = k1;
  }
  for (int r = 0; r < nr; ++r) diag[r] = acc[r];
}

template <bool Transposed>
void reduce_deriv_block(const double* C, int ld, int nab, int ncd, const double* weights, int ncomp, bool bra,
                        double* out) {
  const int bra_rows = bra ? nab / ncomp : nab;
  const int ket_rows = bra ? ncd : ncd / ncomp;
  for (int comp = 0; comp < ncomp; ++comp) {
    double sum = 0.0;
    for (int row = 0; row < bra_rows; ++row) {
      const int i = bra ? comp * bra_rows + row : row;
      const int j = bra ? 0 : comp * ket_rows;
      const double* w = weights + sz(row) * sz(ket_rows);
      if constexpr (Transposed) {
        const double* c = C + sz(j) * sz(ld) + sz(i);
        for (int col = 0; col < ket_rows; ++col) sum += w[col] * c[sz(col) * sz(ld)];
      } else {
        const double* c = C + sz(i) * sz(ld) + sz(j);
        for (int col = 0; col < ket_rows; ++col) sum += w[col] * c[col];
      }
    }
    out[comp] = sum;
  }
}

// Both pairs component-expanded: out[cb * nk + ck] = sum_{row, col} w[row][col] I[cb * br + row][ck * kr + col]
// (br = nab / nb, kr = ncd / nk; the second-derivative mixed bra-ket blocks, hess_4c.hpp).
template <bool Transposed>
void reduce_deriv_block2(const double* C, int ld, int nab, int ncd, const double* weights, int nb, int nk,
                         double* out) {
  const int br = nab / nb, kr = ncd / nk;
  for (int cb = 0; cb < nb; ++cb)
    for (int ck = 0; ck < nk; ++ck) {
      double sum = 0.0;
      for (int row = 0; row < br; ++row) {
        const int i = cb * br + row, j = ck * kr;
        const double* w = weights + sz(row) * sz(kr);
        if constexpr (Transposed) {
          const double* c = C + sz(j) * sz(ld) + sz(i);
          for (int col = 0; col < kr; ++col) sum += w[col] * c[sz(col) * sz(ld)];
        } else {
          const double* c = C + sz(i) * sz(ld) + sz(j);
          for (int col = 0; col < kr; ++col) sum += w[col] * c[col];
        }
      }
      out[cb * nk + ck] = sum;
    }
}

// ncomp2 > 0: both pairs component-expanded (ncomp bra components, ncomp2 ket components; reduce_deriv_block2)
// oscale: factor of the plain block output (weights == nullptr), applied when the block is written out
void coulomb_4c_core(const ShellPairData& ab, const ShellPairData& cd, double omega, double thr, Workspace& ws,
                     double* out, const double* weights = nullptr, int ncomp = 0, bool bra = false, int ncomp2 = 0,
                     double oscale = 1.0) {
  check_pairs(ab, cd);
  const int nab = ab.nrows, ncd = cd.nrows;
  const std::size_t out_size = weights ? sz(ncomp) * sz(ncomp2 > 0 ? ncomp2 : 1) : sz(nab) * sz(ncd);
  if (ab.nprim == 0 || cd.nprim == 0) {
    std::fill_n(out, out_size, 0.0);
    return;
  }
  const int L = ab.L + cd.L;
  if (L == 0 && !weights) {
    coulomb_4c_ssss(ab, cd, omega, thr, ws, out);
    if (oscale != 1.0)
      for (std::size_t e = 0; e < out_size; ++e) out[e] *= oscale;
    return;
  }

  // ---- orientation: flops of the inner product (all quartets) + outer product -----------------------
  auto cost = [](const ShellPairData& X, const ShellPairData& Y) {
    const double nX = X.nprim, nY = Y.nprim, hX = X.nherm, hY = Y.nherm;
    const double ny = (Y.nherm == 1 && Y.nrows == 1) ? 0.25 : Y.nrows_pad;
    return nX * nY * hX * hY * (ny + 2.0) + nX * hX * X.nrows * Y.nrows_pad;
  };
  const bool x_is_ab = cost(ab, cd) <= cost(cd, ab);
  const ShellPairData& X = x_is_ab ? ab : cd;
  const ShellPairData& Y = x_is_ab ? cd : ab;
  const int nX = X.nprim, nY = Y.nprim;
  const int nhX = X.nherm, nhY = Y.nherm;
  const int nrX = X.nrows, nrXp = X.nrows_pad, nrYp = Y.nrows_pad, nrY = Y.nrows;
  const int nR = md::nherm(L);
  const Plan4& plan = plan4(X.L, Y.L);
  // s-type inner pair with a single row: its E value is folded into the lane scale and W_k is a row sum
  const bool ys1 = (nhY == 1 && nrY == 1);
  const int ldw = ys1 ? 1 : nrYp;
  // general contraction of the outer pair, large classes: outer product on the coefficient-free Eu_X
  // (nfa*nfb rows), contraction weights applied afterwards (ShellPairData::Eu / wc)
  const int ncX = X.ncontr_a * X.ncontr_b, ncY = Y.ncontr_a * Y.ncontr_b;
  const int nfX = X.nfa * X.nfb, nfXp = X.nfp, nfYp = Y.nfp;
  const bool gcX = !ys1 && X.Eu != nullptr && ncX > 1 && sz(nhX) * sz(nrX) * sz(nrYp) >= 32768;
  // outer product orientation: (a) C[r_X][j] vectorised over j, (b) D[j][r_X] vectorised over r_X
  const bool gemm2_t = !gcX && (ys1 || (sz(nrY) * sz(nrXp) < sz(nrX) * sz(nrYp)));

  // ---- sizes, one allocation ----
  constexpr std::size_t kRBudget = 16384;  // doubles of R per batch (soft)
  constexpr std::size_t kWBudget = 65536;  // doubles of W per batch (soft)
  int maxlanes = static_cast<int>(std::min<std::size_t>(256, std::max<std::size_t>(8, kRBudget / sz(nR))));
  maxlanes = std::max(maxlanes, nY);
  maxlanes = std::min(maxlanes, nX * nY);
  const std::size_t wblk = sz(nhX) * sz(ldw);
  const int maxmem =
      static_cast<int>(std::max<std::size_t>(1, std::min<std::size_t>(sz(std::min(maxlanes, nX)), kWBudget / wblk)));
  const std::size_t ldr = r8(sz(maxlanes));
  const std::size_t nXY = sz(nX) * sz(nY);
  const bool scr = screening_needed(X, Y, thr);
  const std::size_t n_int = r8((sz(nX) + (scr ? nXY : 0) + sz(maxlanes) + 3 * sz(maxmem) + 1) / 2);
  const std::size_t n_seg = r8(sz(maxmem) * (sizeof(Seg) / sizeof(double)));
  const std::size_t n_est = scr ? r8(nXY) : 0;
  const std::size_t n_lane = 5 * ldr, n_Rb = sz(nR) * ldr;
  const std::size_t n_scr = r8(std::max(md::hermite_r_batch_scratch_size(L), md::hermite_r_batch_scaled_scratch(L, sz(maxlanes)))), n_W = r8(sz(maxmem) * wblk);
  const std::size_t n_C = r8(std::max(sz(nrX) * sz(nrYp), sz(nrY) * sz(nrXp)));
  // large Hermite blocks: explicit gather T[h][(s, h')] (row blocks of HB, lane groups of cs) + dense
  // segmented GEMM, which reuses each gathered value for all column tiles
  const bool bigT = !ys1 && sz(nhX) * sz(nhY) >= 700;
  constexpr std::size_t kTBudget = 16384;  // doubles of one gathered T block
  int HB = nhX, cs = 1;
  if (bigT) {
    if (sz(nhX) * sz(nhY) > kTBudget) HB = std::max(4, static_cast<int>((kTBudget / sz(nhY)) & ~std::size_t{3}));
    HB = std::min(HB, nhX);
    cs = std::min(nY, static_cast<int>(std::max<std::size_t>(1, kTBudget / (sz(HB) * sz(nhY)))));
  }
  // general contraction of the inner pair (large classes): per lane V = T Eu_Y[l] over the nfc*nfd
  // functions, then W_k += wc_Y[l] (x) V
  const bool gcY = bigT && Y.Eu != nullptr && ncY > 1;
  if (gcY) cs = 1;
  const std::size_t n_T = bigT ? r8(sz(HB) * sz(cs) * sz(nhY)) : 0;
  const std::size_t n_seg1 = bigT ? r8(sz(cs) * (sizeof(Seg) / sizeof(double))) : 0;
  const std::size_t n_V = gcY ? r8(sz(HB) * sz(nfYp)) : 0;
  const std::size_t n_G = gcX ? r8(sz(nfX) * sz(nrYp)) : 0;
  Workspace::Scope scope(ws);
  double* base = ws.alloc(n_int + n_seg + n_est + n_lane + n_Rb + n_scr + n_W + n_C + n_T + n_seg1 + n_V + n_G);
  double* Tg = base + (n_int + n_seg + n_est + n_lane + n_Rb + n_scr + n_W + n_C);
  Seg* seg1 = reinterpret_cast<Seg*>(Tg + n_T);
  double* Vb = Tg + n_T + n_seg1;
  double* Gb = Vb + n_V;
  int* cnt = reinterpret_cast<int*>(base);
  int* lane_l = cnt + nX;
  int* mk = lane_l + maxlanes;
  int* moff = mk + maxmem;
  int* mcnt = moff + maxmem;
  int* list = mcnt + maxmem;  // only with screening
  Seg* seg2 = reinterpret_cast<Seg*>(base + n_int);
  double* est = base + n_int + n_seg;
  double* alpha = est + n_est;
  double* PCx = alpha + ldr;
  double* PCy = PCx + ldr;
  double* PCz = PCy + ldr;
  double* scale = PCz + ldr;
  double* Rb = alpha + n_lane;
  double* scratch = Rb + n_Rb;
  double* W = scratch + n_scr;
  double* C = W + n_W;

  // ---- screening: surviving inner primitives per outer primitive ----
  int total = static_cast<int>(nXY);
  if (scr) {
    total = screen(X, Y, thr, est, cnt, list);
  } else {
    for (int k = 0; k < nX; ++k) cnt[k] = nY;
  }

  bool first = true;
  if (total > 0) {
    const double* sgn = plan.sgn.data();
    const std::size_t estride = sz(nhY) * sz(nrYp);
    const double* __restrict Yp = Y.p;
    const double* __restrict Yx = Y.Px;
    const double* __restrict Yy = Y.Py;
    const double* __restrict Yz = Y.Pz;
    const double* __restrict YE = Y.E;
    int k = 0;
    while (k < nX) {
      // ---- collect a batch of outer primitives ----
      int nl = 0, nm = 0;
      while (k < nX) {
        const int c = cnt[k];
        if (nm > 0 && (nl + c > maxlanes || nm >= maxmem)) break;
        if (c > 0) {
          mk[nm] = k;
          moff[nm] = nl;
          mcnt[nm] = c;
          ++nm;
          // lane data; PC = P_Y - P_X: R_n(P_Y - P_X) = (-1)^|n| R_n(P_X - P_Y) carries the ket sign
          // up to the factor (-1)^{|h|} of the outer index (applied to the rows of W)
          const double pk = X.p[k], xk = X.Px[k], yk = X.Py[k], zk = X.Pz[k];
          double* __restrict al = alpha + nl;
          double* __restrict px = PCx + nl;
          double* __restrict py = PCy + nl;
          double* __restrict pz = PCz + nl;
          double* __restrict sc = scale + nl;
          int* __restrict ll = lane_l + nl;
          if (!scr) {
            for (int l = 0; l < c; ++l) {
              const double q = Yp[l];
              const double s = 1.0 / (pk + q);
              al[l] = pk * q * s;
              px[l] = Yx[l] - xk;
              py[l] = Yy[l] - yk;
              pz[l] = Yz[l] - zk;
              sc[l] = kTwoPi52 / (pk * q) * std::sqrt(s);
              ll[l] = l;
            }
          } else {
            const int* li = list + sz(k) * sz(nY);
            for (int i = 0; i < c; ++i) {
              const int l = li[i];
              const double q = Yp[l];
              const double s = 1.0 / (pk + q);
              al[i] = pk * q * s;
              px[i] = Yx[l] - xk;
              py[i] = Yy[l] - yk;
              pz[i] = Yz[l] - zk;
              sc[i] = kTwoPi52 / (pk * q) * std::sqrt(s);
              ll[i] = l;
            }
          }
          if (ys1)
            for (int i = 0; i < c; ++i) sc[i] *= YE[sz(ll[i]) * sz(nrYp)];
          nl += c;
        }
        ++k;
      }
      if (nl == 0) continue;

      // ---- R for the whole batch, scaled per lane ----
      const int* idx_all = lane_r(L, nl, alpha, PCx, PCy, PCz, scale, omega, Rb, ldr, scratch, plan);

      // ---- per outer primitive: W_k[h][j] = (-1)^|h| sum_{l,h'} R~_kl[h+h'] E_Y[l][h'][j] ----
      for (int m = 0; m < nm; ++m) {
        double* Wm = W + sz(m) * wblk;
        const int off = moff[m], c = mcnt[m];
        if (ys1) {
          for (int h = 0; h < nhX; ++h) {
            const double* __restrict r = Rb + sz(idx_all[h]) * ldr + sz(off);
            double acc = 0.0;
            for (int s = 0; s < c; ++s) acc += r[s];
            Wm[h] = sgn[h] * acc;
          }
        } else if (!bigT) {
          gemm1(nhX, c, Rb + off, ldr, lane_l + off, YE, estride, idx_all, nhY, sgn, nrYp, Wm);
        } else if (gcY) {
          const int nfa = Y.nfa, nfb = Y.nfb, nca = Y.ncontr_a, ncb = Y.ncontr_b;
          const std::size_t eustride = sz(nhY) * sz(nfYp);
          std::memset(Wm, 0, wblk * sizeof(double));
          for (int h0 = 0; h0 < nhX; h0 += HB) {
            const int hb = std::min(HB, nhX - h0);
            for (int s = 0; s < c; ++s) {
              const int l = lane_l[off + s];
              const double* __restrict r = Rb + sz(off + s);
              for (int hh = 0; hh < hb; ++hh) {
                const int* __restrict id = idx_all + sz(h0 + hh) * sz(nhY);
                double* __restrict t = Tg + sz(hh) * sz(nhY);
                for (int h2 = 0; h2 < nhY; ++h2) t[h2] = r[sz(id[h2]) * ldr];
              }
              const Seg sg{Tg, Y.Eu + sz(l) * eustride, nhY};
              gemm_seg(hb, nfYp, 1, &sg, sz(nhY), 1, sz(nfYp), Vb, sz(nfYp), false);
              const double* __restrict wl = Y.wc + sz(l) * sz(ncY);
              for (int hh = 0; hh < hb; ++hh) {
                const double* __restrict v = Vb + sz(hh) * sz(nfYp);
                double* __restrict wrow = Wm + sz(h0 + hh) * sz(nrYp);
                for (int ca = 0; ca < nca; ++ca)
                  for (int cb = 0; cb < ncb; ++cb) {
                    const double w = wl[ca * ncb + cb];
                    for (int fa = 0; fa < nfa; ++fa) {
                      double* __restrict dst = wrow + sz(((ca * nfa + fa) * ncb + cb) * nfb);
                      const double* __restrict src = v + sz(fa * nfb);
                      for (int fb = 0; fb < nfb; ++fb) dst[fb] += w * src[fb];
                    }
                  }
              }
            }
          }
          for (int h = 0; h < nhX; ++h)
            if (sgn[h] < 0.0) {
              double* __restrict w = Wm + sz(h) * sz(nrYp);
              for (int j = 0; j < nrYp; ++j) w[j] = -w[j];
            }
        } else {
          for (int h0 = 0; h0 < nhX; h0 += HB) {
            const int hb = std::min(HB, nhX - h0);
            for (int s0 = 0; s0 < c; s0 += cs) {
              const int sc = std::min(cs, c - s0);
              const std::size_t lda = sz(sc) * sz(nhY);
              for (int hh = 0; hh < hb; ++hh) {
                const int* __restrict id = idx_all + sz(h0 + hh) * sz(nhY);
                double* __restrict trow = Tg + sz(hh) * lda;
                for (int si = 0; si < sc; ++si) {
                  const double* __restrict r = Rb + sz(off + s0 + si);
                  double* __restrict t = trow + sz(si) * sz(nhY);
                  for (int h2 = 0; h2 < nhY; ++h2) t[h2] = r[sz(id[h2]) * ldr];
                }
              }
              int ns1 = 0, prv = -2;
              for (int si = 0; si < sc; ++si) {
                const int l = lane_l[off + s0 + si];
                if (l == prv + 1 && ns1 > 0) {
                  seg1[ns1 - 1].kn += nhY;
                } else {
                  ::new (static_cast<void*>(seg1 + ns1)) Seg{Tg + sz(si) * sz(nhY), YE + sz(l) * estride, nhY};
                  ++ns1;
                }
                prv = l;
              }
              gemm_seg(hb, nrYp, ns1, seg1, lda, 1, sz(nrYp), Wm + sz(h0) * sz(nrYp), sz(nrYp), s0 > 0);
            }
          }
          for (int h = 0; h < nhX; ++h)
            if (sgn[h] < 0.0) {
              double* __restrict w = Wm + sz(h) * sz(nrYp);
              for (int j = 0; j < nrYp; ++j) w[j] = -w[j];
            }
        }
      }

      // ---- outer product: C += sum_k E_X[k]^T W_k  (or its transpose D) ----
      if (gcX) {  // G = Eu_X[k]^T W_k (nfa*nfb rows), C[(ca,fa,cb,fb)][:] += wc_X[k][ca,cb] G[(fa,fb)][:]
        if (first) std::memset(C, 0, sz(nrX) * sz(nrYp) * sizeof(double));
        first = false;
        const int nfa = X.nfa, nfb = X.nfb, nca = X.ncontr_a, ncb = X.ncontr_b;
        for (int m = 0; m < nm; ++m) {
          const int kx = mk[m];
          const Seg sg{X.Eu + sz(kx) * sz(nhX) * sz(nfXp), W + sz(m) * wblk, nhX};
          gemm_seg(nfX, nrYp, 1, &sg, 1, sz(nfXp), sz(nrYp), Gb, sz(nrYp), false);
          const double* __restrict wk = X.wc + sz(kx) * sz(ncX);
          for (int ca = 0; ca < nca; ++ca)
            for (int cb = 0; cb < ncb; ++cb) {
              const double w = wk[ca * ncb + cb];
              for (int fa = 0; fa < nfa; ++fa)
                for (int fb = 0; fb < nfb; ++fb) {
                  double* __restrict dst = C + sz(((ca * nfa + fa) * ncb + cb) * nfb + fb) * sz(nrYp);
                  const double* __restrict src = Gb + sz(fa * nfb + fb) * sz(nrYp);
                  for (int j = 0; j < nrYp; ++j) dst[j] += w * src[j];
                }
            }
        }
        continue;
      }
      int ns = 0, prev = -2;
      for (int m = 0; m < nm; ++m) {
        if (mk[m] == prev + 1 && ns > 0) {
          seg2[ns - 1].kn += nhX;
        } else {
          const double* ex = X.E + sz(mk[m]) * sz(nhX) * sz(nrXp);
          const double* wm = W + sz(m) * wblk;
          ::new (static_cast<void*>(seg2 + ns)) Seg{gemm2_t ? wm : ex, gemm2_t ? ex : wm, nhX};
          ++ns;
        }
        prev = mk[m];
      }
      if (gemm2_t)
        gemm_seg(nrY, nrXp, ns, seg2, 1, sz(ldw), sz(nrXp), C, sz(nrXp), !first);
      else
        gemm_seg(nrX, nrYp, ns, seg2, 1, sz(nrXp), sz(nrYp), C, sz(nrYp), !first);
      first = false;
    }
  }
  if (first) {
    std::fill_n(out, out_size, 0.0);
    return;
  }

  // ---- output ----
  // C[r_X][j] (ldc nrYp) or D[j][r_X] (ldd nrXp) -> out[r_ab][r_cd]
  const int nr = gemm2_t ? nrY : nrX, nc = gemm2_t ? nrX : nrY, ld = gemm2_t ? nrXp : nrYp;
  const bool transposed = x_is_ab == gemm2_t;
  if (weights && ncomp2 > 0) {
    if (transposed)
      reduce_deriv_block2<true>(C, ld, nab, ncd, weights, ncomp, ncomp2, out);
    else
      reduce_deriv_block2<false>(C, ld, nab, ncd, weights, ncomp, ncomp2, out);
  } else if (weights) {
    if (transposed)
      reduce_deriv_block<true>(C, ld, nab, ncd, weights, ncomp, bra, out);
    else
      reduce_deriv_block<false>(C, ld, nab, ncd, weights, ncomp, bra, out);
  } else if (!transposed) {  // row copies
    if (oscale == 1.0) {
      for (int r = 0; r < nr; ++r) std::memcpy(out + sz(r) * sz(nc), C + sz(r) * sz(ld), sz(nc) * sizeof(double));
    } else {
      for (int r = 0; r < nr; ++r) {
        const double* __restrict c = C + sz(r) * sz(ld);
        double* __restrict o = out + sz(r) * sz(nc);
        for (int j = 0; j < nc; ++j) o[j] = c[j] * oscale;
      }
    }
  } else {  // transpose (x * 1.0 == x)
    for (int r = 0; r < nr; ++r)
      for (int j = 0; j < nc; ++j) out[sz(j) * sz(nr) + sz(r)] = C[sz(r) * sz(ld) + sz(j)] * oscale;
  }
}

void check_l(const ShellView& s) {
  if (s.l < 0 || s.l > kMaxL)
    throw std::invalid_argument("bite::kernel::coulomb_4c: shell angular momentum outside [0, 10]");
}

}  // namespace

void coulomb_4c(const ShellPairData& ab, const ShellPairData& cd, double omega, Workspace& ws, double* out,
                double threshold, double scale) {
  coulomb_4c_core(ab, cd, omega, threshold, ws, out, nullptr, 0, false, 0, scale);
}

void contract_coulomb_4c_deriv(const ShellPairData& ab, const ShellPairData& cd, double omega, Workspace& ws,
                              const double* weights, int ncomp, bool bra, double* out) {
  coulomb_4c_core(ab, cd, omega, kQuartetThreshold, ws, out, weights, ncomp, bra);
}

void contract_coulomb_4c_deriv2(const ShellPairData& ab, const ShellPairData& cd, double omega, Workspace& ws,
                                const double* weights, int ncomp_bra, int ncomp_ket, double* out) {
  if (ncomp_bra < 1 || ncomp_ket < 1 || ab.nrows % ncomp_bra != 0 || cd.nrows % ncomp_ket != 0)
    throw std::invalid_argument("bite::kernel::contract_coulomb_4c_deriv2: rows are not a multiple of the components");
  coulomb_4c_core(ab, cd, omega, kQuartetThreshold, ws, out, weights, ncomp_bra, true, ncomp_ket);
}

void coulomb_4c_diag(const ShellPairData& ab, double omega, Workspace& ws, double* diag) {
  coulomb_4c_diag_core(ab, omega, ws, diag);
}

void coulomb_4c(const ShellView& a, const ShellView& b, const ShellView& c, const ShellView& d, double omega,
                Angular ang, Workspace& ws, double* out) {
  check_l(a);
  check_l(b);
  check_l(c);
  check_l(d);
  if (a.l + b.l + c.l + d.l > kMaxLTotal)
    throw std::invalid_argument("bite::kernel::coulomb_4c: la+lb+lc+ld exceeds the Boys function limit (40)");
  Workspace::Scope scope(ws);
  const ShellPairData ab = make_shell_pair_data(a, b, ang, ws);
  const ShellPairData cd = make_shell_pair_data(c, d, ang, ws);
  coulomb_4c_core(ab, cd, omega, kQuartetThreshold, ws, out);
}

}  // namespace bite::kernel
