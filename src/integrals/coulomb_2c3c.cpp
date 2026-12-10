// Two-centre (a|b) and three-centre (ab|c) Coulomb kernels (McMurchie-Davidson with shell-pair data
// and solid-harmonic Hermite kets; see integrals/pair_data.hpp and md/hermite_box.hpp).
//
// Formulas (exact prefactors; alpha = p q / (p + q); ket sign (-1)^{|h'|}):
//   (ab|c) = sum_{k in ab, k' in c} 2 pi^(5/2) / (p q sqrt(p+q))
//              sum_{h, h'} E_ab[k][h][row] (-1)^{|h'|} E_c[k'][h'][f] R_{h+h'}(alpha, P_k - C)
// The one-centre ket is written in degree groups (pair_data.hpp):
//   E_c[k'][h'][f] = sum_j wj[j][kc][k'] Int_j[f][h'],  |h'| = lc - 2j,  (-1)^{|h'|} = (-1)^lc,
// with exponent-independent Int_j (spherical: j = 0 only, Int_0 = cart->sph matrix). As all ket
// primitives share the distance vector P_k - C and the R recursion is linear in its seeds, the ket
// primitives are contracted IN THE SEEDS:
//   seeds_j[kc][n] = sum_k' wj[j][kc][k'] * pref(k,k') * s_n(alpha_kk', |P_k - C|^2)
//   R_j = R recursion of seeds_j (once per bra primitive pair k and degree group j / ket contraction)
// then W[kc,f][k,h] = sum_j sum_{h'} Int_j[f][h'] R_j[h + h'] and finally ONE dense product over all
// bra primitive pairs and Hermite components:
//   out[row][kc,f] = sum_{k,h} E_ab[k][h][row] W[kc,f][k,h]
// (bra coefficients and bra cart->sph are already folded into E_ab: no later transformation).
//
// (a|b): both sides one-centre; the distance A - B is common to ALL primitive pairs, so every
// primitive pair only adds its Boys values to the seeds of each (degree group, contraction) combination;
// one recursion per combination and a two-sided Int_a / Int_b contraction finish the block.
//
// Fast paths: all-s segmented classes ((ss|s), (s|s), omega = 0) are evaluated directly from F_0; the
// ShellView (ss|s) entry does not even build pair data (single-use calls). s kets skip the gather.
// ShellView (ab|c) entry (single use): the one-centre data of a small segmented c live on the stack, and
// for one significant primitive in a and b with la + lb <= 3 no pair data is built at all
// (coulomb_3c_sv1: sparse bra Hermite -> AO product, pair_data.hpp: pair_block_product).
// Lists of auxiliary shells for one pair: coulomb_3c_batch.cpp (batched across the shells).
// Note: hot loops keep bounds in locals and use __restrict, because clang-cl compiles with
// -fno-strict-aliasing (any double store may otherwise alias int tables and loop bounds).
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "integrals/erfc_seeds.hpp"
#include "integrals/kernels.hpp"
#include "integrals/pair_data.hpp"
#include "math/boys.hpp"
#include "math/simd.hpp"
#include "md/hermite.hpp"
#include "md/hermite_box.hpp"

namespace bite::kernel {

namespace {

constexpr double kTwoPi52 = 34.986836655249725693;  // 2 pi^(5/2)
static_assert(30 <= md::box_max_L);

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }
constexpr int kStackPrims = 16;  // ShellView (ab|c) entry: one-centre data of c on the stack up to this K
constexpr int kSv1MaxLb = 3;     // ShellView (ab|c) entry: single-primitive-pair path up to la + lb = 3

// ---- small SIMD wrapper (4 doubles); scalar fallback for compilers without vector extensions ----
#if defined(__clang__) || defined(__GNUC__)
typedef double v4d __attribute__((vector_size(32)));
inline v4d v4_load(const double* p) noexcept {
  v4d r;
  std::memcpy(&r, p, sizeof r);
  return r;
}
inline void v4_store(double* p, v4d v) noexcept { std::memcpy(p, &v, sizeof v); }
inline v4d v4_set1(double x) noexcept { return v4d{x, x, x, x}; }
inline v4d v4_fma(v4d a, v4d b, v4d c) noexcept {
#if defined(__clang__) && defined(__has_builtin)
#if __has_builtin(__builtin_elementwise_fma) && (defined(__FMA__) || defined(__aarch64__))
  return __builtin_elementwise_fma(a, b, c);
#else
  return a * b + c;
#endif
#elif BITE_SIMD_WIDTH == 4 && BITE_SIMD_HW_FMA
  return simd::fma_exact(a, b, c);  // GCC: fused like the clang branch (was a * b + c: other results, two ops)
#else
  return a * b + c;
#endif
}
inline v4d v4_zero() noexcept { return v4d{0.0, 0.0, 0.0, 0.0}; }
#else
struct v4d {
  double v[4];
};
inline v4d v4_load(const double* p) noexcept { return v4d{{p[0], p[1], p[2], p[3]}}; }
inline void v4_store(double* p, v4d x) noexcept { std::memcpy(p, x.v, sizeof x.v); }
inline v4d v4_set1(double x) noexcept { return v4d{{x, x, x, x}}; }
inline v4d v4_fma(v4d a, v4d b, v4d c) noexcept {
  return v4d{{a.v[0] * b.v[0] + c.v[0], a.v[1] * b.v[1] + c.v[1], a.v[2] * b.v[2] + c.v[2], a.v[3] * b.v[3] + c.v[3]}};
}
inline v4d v4_zero() noexcept { return v4d{{0.0, 0.0, 0.0, 0.0}}; }
#endif

// X[c][r0 .. r0+4*RW) = sum_k W[c][k] E[k][r0 ..], c < CW   (X OVERWRITTEN)
template <int CW, int RW>
inline void gemm_block(int ktot, const double* __restrict W, std::size_t wst, const double* __restrict E,
                       std::size_t est, double* __restrict X, std::size_t xst) noexcept {
  v4d acc[CW][RW];
  BITE_UNROLL_FULL for (int c = 0; c < CW; ++c)
    BITE_UNROLL_FULL for (int r = 0; r < RW; ++r) acc[c][r] = v4_zero();
  for (int k = 0; k < ktot; ++k) {
    v4d e[RW];
    BITE_UNROLL_FULL for (int r = 0; r < RW; ++r) e[r] = v4_load(E + sz(k) * est + 4 * sz(r));
    BITE_UNROLL_FULL for (int c = 0; c < CW; ++c) {
      const v4d w = v4_set1(W[sz(c) * wst + sz(k)]);
      BITE_UNROLL_FULL for (int r = 0; r < RW; ++r) acc[c][r] = v4_fma(w, e[r], acc[c][r]);
    }
  }
  BITE_UNROLL_FULL for (int c = 0; c < CW; ++c)
    BITE_UNROLL_FULL for (int r = 0; r < RW; ++r) v4_store(X + sz(c) * xst + 4 * sz(r), acc[c][r]);
}

template <int CW>
inline void gemm_cols(int ktot, const double* W, std::size_t wst, const double* E, int nrp, double* X) noexcept {
  int r0 = 0;
  for (; r0 + 8 <= nrp; r0 += 8) gemm_block<CW, 2>(ktot, W, wst, E + r0, sz(nrp), X + r0, sz(nrp));
  if (r0 < nrp) gemm_block<CW, 1>(ktot, W, wst, E + r0, sz(nrp), X + r0, sz(nrp));
}

// XT[col][0..nrp) = sum_k W[col][k] E[k][0..nrp), col < ncol, k < ktot (W row stride wst).
void gemm_wt_e(int ncol, int ktot, const double* W, std::size_t wst, const double* E, int nrp, double* XT) noexcept {
  int c0 = 0;
  for (; c0 + 4 <= ncol; c0 += 4) gemm_cols<4>(ktot, W + sz(c0) * wst, wst, E, nrp, XT + sz(c0) * sz(nrp));
  switch (ncol - c0) {
    case 3: gemm_cols<3>(ktot, W + sz(c0) * wst, wst, E, nrp, XT + sz(c0) * sz(nrp)); break;
    case 2: gemm_cols<2>(ktot, W + sz(c0) * wst, wst, E, nrp, XT + sz(c0) * sz(nrp)); break;
    case 1: gemm_cols<1>(ktot, W + sz(c0) * wst, wst, E, nrp, XT + sz(c0) * sz(nrp)); break;
    default: break;
  }
}

// ---- gather plans for the ket step ---------------------------------------------------------
// For a bra Hermite range box(Lb) and a ket (lc, ang): for every degree group g of ket_table(lc,
// ang) (all j, in table order) and every bra index h = (t,u,v) in box(Lb):
//     idx[g*nhb + h] = box_index(Lj, t + hx_g, u + hy_g, v + hz_g),   Lj = Lb + lc - 2 j(g)
// so that W[f][h] += val * R_j[idx[g*nhb + h]] is a plain indexed loop. Built lazily per
// (ang, lc, Lb), cached for the process lifetime (lock-free lookup).
struct GatherPlan {
  int nhb = 0;
  int ngroups = 0;
  std::vector<int> idx;
  std::vector<int> group_j;  // degree group index j of every group
};

constexpr int kPlanMaxLb = 20;  // two shells with l <= 10
std::atomic<const GatherPlan*> g_plans[2][11][kPlanMaxLb + 1];
std::mutex g_plan_mutex;

const GatherPlan& gather_plan(Angular ang, int lc, int Lb) {
  const int a = ang == Angular::Spherical ? 1 : 0;
  std::atomic<const GatherPlan*>& slot = g_plans[a][lc][Lb];
  const GatherPlan* p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  std::lock_guard<std::mutex> lk(g_plan_mutex);
  p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  static std::vector<std::unique_ptr<GatherPlan>> storage;  // owns the plans (guarded by the mutex)
  storage.push_back(std::make_unique<GatherPlan>());
  GatherPlan* np = storage.back().get();
  const KetTable& kt = ket_table(lc, ang);
  np->nhb = md::nherm(Lb);
  for (int j = 0; j < 6; ++j)
    for (int gi = 0; gi < kt.ngroups[j]; ++gi) {
      const KetTable::Group& G = kt.groups[j][gi];
      const int Lj = Lb + lc - 2 * j;
      for (int t = 0; t <= Lb; ++t)
        for (int u = 0; u <= Lb - t; ++u)
          for (int v = 0; v <= Lb - t - u; ++v) np->idx.push_back(md::box_index(Lj, t + G.hx, u + G.hy, v + G.hz));
      np->group_j.push_back(j);
      ++np->ngroups;
    }
  slot.store(np, std::memory_order_release);
  return *np;
}

void check_same_ang(const ShellPairData& x, const ShellPairData& y) {
  if (x.ang != y.ang) throw std::invalid_argument("bite::kernel: pair data built for different Angular types");
}

// ---- (ab|c) core -------------------------------------------------------------------------------
void coulomb_3c_core(const ShellPairData& ab, const ShellPairData& c, double omega, Workspace& ws, double* out) {
  if (ab.one_centre || !c.one_centre)
    throw std::invalid_argument("bite::kernel::coulomb_3c: expects a two-centre pair and a one-centre shell");
  check_same_ang(ab, c);
  const int lc = c.la, Lb = ab.L, L0 = Lb + lc;
  const int nf = c.nfa, ncc = c.ncontr_a, ncol = ncc * nf;
  const int nrows = ab.nrows, nrp = ab.nrows_pad;
  const int npp = ab.nprim, kc_n = c.nprim, nj = c.nj;
  if (npp == 0 || kc_n == 0) {
    std::memset(out, 0, sz(nrows) * sz(ncol) * sizeof(double));
    return;
  }
  const double sign = (lc & 1) ? -1.0 : 1.0;
  const double Cx = c.A[0], Cy = c.A[1], Cz = c.A[2];
  if (L0 == 0 && nrows == 1 && ncc == 1 && omega == 0.0) {
    // (ss|s), segmented bra and ket:
    //   out = sum_{k,k'} E_k 2 pi^(5/2) w_k' / (p q sqrt(p+q)) F_0(alpha |P_k - C|^2) * C_00
    const double c00 = kTwoPi52 * ket_table(0, c.ang).val[0];
    double acc = 0.0;
    for (int k = 0; k < npp; ++k) {
      const double p = ab.p[k];
      const double x = ab.Px[k] - Cx, y = ab.Py[k] - Cy, z = ab.Pz[k] - Cz;
      const double r2 = x * x + y * y + z * z;
      double sk = 0.0;
      for (int kk = 0; kk < kc_n; ++kk) {
        const double q = c.p[kk];
        const double s = 1.0 / (p + q);
        double F0;
        math::boys(0, p * q * s * r2, &F0);
        sk += c.wj[kk] / q * std::sqrt(s) * F0;
      }
      acc += ab.E[sz(k) * sz(nrp)] * sk / p;
    }
    out[0] = c00 * acc;
    return;
  }
  Workspace::Scope scope(ws);
  const KetTable& kt = ket_table(lc, c.ang);
  const GatherPlan& plan = gather_plan(c.ang, lc, Lb);
  const int nhb = ab.nherm, nh0 = md::nherm(L0);
  const int ktot = npp * nhb;
  const int ncombo = nj * ncc;
  const int ns = L0 + 1;
  // one allocation carved into all buffers (each part rounded to 8 doubles: 64-byte alignment kept)
  auto r8 = [](std::size_t n) { return (n + 7) & ~std::size_t{7}; };
  const std::size_t nW = r8(sz(ncol) * sz(ktot)), nSd = r8(sz(npp) * sz(ncombo) * sz(ns)), nR = r8(sz(ncombo) * sz(nh0)),
                    nS = r8(sz(nh0)), nX = r8(sz(ncol) * sz(nrp)), nK = r8(sz(npp)), nF = r8(sz(ns) * sz(npp)),
                    nG = r8(sz(nhb));
  double* base = ws.alloc(nW + nSd + nR + nS + nX + 4 * nK + nF + nG);
  double* W = base;
  double* seeds = W + nW;  // [k][combo][n]
  double* Rj = seeds + nSd;
  double* S = Rj + nR;
  double* XT = S + nS;
  double* R2 = XT + nX;
  double* T = R2 + nK;
  double* sc = T + nK;
  double* m2a = sc + nK;
  double* F = m2a + nK;
  double* __restrict gath = F + nF;
  for (int k = 0; k < npp; ++k) {
    const double x = ab.Px[k] - Cx, y = ab.Py[k] - Cy, z = ab.Pz[k] - Cz;
    R2[k] = x * x + y * y + z * z;
  }

  // ---- seeds of all bra primitive pairs, ket primitives contracted in ----------------------
  if (omega == 0.0) {
    const bool direct = (ncombo == 1 && kc_n == 1);
    if (!direct) std::memset(seeds, 0, sz(npp) * sz(ncombo) * sz(ns) * sizeof(double));
    for (int kk = 0; kk < kc_n; ++kk) {
      const double q = c.p[kk];
      const double pre = sign * kTwoPi52 / q * (direct ? c.wj[0] : 1.0);
      for (int k = 0; k < npp; ++k) {
        const double p = ab.p[k];
        const double s = 1.0 / (p + q);
        const double alpha = p * q * s;
        T[k] = alpha * R2[k];
        sc[k] = pre / p * std::sqrt(s);
        m2a[k] = -2.0 * alpha;
      }
      math::boys_batch(L0, T, sz(npp), F);
      for (int k = 0; k < npp; ++k) {
        double f = sc[k];
        const double r = m2a[k];
        double* sd = seeds + sz(k) * sz(ncombo) * sz(ns);
        if (direct) {
          for (int n = 0; n < ns; ++n, f *= r) sd[n] = f * F[sz(n) * sz(npp) + sz(k)];
          continue;
        }
        double g[md::box_max_L + 1];
        for (int n = 0; n < ns; ++n, f *= r) g[n] = f * F[sz(n) * sz(npp) + sz(k)];
        for (int j = 0; j < nj; ++j)
          for (int cc = 0; cc < ncc; ++cc) {
            const double w = c.wj[(sz(j) * sz(ncc) + sz(cc)) * sz(kc_n) + sz(kk)];
            double* s2 = sd + sz(j * ncc + cc) * sz(ns);
            const int nn = ns - 2 * j;
            for (int n = 0; n < nn; ++n) s2[n] += w * g[n];
          }
      }
    }
  } else {
    std::memset(seeds, 0, sz(npp) * sz(ncombo) * sz(ns) * sizeof(double));
    double g[md::box_max_L + 1];
    const double* gall = erfc_seeds_all(ab.p, npp, c.p, kc_n, R2, 0.0, sign * kTwoPi52, L0, omega, ws);
    for (int k = 0; k < npp; ++k) {
      const double p = ab.p[k];
      double* sd = seeds + sz(k) * sz(ncombo) * sz(ns);
      for (int kk = 0; kk < kc_n; ++kk) {
        const double* gp = g;
        if (gall) {
          gp = gall + (sz(k) * sz(kc_n) + sz(kk)) * sz(ns);
        } else {
          const double q = c.p[kk];
          const double s = 1.0 / (p + q);
          md::hermite_seeds_scaled(L0, p * q * s, R2[k], omega, sign * kTwoPi52 / (p * q) * std::sqrt(s), g);
        }
        for (int j = 0; j < nj; ++j)
          for (int cc = 0; cc < ncc; ++cc) {
            const double w = c.wj[(sz(j) * sz(ncc) + sz(cc)) * sz(kc_n) + sz(kk)];
            double* s2 = sd + sz(j * ncc + cc) * sz(ns);
            const int nn = ns - 2 * j;
            for (int n = 0; n < nn; ++n) s2[n] += w * gp[n];
          }
      }
    }
  }

  // ---- per bra primitive pair: R recursion(s), then the ket step into W --------------------
  const int* idx_all = plan.idx.data();
  const double* kv = kt.val;
  const int* kf = kt.f;
  for (int k = 0; k < npp; ++k) {
    const double PC[3] = {ab.Px[k] - Cx, ab.Py[k] - Cy, ab.Pz[k] - Cz};
    const double* sd = seeds + sz(k) * sz(ncombo) * sz(ns);
    for (int j = 0; j < nj; ++j)
      for (int cc = 0; cc < ncc; ++cc) {
        const int ci = j * ncc + cc;
        md::hermite_r_box(L0 - 2 * j, sd + sz(ci) * sz(ns), PC, Rj + sz(ci) * sz(nh0), S);
      }
    // W[cc*nf + f][k*nhb + h] = sum_g Int[f][g] R_{j(g)}[idx[g][h]]
    // (pointers restrict-qualified and bounds in locals: clang-cl uses -fno-strict-aliasing)
    double* Wk = W + sz(k) * sz(nhb);
    if (lc == 0) {  // s ket: one group (0,0,0), one entry, identity gather (L0 = Lb)
      const double val = kv[0];
      for (int cc = 0; cc < ncc; ++cc) {
        const double* __restrict R = Rj + sz(cc) * sz(nh0);
        double* __restrict dst = Wk + sz(cc) * sz(ktot);
        for (int h = 0; h < nhb; ++h) dst[h] = val * R[h];
      }
      continue;
    }
    for (int col = 0; col < ncol; ++col) {
      double* __restrict wz = Wk + sz(col) * sz(ktot);
      for (int h = 0; h < nhb; ++h) wz[h] = 0.0;
    }
    int gi = 0;
    for (int j = 0; j < nj; ++j) {
      const KetTable::Group* grp = kt.groups[j];
      const int ng = kt.ngroups[j];
      for (int x = 0; x < ng; ++x, ++gi) {
        const int gb = grp[x].begin, ge = grp[x].end;
        const int* __restrict idx = idx_all + sz(gi) * sz(nhb);
        for (int cc = 0; cc < ncc; ++cc) {
          const double* __restrict R = Rj + sz(j * ncc + cc) * sz(nh0);
          double* Wc = Wk + sz(cc) * sz(nf) * sz(ktot);
          if (ge - gb == 1) {
            const double val = kv[gb];
            double* __restrict dst = Wc + sz(kf[gb]) * sz(ktot);
            for (int h = 0; h < nhb; ++h) dst[h] += val * R[idx[h]];
            continue;
          }
          for (int h = 0; h < nhb; ++h) gath[h] = R[idx[h]];
          for (int e = gb; e < ge; ++e) {
            const double val = kv[e];
            double* __restrict dst = Wc + sz(kf[e]) * sz(ktot);
            for (int h = 0; h < nhb; ++h) dst[h] += val * gath[h];
          }
        }
      }
    }
  }
  gemm_wt_e(ncol, ktot, W, sz(ktot), ab.E, nrp, XT);
  {
    double* __restrict o = out;
    const double* __restrict x = XT;
    for (int r = 0; r < nrows; ++r)
      for (int col = 0; col < ncol; ++col) o[sz(r) * sz(ncol) + sz(col)] = x[sz(col) * sz(nrp) + sz(r)];
  }
}

// ---- (a|b) core --------------------------------------------------------------------------------
void coulomb_2c_core(const ShellPairData& a, const ShellPairData& b, double omega, Workspace& ws, double* out) {
  if (!a.one_centre || !b.one_centre)
    throw std::invalid_argument("bite::kernel::coulomb_2c: expects one-centre data for both shells");
  check_same_ang(a, b);
  const int la = a.la, lb = b.la, L0 = la + lb;
  const int nfa = a.nfa, nfb = b.nfa, nca = a.ncontr_a, ncb = b.ncontr_a;
  const int ncolb = ncb * nfb;
  const std::size_t nout = sz(nca) * sz(nfa) * sz(ncolb);
  const double AB[3] = {a.A[0] - b.A[0], a.A[1] - b.A[1], a.A[2] - b.A[2]};
  const double R2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  const int Ka = a.nprim, Kb = b.nprim;
  if (L0 == 0 && nca == 1 && ncb == 1 && omega == 0.0) {
    // (s|s), segmented: sum_{k,k'} w_k w_k' 2 pi^(5/2) / (p q sqrt(p+q)) F_0(alpha R^2) * C_00^2
    double acc = 0.0;
    for (int ia = 0; ia < Ka; ++ia) {
      const double pa = a.p[ia];
      double sk = 0.0;
      for (int ib = 0; ib < Kb; ++ib) {
        const double pb = b.p[ib];
        const double s = 1.0 / (pa + pb);
        double F0;
        math::boys(0, pa * pb * s * R2, &F0);
        sk += b.wj[ib] / pb * std::sqrt(s) * F0;
      }
      acc += a.wj[ia] / pa * sk;
    }
    const double c00 = ket_table(0, a.ang).val[0];
    out[0] = Ka && Kb ? kTwoPi52 * c00 * c00 * acc : 0.0;
    return;
  }
  std::memset(out, 0, nout * sizeof(double));
  if (a.nprim == 0 || b.nprim == 0) return;
  Workspace::Scope scope(ws);
  const KetTable& ta = ket_table(la, a.ang);
  const KetTable& tb = ket_table(lb, b.ang);
  const int nja = a.nj, njb = b.nj;
  const int ncombo = nja * njb * nca * ncb;
  const int nh0 = md::nherm(L0);
  const int ncart_a = ncart(la);
  auto r8 = [](std::size_t n) { return (n + 7) & ~std::size_t{7}; };
  const std::size_t n1 = r8(sz(ncombo) * sz(L0 + 1)), n2 = r8(sz(L0 + 1)), n3 = r8(sz(nh0));
  double* seeds = ws.alloc(n1 + n2 + 2 * n3 + sz(ncart_a) * sz(nfb));
  double* g = seeds + n1;
  double* R = g + n2;
  double* S = R + n3;
  double* T = S + n3;  // T[group of a][fb]
  const double sign = (lb & 1) ? -1.0 : 1.0;
  const bool simple = (ncombo == 1 && Ka == 1 && Kb == 1);

  if (simple) {
    const double pa = a.p[0], pb = b.p[0];
    const double s = 1.0 / (pa + pb);
    md::hermite_seeds_scaled(L0, pa * pb * s, R2, omega, sign * kTwoPi52 / (pa * pb) * std::sqrt(s) * a.wj[0] * b.wj[0],
                             seeds);
  } else {
    std::memset(seeds, 0, sz(ncombo) * sz(L0 + 1) * sizeof(double));
    const double* gall = erfc_seeds_all(a.p, Ka, b.p, Kb, nullptr, R2, sign * kTwoPi52, L0, omega, ws);
    for (int ia = 0; ia < Ka; ++ia)
      for (int ib = 0; ib < Kb; ++ib) {
        const double pa = a.p[ia], pb = b.p[ib];
        const double s = 1.0 / (pa + pb);
        if (gall)
          std::memcpy(g, gall + (sz(ia) * sz(Kb) + sz(ib)) * sz(L0 + 1), sz(L0 + 1) * sizeof(double));
        else
          md::hermite_seeds_scaled(L0, pa * pb * s, R2, omega, sign * kTwoPi52 / (pa * pb) * std::sqrt(s), g);
        int idx = 0;
        for (int ja = 0; ja < nja; ++ja)
          for (int jb = 0; jb < njb; ++jb) {
            const int Lj = L0 - 2 * ja - 2 * jb;
            for (int ca = 0; ca < nca; ++ca) {
              const double wa = a.wj[(sz(ja) * sz(nca) + sz(ca)) * sz(Ka) + sz(ia)];
              for (int cb = 0; cb < ncb; ++cb, ++idx) {
                const double w = wa * b.wj[(sz(jb) * sz(ncb) + sz(cb)) * sz(Kb) + sz(ib)];
                double* sd = seeds + sz(idx) * sz(L0 + 1);
                for (int n = 0; n <= Lj; ++n) sd[n] += w * g[n];
              }
            }
          }
      }
  }
  int idx = 0;
  for (int ja = 0; ja < nja; ++ja)
    for (int jb = 0; jb < njb; ++jb) {
      const int Lj = L0 - 2 * ja - 2 * jb;
      const KetTable::Group* ga = ta.groups[ja];
      const KetTable::Group* gb = tb.groups[jb];
      const int nga = ta.ngroups[ja], ngb = tb.ngroups[jb];
      for (int ca = 0; ca < nca; ++ca)
        for (int cb = 0; cb < ncb; ++cb, ++idx) {
          md::hermite_r_box(Lj, seeds + sz(idx) * sz(L0 + 1), AB, R, S);
          // T[ga][fb] = sum_{gb} R[ga + gb] Int_b[fb][gb]
          std::memset(T, 0, sz(nga) * sz(nfb) * sizeof(double));
          for (int x = 0; x < nga; ++x) {
            const KetTable::Group& A = ga[x];
            double* Tx = T + sz(x) * sz(nfb);
            for (int y = 0; y < ngb; ++y) {
              const KetTable::Group& B = gb[y];
              const double r = R[md::box_index(Lj, A.hx + B.hx, A.hy + B.hy, A.hz + B.hz)];
              for (int e = B.begin; e < B.end; ++e) Tx[tb.f[e]] += tb.val[e] * r;
            }
          }
          // out[ca*nfa + fa][cb*nfb + fb] += sum_{ga} Int_a[fa][ga] T[ga][fb]
          for (int x = 0; x < nga; ++x) {
            const KetTable::Group& A = ga[x];
            const double* Tx = T + sz(x) * sz(nfb);
            for (int e = A.begin; e < A.end; ++e) {
              const double v = ta.val[e];
              double* o = out + (sz(ca) * sz(nfa) + sz(ta.f[e])) * sz(ncolb) + sz(cb) * sz(nfb);
              for (int fb = 0; fb < nfb; ++fb) o[fb] += v * Tx[fb];
            }
          }
        }
    }
}

// Index of the only primitive with a non-zero coefficient of a segmented shell; -1 if there are several
// or none.
int single_prim(const ShellView& s) noexcept {
  if (s.ncontr != 1) return -1;
  int k1 = -1;
  for (int k = 0; k < s.nprim; ++k)
    if (s.coefs[k] != 0.0) {
      if (k1 >= 0) return -1;
      k1 = k;
    }
  return k1;
}

// (ab|c) from ShellViews when a and b have ONE significant primitive each (segmented) and c is a segmented
// one-centre shell (single-use calls; no pair data): one bra primitive pair, the ket primitives
// contracted in the seeds as in coulomb_3c_core, the ket step into W[h][col] (bra Hermite index slowest)
// and the bra Hermite -> AO step as a sparse product (pair_block_product): the pair block E is never
// built, only its non-zero entries are visited.
void coulomb_3c_sv1(const ShellView& a, int ia, const ShellView& b, int ib, const ShellPairData& c, double omega,
                    Angular ang, Workspace& ws, double* out) {
  const int la = a.l, lb = b.l, lc = c.la, Lb = la + lb, L0 = Lb + lc;
  const int nf = c.nfa, nrows = (ang == Angular::Spherical ? nsph(la) * nsph(lb) : ncart(la) * ncart(lb));
  const double ea = a.exps[ia], eb = b.exps[ib];
  const double p = ea + eb, ip = 1.0 / p;
  double AB2 = 0.0;
  for (int x = 0; x < 3; ++x) AB2 += (a.center[x] - b.center[x]) * (a.center[x] - b.center[x]);
  const double K = std::exp(-(ea * eb * ip) * AB2);
  if (!(K > 0.0) || c.nprim == 0) {
    std::memset(out, 0, sz(nrows) * sz(nf) * sizeof(double));
    return;
  }
  double PA[3], PB[3], PC[3];
  for (int x = 0; x < 3; ++x) {
    // from centre differences, as make_shell_pair_data (exact zeros for coincident centres)
    const double XAB = a.center[x] - b.center[x];
    PA[x] = -(eb * ip) * XAB;
    PB[x] = (ea * ip) * XAB;
    PC[x] = ea >= eb ? (a.center[x] - c.A[x]) + PA[x] : (b.center[x] - c.A[x]) + PB[x];
  }
  const double R2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
  const int nj = c.nj, kc_n = c.nprim, ns = L0 + 1;
  const double sign = (lc & 1) ? -1.0 : 1.0;
  Workspace::Scope scope(ws);
  const int nhb = md::nherm(Lb), nh0 = md::nherm(L0), ldw = (nf + 3) & ~3;
  double* base = ws.alloc(sz(nj) * sz(ns) + sz(nj) * sz(nh0) + sz(nh0) + sz(nhb) * sz(ldw) + sz(nrows) * sz(ldw));
  double* seeds = base;                     // [j][n]
  double* Rj = seeds + sz(nj) * sz(ns);     // [j][box(L0 - 2j)]
  double* S = Rj + sz(nj) * sz(nh0);
  double* W = S + nh0;                      // [h][ldw]
  double* acc = W + sz(nhb) * sz(ldw);      // [row][ldw]
  // seeds, ket primitives contracted in
  if (kc_n == 1 && nj == 1) {
    const double q = c.p[0], s = 1.0 / (p + q);
    md::hermite_seeds_scaled(L0, p * q * s, R2, omega, sign * kTwoPi52 / (p * q) * std::sqrt(s) * c.wj[0], seeds);
  } else {
    std::memset(seeds, 0, sz(nj) * sz(ns) * sizeof(double));
    double g[md::box_max_L + 1];
    for (int kk = 0; kk < kc_n; ++kk) {
      const double q = c.p[kk], s = 1.0 / (p + q);
      md::hermite_seeds_scaled(L0, p * q * s, R2, omega, sign * kTwoPi52 / (p * q) * std::sqrt(s), g);
      for (int j = 0; j < nj; ++j) {
        const double w = c.wj[sz(j) * sz(kc_n) + sz(kk)];
        double* s2 = seeds + sz(j) * sz(ns);
        for (int n = 0; n < ns - 2 * j; ++n) s2[n] += w * g[n];
      }
    }
  }
  for (int j = 0; j < nj; ++j) md::hermite_r_box(L0 - 2 * j, seeds + sz(j) * sz(ns), PC, Rj + sz(j) * sz(nh0), S);
  // ket step: W[h][f] = sum_g Int[f][g] R_{j(g)}[idx[g][h]]
  const KetTable& kt = ket_table(lc, ang);
  const GatherPlan& plan = gather_plan(ang, lc, Lb);
  std::memset(W, 0, sz(nhb) * sz(ldw) * sizeof(double));
  const int* idx_all = plan.idx.data();
  int gi = 0;
  for (int j = 0; j < nj; ++j) {
    const double* __restrict R = Rj + sz(j) * sz(nh0);
    for (int x = 0; x < kt.ngroups[j]; ++x, ++gi) {
      const KetTable::Group& G = kt.groups[j][x];
      const int* __restrict idx = idx_all + sz(gi) * sz(nhb);
      for (int e = G.begin; e < G.end; ++e) {
        const double v = kt.val[e];
        double* __restrict w = W + kt.f[e];
        for (int h = 0; h < nhb; ++h) w[sz(h) * sz(ldw)] += v * R[idx[h]];
      }
    }
  }
  pair_block_product(ang, la, lb, 0.5 * ip, PA, PB, K, a.coefs[ia] * b.coefs[ib], W, ldw, acc, ws);
  for (int r = 0; r < nrows; ++r)
    for (int f = 0; f < nf; ++f) out[sz(r) * sz(nf) + sz(f)] = acc[sz(r) * sz(ldw) + sz(f)];
}

// (ss|s) with segmented shells from ShellViews: no pair data at all (single-use calls).
void coulomb_sss(const ShellView& a, const ShellView& b, const ShellView& c, Angular ang, double* out) {
  const double f = ang == Angular::Spherical ? 0.28209479177387814347 : 1.0;  // sqrt(1/(4 pi)) per index
  double AB2 = 0.0;
  for (int x = 0; x < 3; ++x) AB2 += (a.center[x] - b.center[x]) * (a.center[x] - b.center[x]);
  double acc = 0.0;
  for (int i = 0; i < a.nprim; ++i) {
    const double ea = a.exps[i], ca = a.coefs[i];
    if (ca == 0.0) continue;
    for (int j = 0; j < b.nprim; ++j) {
      const double eb = b.exps[j], cb = b.coefs[j];
      const double p = ea + eb, ip = 1.0 / p;
      const double K = std::exp(-ea * eb * ip * AB2);
      if (cb == 0.0 || !(K > 0.0)) continue;
      double r2 = 0.0;
      for (int x = 0; x < 3; ++x) {
        const double XAB = a.center[x] - b.center[x];
        const double d = ea >= eb ? (a.center[x] - c.center[x]) - (eb * ip) * XAB
                                  : (b.center[x] - c.center[x]) + (ea * ip) * XAB;
        r2 += d * d;
      }
      double sk = 0.0;
      for (int k = 0; k < c.nprim; ++k) {
        const double q = c.exps[k];
        const double s = 1.0 / (p + q);
        double F0;
        math::boys(0, p * q * s * r2, &F0);
        sk += c.coefs[k] / q * std::sqrt(s) * F0;
      }
      acc += ca * cb * K * ip * sk;
    }
  }
  out[0] = kTwoPi52 * f * f * f * acc;
}

}  // namespace

// ---- public entry points ------------------------------------------------------------------------

void coulomb_2c(const ShellView& a, const ShellView& b, double omega, Angular ang, Workspace& ws, double* out) {
  Workspace::Scope scope(ws);
  const ShellPairData da = make_one_centre_data(a, ang, ws);
  const ShellPairData db = make_one_centre_data(b, ang, ws);
  coulomb_2c_core(da, db, omega, ws, out);
}

void coulomb_2c(const ShellPairData& a, const ShellPairData& b, double omega, Workspace& ws, double* out) {
  coulomb_2c_core(a, b, omega, ws, out);
}


void coulomb_3c(const ShellView& a, const ShellView& b, const ShellView& c, double omega, Angular ang,
                Workspace& ws, double* out) {
  if (a.l == 0 && b.l == 0 && c.l == 0 && a.ncontr == 1 && b.ncontr == 1 && c.ncontr == 1 && omega == 0.0) {
    coulomb_sss(a, b, c, ang, out);
    return;
  }
  Workspace::Scope scope(ws);
  // (the sparse bra product beats pair data + dense product only for small bra classes: measured gain
  // for la + lb <= 3, break-even at 4, clearly slower at 6)
  const bool lok = a.l >= 0 && b.l >= 0 && a.l + b.l <= kSv1MaxLb && c.ncontr == 1;
  const int ia = lok ? single_prim(a) : -1;
  const int ib = ia >= 0 ? single_prim(b) : -1;
  const bool sv1 = ia >= 0 && ib >= 0;  // one primitive pair, segmented third shell: no pair data
  const ShellPairData ab = sv1 ? ShellPairData{} : make_shell_pair_data(a, b, ang, ws);
  if (c.ncontr == 1 && c.nprim <= kStackPrims && c.l >= 0 && c.l <= 10) {
    // single-use call, small segmented third shell: its one-centre data on the stack (the same values
    // as make_one_centre_data: significant primitives, wj = coef (2q)^-l q^j)
    double p[kStackPrims], wj[6 * kStackPrims];
    ShellPairData dc;
    dc.la = c.l;
    dc.nfa = ang == Angular::Spherical ? nsph(c.l) : ncart(c.l);
    dc.ang = ang;
    dc.one_centre = true;
    for (int x = 0; x < 3; ++x) dc.A[x] = dc.B[x] = c.center[x];
    dc.L = c.l;
    dc.nherm = md::nherm(c.l);
    dc.nrows = dc.nfa;
    dc.nrows_pad = (dc.nrows + 3) & ~3;
    dc.nj = ang == Angular::Spherical ? 1 : c.l / 2 + 1;
    int idx[kStackPrims], m = 0;
    for (int k = 0; k < c.nprim; ++k)
      if (c.coefs[k] != 0.0) idx[m++] = k;
    dc.nprim = m;
    for (int i = 0; i < m; ++i) {
      const double q = c.exps[idx[i]];
      p[i] = q;
      double base = 1.0;
      const double inv2q = 0.5 / q;
      for (int x = 0; x < c.l; ++x) base *= inv2q;
      double qj = base;
      for (int j = 0; j < dc.nj; ++j, qj *= q) wj[sz(j) * sz(m) + sz(i)] = c.coefs[idx[i]] * qj;
    }
    dc.p = p;
    dc.wj = wj;
    if (sv1)
      coulomb_3c_sv1(a, ia, b, ib, dc, omega, ang, ws, out);
    else
      coulomb_3c_core(ab, dc, omega, ws, out);
    return;
  }
  const ShellPairData dc = make_one_centre_data(c, ang, ws);
  if (sv1)
    coulomb_3c_sv1(a, ia, b, ib, dc, omega, ang, ws, out);
  else
    coulomb_3c_core(ab, dc, omega, ws, out);
}

void coulomb_3c(const ShellPairData& ab, const ShellView& c, double omega, Workspace& ws, double* out) {
  Workspace::Scope scope(ws);
  const ShellPairData dc = make_one_centre_data(c, ab.ang, ws);
  coulomb_3c_core(ab, dc, omega, ws, out);
}

void coulomb_3c(const ShellPairData& ab, const ShellPairData& c, double omega, Workspace& ws, double* out) {
  coulomb_3c_core(ab, c, omega, ws, out);
}

}  // namespace bite::kernel
