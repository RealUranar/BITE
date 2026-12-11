// Density-contracted second derivatives of the nuclear attraction of one shell pair (Hermite method;
// kernel::nuclear_hess_contracted, deriv_kernels.hpp). For a primitive pair k (exponents a, b, centre P, p = a + b)
//     V_row = sum_h E[k][h][row] (2 pi / p) sum_C (-q_C) R_h(p, P - C),
// contracted with the weights before anything else:
//     DE[h]      = sum_row w[row] E[k][h][row]                          h in box(L)
//     DEA[x][h]  = sum_row w[row] dE/dA_x                               h in box(L + 1)
//     DEAA[uv][h]= sum_row w[row] d2E/dA_u dA_v                         h in box(L + 2)
// built straight from the 1-D Hermite tables of (la + 2, lb) (no per-row derivative bra is formed):
//     d/dA   [x_A^i e^{-a x_A^2}] -> e1_i = 2a E^{i+1} - i E^{i-1}
//     d2/dA2 [x_A^i e^{-a x_A^2}] -> e2_i = 4a^2 E^{i+2} - 2a (2i + 1) E^i + i (i - 1) E^{i-2}
// (u != v: e1 in both directions). The weights are first taken to the cartesian components of each contraction
// pair (the transpose of the cart->sph step of ShellPairData::E) and then, per primitive pair, contracted with the
// coefficients. The charge derivatives are Hermite shifts, d/dC_x R_h(P - C) = -R_{h + e_x}:
//     CC_c[uv]  = -q_c sum_h DE[h] R_{h + e_u + e_v}
//     AC_c[u][v]=  q_c sum_h DEA[u][h] R_{h + e_v}
//     AA[uv]    = sum_h DEAA[uv][h] sum_c (-q_c) R_h
// with one R evaluation of order L + 2 per (primitive pair, charge). The B blocks follow from translational
// invariance in the driver (hessians_1e.cpp).
#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "integrals/deriv_kernels.hpp"
#include "math/cart2sph.hpp"
#include "md/hermite.hpp"
#include "md/hermite_box.hpp"

namespace bite::kernel {

namespace {

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

// Index maps into box(L + 2): s1[x][h] = h + e_x (h in box(L + 1)), s2[c][h] = h + e_u + e_v (h in box(L)),
// c = xx, xy, xz, yy, yz, zz.
struct HessShiftPlan {
  std::vector<int> s1, s2;
};
constexpr int kMaxPairL = 2 * hess_max_l;
std::atomic<const HessShiftPlan*> g_hplans[kMaxPairL + 1];
std::mutex g_hplan_mutex;
constexpr int kCu[6] = {0, 0, 0, 1, 1, 2}, kCv[6] = {0, 1, 2, 1, 2, 2};

const HessShiftPlan& hess_shift_plan(int L) {
  std::atomic<const HessShiftPlan*>& slot = g_hplans[L];
  const HessShiftPlan* p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  std::lock_guard<std::mutex> lk(g_hplan_mutex);
  p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  static std::vector<std::unique_ptr<HessShiftPlan>> storage;
  storage.push_back(std::make_unique<HessShiftPlan>());
  HessShiftPlan* np = storage.back().get();
  const int L1 = L + 1, L2 = L + 2, nh0 = md::nherm(L), nh1 = md::nherm(L1);
  np->s1.resize(3 * sz(nh1));
  np->s2.resize(6 * sz(nh0));
  for (int x = 0; x < 3; ++x) {
    int h = 0;
    for (int t = 0; t <= L1; ++t)
      for (int u = 0; u <= L1 - t; ++u)
        for (int v = 0; v <= L1 - t - u; ++v, ++h)
          np->s1[sz(x) * sz(nh1) + sz(h)] = md::box_index(L2, t + (x == 0), u + (x == 1), v + (x == 2));
  }
  for (int c = 0; c < 6; ++c) {
    const int e[3] = {(kCu[c] == 0) + (kCv[c] == 0), (kCu[c] == 1) + (kCv[c] == 1), (kCu[c] == 2) + (kCv[c] == 2)};
    int h = 0;
    for (int t = 0; t <= L; ++t)
      for (int u = 0; u <= L - t; ++u)
        for (int v = 0; v <= L - t - u; ++v, ++h)
          np->s2[sz(c) * sz(nh0) + sz(h)] = md::box_index(L2, t + e[0], u + e[1], v + e[2]);
  }
  slot.store(np, std::memory_order_release);
  return *np;
}

// dst[box(Lb, t, u, v)] += w fx[t] fy[u] fz[v],  t <= nx, u <= ny, v <= nz (nx + ny + nz <= Lb)
inline void add_product(double* __restrict dst, int Lb, double w, const double* fx, int nx, const double* fy, int ny,
                        const double* __restrict fz, int nz) noexcept {
  for (int t = 0; t <= nx; ++t) {
    const double wx = w * fx[t];
    if (wx == 0.0) continue;
    for (int u = 0; u <= ny; ++u) {
      const double wxy = wx * fy[u];
      double* __restrict row = dst + md::box_off(Lb, t, u);
      for (int v = 0; v <= nz; ++v) row[v] += wxy * fz[v];
    }
  }
}

}  // namespace

void nuclear_hess_contracted(const ShellView& a, const ShellView& b, Angular ang, const double* w,
                             std::span<const PointCharge> q, bool full, Workspace& ws, double aa[6], double* ac,
                             double* cc) {
  if (a.l < 0 || b.l < 0 || a.l > hess_max_l || b.l > hess_max_l)
    throw std::invalid_argument("bite::kernel::nuclear_hess_contracted: shell l outside [0, hess_max_l]");
  const std::size_t nq = q.size();
  for (std::size_t e = 0; e < 6 * nq; ++e) cc[e] = 0.0;
  if (full) {
    for (int c = 0; c < 6; ++c) aa[c] = 0.0;
    for (std::size_t e = 0; e < 9 * nq; ++e) ac[e] = 0.0;
  }
  if (nq == 0) return;
  Workspace::Scope scope(ws);
  const ShellPairData B = make_shell_pair_data(a, b, ang, ws, kPairThreshold, false);
  const int npp = B.nprim;
  if (npp == 0) return;
  const int la = a.l, lb = b.l, L = la + lb, L1 = L + 1, L2 = L + 2;
  const int nca = math::ncart(la), ncb = math::ncart(lb);
  const bool sph = ang == Angular::Spherical;
  const int nfa = sph ? math::nsph(la) : nca, nfb = sph ? math::nsph(lb) : ncb;
  const int kca = a.ncontr, kcb = b.ncontr;
  const std::size_t ncc = sz(nca) * sz(ncb);

  // cartesian weights of every contraction pair: Wc[ka kcb + kb][ca][cb] = sum_{fa, fb} Ca[fa][ca] w Cb[fb][cb]
  double* Wc = ws.alloc(sz(kca) * sz(kcb) * ncc);
  {
    const double* Ca = sph ? math::cart2sph_matrix(la) : nullptr;
    const double* Cb = sph ? math::cart2sph_matrix(lb) : nullptr;
    double* tmp = ws.alloc(sz(nfa) * sz(ncb));
    const std::size_t dj = sz(kcb) * sz(nfb);
    for (int ka = 0; ka < kca; ++ka)
      for (int kb = 0; kb < kcb; ++kb) {
        for (int fa = 0; fa < nfa; ++fa) {
          const double* wr = w + (sz(ka) * sz(nfa) + sz(fa)) * dj + sz(kb) * sz(nfb);
          for (int cb = 0; cb < ncb; ++cb) {
            double s = 0.0;
            if (sph) {
              for (int fb = 0; fb < nfb; ++fb) s += wr[fb] * Cb[sz(fb) * sz(ncb) + sz(cb)];
            } else {
              s = wr[cb];
            }
            tmp[sz(fa) * sz(ncb) + sz(cb)] = s;
          }
        }
        double* dst = Wc + (sz(ka) * sz(kcb) + sz(kb)) * ncc;
        for (int ca = 0; ca < nca; ++ca)
          for (int cb = 0; cb < ncb; ++cb) {
            double s = 0.0;
            if (sph) {
              for (int fa = 0; fa < nfa; ++fa) s += Ca[sz(fa) * sz(nca) + sz(ca)] * tmp[sz(fa) * sz(ncb) + sz(cb)];
            } else {
              s = tmp[sz(ca) * sz(ncb) + sz(cb)];
            }
            dst[sz(ca) * sz(ncb) + sz(cb)] = s;
          }
      }
  }

  const int nh0 = md::nherm(L), nh1 = md::nherm(L1), nh2 = md::nherm(L2);
  double* Wk = ws.alloc(ncc);
  double* DE = ws.alloc(sz(nh0));
  double* DEA = ws.alloc(3 * sz(nh1));
  double* DEAA = ws.alloc(6 * sz(nh2));
  const std::size_t esz = md::e_size(la + 2, lb);
  double* T = ws.alloc(3 * esz);
  const int nt = L2 + 1;  // length of one derived 1-D factor (zero padded)
  const std::size_t fstride = 3 * sz(nt);
  double* F = ws.alloc(3 * sz(la + 1) * sz(lb + 1) * fstride);  // [d][i][j][e0|e1|e2][t]
  double* R = ws.alloc(sz(nh2));
  double* S = ws.alloc(sz(nh2));
  double* Rsum = ws.alloc(sz(nh2));
  double seeds[md::box_max_L + 1];
  const HessShiftPlan& plan = hess_shift_plan(L);
  const int* __restrict s1 = plan.s1.data();
  const int* __restrict s2 = plan.s2.data();
  const gh::CartPowers& pa = gh::cart_powers(la);
  const gh::CartPowers& pb = gh::cart_powers(lb);
  auto fac = [&](int d, int i, int j) { return F + ((sz(d) * sz(la + 1) + sz(i)) * sz(lb + 1) + sz(j)) * fstride; };

  for (int k = 0; k < npp; ++k) {
    const int ia = B.prim_a[k], ib = B.prim_b[k];
    const double ea = a.exps[ia], eb = b.exps[ib], p = ea + eb;
    // weights of this primitive pair
    bool any = false;
    for (std::size_t e = 0; e < ncc; ++e) Wk[e] = 0.0;
    for (int ka = 0; ka < kca; ++ka)
      for (int kb = 0; kb < kcb; ++kb) {
        const double c = a.coefs[sz(ka) * sz(a.nprim) + sz(ia)] * b.coefs[sz(kb) * sz(b.nprim) + sz(ib)];
        if (c == 0.0) continue;
        const double* src = Wc + (sz(ka) * sz(kcb) + sz(kb)) * ncc;
        for (std::size_t e = 0; e < ncc; ++e) Wk[e] += c * src[e];
        any = true;
      }
    if (!any) continue;
    // 1-D factors e0, e1, e2 per direction and (i, j)
    for (int d = 0; d < 3; ++d) {
      double* Td = T + sz(d) * esz;
      const double XAB = a.center[d] - b.center[d];
      md::hermite_e_1d_from(la + 2, lb, B.inv_2p[k], -eb / p * XAB, ea / p * XAB, d == 0 ? B.Kab[k] : 1.0, Td);
      auto E = [&](int i, int j, int t) { return Td[md::e_index(la + 2, lb, i, j, t)]; };
      for (int i = 0; i <= la; ++i)
        for (int j = 0; j <= lb; ++j) {
          double* f = fac(d, i, j);
          for (std::size_t e = 0; e < fstride; ++e) f[e] = 0.0;
          for (int t = 0; t <= i + j; ++t) f[t] = E(i, j, t);
          if (!full) continue;
          double* f1 = f + nt;
          double* f2 = f + 2 * nt;
          for (int t = 0; t <= i + j + 1; ++t) {
            double v = 2.0 * ea * E(i + 1, j, t);
            if (i > 0 && t <= i - 1 + j) v -= static_cast<double>(i) * E(i - 1, j, t);
            f1[t] = v;
          }
          for (int t = 0; t <= i + j + 2; ++t) {
            double v = 4.0 * ea * ea * E(i + 2, j, t);
            if (t <= i + j) v -= 2.0 * ea * static_cast<double>(2 * i + 1) * E(i, j, t);
            if (i > 1 && t <= i - 2 + j) v += static_cast<double>(i * (i - 1)) * E(i - 2, j, t);
            f2[t] = v;
          }
        }
    }
    // contracted bras
    for (int h = 0; h < nh0; ++h) DE[h] = 0.0;
    if (full) {
      for (std::size_t e = 0; e < 3 * sz(nh1); ++e) DEA[e] = 0.0;
      for (std::size_t e = 0; e < 6 * sz(nh2); ++e) DEAA[e] = 0.0;
    }
    for (int ca = 0; ca < nca; ++ca)
      for (int cb = 0; cb < ncb; ++cb) {
        const double om = Wk[sz(ca) * sz(ncb) + sz(cb)];
        if (om == 0.0) continue;
        const int i[3] = {pa.i[ca], pa.j[ca], pa.k[ca]}, j[3] = {pb.i[cb], pb.j[cb], pb.k[cb]};
        const double* f[3] = {fac(0, i[0], j[0]), fac(1, i[1], j[1]), fac(2, i[2], j[2])};
        const int n[3] = {i[0] + j[0], i[1] + j[1], i[2] + j[2]};
        add_product(DE, L, om, f[0], n[0], f[1], n[1], f[2], n[2]);
        if (!full) continue;
        for (int x = 0; x < 3; ++x) {
          const double* g[3] = {f[0], f[1], f[2]};
          int m[3] = {n[0], n[1], n[2]};
          g[x] += nt;
          m[x] += 1;
          add_product(DEA + sz(x) * sz(nh1), L1, om, g[0], m[0], g[1], m[1], g[2], m[2]);
        }
        for (int c = 0; c < 6; ++c) {
          const double* g[3] = {f[0], f[1], f[2]};
          int m[3] = {n[0], n[1], n[2]};
          g[kCu[c]] += nt;
          m[kCu[c]] += 1;
          g[kCv[c]] += nt;
          m[kCv[c]] += 1;
          add_product(DEAA + sz(c) * sz(nh2), L2, om, g[0], m[0], g[1], m[1], g[2], m[2]);
        }
      }
    // charges
    const double pref = 2.0 * md::pi / p;
    if (full)
      for (int h = 0; h < nh2; ++h) Rsum[h] = 0.0;
    for (std::size_t c = 0; c < nq; ++c) {
      const double qc = q[c].charge;
      if (qc == 0.0) continue;
      const double PC[3] = {B.Px[k] - q[c].position[0], B.Py[k] - q[c].position[1], B.Pz[k] - q[c].position[2]};
      const double R2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
      md::hermite_seeds_scaled(L2, p, R2, 0.0, pref, seeds);
      md::hermite_r_box(L2, seeds, PC, R, S);
      double* ccc = cc + 6 * c;
      for (int cu = 0; cu < 6; ++cu) {
        const int* __restrict idx = s2 + sz(cu) * sz(nh0);
        double t = 0.0;
        for (int h = 0; h < nh0; ++h) t += DE[h] * R[idx[h]];
        ccc[cu] -= qc * t;
      }
      if (!full) continue;
      double* acc = ac + 9 * c;
      for (int x = 0; x < 3; ++x) {
        const double* __restrict dea = DEA + sz(x) * sz(nh1);
        for (int v = 0; v < 3; ++v) {
          const int* __restrict idx = s1 + sz(v) * sz(nh1);
          double t = 0.0;
          for (int h = 0; h < nh1; ++h) t += dea[h] * R[idx[h]];
          acc[3 * x + v] += qc * t;
        }
      }
      const double mq = -qc;
      for (int h = 0; h < nh2; ++h) Rsum[h] += mq * R[h];
    }
    if (full)
      for (int c = 0; c < 6; ++c) {
        const double* __restrict d2 = DEAA + sz(c) * sz(nh2);
        double t = 0.0;
        for (int h = 0; h < nh2; ++h) t += d2[h] * Rsum[h];
        aa[c] += t;
      }
  }
}

}  // namespace bite::kernel
