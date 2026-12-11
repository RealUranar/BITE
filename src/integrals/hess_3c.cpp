// d^2 (ab|c) by the Hermite method (see hess_3c.hpp). One R evaluation of order L + 2 + lc per bra primitive pair
// (ket primitives contracted into the seeds, as in deriv_fast_coulomb.cpp) gives, after the ket gather,
//     W2[col][k, h''] = sum_g Int[col][g] R[h'' + g],  h'' in box(L + 2);
// then   AA / AB / BB = E^{XY} . W2,   AC_xy = -E^A_x . W2[h' + e_y],   CC_xy = E . W2[h + e_x + e_y]
// (each ket-centre derivative is a Hermite shift with a minus sign; the ket sign (-1)^lc sits in the seeds).
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "integrals/erfc_seeds.hpp"
#include "integrals/hess_3c.hpp"
#include "math/boys.hpp"
#include "md/hermite.hpp"
#include "md/hermite_box.hpp"

namespace bite::kernel {

namespace {

constexpr double kTwoPi52 = 34.986836655249725693;  // 2 pi^(5/2)
inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }
inline std::size_t r8(std::size_t n) noexcept { return (n + 7) & ~std::size_t{7}; }

// ---- seeds of all bra primitive pairs for total order Lt, ket primitives contracted in ---------------
// (the make_seeds of deriv_fast_coulomb.cpp, same operation order)
// seeds[(k*ncombo + combo)*ns + n], combo = j*ncc + cc, ns = Lt + 1; prefactor and ket sign included.
void make_seeds(const ShellPairData& ab, const ShellPairData& c, double omega, int Lt, double* __restrict seeds,
                double* R2, double* T, double* sc, double* m2a, double* F, Workspace& ws) {
  const int npp = ab.nprim, kc_n = c.nprim, nj = c.nj, ncc = c.ncontr_a;
  const int ncombo = nj * ncc, ns = Lt + 1;
  const double sign = (c.la & 1) ? -1.0 : 1.0;
  const double Cx = c.A[0], Cy = c.A[1], Cz = c.A[2];
  for (int k = 0; k < npp; ++k) {
    const double x = ab.Px[k] - Cx, y = ab.Py[k] - Cy, z = ab.Pz[k] - Cz;
    R2[k] = x * x + y * y + z * z;
  }
  std::memset(seeds, 0, sz(npp) * sz(ncombo) * sz(ns) * sizeof(double));
  double g[md::box_max_L + 1];
  if (omega == 0.0) {
    for (int kk = 0; kk < kc_n; ++kk) {
      const double q = c.p[kk];
      const double pre = sign * kTwoPi52 / q;
      for (int k = 0; k < npp; ++k) {
        const double p = ab.p[k];
        const double s = 1.0 / (p + q);
        const double alpha = p * q * s;
        T[k] = alpha * R2[k];
        sc[k] = pre / p * std::sqrt(s);
        m2a[k] = -2.0 * alpha;
      }
      math::boys_batch(Lt, T, sz(npp), F);
      for (int k = 0; k < npp; ++k) {
        double f = sc[k];
        const double r = m2a[k];
        for (int n = 0; n < ns; ++n, f *= r) g[n] = f * F[sz(n) * sz(npp) + sz(k)];
        double* sd = seeds + sz(k) * sz(ncombo) * sz(ns);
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
    Workspace::Scope scope(ws);
    const double* gall = erfc_seeds_all(ab.p, npp, c.p, kc_n, R2, 0.0, sign * kTwoPi52, Lt, omega, ws);
    for (int k = 0; k < npp; ++k) {
      const double p = ab.p[k];
      double* sd = seeds + sz(k) * sz(ncombo) * sz(ns);
      for (int kk = 0; kk < kc_n; ++kk) {
        const double q = c.p[kk];
        const double s = 1.0 / (p + q);
        if (gall)
          std::memcpy(g, gall + (sz(k) * sz(kc_n) + sz(kk)) * sz(ns), sz(ns) * sizeof(double));
        else
          md::hermite_seeds_scaled(Lt, p * q * s, R2[k], omega, sign * kTwoPi52 / (p * q) * std::sqrt(s), g);
        for (int j = 0; j < nj; ++j)
          for (int cc = 0; cc < ncc; ++cc) {
            const double w = c.wj[(sz(j) * sz(ncc) + sz(cc)) * sz(kc_n) + sz(kk)];
            double* s2 = sd + sz(j * ncc + cc) * sz(ns);
            const int nn = ns - 2 * j;
            for (int n = 0; n < nn; ++n) s2[n] += w * g[n];
          }
      }
    }
  }
}

// ---- cached index tables (lazy, process lifetime, lock-free lookup) ----------------------------------
// Gather plan for bra box(Lb) and ket (lc, ang): idx[g*nhb + h] = box_index(Lb + lc - 2 j(g), h + h'_g).
struct GatherPlan {
  int nhb = 0;
  int ngroups = 0;
  std::vector<int> idx;
  std::vector<int> group_j;
};
// Shifts of the pair box: s1[y*nherm(L+1) + h] = box_index(L + 2, h + e_y) for h in box(L + 1);
// s2[e*nherm(L) + h] = box_index(L + 2, h + e_x + e_y) for h in box(L), e in kHessComp order.
struct ShiftPlan2 {
  std::vector<int> s1, s2;
};

constexpr int kMaxL = 2 * hess_max_l;  // pair L
std::atomic<const GatherPlan*> g_gplans[2][max_angular_momentum + 1][kMaxL + 3];
std::atomic<const ShiftPlan2*> g_splans[kMaxL + 1];
std::mutex g_plan_mutex;

const GatherPlan& gather_plan(Angular ang, int lc, int Lb) {
  if (lc < 0 || lc > max_angular_momentum || Lb < 0 || Lb > kMaxL + 2)
    throw std::invalid_argument("bite::kernel: second-derivative gather plan out of range");
  std::atomic<const GatherPlan*>& slot = g_gplans[ang == Angular::Spherical ? 1 : 0][lc][Lb];
  const GatherPlan* p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  std::lock_guard<std::mutex> lk(g_plan_mutex);
  p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  static std::vector<std::unique_ptr<GatherPlan>> storage;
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

const ShiftPlan2& shift_plan2(int L) {
  if (L < 0 || L > kMaxL) throw std::invalid_argument("bite::kernel: second-derivative shift plan out of range");
  std::atomic<const ShiftPlan2*>& slot = g_splans[L];
  const ShiftPlan2* p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  std::lock_guard<std::mutex> lk(g_plan_mutex);
  p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  static std::vector<std::unique_ptr<ShiftPlan2>> storage;
  storage.push_back(std::make_unique<ShiftPlan2>());
  ShiftPlan2* np = storage.back().get();
  const int L2 = L + 2;
  for (int y = 0; y < 3; ++y)
    for (int t = 0; t <= L + 1; ++t)
      for (int u = 0; u <= L + 1 - t; ++u)
        for (int v = 0; v <= L + 1 - t - u; ++v) np->s1.push_back(md::box_index(L2, t + (y == 0), u + (y == 1), v + (y == 2)));
  for (int e = 0; e < 6; ++e) {
    int d[3] = {0, 0, 0};
    ++d[kHessComp[e][0]];
    ++d[kHessComp[e][1]];
    for (int t = 0; t <= L; ++t)
      for (int u = 0; u <= L - t; ++u)
        for (int v = 0; v <= L - t - u; ++v) np->s2.push_back(md::box_index(L2, t + d[0], u + d[1], v + d[2]));
  }
  slot.store(np, std::memory_order_release);
  return *np;
}

void check_pair_ket(const ShellPairData& base, const ShellPairData& c, const char* what) {
  if (base.one_centre || !c.one_centre)
    throw std::invalid_argument(std::string("bite::kernel::") + what + ": expects a two-centre pair and a one-centre shell");
  if (base.ang != c.ang) throw std::invalid_argument("bite::kernel: pair data built for different Angular types");
  if (base.la > hess_max_l || base.lb > hess_max_l || c.la > hess_max_l)
    throw std::invalid_argument(std::string("bite::kernel::") + what + ": shell l > hess_max_l");
}

}  // namespace

// =================================================================================================
// block form (every centre pair direct)
// =================================================================================================

void coulomb_3c_hess(const HessPair& ab, const ShellPairData& c, double omega, Workspace& ws, double* out) {
  if ((ab.built & kHessNeedAll) != kHessNeedAll)
    throw std::logic_error("bite::kernel::coulomb_3c_hess: the pair needs every derivative view (kHessNeedAll)");
  const ShellPairData& base = ab.base;
  check_pair_ket(base, c, "coulomb_3c_hess");
  const int lc = c.la, Lb = base.L, L2 = Lb + 2, Lt = L2 + lc;
  const int nf = c.nfa, ncc = c.ncontr_a, ncol = ncc * nf, nr = base.nrows;
  const std::size_t blk = sz(nr) * sz(ncol);
  std::memset(out, 0, sz(kHess3cNcomp) * blk * sizeof(double));
  const int npp = base.nprim, kc_n = c.nprim, nj = c.nj;
  if (npp == 0 || kc_n == 0) return;
  Workspace::Scope scope(ws);
  const KetTable& kt = ket_table(lc, c.ang);
  const GatherPlan& plan = gather_plan(c.ang, lc, L2);
  const ShiftPlan2& shp = shift_plan2(Lb);
  const int nh0 = base.nherm, nh1 = md::nherm(Lb + 1), nh2 = md::nherm(L2), nht = md::nherm(Lt);
  const int ncombo = nj * ncc, ns = Lt + 1;
  const std::size_t ktot = sz(npp) * sz(nh2);
  double* W2 = ws.alloc(sz(ncol) * ktot);
  double* seeds = ws.alloc(sz(npp) * sz(ncombo) * sz(ns));
  double* Rj = ws.alloc(sz(ncombo) * sz(nht));
  double* S = ws.alloc(sz(nht));
  double* R2 = ws.alloc(sz(npp));
  double* T = ws.alloc(sz(npp));
  double* scl = ws.alloc(sz(npp));
  double* m2a = ws.alloc(sz(npp));
  double* F = ws.alloc(sz(ns) * sz(npp));
  make_seeds(base, c, omega, Lt, seeds, R2, T, scl, m2a, F, ws);
  for (std::size_t e = 0; e < sz(ncol) * ktot; ++e) W2[e] = 0.0;
  const double Cx = c.A[0], Cy = c.A[1], Cz = c.A[2];
  for (int k = 0; k < npp; ++k) {
    const double PC[3] = {base.Px[k] - Cx, base.Py[k] - Cy, base.Pz[k] - Cz};
    const double* sd = seeds + sz(k) * sz(ncombo) * sz(ns);
    for (int j = 0; j < nj; ++j)
      for (int cc = 0; cc < ncc; ++cc) {
        const int ci = j * ncc + cc;
        md::hermite_r_box(Lt - 2 * j, sd + sz(ci) * sz(ns), PC, Rj + sz(ci) * sz(nht), S);
      }
    int gi = 0;
    for (int j = 0; j < nj; ++j)
      for (int x = 0; x < kt.ngroups[j]; ++x, ++gi) {
        const KetTable::Group& G = kt.groups[j][x];
        const int* idx = plan.idx.data() + sz(gi) * sz(nh2);
        for (int cc = 0; cc < ncc; ++cc) {
          const double* R = Rj + sz(j * ncc + cc) * sz(nht);
          for (int e = G.begin; e < G.end; ++e) {
            double* dst = W2 + (sz(cc) * sz(nf) + sz(kt.f[e])) * ktot + sz(k) * sz(nh2);
            const double val = kt.val[e];
            for (int h = 0; h < nh2; ++h) dst[h] += val * R[idx[h]];
          }
        }
      }
  }
  // o[r][col] = sign sum_{k,h} V.E[k][h][comp nr + r] W2[col][k, map(h)]
  auto prod = [&](const ShellPairData& V, int comp, const int* map, double sign, double* o) {
    const int nhv = V.nherm, nvp = V.nrows_pad;
    for (int r = 0; r < nr; ++r)
      for (int col = 0; col < ncol; ++col) {
        const double* w = W2 + sz(col) * ktot;
        double s = 0.0;
        for (int k = 0; k < npp; ++k) {
          const double* e = V.E + sz(k) * sz(nhv) * sz(nvp) + sz(comp) * sz(nr) + sz(r);
          const double* wk = w + sz(k) * sz(nh2);
          for (int h = 0; h < nhv; ++h) s += e[sz(h) * sz(nvp)] * wk[map ? map[h] : h];
        }
        o[sz(r) * sz(ncol) + sz(col)] = sign * s;
      }
  };
  for (int e = 0; e < 6; ++e) {
    prod(ab.daa, e, nullptr, 1.0, out + sz(kH3AA + e) * blk);
    prod(ab.dbb, e, nullptr, 1.0, out + sz(kH3BB + e) * blk);
    prod(base, 0, shp.s2.data() + sz(e) * sz(nh0), 1.0, out + sz(kH3CC + e) * blk);
  }
  for (int x = 0; x < 3; ++x)
    for (int y = 0; y < 3; ++y) {
      prod(ab.dab, 3 * x + y, nullptr, 1.0, out + sz(kH3AB + 3 * x + y) * blk);
      prod(ab.da, x, shp.s1.data() + sz(y) * sz(nh1), -1.0, out + sz(kH3AC + 3 * x + y) * blk);
      prod(ab.db, x, shp.s1.data() + sz(y) * sz(nh1), -1.0, out + sz(kH3BC + 3 * x + y) * blk);
    }
}

// =================================================================================================
// density- and coefficient-contracted form (RI-J Hessian)
// =================================================================================================

void coulomb_3c_hess_contracted(const ContractedHessBra& cb, const ShellPairData& c, const double* cvec, double omega,
                                Workspace& ws, double aa[6], double ac[9], double cc6[6]) {
  const ShellPairData& base = *cb.base;
  check_pair_ket(base, c, "coulomb_3c_hess_contracted");
  const int lc = c.la, Lb = base.L, L2 = Lb + 2, Lt = L2 + lc;
  const int nf = c.nfa, ncc = c.ncontr_a;
  const int npp = base.nprim, kc_n = c.nprim, nj = c.nj;
  if (npp == 0 || kc_n == 0) return;
  Workspace::Scope scope(ws);
  const KetTable& kt = ket_table(lc, c.ang);
  const GatherPlan& plan = gather_plan(c.ang, lc, L2);
  const ShiftPlan2& shp = shift_plan2(Lb);
  const int nh0 = md::nherm(Lb), nh1 = md::nherm(Lb + 1), nh2 = md::nherm(L2), nht = md::nherm(Lt);
  const int ncombo = nj * ncc, ns = Lt + 1, ngt = plan.ngroups;
  const std::size_t nSd = r8(sz(npp) * sz(ncombo) * sz(ns)), nR = r8(sz(ncombo) * sz(nht)), nS = r8(sz(nht)),
                    nK = r8(sz(npp)), nF = r8(sz(ns) * sz(npp)), nV = r8(sz(nh2)), nGm = r8(sz(ngt) * sz(ncc));
  double* basep = ws.alloc(nSd + nR + nS + 4 * nK + nF + nV + nGm);
  double* seeds = basep;
  double* Rj = seeds + nSd;
  double* S = Rj + nR;
  double* R2 = S + nS;
  double* T = R2 + nK;
  double* scl = T + nK;
  double* m2a = scl + nK;
  double* F = m2a + nK;
  double* __restrict V = F + nF;
  double* gam = V + nV;  // [group][cc]
  bool anyg = false;
  {
    int gi = 0;
    for (int j = 0; j < nj; ++j)
      for (int x = 0; x < kt.ngroups[j]; ++x, ++gi) {
        const KetTable::Group& G = kt.groups[j][x];
        for (int k = 0; k < ncc; ++k) {
          double s = 0.0;
          for (int e = G.begin; e < G.end; ++e) s += kt.val[e] * cvec[sz(k) * sz(nf) + sz(kt.f[e])];
          gam[sz(gi) * sz(ncc) + sz(k)] = s;
          anyg = anyg || s != 0.0;
        }
      }
  }
  if (!anyg) return;
  make_seeds(base, c, omega, Lt, seeds, R2, T, scl, m2a, F, ws);
  const int* idx_all = plan.idx.data();
  const int* __restrict s1 = shp.s1.data();
  const int* __restrict s2 = shp.s2.data();
  const double Cx = c.A[0], Cy = c.A[1], Cz = c.A[2];
  double gAA[6] = {0, 0, 0, 0, 0, 0}, gAC[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, gCC[6] = {0, 0, 0, 0, 0, 0};
  for (int k = 0; k < npp; ++k) {
    const double PC[3] = {base.Px[k] - Cx, base.Py[k] - Cy, base.Pz[k] - Cz};
    const double* sd = seeds + sz(k) * sz(ncombo) * sz(ns);
    for (int j = 0; j < nj; ++j)
      for (int k2 = 0; k2 < ncc; ++k2) {
        const int ci = j * ncc + k2;
        md::hermite_r_box(Lt - 2 * j, sd + sz(ci) * sz(ns), PC, Rj + sz(ci) * sz(nht), S);
      }
    for (int h = 0; h < nh2; ++h) V[h] = 0.0;
    for (int gi = 0; gi < ngt; ++gi) {
      const int j = plan.group_j[sz(gi)];
      const int* __restrict idx = idx_all + sz(gi) * sz(nh2);
      for (int k2 = 0; k2 < ncc; ++k2) {
        const double gm = gam[sz(gi) * sz(ncc) + sz(k2)];
        if (gm == 0.0) continue;
        const double* __restrict R = Rj + sz(j * ncc + k2) * sz(nht);
        for (int h = 0; h < nh2; ++h) V[h] += gm * R[idx[h]];
      }
    }
    // AA: E^AA . V
    const double* __restrict deaa = cb.DEAA + sz(k) * sz(nh2) * 6;
    double a[6] = {0, 0, 0, 0, 0, 0};
    for (int h = 0; h < nh2; ++h) {
      const double v = V[h];
      const double* d = deaa + 6 * sz(h);
      for (int e = 0; e < 6; ++e) a[e] += d[e] * v;
    }
    for (int e = 0; e < 6; ++e) gAA[e] += a[e];
    // AC: -E^A_x . V[h + e_y]
    const double* __restrict dea = cb.DEA + sz(k) * sz(nh1) * 3;
    for (int y = 0; y < 3; ++y) {
      const int* __restrict s = s1 + sz(y) * sz(nh1);
      double t0 = 0.0, t1 = 0.0, t2 = 0.0;
      for (int h = 0; h < nh1; ++h) {
        const double v = V[s[h]];
        t0 += dea[3 * sz(h)] * v;
        t1 += dea[3 * sz(h) + 1] * v;
        t2 += dea[3 * sz(h) + 2] * v;
      }
      gAC[y] -= t0;
      gAC[3 + y] -= t1;
      gAC[6 + y] -= t2;
    }
    // CC: E . V[h + e_x + e_y]
    const double* __restrict de = cb.DE + sz(k) * sz(nh0);
    for (int e = 0; e < 6; ++e) {
      const int* __restrict s = s2 + sz(e) * sz(nh0);
      double t = 0.0;
      for (int h = 0; h < nh0; ++h) t += de[h] * V[s[h]];
      gCC[e] += t;
    }
  }
  for (int e = 0; e < 6; ++e) {
    aa[e] += gAA[e];
    cc6[e] += gCC[e];
  }
  for (int e = 0; e < 9; ++e) ac[e] += gAC[e];
}

}  // namespace bite::kernel
