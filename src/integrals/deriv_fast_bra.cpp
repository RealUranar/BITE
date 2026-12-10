// Derivative bra data of a two-centre pair (Hermite method, see deriv_kernels.hpp):
// for every stored primitive pair k of the ordinary pair data and every output function pair row,
//     d/dA_x (a b)_row = sum_{h' in box(L+1)} E^A[k][h'][x*nrows + row] Lambda_h'(r; p_k, P_k)
// (likewise B), built from the 1-D Hermite tables of (la+1, lb+1):
//     d/dA_x [x_A^i e^{-a x_A^2}] = 2a x_A^{i+1} e^{..} - i x_A^{i-1} e^{..}
//  => D^A_t(i, j) = 2a E_t^{i+1, j} - i E_t^{i-1, j},   D^B_t(i, j) = 2b E_t^{i, j+1} - j E_t^{i, j-1},
// times the plain y / z factors; contraction coefficients and cart->sph of both shells are folded in exactly
// as in ShellPairData::E, and the primitive pairs are those of the ordinary pair data (same screening).
// The Hermite -> AO step uses a cached sparse recipe per (Angular, la, lb, side) (like pair_data.cpp's
// block plans): products of three 1-D factors, scattered with the non-zero cart->sph coefficients.
#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "integrals/deriv_kernels.hpp"
#include "math/cart2sph.hpp"
#include "md/hermite.hpp"
#include "md/hermite_box.hpp"

namespace bite::kernel {

namespace {

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }
inline int round4(int n) noexcept { return (n + 3) & ~3; }

void check_shell(const ShellView& s) {
  if (s.l < 0 || s.l > deriv_max_l)
    throw std::invalid_argument("bite::kernel: differentiated shell has l = " + std::to_string(s.l) + " outside [0, " +
                                std::to_string(deriv_max_l) + "]");
  if (s.nprim < 1 || s.ncontr < 1 || !s.exps || !s.coefs || !s.center)
    throw std::invalid_argument("bite::kernel: malformed ShellView");
}

ShellPairData make_view(const ShellPairData& base, int mult, const double* E, int nrp) {
  ShellPairData v = base;
  v.L = base.L + 1;
  v.nherm = md::nherm(v.L);
  v.nrows = mult * base.nrows;
  v.nrows_pad = nrp;
  v.E = E;
  v.E1 = nullptr;
  v.e1_size = 0;
  v.nfp = 0;
  v.Eu = nullptr;
  v.wc = nullptr;
  return v;
}

// ---- per-direction factor tables of one primitive pair ----------------------------------------------
// T_d = [ plain E (md::e_index(la+1, lb+1, i, j, t)) | D^A (i<=la, j<=lb, t<=L+1) | D^B (same) ]
struct TableLayout {
  int la, lb, L1;
  std::size_t esz;  // md::e_size(la+1, lb+1)
  std::size_t nd;   // (la+1)(lb+1)(L1+1)
  std::size_t total() const { return esz + 2 * nd; }
  std::size_t plain(int i, int j, int t) const { return md::e_index(la + 1, lb + 1, i, j, t); }
  std::size_t der(int side, int i, int j, int t) const {
    return esz + sz(side) * nd + (sz(i) * sz(lb + 1) + sz(j)) * sz(L1 + 1) + sz(t);
  }
};
TableLayout layout(int la, int lb) {
  TableLayout L{la, lb, la + lb + 1, md::e_size(la + 1, lb + 1), 0};
  L.nd = sz(la + 1) * sz(lb + 1) * sz(L.L1 + 1);
  return L;
}

// Recipe of the derivative block of one primitive pair (side 0: d/dA, 1: d/dB):
//   block[h'][x*nr0 + fa*nfb + fb] = sum coef * Tx[ix] Ty[iy] Tz[iz],  nr0 = nfa*nfb, row stride nrp = round4(3 nr0)
// Points and updates are stored in Hermite-index order (hb[h] .. hb[h+1] are the updates of row h'): the block
// is written one h'-row at a time, so every update hits the L1-resident current row. (In cartesian-pair order
// each update landed in a different row of the whole block, 142 KB for (ff), and missed L1.)
struct DerivPlan {
  int nh1 = 0, nr0 = 0, nrp = 0;
  std::vector<int> pix, piy, piz;   // points, sorted by h'
  std::vector<int> ur, up;          // updates: column x*nr0 + r within the h'-row, point index
  std::vector<double> ucoef;
  std::vector<int> hb;              // [nh1 + 1] update range of each h'-row
};

// Indexed by BOTH angular momenta: only the differentiated shell is limited to deriv_max_l, the other one
// may have any supported l (<= max_angular_momentum).
constexpr int kMaxL = max_angular_momentum;
std::atomic<const DerivPlan*> g_dplans[2][2][kMaxL + 1][kMaxL + 1];
std::mutex g_dplan_mutex;

const DerivPlan& deriv_plan(Angular ang, int side, int la, int lb) {
  const int ai = ang == Angular::Spherical ? 1 : 0;
  std::atomic<const DerivPlan*>& slot = g_dplans[ai][side][la][lb];
  const DerivPlan* p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  std::lock_guard<std::mutex> lk(g_dplan_mutex);
  p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  static std::vector<std::unique_ptr<DerivPlan>> storage;
  storage.push_back(std::make_unique<DerivPlan>());
  DerivPlan* np = storage.back().get();
  const TableLayout T = layout(la, lb);
  const int L1 = T.L1;
  np->nh1 = md::nherm(L1);
  const int nca = ncart(la), ncb = ncart(lb);
  const bool sph = ang == Angular::Spherical;
  const int nfa = sph ? nsph(la) : nca, nfb = sph ? nsph(lb) : ncb;
  np->nr0 = nfa * nfb;
  np->nrp = round4(3 * np->nr0);
  const double* Ca = sph ? math::cart2sph_matrix(la) : nullptr;
  const double* Cb = sph ? math::cart2sph_matrix(lb) : nullptr;
  std::vector<int> rows;
  std::vector<double> coefs;
  // raw points in cartesian-pair order; emitted below sorted (stably) by h'
  struct RawPoint {
    int h, ix, iy, iz, ubeg, uend;
  };
  std::vector<RawPoint> pts;
  std::vector<int> rcol;
  std::vector<double> rcoef;
  for (int ca = 0; ca < nca; ++ca) {
    int pa[3];
    cart_powers(la, ca, pa[0], pa[1], pa[2]);
    for (int cb = 0; cb < ncb; ++cb) {
      int pb[3];
      cart_powers(lb, cb, pb[0], pb[1], pb[2]);
      rows.clear();
      coefs.clear();
      for (int fa = 0; fa < nfa; ++fa) {
        const double wa = sph ? Ca[fa * nca + ca] : (ca == fa ? 1.0 : 0.0);
        if (wa == 0.0) continue;
        for (int fb = 0; fb < nfb; ++fb) {
          const double wb = sph ? Cb[fb * ncb + cb] : (cb == fb ? 1.0 : 0.0);
          if (wb == 0.0) continue;
          rows.push_back(fa * nfb + fb);
          coefs.push_back(wa * wb);
        }
      }
      if (rows.empty()) continue;
      for (int dx = 0; dx < 3; ++dx) {
        int n[3];
        for (int d = 0; d < 3; ++d) n[d] = pa[d] + pb[d] + (d == dx ? 2 : 1);
        for (int t = 0; t < n[0]; ++t)
          for (int u = 0; u < n[1]; ++u)
            for (int v = 0; v < n[2]; ++v) {
              const int idx[3] = {t, u, v};
              int pi[3];
              for (int d = 0; d < 3; ++d)
                pi[d] = static_cast<int>(d == dx ? T.der(side, pa[d], pb[d], idx[d]) : T.plain(pa[d], pb[d], idx[d]));
              RawPoint rp{static_cast<int>(md::box_index(L1, t, u, v)), pi[0], pi[1], pi[2],
                          static_cast<int>(rcol.size()), 0};
              for (std::size_t e = 0; e < rows.size(); ++e) {
                rcol.push_back(dx * np->nr0 + rows[e]);
                rcoef.push_back(coefs[e]);
              }
              rp.uend = static_cast<int>(rcol.size());
              pts.push_back(rp);
            }
      }
    }
  }
  std::stable_sort(pts.begin(), pts.end(), [](const RawPoint& x, const RawPoint& y) { return x.h < y.h; });
  np->hb.assign(sz(np->nh1) + 1, 0);
  for (const RawPoint& rp : pts) {
    const int pidx = static_cast<int>(np->pix.size());
    np->pix.push_back(rp.ix);
    np->piy.push_back(rp.iy);
    np->piz.push_back(rp.iz);
    for (int e = rp.ubeg; e < rp.uend; ++e) {
      np->ur.push_back(rcol[sz(e)]);
      np->up.push_back(pidx);
      np->ucoef.push_back(rcoef[sz(e)]);
    }
    np->hb[sz(rp.h) + 1] = static_cast<int>(np->ur.size());
  }
  for (int h = 0; h < np->nh1; ++h) np->hb[sz(h) + 1] = std::max(np->hb[sz(h) + 1], np->hb[sz(h)]);
  slot.store(np, std::memory_order_release);
  return *np;
}

// block[h'][r] (nh1 x nrp, fully written) for one primitive pair; val: scratch of plan.pix.size()
void build_block(const DerivPlan& dp, const double* Tx, const double* Ty, const double* Tz, double scale,
                 double* __restrict block, double* __restrict val) {
  const int np = static_cast<int>(dp.pix.size());
  const int* __restrict ix = dp.pix.data();
  const int* __restrict iy = dp.piy.data();
  const int* __restrict iz = dp.piz.data();
  for (int i = 0; i < np; ++i) val[i] = scale * Tx[ix[i]] * Ty[iy[i]] * Tz[iz[i]];
  const int nh1 = dp.nh1;
  const std::size_t nrp = sz(dp.nrp);
  const int* __restrict hb = dp.hb.data();
  const int* __restrict ur = dp.ur.data();
  const int* __restrict upp = dp.up.data();
  const double* __restrict uc = dp.ucoef.data();
  for (int h = 0; h < nh1; ++h) {
    double* __restrict row = block + sz(h) * nrp;
    for (std::size_t r = 0; r < nrp; ++r) row[r] = 0.0;
    const int e = hb[h + 1];
    for (int i = hb[h]; i < e; ++i) row[ur[i]] += uc[i] * val[upp[i]];
  }
}

}  // namespace

DerivPair make_deriv_pair(const ShellView& a, const ShellView& b, Angular ang, unsigned need, Workspace& ws) {
  const bool nA = (need & kPairNeedA) != 0, nB = (need & kPairNeedB) != 0;
  if (nA) check_shell(a);
  if (nB) check_shell(b);
  DerivPair p;
  p.ang = ang;
  p.a = a;
  p.b = b;
  const bool base_e = (need & kPairNoBaseE) == 0 || (!nA && !nB);
  p.base = make_shell_pair_data(a, b, ang, ws, kPairThreshold, base_e);
  p.built = (base_e ? kPairNeedBase : 0u) | (nA ? kPairNeedA : 0u) | (nB ? kPairNeedB : 0u);
  if (!nA && !nB) return p;

  const ShellPairData& B = p.base;
  const int la = a.l, lb = b.l, L1 = la + lb + 1, nh1 = md::nherm(L1);
  const int kca = a.ncontr, kcb = b.ncontr;
  const int nr = B.nrows;  // kca * nfa * kcb * nfb
  const int nfa = B.nfa, nfb = B.nfb;
  const int npp = B.nprim;
  const int nrp3 = round4(3 * nr), nrp6 = round4(6 * nr);
  const bool combined_only = nA && nB && (need & kPairNeedCombined) != 0;
  double* EA = nA && !combined_only ? ws.alloc(sz(npp) * sz(nh1) * sz(nrp3) + 1) : nullptr;
  double* EB = nB && !combined_only ? ws.alloc(sz(npp) * sz(nh1) * sz(nrp3) + 1) : nullptr;
  double* EAB = (nA && nB) ? ws.alloc(sz(npp) * sz(nh1) * sz(nrp6) + 1) : nullptr;
  if (EA) p.da = make_view(B, 3, EA, nrp3);
  if (EB) p.db = make_view(B, 3, EB, nrp3);
  if (EAB) p.dab = make_view(B, 6, EAB, nrp6);
  if (npp == 0) return p;

  Workspace::Scope scope(ws);
  double* E3tmp = combined_only ? ws.alloc(sz(nh1) * sz(nrp3)) : nullptr;  // one primitive pair, one side
  const TableLayout TL = layout(la, lb);
  const std::size_t tsz = TL.total();
  double* Tab = ws.alloc(3 * tsz);
  const bool single = kca == 1 && kcb == 1;
  const DerivPlan* plans[2] = {nA ? &deriv_plan(ang, 0, la, lb) : nullptr, nB ? &deriv_plan(ang, 1, la, lb) : nullptr};
  const int nr0 = nfa * nfb, nrpu = round4(3 * nr0);
  std::size_t nval = 0;
  for (const DerivPlan* dp : plans)
    if (dp) nval = std::max(nval, dp->pix.size());
  double* val = ws.alloc(nval + 1);
  double* blk = single ? nullptr : ws.alloc(sz(nh1) * sz(nrpu));
  for (int k = 0; k < npp; ++k) {
    const int ia = B.prim_a[k], ib = B.prim_b[k];
    const double ea = a.exps[ia], eb = b.exps[ib];
    const double p = ea + eb;
    for (int d = 0; d < 3; ++d) {
      double* Td = Tab + sz(d) * tsz;
      const double XAB = a.center[d] - b.center[d];  // P - A = -(b/p) XAB exactly (0 for equal centres)
      md::hermite_e_1d_from(la + 1, lb + 1, B.inv_2p[k], -eb / p * XAB, ea / p * XAB, d == 0 ? B.Kab[k] : 1.0, Td);
      for (int i = 0; i <= la; ++i)
        for (int j = 0; j <= lb; ++j)
          for (int t = 0; t <= L1; ++t) {
            double vA = 2.0 * ea * Td[TL.plain(i + 1, j, t)];
            if (i > 0) vA -= static_cast<double>(i) * Td[TL.plain(i - 1, j, t)];
            double vB = 2.0 * eb * Td[TL.plain(i, j + 1, t)];
            if (j > 0) vB -= static_cast<double>(j) * Td[TL.plain(i, j - 1, t)];
            Td[TL.der(0, i, j, t)] = vA;
            Td[TL.der(1, i, j, t)] = vB;
          }
    }
    const double* Tx = Tab;
    const double* Ty = Tab + tsz;
    const double* Tz = Tab + 2 * tsz;
    for (int side = 0; side < 2; ++side) {
      const DerivPlan* dp = plans[side];
      if (!dp) continue;
      double* E3 = combined_only ? E3tmp : (side == 0 ? EA : EB) + sz(k) * sz(nh1) * sz(nrp3);
      if (single) {
        build_block(*dp, Tx, Ty, Tz, a.coefs[ia] * b.coefs[ib], E3, val);  // rows x*nr + r, padding zeroed
      } else {
        build_block(*dp, Tx, Ty, Tz, 1.0, blk, val);
        for (int h = 0; h < nh1; ++h) {
          double* dst = E3 + sz(h) * sz(nrp3);
          for (int r = 3 * nr; r < nrp3; ++r) dst[r] = 0.0;
          const double* src = blk + sz(h) * sz(nrpu);
          for (int ka = 0; ka < kca; ++ka) {
            const double wa = a.coefs[sz(ka) * sz(a.nprim) + sz(ia)];
            for (int kb = 0; kb < kcb; ++kb) {
              const double w = wa * b.coefs[sz(kb) * sz(b.nprim) + sz(ib)];
              for (int x = 0; x < 3; ++x)
                for (int fa = 0; fa < nfa; ++fa) {
                  double* drow = dst + sz(x) * sz(nr) + ((sz(ka) * sz(nfa) + sz(fa)) * sz(kcb) + sz(kb)) * sz(nfb);
                  const double* srow = src + sz(x) * sz(nr0) + sz(fa) * sz(nfb);
                  for (int fb = 0; fb < nfb; ++fb) drow[fb] = w * srow[fb];
                }
            }
          }
        }
      }
      if (EAB) {
        for (int h = 0; h < nh1; ++h) {
          const double* src = E3 + sz(h) * sz(nrp3);
          double* dst = EAB + (sz(k) * sz(nh1) + sz(h)) * sz(nrp6);
          std::memcpy(dst + sz(3 * side) * sz(nr), src, 3 * sz(nr) * sizeof(double));
          if (side == 1)
            for (int r = 6 * nr; r < nrp6; ++r) dst[r] = 0.0;
        }
      }
    }
  }
  return p;
}

}  // namespace bite::kernel
