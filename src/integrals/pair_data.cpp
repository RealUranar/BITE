// Shell-pair data builders; see pair_data.hpp for layout, screening and ownership.
#include "integrals/pair_data.hpp"

#include <algorithm>
#include <array>
#include <utility>
#include <atomic>
#include <memory>
#include <mutex>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "math/cart2sph.hpp"
#include "md/hermite.hpp"
#include "md/hermite_box.hpp"

namespace bite::kernel {

namespace {

constexpr int kMaxL = 10;
constexpr double kPi = 3.14159265358979323846;
constexpr int kMaxCart = (kMaxL + 1) * (kMaxL + 2) / 2;

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

void check_l(const ShellView& s) {
  if (s.l < 0 || s.l > kMaxL) throw std::invalid_argument("bite::kernel: shell angular momentum outside [0, 10]");
}

int* alloc_int(Workspace& ws, int n) {
  double* raw = ws.alloc(sz((n + 1) / 2));
  int* p = reinterpret_cast<int*>(raw);
  for (int i = 0; i < n; ++i) ::new (static_cast<void*>(p + i)) int(0);
  return p;
}

// md::hermite_e_1d_from with compile-time (la, lb): operation for operation the same recursion (so the
// tables are bit-identical), but with constant loop bounds the compiler emits straight-line code.
template <int LA, int LB>
void e1d_fixed(double oo2p, double XPA, double XPB, double e00, double* E) noexcept {
  constexpr int L = LA + LB, ld = L + 1;
  auto at = [E](int i, int j) noexcept { return E + (i * (LB + 1) + j) * ld; };
  {
    double* d = at(0, 0);
    d[0] = e00;
    for (int t = 1; t <= L; ++t) d[t] = 0.0;
  }
  for (int i = 0; i < LA; ++i) {
    const double* s = at(i, 0);
    double* d = at(i + 1, 0);
    for (int t = 0; t <= i + 1; ++t) {
      double v = 0.0;
      if (t >= 1) v += oo2p * s[t - 1];
      if (t <= i) v += XPA * s[t];
      if (t + 1 <= i) v += (t + 1) * s[t + 1];
      d[t] = v;
    }
    for (int t = i + 2; t <= L; ++t) d[t] = 0.0;
  }
  for (int i = 0; i <= LA; ++i)
    for (int j = 0; j < LB; ++j) {
      const double* s = at(i, j);
      double* d = at(i, j + 1);
      const int tmax = i + j + 1;
      d[0] = XPB * s[0] + (tmax >= 2 ? s[1] : 0.0);
      for (int t = 1; t <= tmax; ++t) {
        double v = oo2p * s[t - 1];
        if (t < tmax) v += XPB * s[t];
        if (t + 1 < tmax) v += (t + 1) * s[t + 1];
        d[t] = v;
      }
      for (int t = tmax + 1; t <= L; ++t) d[t] = 0.0;
    }
}

using E1dFn = void (*)(double, double, double, double, double*) noexcept;
constexpr int kE1dFixed = 4;  // la, lb < 4: fixed-size variants
template <int... I>
constexpr std::array<E1dFn, sizeof...(I)> e1d_table(std::integer_sequence<int, I...>) {
  return {&e1d_fixed<I / kE1dFixed, I % kE1dFixed>...};
}
constexpr std::array<E1dFn, kE1dFixed * kE1dFixed> kE1d = e1d_table(std::make_integer_sequence<int, kE1dFixed * kE1dFixed>{});

// The 1-D table builder for (la, lb): fixed-size variant if available, else md::hermite_e_1d_from.
struct E1d {
  int la, lb;
  E1dFn fn;
  E1d(int a, int b) noexcept : la(a), lb(b), fn(a < kE1dFixed && b < kE1dFixed ? kE1d[sz(a * kE1dFixed + b)] : nullptr) {}
  void operator()(double oo2p, double XPA, double XPB, double e00, double* E) const noexcept {
    if (fn)
      fn(oo2p, XPA, XPB, e00, E);
    else
      md::hermite_e_1d_from(la, lb, oo2p, XPA, XPB, e00, E);
  }
};

// Indices of primitives with a non-zero coefficient in at least one contraction.
int significant_prims(const ShellView& s, int* idx) {
  int n = 0;
  for (int k = 0; k < s.nprim; ++k) {
    bool nz = false;
    for (int c = 0; c < s.ncontr; ++c) nz = nz || (s.coefs[c * s.nprim + k] != 0.0);
    if (nz) idx[n++] = k;
  }
  return n;
}

// Per-class recipe of the Hermite -> AO block of one primitive pair (built once per (ang, la, lb),
// cached for the process lifetime, lock-free lookup):
//   block[h][r] = sum_{terms of row r} coef * Ex[ia,ib][t] Ey[ja,jb][u] Ez[ka,kb][v],
//   h = box_off(L, t, u) + v over the non-zero sub-box t <= ia+ib, u <= ja+jb, v <= ka+kb;
// row r = fa*nfb + fb; coef = Ca[fa][ca] Cb[fb][cb] (spherical) or 1 (cartesian, ca = fa, cb = fb).
struct BlockGroup {  // one cartesian pair (ca, cb): its sub-box and the rows it feeds
  int ex, ey, ez;     // offsets of the 1-D vectors in the x / y / z tables (md::e_index)
  int nt, nu, nv;     // sub-box extents
  int begin, end;     // entries [begin, end) of BlockPlan::row / coef
};
struct BlockPlan {
  int L = 0, nh = 0, nrows0 = 0;
  int nrp0 = 0;  // nrows0 rounded up to a multiple of 4: row stride of the built block
  std::vector<BlockGroup> groups;
  std::vector<int> row;
  std::vector<double> coef;
  std::vector<int> off;  // box_off(L, t, u) at t*(L+1) + u
  // flattened form (branch-free build): points p with value Ex[pix] Ey[piy] Ez[piz], then
  // updates block[udst] += ucoef * value[up]; in group order, so that consecutive updates hit
  // different addresses
  std::vector<int> pix, piy, piz;
  std::vector<int> udst, up;
  std::vector<double> ucoef;
  std::vector<int> uh, ur;  // udst split into h and row (pair_block_product)
};

std::atomic<const BlockPlan*> g_block_plans[2][kMaxL + 1][kMaxL + 1];
std::mutex g_block_mutex;

const BlockPlan& block_plan(Angular ang, int la, int lb) {
  const int ai = ang == Angular::Spherical ? 1 : 0;
  std::atomic<const BlockPlan*>& slot = g_block_plans[ai][la][lb];
  const BlockPlan* p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  std::lock_guard<std::mutex> lk(g_block_mutex);
  p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  static std::vector<std::unique_ptr<BlockPlan>> storage;  // owns the plans (guarded by the mutex)
  storage.push_back(std::make_unique<BlockPlan>());
  BlockPlan* np = storage.back().get();
  const int L = la + lb;
  np->L = L;
  np->nh = md::nherm(L);
  np->off.assign(sz((L + 1) * (L + 1)), 0);
  for (int t = 0; t <= L; ++t)
    for (int u = 0; u <= L - t; ++u) np->off[sz(t * (L + 1) + u)] = md::box_off(L, t, u);
  const int nca = ncart(la), ncb = ncart(lb);
  const bool sph = ang == Angular::Spherical;
  const int nfa = sph ? nsph(la) : nca, nfb = sph ? nsph(lb) : ncb;
  np->nrows0 = nfa * nfb;
  const double* Ca = sph ? math::cart2sph_matrix(la) : nullptr;
  const double* Cb = sph ? math::cart2sph_matrix(lb) : nullptr;
  int pa_[3][kMaxCart], pb_[3][kMaxCart];
  auto powers = [](int l, int (*pw)[kMaxCart]) {
    int c = 0;
    for (int i = l; i >= 0; --i)
      for (int j = l - i; j >= 0; --j, ++c) {
        pw[0][c] = i;
        pw[1][c] = j;
        pw[2][c] = l - i - j;
      }
  };
  powers(la, pa_);
  powers(lb, pb_);
  for (int ca = 0; ca < nca; ++ca)
    for (int cb = 0; cb < ncb; ++cb) {
      BlockGroup g;
      const int ia = pa_[0][ca], ja = pa_[1][ca], ka = pa_[2][ca];
      const int ib = pb_[0][cb], jb = pb_[1][cb], kb = pb_[2][cb];
      g.ex = static_cast<int>(md::e_index(la, lb, ia, ib, 0));
      g.ey = static_cast<int>(md::e_index(la, lb, ja, jb, 0));
      g.ez = static_cast<int>(md::e_index(la, lb, ka, kb, 0));
      g.nt = ia + ib + 1;
      g.nu = ja + jb + 1;
      g.nv = ka + kb + 1;
      g.begin = static_cast<int>(np->row.size());
      for (int fa = 0; fa < nfa; ++fa) {
        const double wa = sph ? Ca[fa * nca + ca] : (ca == fa ? 1.0 : 0.0);
        if (wa == 0.0) continue;
        for (int fb = 0; fb < nfb; ++fb) {
          const double wb = sph ? Cb[fb * ncb + cb] : (cb == fb ? 1.0 : 0.0);
          if (wb == 0.0) continue;
          np->row.push_back(fa * nfb + fb);
          np->coef.push_back(wa * wb);
        }
      }
      g.end = static_cast<int>(np->row.size());
      if (g.end > g.begin) np->groups.push_back(g);
    }
  np->nrp0 = (np->nrows0 + 3) & ~3;
  for (const BlockGroup& g : np->groups)
    for (int t = 0; t < g.nt; ++t)
      for (int u = 0; u < g.nu; ++u)
        for (int v = 0; v < g.nv; ++v) {
          const int pidx = static_cast<int>(np->pix.size());
          np->pix.push_back(g.ex + t);
          np->piy.push_back(g.ey + u);
          np->piz.push_back(g.ez + v);
          const int h = np->off[sz(t * (L + 1) + u)] + v;
          for (int e = g.begin; e < g.end; ++e) {
            np->udst.push_back(h * np->nrp0 + np->row[sz(e)]);
            np->up.push_back(pidx);
            np->ucoef.push_back(np->coef[sz(e)]);
            np->uh.push_back(h);
            np->ur.push_back(np->row[sz(e)]);
          }
        }
  slot.store(np, std::memory_order_release);
  return *np;
}

// block[h*nrp0 + r] = scale * sum (see BlockPlan) for one primitive pair; the whole nh x nrp0
// block is written (padding rows zero). val: scratch of bp.pix.size() doubles.
void build_block(const BlockPlan& bp, const double* E1, std::size_t e1, double scale, double* __restrict block,
                 double* __restrict val) {
  // (all bounds in locals: clang-cl compiles with -fno-strict-aliasing)
  const std::size_t nblk = sz(bp.nh) * sz(bp.nrp0);
  for (std::size_t i = 0; i < nblk; ++i) block[i] = 0.0;
  const double* __restrict Ex = E1;
  const double* __restrict Ey = E1 + e1;
  const double* __restrict Ez = E1 + 2 * e1;
  const int np = static_cast<int>(bp.pix.size());
  const int* __restrict ix = bp.pix.data();
  const int* __restrict iy = bp.piy.data();
  const int* __restrict iz = bp.piz.data();
  for (int i = 0; i < np; ++i) val[i] = scale * Ex[ix[i]] * Ey[iy[i]] * Ez[iz[i]];
  const int nu = static_cast<int>(bp.udst.size());
  const int* __restrict ud = bp.udst.data();
  const int* __restrict upp = bp.up.data();
  const double* __restrict uc = bp.ucoef.data();
  for (int i = 0; i < nu; ++i) block[ud[i]] += uc[i] * val[upp[i]];
}

// Hermite-weighted size of a primitive pair:
//   max over cartesian component pairs (ca, cb) of prod_d S_d(i_d, j_d),
//   S_d(i, j) = sum_t |E_t^{ij}(d)| s^t,  s = sqrt(2p)
// (the powers of a component are shared between the directions, i+j+k = l: maximising each
// direction separately would credit e.g. a tight high-l primitive with the size of its (0,0)
// 1-D factor in all three directions at once and inflate the bound by orders of magnitude).
double pair_size(int la, int lb, const double* E, std::size_t e1, double s) {
  double S[3][(kMaxL + 1) * (kMaxL + 1)];
  for (int d = 0; d < 3; ++d)
    for (int i = 0; i <= la; ++i)
      for (int j = 0; j <= lb; ++j) {
        const double* e = E + sz(d) * e1 + md::e_index(la, lb, i, j, 0);
        double acc = 0.0, f = 1.0;
        for (int t = 0; t <= i + j; ++t, f *= s) acc += std::abs(e[t]) * f;
        S[d][i * (lb + 1) + j] = acc;
      }
  double best = 0.0;
  for (int ia = la; ia >= 0; --ia)
    for (int ja = la - ia; ja >= 0; --ja) {
      const int ka = la - ia - ja;
      for (int ib = lb; ib >= 0; --ib)
        for (int jb = lb - ib; jb >= 0; --jb) {
          const int kb = lb - ib - jb;
          best = std::max(best, S[0][ia * (lb + 1) + ib] * S[1][ja * (lb + 1) + jb] * S[2][ka * (lb + 1) + kb]);
        }
    }
  return best;
}

// One-centre variant (light: E / E1 only when `full`).
ShellPairData build_one(const ShellView& a, Angular ang, Workspace& ws, bool full) {
  check_l(a);
  ShellPairData d;
  d.la = a.l;
  d.lb = 0;
  d.ncontr_a = a.ncontr;
  d.ncontr_b = 1;
  d.nfa = ang == Angular::Spherical ? nsph(d.la) : ncart(d.la);
  d.nfb = 1;
  d.ang = ang;
  d.one_centre = true;
  for (int x = 0; x < 3; ++x) d.A[x] = d.B[x] = a.center[x];
  d.L = d.la;
  d.nherm = md::nherm(d.L);
  d.nrows = d.ncontr_a * d.nfa;
  d.nrows_pad = (d.nrows + 3) & ~3;
  d.e1_size = static_cast<int>(md::e_size(d.la, 0));
  const int K = a.nprim, nc = a.ncontr, l = a.l;
  d.nj = (ang == Angular::Spherical) ? 1 : l / 2 + 1;
  // one block: p | inv_2p | P (3) | Kab | bound | wj ; ints: prim_a, prim_b
  double* blk = ws.alloc(sz(K) * (7 + sz(d.nj) * sz(nc)));
  int* pa = alloc_int(ws, 2 * K);
  int* pb = pa + K;
  double* p = blk;
  double* inv_2p = p + K;
  double* Pxyz = inv_2p + K;
  double* Kab = Pxyz + 3 * sz(K);
  double* bound = Kab + K;
  double* wj = bound + K;
  int m = 0;
  for (int k = 0; k < K; ++k) {
    bool nz = false;
    for (int c = 0; c < nc; ++c) nz = nz || (a.coefs[c * K + k] != 0.0);
    if (nz) pa[m++] = k;
  }
  d.nprim = m;
  double bmax = 0.0;
  for (int i = 0; i < m; ++i) {
    const int k = pa[i];
    const double q = a.exps[k];
    p[i] = q;
    inv_2p[i] = 0.5 / q;
    Kab[i] = 1.0;
    pb[i] = 0;
    double wmax = 0.0;
    for (int c = 0; c < nc; ++c) wmax = std::max(wmax, std::abs(a.coefs[c * K + k]));
    const double pq = kPi / q;
    bound[i] = wmax * pq * std::sqrt(pq);
    bmax = std::max(bmax, bound[i]);
    // (2q)^-l and q^j by repeated multiplication
    double base = 1.0;
    const double inv2q = 0.5 / q;
    for (int x = 0; x < l; ++x) base *= inv2q;
    double qj = base;
    for (int j = 0; j < d.nj; ++j, qj *= q)
      for (int c = 0; c < nc; ++c) wj[(sz(j) * sz(nc) + sz(c)) * sz(m) + sz(i)] = a.coefs[c * K + k] * qj;
  }
  // centre arrays (stride m)
  for (int i = 0; i < m; ++i) {
    Pxyz[i] = a.center[0];
    Pxyz[sz(m) + sz(i)] = a.center[1];
    Pxyz[2 * sz(m) + sz(i)] = a.center[2];
  }
  d.p = p;
  d.inv_2p = inv_2p;
  d.Px = Pxyz;
  d.Py = Pxyz + m;
  d.Pz = Pxyz + 2 * sz(m);
  d.Kab = Kab;
  d.bound = bound;
  d.bound_max = bmax;
  d.prim_a = pa;
  d.prim_b = pb;
  d.wj = wj;
  if (!full) return d;

  const std::size_t e1 = sz(d.e1_size);
  const int nh = d.nherm;
  double* E1 = ws.alloc(std::max<std::size_t>(sz(m) * 3 * e1, 1));
  double* E = ws.alloc(std::max<std::size_t>(sz(m) * sz(nh) * sz(d.nrows_pad), 1));
  Workspace::Mark mk = ws.mark();
  const BlockPlan& bp = block_plan(ang, l, 0);
  double* tmp = ws.alloc(sz(bp.nrp0) * sz(nh));
  double* val = ws.alloc(bp.pix.size());
  for (int i = 0; i < m; ++i) {
    double* e = E1 + sz(i) * 3 * e1;
    for (int x = 0; x < 3; ++x) md::hermite_e_1d_from(l, 0, inv_2p[i], 0.0, 0.0, 1.0, e + sz(x) * e1);
    double* Ek = E + sz(i) * sz(nh) * sz(d.nrows_pad);
    if (nc == 1) {
      build_block(bp, e, e1, a.coefs[pa[i]], Ek, val);
    } else {
      build_block(bp, e, e1, 1.0, tmp, val);
      for (int h = 0; h < nh; ++h)
        for (int c = 0; c < nc; ++c) {
          const double w = a.coefs[c * K + pa[i]];
          for (int f = 0; f < d.nfa; ++f)
            Ek[sz(h) * sz(d.nrows_pad) + sz(c * d.nfa + f)] = w * tmp[sz(h) * sz(bp.nrp0) + sz(f)];
        }
    }
    for (int h = 0; h < nh; ++h)
      for (int r = d.nrows; r < d.nrows_pad; ++r) Ek[sz(h) * sz(d.nrows_pad) + sz(r)] = 0.0;
  }
  ws.release(mk);
  d.E1 = E1;
  d.E = E;
  return d;
}

// Two-centre builder.
ShellPairData build_pair(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws, double threshold,
                         bool with_e) {
  check_l(a);
  check_l(b);
  ShellPairData d;
  d.la = a.l;
  d.lb = b.l;
  d.ncontr_a = a.ncontr;
  d.ncontr_b = b.ncontr;
  d.nfa = ang == Angular::Spherical ? nsph(d.la) : ncart(d.la);
  d.nfb = ang == Angular::Spherical ? nsph(d.lb) : ncart(d.lb);
  d.ang = ang;
  d.one_centre = false;
  for (int x = 0; x < 3; ++x) {
    d.A[x] = a.center[x];
    d.B[x] = b.center[x];
  }
  d.L = d.la + d.lb;
  d.nherm = md::nherm(d.L);
  // row counts are int (derivative views use 6 * nrows): refuse pairs whose function-pair count cannot be
  // represented instead of wrapping around (huge general contractions)
  if (static_cast<long long>(d.ncontr_a) * d.nfa * d.ncontr_b * d.nfb > std::numeric_limits<int>::max() / 8)
    throw std::length_error("bite::kernel::make_shell_pair_data: shell pair has too many function pairs");
  d.nrows = d.ncontr_a * d.nfa * d.ncontr_b * d.nfb;
  d.nrows_pad = (d.nrows + 3) & ~3;
  d.e1_size = static_cast<int>(md::e_size(d.la, d.lb));
  const std::size_t e1 = sz(d.e1_size);
  const int la = d.la, lb = d.lb;

  int* ia_list = alloc_int(ws, a.nprim + b.nprim);
  int* ib_list = ia_list + a.nprim;
  const int na = significant_prims(a, ia_list);
  const int nb = significant_prims(b, ib_list);
  const int ncand = na * nb;

  // candidate arrays (compacted in place after screening): p | inv_2p | Px | Py | Pz | Kab | bound
  double* blk = ws.alloc(7 * sz(ncand));
  double* p = blk;
  double* inv_2p = p + ncand;
  double* Px = inv_2p + ncand;
  double* Py = Px + ncand;
  double* Pz = Py + ncand;
  double* Kab = Pz + ncand;
  double* bound = Kab + ncand;
  int* pa = alloc_int(ws, 2 * ncand);
  int* pb = pa + ncand;
  double* E1 = ws.alloc(std::max<std::size_t>(sz(ncand) * 3 * e1, 1));

  const double AB[3] = {d.A[0] - d.B[0], d.A[1] - d.B[1], d.A[2] - d.B[2]};
  const double AB2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  int n = 0;
  double bmax = 0.0;
  const E1d e1d(la, lb);
  for (int i = 0; i < na; ++i)
    for (int j = 0; j < nb; ++j) {
      const int ka = ia_list[i], kb = ib_list[j];
      const double ea = a.exps[ka], eb = b.exps[kb];
      const double pp = ea + eb;
      const double ip = 1.0 / pp;
      const double K = std::exp(-(ea * eb * ip) * AB2);
      if (!(K > 0.0)) continue;  // underflow: exact zero contribution
      double wmax = 0.0;
      for (int ca = 0; ca < a.ncontr; ++ca) {
        const double wa = std::abs(a.coefs[ca * a.nprim + ka]);
        for (int cb = 0; cb < b.ncontr; ++cb) wmax = std::max(wmax, wa * std::abs(b.coefs[cb * b.nprim + kb]));
      }
      if (wmax == 0.0) continue;
      double* e = E1 + sz(n) * 3 * e1;
      const double oo2p = 0.5 * ip;
      double P[3];
      for (int x = 0; x < 3; ++x) {
        // P - A, P - B from the centre difference (exact zeros for coincident centres; the absolute form
        // (a A + b B)/p - A leaves ulp(|A|) offsets that odd Hermite terms amplify, e.g. for erf with small
        // omega), and P from the centre of the tighter primitive (P = A exactly when A = B)
        const double PA = -(eb * ip) * AB[x], PB = (ea * ip) * AB[x];
        P[x] = ea >= eb ? d.A[x] + PA : d.B[x] + PB;
        // the full Gaussian-product factor K goes into the x table
        e1d(oo2p, PA, PB, x == 0 ? K : 1.0, e + sz(x) * e1);
      }
      const double s = std::sqrt(2.0 * pp);
      const double pq = kPi * ip;
      double bd = wmax * pq * std::sqrt(pq);
      if (la + lb > 0 && ncand > 1)
        bd *= pair_size(la, lb, e, e1, s);
      else
        bd *= K;
      if (!(bd > 0.0)) continue;
      p[n] = pp;
      inv_2p[n] = oo2p;
      Px[n] = P[0];
      Py[n] = P[1];
      Pz[n] = P[2];
      Kab[n] = K;
      bound[n] = bd;
      pa[n] = ka;
      pb[n] = kb;
      bmax = std::max(bmax, bd);
      ++n;
    }
  d.bound_max = bmax;

  // screening + compaction (keeps the original order)
  const double cut = threshold * bmax;
  int m = 0;
  for (int k = 0; k < n; ++k) {
    if (bound[k] < cut) continue;
    if (m != k) {
      p[m] = p[k];
      inv_2p[m] = inv_2p[k];
      Px[m] = Px[k];
      Py[m] = Py[k];
      Pz[m] = Pz[k];
      Kab[m] = Kab[k];
      bound[m] = bound[k];
      pa[m] = pa[k];
      pb[m] = pb[k];
      std::memmove(E1 + sz(m) * 3 * e1, E1 + sz(k) * 3 * e1, 3 * e1 * sizeof(double));
    }
    ++m;
  }
  d.nprim = m;
  d.p = p;
  d.inv_2p = inv_2p;
  d.Px = Px;
  d.Py = Py;
  d.Pz = Pz;
  d.Kab = Kab;
  d.bound = bound;
  d.prim_a = pa;
  d.prim_b = pb;
  d.E1 = E1;
  if (!with_e) return d;  // E, Eu, wc stay null

  // Hermite -> AO matrix with coefficients and cart->sph folded in
  const int nh = d.nherm;
  const int nrp = d.nrows_pad;
  double* E = ws.alloc(std::max<std::size_t>(sz(m) * sz(nh) * sz(nrp), 1));
  const BlockPlan& bp = block_plan(ang, la, lb);
  const int ncb_tot = d.ncontr_b * d.nfb;
  const bool single = (d.ncontr_a == 1 && d.ncontr_b == 1);
  // general contractions: also keep the coefficient-free blocks Eu and the coefficient products wc
  // (see ShellPairData::Eu)
  double* Eu = nullptr;
  double* wc = nullptr;
  if (!single) {
    const int ncc = d.ncontr_a * d.ncontr_b;
    d.nfp = bp.nrp0;
    Eu = ws.alloc(std::max<std::size_t>(sz(m) * sz(nh) * sz(bp.nrp0), 1));
    wc = ws.alloc(std::max<std::size_t>(sz(m) * sz(ncc), 1));
    for (int k = 0; k < m; ++k)
      for (int ca = 0; ca < d.ncontr_a; ++ca)
        for (int cb = 0; cb < d.ncontr_b; ++cb)
          wc[sz(k) * sz(ncc) + sz(ca * d.ncontr_b + cb)] = a.coefs[ca * a.nprim + pa[k]] * b.coefs[cb * b.nprim + pb[k]];
  }
  Workspace::Mark mk = ws.mark();
  double* val = ws.alloc(bp.pix.size());
  for (int k = 0; k < m; ++k) {
    double* Ek = E + sz(k) * sz(nh) * sz(nrp);
    const double* e1k = E1 + sz(k) * 3 * e1;
    if (single) {
      build_block(bp, e1k, e1, a.coefs[pa[k]] * b.coefs[pb[k]], Ek, val);  // padding rows included
      continue;
    } else {
      double* tmp = Eu + sz(k) * sz(nh) * sz(bp.nrp0);
      build_block(bp, e1k, e1, 1.0, tmp, val);
      for (int h = 0; h < nh; ++h) {
        const double* src = tmp + sz(h) * sz(bp.nrp0);
        double* dst = Ek + sz(h) * sz(nrp);
        for (int ca = 0; ca < d.ncontr_a; ++ca) {
          const double wa = a.coefs[ca * a.nprim + pa[k]];
          for (int cb = 0; cb < d.ncontr_b; ++cb) {
            const double w = wa * b.coefs[cb * b.nprim + pb[k]];
            for (int fa = 0; fa < d.nfa; ++fa) {
              double* drow = dst + (ca * d.nfa + fa) * ncb_tot + cb * d.nfb;
              const double* srow = src + fa * d.nfb;
              for (int fb = 0; fb < d.nfb; ++fb) drow[fb] = w * srow[fb];
            }
          }
        }
      }
    }
    for (int h = 0; h < nh; ++h)
      for (int r = d.nrows; r < nrp; ++r) Ek[sz(h) * sz(nrp) + sz(r)] = 0.0;
  }
  ws.release(mk);
  d.E = E;
  d.Eu = Eu;
  d.wc = wc;
  return d;
}

// acc[r*LDW + c] += cf * W[h*LDW + c] for all updates (compile-time row width)
template <int LDW>
void apply_updates(int nu, const int* __restrict uh, const int* __restrict ur, const int* __restrict up,
                   const double* __restrict uc, const double* __restrict val, const double* __restrict W,
                   double* __restrict acc) noexcept {
  for (int u = 0; u < nu; ++u) {
    const double cf = uc[u] * val[up[u]];
    const double* __restrict w = W + sz(uh[u]) * LDW;
    double* __restrict a = acc + sz(ur[u]) * LDW;
    for (int c = 0; c < LDW; ++c) a[c] += cf * w[c];
  }
}

}  // namespace

void pair_block_product(Angular ang, int la, int lb, double oo2p, const double PA[3], const double PB[3], double K,
                        double scale, const double* W, int ldw, double* acc, Workspace& ws) {
  const BlockPlan& bp = block_plan(ang, la, lb);
  Workspace::Scope scope(ws);
  const std::size_t e1 = md::e_size(la, lb);
  double* E1 = ws.alloc(3 * e1 + bp.pix.size());
  double* val = E1 + 3 * e1;
  const E1d e1d(la, lb);
  for (int x = 0; x < 3; ++x) e1d(oo2p, PA[x], PB[x], x == 0 ? K : 1.0, E1 + sz(x) * e1);
  {
    const double* __restrict Ex = E1;
    const double* __restrict Ey = E1 + e1;
    const double* __restrict Ez = E1 + 2 * e1;
    const int np = static_cast<int>(bp.pix.size());
    const int* __restrict ix = bp.pix.data();
    const int* __restrict iy = bp.piy.data();
    const int* __restrict iz = bp.piz.data();
    double* __restrict v = val;
    for (int i = 0; i < np; ++i) v[i] = scale * Ex[ix[i]] * Ey[iy[i]] * Ez[iz[i]];
  }
  const std::size_t nacc = sz(bp.nrows0) * sz(ldw);
  for (std::size_t i = 0; i < nacc; ++i) acc[i] = 0.0;
  const int nu = static_cast<int>(bp.uh.size());
  const int* uh = bp.uh.data();
  const int* ur = bp.ur.data();
  const int* up = bp.up.data();
  const double* uc = bp.ucoef.data();
  switch (ldw) {
    case 4: apply_updates<4>(nu, uh, ur, up, uc, val, W, acc); return;
    case 8: apply_updates<8>(nu, uh, ur, up, uc, val, W, acc); return;
    case 12: apply_updates<12>(nu, uh, ur, up, uc, val, W, acc); return;
    case 16: apply_updates<16>(nu, uh, ur, up, uc, val, W, acc); return;
    default: break;
  }
  for (int u = 0; u < nu; ++u) {
    const double cf = uc[u] * val[up[u]];
    const double* w = W + sz(uh[u]) * sz(ldw);
    double* a = acc + sz(ur[u]) * sz(ldw);
    for (int c = 0; c < ldw; ++c) a[c] += cf * w[c];
  }
}

namespace {

// ---- ket tables -------------------------------------------------------------------------------

struct KetTables {
  struct One {
    std::vector<KetTable::Group> groups;
    std::vector<int> f;
    std::vector<double> val;
    KetTable view;
  };
  One t[2][kMaxL + 1];  // [ang][l]

  KetTables() {
    for (int l = 0; l <= kMaxL; ++l) {
      // spherical: j = 0, h' = cartesian triple of degree l, value C[m][c]
      {
        One& o = t[1][l];
        const double* C = math::cart2sph_matrix(l);
        const int nc = ncart(l), ns = nsph(l);
        int c = 0;
        for (int i = l; i >= 0; --i)
          for (int j = l - i; j >= 0; --j, ++c) {
            KetTable::Group g{i, j, l - i - j, static_cast<int>(o.f.size()), 0};
            for (int mm = 0; mm < ns; ++mm) {
              const double v = C[mm * nc + c];
              if (v != 0.0) {
                o.f.push_back(mm);
                o.val.push_back(v);
              }
            }
            g.end = static_cast<int>(o.f.size());
            if (g.end > g.begin) o.groups.push_back(g);
          }
        o.view.ngroups[0] = static_cast<int>(o.groups.size());
      }
      // cartesian: x^i -> sum_k i!/(k!(i-2k)!) a^k (2a)^-i Lambda_{i-2k}
      {
        One& o = t[0][l];
        auto coef1 = [](int i, int k) {
          double r = 1.0;
          for (int x = 2; x <= i; ++x) r *= x;
          for (int x = 2; x <= k; ++x) r /= x;
          for (int x = 2; x <= i - 2 * k; ++x) r /= x;
          return r;
        };
        // collect (j, hx, hy, hz) -> list of (f, val)
        std::map<std::tuple<int, int, int, int>, std::vector<std::pair<int, double>>> mp;
        int c = 0;
        for (int i = l; i >= 0; --i)
          for (int j = l - i; j >= 0; --j, ++c) {
            const int k = l - i - j;
            for (int kx = 0; 2 * kx <= i; ++kx)
              for (int ky = 0; 2 * ky <= j; ++ky)
                for (int kz = 0; 2 * kz <= k; ++kz) {
                  const double v = coef1(i, kx) * coef1(j, ky) * coef1(k, kz);
                  mp[{kx + ky + kz, i - 2 * kx, j - 2 * ky, k - 2 * kz}].push_back({c, v});
                }
          }
        int cnt[6] = {0, 0, 0, 0, 0, 0};
        for (const auto& [key, lst] : mp) {
          KetTable::Group g{std::get<1>(key), std::get<2>(key), std::get<3>(key), static_cast<int>(o.f.size()), 0};
          for (const auto& e : lst) {
            o.f.push_back(e.first);
            o.val.push_back(e.second);
          }
          g.end = static_cast<int>(o.f.size());
          o.groups.push_back(g);
          ++cnt[std::get<0>(key)];
        }
        for (int j = 0; j < 6; ++j) o.view.ngroups[j] = cnt[j];
      }
    }
    for (int a = 0; a < 2; ++a)
      for (int l = 0; l <= kMaxL; ++l) {
        One& o = t[a][l];
        int off = 0;
        for (int j = 0; j < 6; ++j) {
          o.view.groups[j] = o.groups.data() + off;
          off += o.view.ngroups[j];
        }
        o.view.f = o.f.data();
        o.view.val = o.val.data();
      }
  }
};

}  // namespace

ShellPairData make_shell_pair_data(const ShellView& a, const ShellView& b, Angular ang, Workspace& ws,
                                   double threshold, bool with_e) {
  return build_pair(a, b, ang, ws, threshold, with_e);
}

ShellPairData make_one_centre_data(const ShellView& a, Angular ang, Workspace& ws, bool with_hermite) {
  return build_one(a, ang, ws, with_hermite);
}

const KetTable& ket_table(int l, Angular ang) {
  static const KetTables tables;
  if (l < 0 || l > kMaxL) throw std::invalid_argument("bite::kernel::ket_table: l outside [0, 10]");
  return tables.t[ang == Angular::Spherical ? 1 : 0][l].view;
}

}  // namespace bite::kernel
