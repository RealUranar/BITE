// Shell-pair data builders; see pair_data.hpp for layout, screening and ownership.
#include "integrals/pair_data.hpp"

#include <algorithm>
#include <array>
#include <utility>
#include <atomic>
#include <memory>
#include <mutex>
#include <cmath>
#include <cstdint>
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

// ---- compile-time block recipes for la, lb <= 2 ------------------------------------------------------
// The same recipe as BlockPlan (below; same group, point and update order, same weights wa * wb), generated
// at compile time, so that build_block runs as straight-line code with constant offsets: for the small
// classes the run-time loops spent more time on index loads and on mispredicted short loops than on the
// arithmetic (profile of a single-use (dd|f) call: the (dd) block build took about 40 % of the call).
// block_plan() checks once per class that the recipe equals the run-time one before using it.
namespace fixed {

constexpr double kC2S[] = {
#include "math/cart2sph_tables.inc"
};

constexpr int c2s_off(int l) {
  int o = 0;
  for (int k = 0; k < l; ++k) o += (2 * k + 1) * (k + 1) * (k + 2) / 2;
  return o;
}

constexpr void powers(int l, int (&pw)[3][6]) {
  int c = 0;
  for (int i = l; i >= 0; --i)
    for (int j = l - i; j >= 0; --j, ++c) {
      pw[0][c] = i;
      pw[1][c] = j;
      pw[2][c] = l - i - j;
    }
}

template <bool Sph, int LA, int LB>
struct Recipe {
  static constexpr int L = LA + LB, nca = ncart(LA), ncb = ncart(LB);
  static constexpr int nfa = Sph ? nsph(LA) : nca, nfb = Sph ? nsph(LB) : ncb;
  static constexpr int nrp0 = (nfa * nfb + 3) & ~3, nh = md::nherm(L);
  static constexpr std::size_t e1 = md::e_size(LA, LB);
  static constexpr double wa(int f, int c) { return Sph ? kC2S[c2s_off(LA) + f * nca + c] : (c == f ? 1.0 : 0.0); }
  static constexpr double wb(int f, int c) { return Sph ? kC2S[c2s_off(LB) + f * ncb + c] : (c == f ? 1.0 : 0.0); }
  // visits points (t, u, v of a group) and updates (point, row, weight) in BlockPlan order
  template <class F, class G>
  static constexpr void walk(F&& point, G&& update) {
    int pa[3][6] = {}, pb[3][6] = {};
    powers(LA, pa);
    powers(LB, pb);
    int np = 0;
    for (int ca = 0; ca < nca; ++ca)
      for (int cb = 0; cb < ncb; ++cb) {
        bool any = false;
        for (int fa = 0; fa < nfa; ++fa)
          for (int fb = 0; fb < nfb; ++fb) any = any || (wa(fa, ca) != 0.0 && wb(fb, cb) != 0.0);
        if (!any) continue;
        const int ex = static_cast<int>(md::e_index(LA, LB, pa[0][ca], pb[0][cb], 0));
        const int ey = static_cast<int>(md::e_index(LA, LB, pa[1][ca], pb[1][cb], 0));
        const int ez = static_cast<int>(md::e_index(LA, LB, pa[2][ca], pb[2][cb], 0));
        const int nt = pa[0][ca] + pb[0][cb] + 1, nu = pa[1][ca] + pb[1][cb] + 1, nv = pa[2][ca] + pb[2][cb] + 1;
        for (int t = 0; t < nt; ++t)
          for (int u = 0; u < nu; ++u)
            for (int v = 0; v < nv; ++v) {
              const int h = md::box_off(L, t, u) + v;
              point(np, ex + t, ey + u, ez + v);
              for (int fa = 0; fa < nfa; ++fa) {
                const double a = wa(fa, ca);
                if (a == 0.0) continue;
                for (int fb = 0; fb < nfb; ++fb) {
                  const double b = wb(fb, cb);
                  if (b == 0.0) continue;
                  update(np, h * nrp0 + fa * nfb + fb, a * b);
                }
              }
              ++np;
            }
      }
  }
  static constexpr int count_points() {
    int n = 0;
    walk([&](int, int, int, int) { ++n; }, [](int, int, double) {});
    return n;
  }
  static constexpr int count_updates() {
    int n = 0;
    walk([](int, int, int, int) {}, [&](int, int, double) { ++n; });
    return n;
  }
  static constexpr int NP = count_points(), NU = count_updates();
  struct Data {
    int ix[NP], iy[NP], iz[NP];
    int ub[NP + 1];  // updates of point p: [ub[p], ub[p + 1])
    int ud[NU], up[NU];
    double uc[NU];
  };
  static constexpr Data make() {
    Data d{};
    int u = 0;
    walk(
        [&](int p, int x, int y, int z) {
          d.ix[p] = x;
          d.iy[p] = y;
          d.iz[p] = z;
          d.ub[p] = u;
        },
        [&](int p, int dst, double c) {
          d.ud[u] = dst;
          d.up[u] = p;
          d.uc[u] = c;
          ++u;
        });
    d.ub[NP] = u;
    return d;
  }
  static constexpr Data d = make();

  // point P and its updates (the value stays in a register; the updates keep the global order)
  template <std::size_t P, std::size_t... J>
  static void point_updates(double v, double* __restrict block, std::index_sequence<J...>) noexcept {
    ((block[d.ud[sz(d.ub[P]) + J]] += d.uc[sz(d.ub[P]) + J] * v), ...);
  }
  template <std::size_t P>
  static void point(const double* __restrict E1, double scale, double* __restrict block) noexcept {
    point_updates<P>(scale * E1[d.ix[P]] * E1[e1 + sz(d.iy[P])] * E1[2 * e1 + sz(d.iz[P])], block,
                     std::make_index_sequence<static_cast<std::size_t>(d.ub[P + 1] - d.ub[P])>{});
  }
  // points in chunks of kChunk (a fold expression may not exceed the compiler's nesting limit, 256 by default)
  static constexpr std::size_t kChunk = 64;
  template <std::size_t C, std::size_t... I>
  static void chunk(const double* __restrict E1, double scale, double* __restrict block, std::index_sequence<I...>) noexcept {
    (point<C * kChunk + I>(E1, scale, block), ...);
  }
  static constexpr std::size_t chunk_len(std::size_t c) {
    return static_cast<std::size_t>(NP) - c * kChunk < kChunk ? static_cast<std::size_t>(NP) - c * kChunk : kChunk;
  }
  template <std::size_t... C>
  static void chunks(const double* __restrict E1, double scale, double* __restrict block, std::index_sequence<C...>) noexcept {
    (chunk<C>(E1, scale, block, std::make_index_sequence<chunk_len(C)>{}), ...);
  }
  static void build(const double* E1, std::size_t, double scale, double* __restrict block) noexcept {
    for (int i = 0; i < nh * nrp0; ++i) block[i] = 0.0;
    chunks(E1, scale, block, std::make_index_sequence<(static_cast<std::size_t>(NP) + kChunk - 1) / kChunk>{});
  }
};

using BuildFn = void (*)(const double*, std::size_t, double, double*) noexcept;
struct Entry {
  BuildFn build;
  int np, nu;
  const int *ix, *iy, *iz, *ud, *up;
  const double* uc;
};
template <bool Sph, int LA, int LB>
constexpr Entry entry() {
  using R = Recipe<Sph, LA, LB>;
  return Entry{&R::build, R::NP, R::NU, R::d.ix, R::d.iy, R::d.iz, R::d.ud, R::d.up, R::d.uc};
}
// shortcut: recipes only for la, lb <= 2 (54 KB of code for these 18 classes, (dd) spherical 21 KB); larger classes
// use the per-group loop of build_block. A single-use (ab|c) call still builds the whole block before the dense
// product: (dd|f) K=1 through the ShellView entry stays 1.09 times libcint (AKL007 2026-12-11, the core is now about
// three quarters of the call); the sparse product without a block (pair_block_product) loses accuracy at la + lb >= 4
// (cartesian intermediates, tight/diffuse pairs) and was not kept.
constexpr int kMaxFixedL = 2;
// [sph][la][lb]
constexpr Entry kEntries[2][3][3] = {
    {{entry<false, 0, 0>(), entry<false, 0, 1>(), entry<false, 0, 2>()},
     {entry<false, 1, 0>(), entry<false, 1, 1>(), entry<false, 1, 2>()},
     {entry<false, 2, 0>(), entry<false, 2, 1>(), entry<false, 2, 2>()}},
    {{entry<true, 0, 0>(), entry<true, 0, 1>(), entry<true, 0, 2>()},
     {entry<true, 1, 0>(), entry<true, 1, 1>(), entry<true, 1, 2>()},
     {entry<true, 2, 0>(), entry<true, 2, 1>(), entry<true, 2, 2>()}}};

}  // namespace fixed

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
  // per-group form (build_block): the points of group g are [gp[g], gp[g+1]) in the order above, each packed
  // as ix | iy << 12 | iz << 24 | (h * nrp0) << 36 (e_size <= 2541 < 2^12); a group feeds the rows
  // row[begin, end) of its BlockGroup with weights coef[begin, end)
  std::vector<int> gp;
  std::vector<std::uint64_t> pk;
  fixed::BuildFn fixed_build = nullptr;  // compile-time recipe (la, lb <= 2), checked equal to this plan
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
  static_assert(md::e_size(kMaxL, kMaxL) < (1u << 12));
  for (const BlockGroup& g : np->groups) {
    np->gp.push_back(static_cast<int>(np->pix.size()));
    for (int t = 0; t < g.nt; ++t)
      for (int u = 0; u < g.nu; ++u)
        for (int v = 0; v < g.nv; ++v) {
          const int pidx = static_cast<int>(np->pix.size());
          np->pix.push_back(g.ex + t);
          np->piy.push_back(g.ey + u);
          np->piz.push_back(g.ez + v);
          const int h = np->off[sz(t * (L + 1) + u)] + v;
          np->pk.push_back(static_cast<std::uint64_t>(g.ex + t) | static_cast<std::uint64_t>(g.ey + u) << 12 |
                           static_cast<std::uint64_t>(g.ez + v) << 24 |
                           static_cast<std::uint64_t>(h) * static_cast<std::uint64_t>(np->nrp0) << 36);
          for (int e = g.begin; e < g.end; ++e) {
            np->udst.push_back(h * np->nrp0 + np->row[sz(e)]);
            np->up.push_back(pidx);
            np->ucoef.push_back(np->coef[sz(e)]);
            np->uh.push_back(h);
            np->ur.push_back(np->row[sz(e)]);
          }
        }
  }
  np->gp.push_back(static_cast<int>(np->pix.size()));
  if (la <= fixed::kMaxFixedL && lb <= fixed::kMaxFixedL) {
    const fixed::Entry& fe = fixed::kEntries[ai][la][lb];
    bool same = fe.np == static_cast<int>(np->pix.size()) && fe.nu == static_cast<int>(np->udst.size());
    for (int i = 0; same && i < fe.np; ++i)
      same = fe.ix[i] == np->pix[sz(i)] && fe.iy[i] == np->piy[sz(i)] && fe.iz[i] == np->piz[sz(i)];
    for (int i = 0; same && i < fe.nu; ++i)
      same = fe.ud[i] == np->udst[sz(i)] && fe.up[i] == np->up[sz(i)] && fe.uc[i] == np->ucoef[sz(i)];
    if (same) np->fixed_build = fe.build;
  }
  slot.store(np, std::memory_order_release);
  return *np;
}

// The points [p0, p1) of one group, each feeding the NR rows r[] with weights c[] (NR = 0: run-time nr).
template <int NR>
inline void block_group(const std::uint64_t* __restrict pk, int p0, int p1, const double* __restrict Ex,
                        const double* __restrict Ey, const double* __restrict Ez, double scale, const int* __restrict r_,
                        const double* __restrict c_, int nr_, double* __restrict block) noexcept {
  constexpr int kN = NR > 0 ? NR : 1;
  int r[kN];
  double c[kN];
  if constexpr (NR > 0)
    for (int e = 0; e < NR; ++e) {
      r[e] = r_[e];
      c[e] = c_[e];
    }
  for (int p = p0; p < p1; ++p) {
    const std::uint64_t w = pk[p];
    const double v = scale * Ex[w & 0xFFF] * Ey[(w >> 12) & 0xFFF] * Ez[(w >> 24) & 0xFFF];
    double* __restrict d = block + (w >> 36);
    if constexpr (NR > 0) {
      for (int e = 0; e < NR; ++e) d[r[e]] += c[e] * v;
    } else {
      for (int e = 0; e < nr_; ++e) d[r_[e]] += c_[e] * v;
    }
  }
}

// block[h*nrp0 + r] = scale * sum (see BlockPlan) for one primitive pair; the whole nh x nrp0
// block is written (padding rows zero). Group by group: every block entry receives at most one
// contribution per group, so the summation order of an entry is the group order (as in the flat
// update list), with the row offsets and weights of a group in registers and one packed index word per
// point (the flat form loaded four indices per update and three per point).
void build_block(const BlockPlan& bp, const double* E1, std::size_t e1, double scale, double* __restrict block) {
  if (bp.fixed_build) {
    bp.fixed_build(E1, e1, scale, block);
    return;
  }
  // (all bounds in locals: clang-cl compiles with -fno-strict-aliasing)
  const std::size_t nblk = sz(bp.nh) * sz(bp.nrp0);
  for (std::size_t i = 0; i < nblk; ++i) block[i] = 0.0;
  const double* __restrict Ex = E1;
  const double* __restrict Ey = E1 + e1;
  const double* __restrict Ez = E1 + 2 * e1;
  const std::uint64_t* __restrict pk = bp.pk.data();
  const int* __restrict gp = bp.gp.data();
  const int* __restrict row = bp.row.data();
  const double* __restrict coef = bp.coef.data();
  const BlockGroup* __restrict G = bp.groups.data();
  const int ng = static_cast<int>(bp.groups.size());
  for (int g = 0; g < ng; ++g) {
    const int b = G[g].begin, nr = G[g].end - b, p0 = gp[g], p1 = gp[g + 1];
    const int* r = row + b;
    const double* c = coef + b;
    switch (nr) {
      case 1: block_group<1>(pk, p0, p1, Ex, Ey, Ez, scale, r, c, nr, block); break;
      case 2: block_group<2>(pk, p0, p1, Ex, Ey, Ez, scale, r, c, nr, block); break;
      case 3: block_group<3>(pk, p0, p1, Ex, Ey, Ez, scale, r, c, nr, block); break;
      case 4: block_group<4>(pk, p0, p1, Ex, Ey, Ez, scale, r, c, nr, block); break;
      case 6: block_group<6>(pk, p0, p1, Ex, Ey, Ez, scale, r, c, nr, block); break;
      case 9: block_group<9>(pk, p0, p1, Ex, Ey, Ez, scale, r, c, nr, block); break;
      default: block_group<0>(pk, p0, p1, Ex, Ey, Ez, scale, r, c, nr, block); break;
    }
  }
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
  // one block: p | inv_2p | P (3) | Kab | bound | wq | wj ; ints: prim_a, prim_b
  double* blk = ws.alloc(sz(K) * (8 + sz(d.nj) * sz(nc)));
  int* pa = alloc_int(ws, 2 * K);
  int* pb = pa + K;
  double* p = blk;
  double* inv_2p = p + K;
  double* Pxyz = inv_2p + K;
  double* Kab = Pxyz + 3 * sz(K);
  double* bound = Kab + K;
  double* wq = bound + K;
  double* wj = wq + K;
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
  for (int i = 0; i < m; ++i) wq[i] = wj[i] / p[i];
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
  d.wq = wq;
  if (!full) return d;

  const std::size_t e1 = sz(d.e1_size);
  const int nh = d.nherm;
  double* E1 = ws.alloc(std::max<std::size_t>(sz(m) * 3 * e1, 1));
  double* E = ws.alloc(std::max<std::size_t>(sz(m) * sz(nh) * sz(d.nrows_pad), 1));
  Workspace::Mark mk = ws.mark();
  const BlockPlan& bp = block_plan(ang, l, 0);
  double* tmp = ws.alloc(sz(bp.nrp0) * sz(nh));
  for (int i = 0; i < m; ++i) {
    double* e = E1 + sz(i) * 3 * e1;
    for (int x = 0; x < 3; ++x) md::hermite_e_1d_from(l, 0, inv_2p[i], 0.0, 0.0, 1.0, e + sz(x) * e1);
    double* Ek = E + sz(i) * sz(nh) * sz(d.nrows_pad);
    if (nc == 1) {
      build_block(bp, e, e1, a.coefs[pa[i]], Ek);
    } else {
      build_block(bp, e, e1, 1.0, tmp);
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
  if (m > 0) {
    double b0 = bound[0], b1 = bound[0], p0 = p[0], p1 = p[0];
    for (int k = 1; k < m; ++k) {
      b0 = std::min(b0, bound[k]);
      b1 = std::max(b1, bound[k]);
      p0 = std::min(p0, p[k]);
      p1 = std::max(p1, p[k]);
    }
    d.ext_bmin = b0;
    d.ext_bmax = b1;
    d.ext_pmin = p0;
    d.ext_pmax = p1;
    d.ext_p = p;
    d.ext_bound = bound;
    d.ext_n = m;
  }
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
  for (int k = 0; k < m; ++k) {
    double* Ek = E + sz(k) * sz(nh) * sz(nrp);
    const double* e1k = E1 + sz(k) * 3 * e1;
    if (single) {
      build_block(bp, e1k, e1, a.coefs[pa[k]] * b.coefs[pb[k]], Ek);  // padding rows included
      continue;
    } else {
      double* tmp = Eu + sz(k) * sz(nh) * sz(bp.nrp0);
      build_block(bp, e1k, e1, 1.0, tmp);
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
