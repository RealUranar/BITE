// Fused pnucp kernel (declared in pnucp_kernel.hpp).
//
// For a primitive pair, d/dx x_A^i exp(-a x_A^2) = i x_A^(i-1) - 2a x_A^(i+1), so the 1-D expansion of
// d_x G_i(a) d_x G_j(b) in Hermite Gaussians is
//   D_t^{ij} = 4ab E_t^{i+1,j+1} - 2a j E_t^{i+1,j-1} - 2b i E_t^{i-1,j+1} + ij E_t^{i-1,j-1},  t <= i+j+2,
// all from the one table E(la+1, lb+1). With the charge-summed Rsum_{tuv} (L = la+lb+2, as in nuclear_batch.cpp):
//   W_ab = (2 pi / p) sum_{tuv} (Dx Ey Ez + Ex Dy Ez + Ex Ey Dz)_{tuv} Rsum_{tuv},
// contracted in three stages (contract() below): the z sums depend only on (ka, kb) and are shared by every
// cartesian pair with those z powers, the y and x sums run per pair over the shared z intermediates.
#include "integrals/pnucp_kernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

#include "math/cart2sph.hpp"
#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"
#include "md/hermite_box.hpp"

namespace bite::kernel {

namespace {
inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

// Map box rows to the charge kernel's Hermite order once for each L. In box order the
// innermost z contraction reads consecutive elements.
const std::vector<int>& box_to_herm(int L) {
  static const auto maps = [] {
    std::array<std::vector<int>, 2 * max_angular_momentum + 1> out;
    for (int l = 0; l <= 2 * max_angular_momentum; ++l)
      for (int t = 0; t <= l; ++t)
        for (int u = 0; u <= l - t; ++u)
          for (int v = 0; v <= l - t - u; ++v) out[sz(l)].push_back(md::herm_index(t, u, v));
    return out;
  }();
  return maps[sz(L)];
}

inline double dot(const double* a, const double* r, int n) noexcept {
  double sum = 0.0;
  for (int i = 0; i < n; ++i) sum += a[i] * r[i];
  return sum;
}

// D tables of the three directions from E (both in the layout of e_size(la+1, lb+1)); entries t > i+j+2 untouched.
// Each term is added only over the t range where its E factor can be nonzero (E^{i'j'}_t = 0 for t > i'+j'), so the
// result equals the full-range sum bit for bit and the inner loops carry no branches. LA, LB >= 0 fix la, lb at
// compile time (see primitive_loop); -1 takes them from the arguments.
template <int LA, int LB>
[[gnu::always_inline]] inline void derivative_tables(int la_rt, int lb_rt, double a, double b, const double* E,
                                                     double* D) noexcept {
  const int la = LA >= 0 ? LA : la_rt, lb = LB >= 0 ? LB : lb_rt;
  const int La = la + 1, Lb = lb + 1;
  const std::size_t n1 = md::e_size(La, Lb);
  const double cpp = 4.0 * a * b;
  for (int d = 0; d < 3; ++d) {
    const double* e = E + sz(d) * n1;
    double* o = D + sz(d) * n1;
    for (int i = 0; i <= la; ++i)
      for (int j = 0; j <= lb; ++j) {
        const double* pp = e + md::e_index(La, Lb, i + 1, j + 1, 0);
        double* oo = o + md::e_index(La, Lb, i, j, 0);
        for (int t = 0; t <= i + j + 2; ++t) oo[t] = cpp * pp[t];
        if (j > 0) {
          const double* pm = e + md::e_index(La, Lb, i + 1, j - 1, 0);
          const double c = -2.0 * a * j;
          for (int t = 0; t <= i + j; ++t) oo[t] += c * pm[t];
        }
        if (i > 0) {
          const double* mp = e + md::e_index(La, Lb, i - 1, j + 1, 0);
          const double c = -2.0 * b * i;
          for (int t = 0; t <= i + j; ++t) oo[t] += c * mp[t];
        }
        if (i > 0 && j > 0) {
          const double* mm = e + md::e_index(La, Lb, i - 1, j - 1, 0);
          const double c = static_cast<double>(i * j);
          for (int t = 0; t <= i + j - 2; ++t) oo[t] += c * mm[t];
        }
      }
  }
}

// prim[ca*ncb + cb] = sum_{tuv} (Dx Ey Ez + Ex Dy Ez + Ex Ey Dz) R, E and D in the (la+1, lb+1) layout, factorised:
//   G[t][u] = sum_v Ez[v] R_tuv (t+u <= T),  H[t][u] = sum_v Dz[v] R_tuv (t+u <= T-2),  T = L - ka - kb,
// once per z-power pair (ka, kb), then per cartesian pair with those z powers
//   W = sum_t Dx[t] sum_u Ey[u] G[t][u] + sum_t Ex[t] sum_u (Ey[u] H[t][u] + Dy[u] G[t][u]).
// Every R index read has t+u+v <= L (an E factor is zero beyond i+j, a D factor beyond i+j+2). ca_of / cb_of map
// (j, k) to the cartesian index (j * (l+1) + k); G and H hold (L+1)^2 doubles each.
template <int LA, int LB>
[[gnu::always_inline]] inline void contract(int la_rt, int lb_rt, const double* E, const double* D, const double* R,
                                            const int* ca_of, const int* cb_of, double* G, double* H,
                                            double* prim) noexcept {
  const int la = LA >= 0 ? LA : la_rt, lb = LB >= 0 ? LB : lb_rt;
  const int La = la + 1, Lb = lb + 1, ncb = ncart(lb);
  const int L = la + lb + 2;
  const std::size_t n1 = md::e_size(La, Lb);
  const double *Ex = E, *Ey = E + n1, *Ez = E + 2 * n1;
  const double *Dx = D, *Dy = D + n1, *Dz = D + 2 * n1;
  for (int ka = 0; ka <= la; ++ka)
    for (int kb = 0; kb <= lb; ++kb) {
      const int nz = ka + kb, T = L - nz, S = T + 1;  // S: row stride of G and H
      const double* ez = Ez + md::e_index(La, Lb, ka, kb, 0);
      const double* dz = Dz + md::e_index(La, Lb, ka, kb, 0);
      for (int t = 0; t <= T; ++t) {
        const double* line = R + md::box_off(L, t, 0);
        double* g = G + sz(t) * sz(S);
        double* h = H + sz(t) * sz(S);
        for (int u = 0; u <= T - t; ++u) {
          g[u] = dot(ez, line, nz + 1);
          if (t + u <= T - 2) h[u] = dot(dz, line, nz + 3);
          line += L - t - u + 1;
        }
      }
      for (int ja = 0; ja <= la - ka; ++ja) {
        const int ia = la - ka - ja;
        const int ca = ca_of[ja * (la + 1) + ka];
        for (int jb = 0; jb <= lb - kb; ++jb) {
          const int ib = lb - kb - jb;
          const int tx = ia + ib, ty = ja + jb;
          const std::size_t ox = md::e_index(La, Lb, ia, ib, 0), oy = md::e_index(La, Lb, ja, jb, 0);
          const double *ex = Ex + ox, *dx = Dx + ox, *ey = Ey + oy, *dy = Dy + oy;
          double acc = 0.0;
          for (int t = 0; t <= tx; ++t) {
            const double* g = G + sz(t) * sz(S);
            const double* h = H + sz(t) * sz(S);
            double ye = 0.0, yd = 0.0;
            for (int u = 0; u <= ty; ++u) {
              ye += ey[u] * g[u];
              yd += ey[u] * h[u] + dy[u] * g[u];
            }
            yd += dy[ty + 1] * g[ty + 1] + dy[ty + 2] * g[ty + 2];
            acc += dx[t] * ye + ex[t] * yd;
          }
          for (int t = tx + 1; t <= tx + 2; ++t) acc += dx[t] * dot(ey, G + sz(t) * sz(S), ty + 1);
          prim[sz(ca) * sz(ncb) + sz(cb_of[jb * (lb + 1) + kb])] = acc;
        }
      }
    }
}

void accumulate_pair(const ContractionIndex& a, const ContractionIndex& b, double scale, const double* prim,
                     double* out, std::size_t stride) noexcept {
  for (int i = 0; i < a.ncontr; ++i) {
    const double ca = a.w[sz(i) * sz(a.stride)];
    if (ca == 0.0) continue;
    for (int j = 0; j < b.ncontr; ++j) {
      const double cb = b.w[sz(j) * sz(b.stride)];
      if (cb == 0.0) continue;
      const double w = (scale * ca) * cb;
      double* dst = out + sz(i) * sz(a.ncart) * stride + sz(j) * sz(b.ncart);
      for (int ca_index = 0; ca_index < a.ncart; ++ca_index) {
        double* row = dst + sz(ca_index) * stride;
        const double* src = prim + sz(ca_index) * sz(b.ncart);
        for (int cb_index = 0; cb_index < b.ncart; ++cb_index) row[cb_index] += w * src[cb_index];
      }
    }
  }
}
// md::hermite_e_1d(la, lb, ...) with the same operations in the same order (bit-identical), inlined so that fixed
// LA, LB unroll it; -1 calls md::hermite_e_1d.
template <int LA, int LB>
[[gnu::always_inline]] inline void e_1d(int la_rt, int lb_rt, double a, double b, double XAB, double* E) noexcept {
  if constexpr (LA < 0 || LB < 0) {
    md::hermite_e_1d(la_rt, lb_rt, a, b, XAB, E);
  } else {
    constexpr int la = LA, lb = LB;
    std::fill_n(E, md::e_size(la, lb), 0.0);
    const double p = a + b;
    const double oo2p = 0.5 / p;
    const double XPA = -(b / p) * XAB;
    const double XPB = (a / p) * XAB;
    const double mu = a * b / p;
    auto at = [&](int i, int j) noexcept { return E + md::e_index(la, lb, i, j, 0); };
    at(0, 0)[0] = std::exp(-mu * XAB * XAB);
    for (int i = 0; i < la; ++i) {  // raise i with j = 0
      const double* s = at(i, 0);
      double* d = at(i + 1, 0);
      for (int t = 0; t <= i + 1; ++t) {
        double v = XPA * s[t];  // s[i+1] == 0
        if (t > 0) v += oo2p * s[t - 1];
        if (t + 1 <= i) v += (t + 1) * s[t + 1];
        d[t] = v;
      }
    }
    for (int i = 0; i <= la; ++i)  // raise j for every i
      for (int j = 0; j < lb; ++j) {
        const double* s = at(i, j);
        double* d = at(i, j + 1);
        const int tmax = i + j;  // s[t] = 0 for t > tmax
        for (int t = 0; t <= tmax + 1; ++t) {
          double v = (t <= tmax) ? XPB * s[t] : 0.0;
          if (t > 0) v += oo2p * s[t - 1];
          if (t + 1 <= tmax) v += (t + 1) * s[t + 1];
          d[t] = v;
        }
      }
  }
}

struct Buffers {
  std::size_t nq;
  const double *cx, *cy, *cz, *w;  // charges with q != 0 (structure of arrays), w = -q
  const int *ca_of, *cb_of, *permutation;
  double *G, *H, *E, *D, *prim, *Rsum, *Rbox, *scratch;
};

// All primitive pairs of the shell pair, accumulated into contr. LA, LB >= 0: a.l, b.l fixed at compile time, so the
// small loops of the frequent low-l pairs have constant bounds; -1: any l.
template <int LA, int LB>
void primitive_loop(const ShellView& a, const ShellView& b, const Buffers& f, double* contr,
                    std::size_t contr_stride) noexcept {
  const int la = LA >= 0 ? LA : a.l, lb = LB >= 0 ? LB : b.l, L = la + lb + 2;
  const std::size_t esz = md::e_size(la + 1, lb + 1);
  const int nh = md::nherm(L);
  double* E = f.E;
  for (int ia = 0; ia < a.nprim; ++ia)
    for (int ib = 0; ib < b.nprim; ++ib) {
      const double ea = a.exps[ia], eb = b.exps[ib];
      const double p = ea + eb;
      for (int d = 0; d < 3; ++d)  // as md::hermite_e_3d(la + 1, lb + 1, ...)
        e_1d<LA < 0 ? -1 : LA + 1, LB < 0 ? -1 : LB + 1>(la + 1, lb + 1, ea, eb, a.center[d] - b.center[d],
                                                         E + sz(d) * esz);
      if (E[0] * E[esz] * E[2 * esz] == 0.0) continue;  // Gaussian product underflows
      double P[3];
      for (int d = 0; d < 3; ++d) {  // as nuclear_batch.cpp: P = A exactly for coincident centres
        const double XAB = a.center[d] - b.center[d];
        P[d] = ea >= eb ? a.center[d] - (eb / p) * XAB : b.center[d] + (ea / p) * XAB;
      }
      md::hermite_r_batch_sum(L, p, P, f.nq, f.cx, f.cy, f.cz, f.w, 0.0, f.Rsum, f.scratch);
      for (int h = 0; h < nh; ++h) f.Rbox[h] = f.Rsum[f.permutation[h]];
      derivative_tables<LA, LB>(la, lb, ea, eb, E, f.D);
      contract<LA, LB>(la, lb, E, f.D, f.Rbox, f.ca_of, f.cb_of, f.G, f.H, f.prim);
      accumulate_pair(contraction_index(a, ia), contraction_index(b, ib), 2.0 * md::pi / p, f.prim, contr,
                      contr_stride);
    }
}

using LoopFn = void (*)(const ShellView&, const ShellView&, const Buffers&, double*, std::size_t) noexcept;
constexpr int fixed_l = 3;  // every (la, lb) <= (3, 3) has its own instantiation (up to f: def2-TZVP, cc-pVTZ)

template <int... I>
constexpr std::array<LoopFn, sizeof...(I)> loop_table(std::integer_sequence<int, I...>) {
  return {&primitive_loop<I / (fixed_l + 1), I % (fixed_l + 1)>...};
}
constexpr auto fixed_loops = loop_table(std::make_integer_sequence<int, (fixed_l + 1) * (fixed_l + 1)>());
}  // namespace

void pnucp_pair(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang, Workspace& ws,
                double* out, std::size_t stride) {
  Workspace::Scope scope(ws);
  const int la = a.l, lb = b.l, L = la + lb + 2;
  const int nca = ncart(la), ncb = ncart(lb);
  const std::size_t rows = sz(cart_block_dim(a)), cols = sz(cart_block_dim(b));
  const bool cart = ang == Angular::Cartesian;
  if (stride == 0) stride = cart ? cols : sz(b.nfunc);
  const std::size_t contr_stride = cart ? stride : cols;
  double* contr = cart ? out : ws.alloc(rows * cols);
  for (std::size_t i = 0; i < rows; ++i) std::fill_n(contr + i * contr_stride, cols, 0.0);

  std::size_t nq = 0;
  for (const PointCharge& c : q)
    if (c.charge != 0.0) ++nq;
  if (nq > 0) {
    double* cx = ws.alloc(nq);
    double* cy = ws.alloc(nq);
    double* cz = ws.alloc(nq);
    double* w = ws.alloc(nq);
    std::size_t k = 0;
    for (const PointCharge& c : q) {
      if (c.charge == 0.0) continue;
      cx[k] = c.position[0];
      cy[k] = c.position[1];
      cz[k] = c.position[2];
      w[k] = -c.charge;
      ++k;
    }
    int ca_of[10 * 10], cb_of[10 * 10];  // cartesian index of the powers (j, k) at [j * (l+1) + k], l <= 9
    for (int c = 0; c < nca; ++c) {
      int i, j, k;
      cart_powers(la, c, i, j, k);
      ca_of[j * (la + 1) + k] = c;
    }
    for (int c = 0; c < ncb; ++c) {
      int i, j, k;
      cart_powers(lb, c, i, j, k);
      cb_of[j * (lb + 1) + k] = c;
    }
    const std::size_t esz = md::e_size(la + 1, lb + 1);
    const std::vector<int>& permutation = box_to_herm(L);
    Buffers f{};
    f.nq = nq;
    f.cx = cx;
    f.cy = cy;
    f.cz = cz;
    f.w = w;
    f.ca_of = ca_of;
    f.cb_of = cb_of;
    f.permutation = permutation.data();
    f.G = ws.alloc(sz(L + 1) * sz(L + 1));
    f.H = ws.alloc(sz(L + 1) * sz(L + 1));
    f.E = ws.alloc(3 * esz);
    f.D = ws.alloc(3 * esz);
    f.prim = ws.alloc(sz(nca) * sz(ncb));
    f.Rsum = ws.alloc(sz(md::nherm(L)));
    f.Rbox = ws.alloc(permutation.size());
    f.scratch = ws.alloc(md::hermite_r_batch_scratch_size(L));
    // shortcut: shells above f take the run-time-bound loop (no own instantiation, to bound the code size); primitive
    // pairs are screened only by the underflow test; spherical blocks go through a workspace block before cart->sph.
    const LoopFn loop =
        la <= fixed_l && lb <= fixed_l ? fixed_loops[sz(la * (fixed_l + 1) + lb)] : &primitive_loop<-1, -1>;
    loop(a, b, f, contr, contr_stride);
  }
  if (!cart) {
    double* temp = ws.alloc(sz(a.nfunc) * cols);
    math::cart2sph_transform(la, sz(a.ncontr), cols, contr, temp);
    for (std::size_t i = 0; i < sz(a.nfunc); ++i)
      math::cart2sph_transform(lb, sz(b.ncontr), 1, temp + i * cols, out + i * stride);
  }
}

}  // namespace bite::kernel
