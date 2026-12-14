// Coulomb derivative kernels by the Hermite method (see deriv_kernels.hpp, method (2)):
//   (ab|c): one R evaluation of order L_ab + l_c + 1 per bra primitive pair and ket contraction gives
//           W1[f][k, h'] = sum_g Int[f][g] R[h' + g] for all h' in box(L_ab + 1); then
//             dA (or dB / both)  = E^A(L+1) . W1                       (derivative bra, make_deriv_pair)
//             dC_x               = -E(L) . W1[., h + e_x]               (Hermite shift of the ket)
//           and the remaining centre by translational invariance.
//   (a|b):  R of order la + lb + 1, every R index shifted by e_x: dA_x; dB = -dA.
//   (ab|cd): the energy kernel coulomb_4c over derivative views of the pairs.
//   Contracted (RI-J) (ab|c) gradient: the same R / gather, but the ket functions are contracted with the
//   coefficient vector BEFORE the gather (one column instead of nf) and the bra with the density
//   (contract_deriv_bra, once per pair): no block and no matrix product at all.
// Ket sign: the R tensors carry (-1)^{l_c} like the energy kernel; the shifted ket has one Hermite order
// more, hence the extra minus sign of dC.
// Hot loops keep bounds in locals and use __restrict (clang-cl compiles with -fno-strict-aliasing).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "integrals/deriv_kernels.hpp"
#include "integrals/erfc_seeds.hpp"
#include "math/boys.hpp"
#include "math/simd.hpp"
#include "md/hermite.hpp"
#include "md/hermite_box.hpp"

namespace bite::kernel {

// Hot (ab|c) derivative functions start on a 64-byte boundary, so their timing does not depend on how much code
// precedes them (an edit to the cold entry moved them by 16-32 bytes and cost 5 % on the warm (dd|f) path)
#if defined(__GNUC__) || defined(__clang__)
#define BITE_HOT_ALIGN __attribute__((aligned(64)))
#else
#define BITE_HOT_ALIGN
#endif

namespace {

constexpr double kTwoPi52 = 34.986836655249725693;  // 2 pi^(5/2)

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }
inline std::size_t r8(std::size_t n) noexcept { return (n + 7) & ~std::size_t{7}; }

// ---- XT[col][0..nrp) = sum_k W[col][k] E[k][0..nrp)   (nrp a multiple of 4; XT OVERWRITTEN) ---------
using simd::vd;
constexpr int kVW = simd::width;

template <int CW, int NV>
inline void gemm_tile(int ktot, const double* __restrict W, std::size_t wst, const double* __restrict E,
                      std::size_t est, double* __restrict X, std::size_t xst) noexcept {
  vd acc[CW][NV];
  BITE_UNROLL_FULL for (int c = 0; c < CW; ++c)
    BITE_UNROLL_FULL for (int v = 0; v < NV; ++v) acc[c][v] = simd::set1(0.0);
  for (int k = 0; k < ktot; ++k) {
    vd e[NV];
    BITE_UNROLL_FULL for (int v = 0; v < NV; ++v) e[v] = simd::load(E + sz(k) * est + sz(v * kVW));
    BITE_UNROLL_FULL for (int c = 0; c < CW; ++c) {
      const vd w = simd::set1(W[sz(c) * wst + sz(k)]);
      BITE_UNROLL_FULL for (int v = 0; v < NV; ++v) acc[c][v] = simd::fmadd(w, e[v], acc[c][v]);
    }
  }
  BITE_UNROLL_FULL for (int c = 0; c < CW; ++c)
    BITE_UNROLL_FULL for (int v = 0; v < NV; ++v) simd::store(X + sz(c) * xst + sz(v * kVW), acc[c][v]);
}

// Width-4 builds (i71): NVMAX vectors of rows per pass, so a narrow column block (one s or p auxiliary) runs
// NVMAX independent accumulator chains instead of two; the remaining vectors in one smaller tile. Per element the
// same fmadd sequence over k (accumulator from zero), so the result is bit-identical to any other row tiling.
template <int CW, int NV>
inline void gemm_tile_rem(int rem, int ktot, const double* W, std::size_t wst, const double* E, std::size_t est,
                          double* X, std::size_t xst) noexcept {
  if constexpr (NV >= 1) {
    if (rem == NV)
      gemm_tile<CW, NV>(ktot, W, wst, E, est, X, xst);
    else
      gemm_tile_rem<CW, NV - 1>(rem, ktot, W, wst, E, est, X, xst);
  }
}

template <int CW, int NVMAX>
inline void gemm_rows(int ktot, const double* W, std::size_t wst, const double* E, int nrp, double* X) noexcept {
  const int nv = nrp / kVW;
  int v0 = 0;
  for (; v0 + NVMAX <= nv; v0 += NVMAX)
    gemm_tile<CW, NVMAX>(ktot, W, wst, E + sz(v0 * kVW), sz(nrp), X + sz(v0 * kVW), sz(nrp));
  if (v0 < nv)
    gemm_tile_rem<CW, NVMAX - 1>(nv - v0, ktot, W, wst, E + sz(v0 * kVW), sz(nrp), X + sz(v0 * kVW), sz(nrp));
}

template <int CW>
inline void gemm_cols(int ktot, const double* W, std::size_t wst, const double* E, int nrp, double* X) noexcept {
  int r0 = 0;
  if constexpr (kVW == 4) {
    // accumulators + row vectors + one broadcast within the 16 vector registers
    constexpr int nvmax = CW == 1 ? 6 : CW == 2 ? 4 : CW == 3 ? 3 : 2;
    gemm_rows<CW, nvmax>(ktot, W, wst, E, nrp, X);
    (void)r0;
  } else if constexpr (kVW <= 4) {
    for (; r0 + 8 <= nrp; r0 += 8) gemm_tile<CW, 8 / kVW>(ktot, W, wst, E + r0, sz(nrp), X + r0, sz(nrp));
    if (r0 < nrp) gemm_tile<CW, 4 / kVW>(ktot, W, wst, E + r0, sz(nrp), X + r0, sz(nrp));
  } else {
    for (; r0 + 8 <= nrp; r0 += 8) gemm_tile<CW, 1>(ktot, W, wst, E + r0, sz(nrp), X + r0, sz(nrp));
    for (; r0 < nrp; ++r0)
      BITE_UNROLL_FULL for (int c = 0; c < CW; ++c) {
        double s = 0.0;
        for (int k = 0; k < ktot; ++k) s += W[sz(c) * wst + sz(k)] * E[sz(k) * sz(nrp) + sz(r0)];
        X[sz(c) * sz(nrp) + sz(r0)] = s;
      }
  }
}

// ---- the same product with the W columns read through the Hermite shift of the ket box ---------------
// XT[col][0..nrp) = sum_{kp < npp, h < nhb} W[col][kp*nhb1 + sh[h]] E[kp*nhb + h][0..nrp): the C derivative
// of core3 without forming the shifted copy of W1. Same products in the same order as gemm_wt_e over the copy.
template <int CW, int NV>
inline void gemm_tile_sh(int npp, int nhb, int nhb1, const int* __restrict sh, const double* __restrict W,
                         std::size_t wst, const double* __restrict E, std::size_t est, double* __restrict X,
                         std::size_t xst) noexcept {
  vd acc[CW][NV];
  BITE_UNROLL_FULL for (int c = 0; c < CW; ++c)
    BITE_UNROLL_FULL for (int v = 0; v < NV; ++v) acc[c][v] = simd::set1(0.0);
  for (int kp = 0; kp < npp; ++kp) {
    const double* __restrict Wk = W + sz(kp) * sz(nhb1);
    const double* __restrict Ek = E + sz(kp) * sz(nhb) * est;
    for (int h = 0; h < nhb; ++h) {
      vd e[NV];
      BITE_UNROLL_FULL for (int v = 0; v < NV; ++v) e[v] = simd::load(Ek + sz(h) * est + sz(v * kVW));
      const std::size_t wk = sz(sh[h]);
      BITE_UNROLL_FULL for (int c = 0; c < CW; ++c) {
        const vd w = simd::set1(Wk[sz(c) * wst + wk]);
        BITE_UNROLL_FULL for (int v = 0; v < NV; ++v) acc[c][v] = simd::fmadd(w, e[v], acc[c][v]);
      }
    }
  }
  BITE_UNROLL_FULL for (int c = 0; c < CW; ++c)
    BITE_UNROLL_FULL for (int v = 0; v < NV; ++v) simd::store(X + sz(c) * xst + sz(v * kVW), acc[c][v]);
}

template <int CW>
inline void gemm_cols_sh(int npp, int nhb, int nhb1, const int* sh, const double* W, std::size_t wst, const double* E,
                         int nrp, double* X) noexcept {
  int r0 = 0;
  if constexpr (kVW <= 4) {
    for (; r0 + 8 <= nrp; r0 += 8)
      gemm_tile_sh<CW, 8 / kVW>(npp, nhb, nhb1, sh, W, wst, E + r0, sz(nrp), X + r0, sz(nrp));
    if (r0 < nrp) gemm_tile_sh<CW, 4 / kVW>(npp, nhb, nhb1, sh, W, wst, E + r0, sz(nrp), X + r0, sz(nrp));
  } else {
    for (; r0 + 8 <= nrp; r0 += 8) gemm_tile_sh<CW, 1>(npp, nhb, nhb1, sh, W, wst, E + r0, sz(nrp), X + r0, sz(nrp));
    for (; r0 < nrp; ++r0)
      BITE_UNROLL_FULL for (int c = 0; c < CW; ++c) {
        double s = 0.0;
        for (int kp = 0; kp < npp; ++kp)
          for (int h = 0; h < nhb; ++h)
            s += W[sz(c) * wst + sz(kp) * sz(nhb1) + sz(sh[h])] * E[(sz(kp) * sz(nhb) + sz(h)) * sz(nrp) + sz(r0)];
        X[sz(c) * sz(nrp) + sz(r0)] = s;
      }
  }
}

BITE_HOT_ALIGN
void gemm_wt_e_sh(int ncol, int npp, int nhb, int nhb1, const int* sh, const double* W, std::size_t wst, const double* E,
                  int nrp, double* XT) noexcept {
  int c0 = 0;
  for (; c0 + 4 <= ncol; c0 += 4) gemm_cols_sh<4>(npp, nhb, nhb1, sh, W + sz(c0) * wst, wst, E, nrp, XT + sz(c0) * sz(nrp));
  switch (ncol - c0) {
    case 3: gemm_cols_sh<3>(npp, nhb, nhb1, sh, W + sz(c0) * wst, wst, E, nrp, XT + sz(c0) * sz(nrp)); break;
    case 2: gemm_cols_sh<2>(npp, nhb, nhb1, sh, W + sz(c0) * wst, wst, E, nrp, XT + sz(c0) * sz(nrp)); break;
    case 1: gemm_cols_sh<1>(npp, nhb, nhb1, sh, W + sz(c0) * wst, wst, E, nrp, XT + sz(c0) * sz(nrp)); break;
    default: break;
  }
}

// ---- all three shifts x = 0, 1, 2 in one pass (i71): XT_x = gemm_wt_e_sh(sh + x nhb) for x = 0..2 --------
// Each E row is loaded once for the three shifts and the three accumulator sets are independent chains (the small
// classes of the RI pattern were bound by one chain per call). Per element the same fmadd sequence as gemm_tile_sh
// (same products, same order, accumulator from zero), so the blocks are bit-identical. Width 4 only (AVX2); other
// widths keep the three single-shift calls.
template <int CW, int NV>
inline void gemm_tile_sh3(int npp, int nhb, int nhb1, const int* __restrict sh, const double* __restrict W,
                          std::size_t wst, const double* __restrict E, std::size_t est, double* __restrict X,
                          std::size_t xst, std::size_t x3) noexcept {
  vd acc[3][CW][NV];
  BITE_UNROLL_FULL for (int x = 0; x < 3; ++x)
    BITE_UNROLL_FULL for (int c = 0; c < CW; ++c)
      BITE_UNROLL_FULL for (int v = 0; v < NV; ++v) acc[x][c][v] = simd::set1(0.0);
  const int* __restrict sh0 = sh;
  const int* __restrict sh1 = sh + nhb;
  const int* __restrict sh2 = sh + 2 * sz(nhb);
  for (int kp = 0; kp < npp; ++kp) {
    const double* __restrict Wk = W + sz(kp) * sz(nhb1);
    const double* __restrict Ek = E + sz(kp) * sz(nhb) * est;
    for (int h = 0; h < nhb; ++h) {
      vd e[NV];
      BITE_UNROLL_FULL for (int v = 0; v < NV; ++v) e[v] = simd::load(Ek + sz(h) * est + sz(v * kVW));
      const std::size_t wk[3] = {sz(sh0[h]), sz(sh1[h]), sz(sh2[h])};
      BITE_UNROLL_FULL for (int x = 0; x < 3; ++x)
        BITE_UNROLL_FULL for (int c = 0; c < CW; ++c) {
          const vd w = simd::set1(Wk[sz(c) * wst + wk[x]]);
          BITE_UNROLL_FULL for (int v = 0; v < NV; ++v) acc[x][c][v] = simd::fmadd(w, e[v], acc[x][c][v]);
        }
    }
  }
  BITE_UNROLL_FULL for (int x = 0; x < 3; ++x)
    BITE_UNROLL_FULL for (int c = 0; c < CW; ++c)
      BITE_UNROLL_FULL for (int v = 0; v < NV; ++v) simd::store(X + sz(x) * x3 + sz(c) * xst + sz(v * kVW), acc[x][c][v]);
}

// XT[x][col][0..nrp) for x = 0..2 (block stride ncol * nrp); sh = the three shift tables [3][nhb]
BITE_HOT_ALIGN
void gemm_wt_e_sh3(int ncol, int npp, int nhb, int nhb1, const int* sh, const double* W, std::size_t wst, const double* E,
                   int nrp, double* XT) noexcept {
  const std::size_t x3 = sz(ncol) * sz(nrp);
  if constexpr (kVW == 4) {
    // 3 CW NV accumulators: columns in blocks of 4 with one row vector per pass (12 chains); a last block of 3 with
    // one vector, of 2 with two vectors, of 1 with three vectors per pass
    const int nv = nrp / kVW;
    auto rows = [&](auto cw, auto nvmax, int c0) {
      constexpr int CW = decltype(cw)::value, NVM = decltype(nvmax)::value;
      const double* w = W + sz(c0) * wst;
      double* xt = XT + sz(c0) * sz(nrp);
      int v0 = 0;
      for (; v0 + NVM <= nv; v0 += NVM)
        gemm_tile_sh3<CW, NVM>(npp, nhb, nhb1, sh, w, wst, E + sz(v0 * kVW), sz(nrp), xt + sz(v0 * kVW), sz(nrp), x3);
      if constexpr (NVM > 1) {
        for (; v0 < nv; ++v0)
          gemm_tile_sh3<CW, 1>(npp, nhb, nhb1, sh, w, wst, E + sz(v0 * kVW), sz(nrp), xt + sz(v0 * kVW), sz(nrp), x3);
      }
    };
    using I1 = std::integral_constant<int, 1>;
    using I2 = std::integral_constant<int, 2>;
    using I3 = std::integral_constant<int, 3>;
    using I4 = std::integral_constant<int, 4>;
    int c0 = 0;
    for (; c0 + 4 <= ncol; c0 += 4) rows(I4{}, I1{}, c0);
    switch (ncol - c0) {
      case 3: rows(I3{}, I1{}, c0); break;
      case 2: rows(I2{}, I2{}, c0); break;
      case 1: rows(I1{}, I3{}, c0); break;
      default: break;
    }
  } else {
    for (int x = 0; x < 3; ++x) gemm_wt_e_sh(ncol, npp, nhb, nhb1, sh + sz(x) * sz(nhb), W, wst, E, nrp, XT + sz(x) * x3);
  }
}

// ---- XT[col][r] (row stride xst) -> o[r][col], ncol columns ------------------------------------------
// plain copy (NEG false) or negated (C derivative; then optionally inv[r][col] = -(other[r][col] + o[r][col]),
// the remaining centre by translational invariance, in the same pass). Compile-time column counts for the
// one-function to g-shell auxiliaries.
template <int NC, bool NEG>
inline void put_fixed(int nr, const double* __restrict xt, std::size_t xst, double* __restrict o,
                      const double* __restrict other, double* __restrict inv) noexcept {
  for (int r = 0; r < nr; ++r) {
    double* __restrict orow = o + sz(r) * NC;
    BITE_UNROLL_FULL for (int c = 0; c < NC; ++c) orow[c] = NEG ? -xt[sz(c) * xst + sz(r)] : xt[sz(c) * xst + sz(r)];
    if constexpr (NEG) {
      if (inv) {
        const double* __restrict b = other + sz(r) * NC;
        double* __restrict irow = inv + sz(r) * NC;
        BITE_UNROLL_FULL for (int c = 0; c < NC; ++c) irow[c] = -(b[c] + orow[c]);
      }
    }
  }
}

template <bool NEG>
void put_block(int nr, int ncol, const double* xt, std::size_t xst, double* o, const double* other = nullptr,
               double* inv = nullptr) noexcept {
  switch (ncol) {
    case 1: put_fixed<1, NEG>(nr, xt, xst, o, other, inv); return;
    case 3: put_fixed<3, NEG>(nr, xt, xst, o, other, inv); return;
    case 5: put_fixed<5, NEG>(nr, xt, xst, o, other, inv); return;
    case 6: put_fixed<6, NEG>(nr, xt, xst, o, other, inv); return;
    case 7: put_fixed<7, NEG>(nr, xt, xst, o, other, inv); return;
    case 9: put_fixed<9, NEG>(nr, xt, xst, o, other, inv); return;
    default: break;
  }
  for (int r = 0; r < nr; ++r)
    for (int col = 0; col < ncol; ++col) {
      const double v = xt[sz(col) * xst + sz(r)];
      o[sz(r) * sz(ncol) + sz(col)] = NEG ? -v : v;
    }
  if constexpr (NEG) {
    if (inv) {
      const std::size_t n = sz(nr) * sz(ncol);
      for (std::size_t e = 0; e < n; ++e) inv[e] = -(other[e] + o[e]);
    }
  }
}

BITE_HOT_ALIGN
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

// ---- cached index tables (built lazily, process lifetime, lock-free lookup) -----------------------
// Gather plan for bra range box(Lb) and ket (lc, ang): idx[g*nhb + h] = box_index(Lb + lc - 2 j(g), h + h'_g)
// (same definition as the energy kernel's plan).
struct GatherPlan {
  int nhb = 0;
  int ngroups = 0;
  std::vector<int> idx;
  std::vector<int> group_j;
};
// Shift table of box(Lb) into box(Lb + 1): sh[x*nhb + h] = box_index(Lb + 1, h + e_x).
struct ShiftPlan {
  int nhb = 0;
  std::vector<int> sh;
};

constexpr int kMaxLb = 2 * max_angular_momentum + 2;
std::atomic<const GatherPlan*> g_gplans[2][max_angular_momentum + 1][kMaxLb + 1];
std::atomic<const ShiftPlan*> g_splans[kMaxLb + 1];
std::mutex g_plan_mutex;

const GatherPlan& gather_plan(Angular ang, int lc, int Lb) {
  if (lc < 0 || lc > max_angular_momentum || Lb < 0 || Lb > kMaxLb)
    throw std::invalid_argument("bite::kernel: derivative gather plan out of range");
  const int a = ang == Angular::Spherical ? 1 : 0;
  std::atomic<const GatherPlan*>& slot = g_gplans[a][lc][Lb];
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

const ShiftPlan& shift_plan(int Lb) {
  if (Lb < 0 || Lb >= kMaxLb) throw std::invalid_argument("bite::kernel: derivative shift plan out of range");
  std::atomic<const ShiftPlan*>& slot = g_splans[Lb];
  const ShiftPlan* p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  std::lock_guard<std::mutex> lk(g_plan_mutex);
  p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  static std::vector<std::unique_ptr<ShiftPlan>> storage;
  storage.push_back(std::make_unique<ShiftPlan>());
  ShiftPlan* np = storage.back().get();
  np->nhb = md::nherm(Lb);
  np->sh.resize(3 * sz(np->nhb));
  for (int x = 0; x < 3; ++x) {
    int h = 0;
    for (int t = 0; t <= Lb; ++t)
      for (int u = 0; u <= Lb - t; ++u)
        for (int v = 0; v <= Lb - t - u; ++v, ++h)
          np->sh[sz(x) * sz(np->nhb) + sz(h)] = md::box_index(Lb + 1, t + (x == 0), u + (x == 1), v + (x == 2));
  }
  slot.store(np, std::memory_order_release);
  return *np;
}

void check_same_ang(const ShellPairData& x, const ShellPairData& y) {
  if (x.ang != y.ang) throw std::invalid_argument("bite::kernel: pair data built for different Angular types");
}

// ---- seeds of all bra primitive pairs for total order Lt, ket primitives contracted in ---------------
// seeds[(k*ncombo + combo)*ns + n], combo = j*ncc + cc, ns = Lt + 1; prefactor and ket sign included.
// scratch: R2, T, sc, m2a (npp each), F (ns * npp).
BITE_HOT_ALIGN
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

// ---- W1[col][k, 0..nhb1) of one bra primitive pair k from its R tensors Rj[j*ncc + cc][nh0] -----------------------
// W1[cc*nf + f][k, h'] = sum over the ket groups (j, x) that contain f, in group order, of val * R[idx[h']], from
// zero. NH > 0: nhb1 == NH at compile time (i76: the short h loops of bra orders 1..3 unrolled). Per element the same
// multiplications and additions in the same order as the runtime-length loop, so the result is bit-identical.
template <int NH>
inline void w_accumulate(const KetTable& kt, int nj, int ncc, int nf, int nh0, int nhb1_rt, std::size_t ktot1,
                         const int* idx_all, const double* Rj, double* Wk, double* __restrict gath) noexcept {
  const int nhb1 = NH > 0 ? NH : nhb1_rt;
  const double* kv = kt.val;
  const int* kf = kt.f;
  for (int col = 0; col < ncc * nf; ++col) {
    double* __restrict wz = Wk + sz(col) * ktot1;
    for (int h = 0; h < nhb1; ++h) wz[h] = 0.0;
  }
  int gi = 0;
  for (int j = 0; j < nj; ++j) {
    const KetTable::Group* grp = kt.groups[j];
    const int ng = kt.ngroups[j];
    for (int x = 0; x < ng; ++x, ++gi) {
      const int gb = grp[x].begin, ge = grp[x].end;
      const int* __restrict idx = idx_all + sz(gi) * sz(nhb1);
      for (int cc = 0; cc < ncc; ++cc) {
        const double* __restrict R = Rj + sz(j * ncc + cc) * sz(nh0);
        double* Wc = Wk + sz(cc) * sz(nf) * ktot1;
        if (ge - gb == 1) {
          const double val = kv[gb];
          double* __restrict dst = Wc + sz(kf[gb]) * ktot1;
          for (int h = 0; h < nhb1; ++h) dst[h] += val * R[idx[h]];
          continue;
        }
        for (int h = 0; h < nhb1; ++h) gath[h] = R[idx[h]];
        for (int e = gb; e < ge; ++e) {
          const double val = kv[e];
          double* __restrict dst = Wc + sz(kf[e]) * ktot1;
          for (int h = 0; h < nhb1; ++h) dst[h] += val * gath[h];
        }
      }
    }
  }
}

// ---- (ab|c) derivative core ---------------------------------------------------------------------------
// base: plain pair (geometry, E for the ket shift); bra: derivative view of the same pair (L = base.L + 1,
// rows nb = bra->nrows) or null; c: one-centre data. Writes
//   outBra[r'][col] = sum_{k,h'} bra.E[k][h'][r'] W1[col][k,h']          (if bra)
//   outC[x][row][col] = -sum_{k,h} base.E[k][h][row] W1[col][k,h+e_x]    (if outC)
//   outInv[e] = -(outBra[e] + outC[e])   (if outInv; needs bra and outC, bra a one-centre view: nb = 3 nrows)
BITE_HOT_ALIGN
void core3(const ShellPairData& base, const ShellPairData* bra, const ShellPairData& c, double omega, Workspace& ws,
           double* outBra, double* outC, double* outInv = nullptr) {
  if (base.one_centre || !c.one_centre)
    throw std::invalid_argument("bite::kernel::coulomb_3c_deriv: expects a two-centre pair and a one-centre shell");
  check_same_ang(base, c);
  const int lc = c.la, Lb = base.L, Lb1 = Lb + 1, L1 = Lb1 + lc;
  const int nf = c.nfa, ncc = c.ncontr_a, ncol = ncc * nf;
  const int nrows = base.nrows, nrp = base.nrows_pad;
  const int npp = base.nprim, kc_n = c.nprim, nj = c.nj;
  const int nb = bra ? bra->nrows : 0, nbp = bra ? bra->nrows_pad : 0;
  if (npp == 0 || kc_n == 0) {
    if (outBra) std::memset(outBra, 0, sz(nb) * sz(ncol) * sizeof(double));
    if (outC) std::memset(outC, 0, 3 * sz(nrows) * sz(ncol) * sizeof(double));
    if (outInv)
      for (std::size_t e = 0, n = 3 * sz(nrows) * sz(ncol); e < n; ++e) outInv[e] = -(outBra[e] + outC[e]);
    return;
  }
  Workspace::Scope scope(ws);
  const KetTable& kt = ket_table(lc, c.ang);
  const GatherPlan& plan = gather_plan(c.ang, lc, Lb1);
  const int nhb = base.nherm, nhb1 = md::nherm(Lb1), nh0 = md::nherm(L1);
  const int ktot1 = npp * nhb1;
  const int ncombo = nj * ncc, ns = L1 + 1;
  const std::size_t nW1 = r8(sz(ncol) * sz(ktot1)), nSd = r8(sz(npp) * sz(ncombo) * sz(ns)),
                    nR = r8(sz(ncombo) * sz(nh0)), nS = r8(sz(nh0)), nK = r8(sz(npp)), nF = r8(sz(ns) * sz(npp)),
                    nG = r8(sz(nhb1));
  const std::size_t nX = r8(std::max(bra ? sz(ncol) * sz(nbp) : 0, outC ? 3 * sz(ncol) * sz(nrp) : 0));
  double* basep = ws.alloc(nW1 + nSd + nR + nS + 4 * nK + nF + nG + nX);
  double* W1 = basep;
  double* seeds = W1 + nW1;
  double* Rj = seeds + nSd;
  double* S = Rj + nR;
  double* R2 = S + nS;
  double* T = R2 + nK;
  double* sc = T + nK;
  double* m2a = sc + nK;
  double* F = m2a + nK;
  double* __restrict gath = F + nF;
  double* XT = gath + nG;
  make_seeds(base, c, omega, L1, seeds, R2, T, sc, m2a, F, ws);

  const int* idx_all = plan.idx.data();
  const double Cx = c.A[0], Cy = c.A[1], Cz = c.A[2];
  for (int k = 0; k < npp; ++k) {
    const double PC[3] = {base.Px[k] - Cx, base.Py[k] - Cy, base.Pz[k] - Cz};
    const double* sd = seeds + sz(k) * sz(ncombo) * sz(ns);
    for (int j = 0; j < nj; ++j)
      for (int cc = 0; cc < ncc; ++cc) {
        const int ci = j * ncc + cc;
        md::hermite_r_box(L1 - 2 * j, sd + sz(ci) * sz(ns), PC, Rj + sz(ci) * sz(nh0), S);
      }
    double* Wk = W1 + sz(k) * sz(nhb1);
    switch (nhb1) {  // compile-time h-loop length for bra orders 1..3 (i76); same operations, same order
      case 4: w_accumulate<4>(kt, nj, ncc, nf, nh0, nhb1, sz(ktot1), idx_all, Rj, Wk, gath); break;
      case 10: w_accumulate<10>(kt, nj, ncc, nf, nh0, nhb1, sz(ktot1), idx_all, Rj, Wk, gath); break;
      case 20: w_accumulate<20>(kt, nj, ncc, nf, nh0, nhb1, sz(ktot1), idx_all, Rj, Wk, gath); break;
      default: w_accumulate<0>(kt, nj, ncc, nf, nh0, nhb1, sz(ktot1), idx_all, Rj, Wk, gath); break;
    }
  }
  if (bra) {
    gemm_wt_e(ncol, ktot1, W1, sz(ktot1), bra->E, nbp, XT);
    put_block<false>(nb, ncol, XT, sz(nbp), outBra);
  }
  if (outC) {
    // W1 is read through the shift map (no shifted copy); the C block of x and its translational partner
    // -(outBra + outC) are written in one pass
    const int* sh = shift_plan(Lb).sh.data();
    gemm_wt_e_sh3(ncol, npp, nhb, nhb1, sh, W1, sz(ktot1), base.E, nrp, XT);
    const std::size_t xb = sz(nrows) * sz(ncol);
    for (int x = 0; x < 3; ++x)
      put_block<true>(nrows, ncol, XT + sz(x) * sz(ncol) * sz(nrp), sz(nrp), outC + sz(x) * xb,
                      outInv ? outBra + sz(x) * xb : nullptr, outInv ? outInv + sz(x) * xb : nullptr);
  }
}

// ---- (a|b) derivative core: out[x][a][b] = d/dA_x (a|b) ------------------------------------------------
void core2(const ShellPairData& a, const ShellPairData& b, double omega, Workspace& ws, double* out) {
  if (!a.one_centre || !b.one_centre)
    throw std::invalid_argument("bite::kernel::coulomb_2c_deriv: expects one-centre data for both shells");
  check_same_ang(a, b);
  const int la = a.la, lb = b.la, L1 = la + lb + 1;
  const int nfa = a.nfa, nfb = b.nfa, nca = a.ncontr_a, ncb = b.ncontr_a;
  const int ncolb = ncb * nfb;
  const std::size_t nout = sz(nca) * sz(nfa) * sz(ncolb);
  std::memset(out, 0, 3 * nout * sizeof(double));
  const int Ka = a.nprim, Kb = b.nprim;
  if (Ka == 0 || Kb == 0) return;
  const double AB[3] = {a.A[0] - b.A[0], a.A[1] - b.A[1], a.A[2] - b.A[2]};
  const double R2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  Workspace::Scope scope(ws);
  const KetTable& ta = ket_table(la, a.ang);
  const KetTable& tb = ket_table(lb, b.ang);
  const int nja = a.nj, njb = b.nj;
  const int ncombo = nja * njb * nca * ncb;
  const int nh0 = md::nherm(L1);
  const int ncart_a = ncart(la);
  const std::size_t n1 = r8(sz(ncombo) * sz(L1 + 1)), n2 = r8(sz(L1 + 1)), n3 = r8(sz(nh0));
  double* seeds = ws.alloc(n1 + n2 + 2 * n3 + 3 * sz(ncart_a) * sz(nfb));
  double* g = seeds + n1;
  double* R = g + n2;
  double* S = R + n3;
  double* T = S + n3;  // T[x][group of a][fb]
  const double sign = (lb & 1) ? -1.0 : 1.0;
  std::memset(seeds, 0, sz(ncombo) * sz(L1 + 1) * sizeof(double));
  for (int ia = 0; ia < Ka; ++ia)
    for (int ib = 0; ib < Kb; ++ib) {
      const double pa = a.p[ia], pb = b.p[ib];
      const double s = 1.0 / (pa + pb);
      md::hermite_seeds_scaled(L1, pa * pb * s, R2, omega, sign * kTwoPi52 / (pa * pb) * std::sqrt(s), g);
      int idx = 0;
      for (int ja = 0; ja < nja; ++ja)
        for (int jb = 0; jb < njb; ++jb) {
          const int Lj = L1 - 2 * ja - 2 * jb;
          for (int ca = 0; ca < nca; ++ca) {
            const double wa = a.wj[(sz(ja) * sz(nca) + sz(ca)) * sz(Ka) + sz(ia)];
            for (int cb = 0; cb < ncb; ++cb, ++idx) {
              const double w = wa * b.wj[(sz(jb) * sz(ncb) + sz(cb)) * sz(Kb) + sz(ib)];
              double* sd = seeds + sz(idx) * sz(L1 + 1);
              for (int n = 0; n <= Lj; ++n) sd[n] += w * g[n];
            }
          }
        }
    }
  int idx = 0;
  for (int ja = 0; ja < nja; ++ja)
    for (int jb = 0; jb < njb; ++jb) {
      const int Lj = L1 - 2 * ja - 2 * jb;
      const KetTable::Group* ga = ta.groups[ja];
      const KetTable::Group* gb = tb.groups[jb];
      const int nga = ta.ngroups[ja], ngb = tb.ngroups[jb];
      for (int ca = 0; ca < nca; ++ca)
        for (int cb = 0; cb < ncb; ++cb, ++idx) {
          md::hermite_r_box(Lj, seeds + sz(idx) * sz(L1 + 1), AB, R, S);
          std::memset(T, 0, 3 * sz(nga) * sz(nfb) * sizeof(double));
          for (int x = 0; x < nga; ++x) {
            const KetTable::Group& A = ga[x];
            for (int y = 0; y < ngb; ++y) {
              const KetTable::Group& B = gb[y];
              const int hx = A.hx + B.hx, hy = A.hy + B.hy, hz = A.hz + B.hz;
              const double r[3] = {R[md::box_index(Lj, hx + 1, hy, hz)], R[md::box_index(Lj, hx, hy + 1, hz)],
                                   R[md::box_index(Lj, hx, hy, hz + 1)]};
              for (int d = 0; d < 3; ++d) {
                double* Tx = T + (sz(d) * sz(nga) + sz(x)) * sz(nfb);
                for (int e = B.begin; e < B.end; ++e) Tx[tb.f[e]] += tb.val[e] * r[d];
              }
            }
          }
          for (int d = 0; d < 3; ++d)
            for (int x = 0; x < nga; ++x) {
              const KetTable::Group& A = ga[x];
              const double* Tx = T + (sz(d) * sz(nga) + sz(x)) * sz(nfb);
              for (int e = A.begin; e < A.end; ++e) {
                const double v = ta.val[e];
                double* o = out + sz(d) * nout + (sz(ca) * sz(nfa) + sz(ta.f[e])) * sz(ncolb) + sz(cb) * sz(nfb);
                for (int fb = 0; fb < nfb; ++fb) o[fb] += v * Tx[fb];
              }
            }
        }
    }
}

void require(bool ok, const char* what) {
  if (!ok) throw std::logic_error(what);
}

}  // namespace

// =================================================================================================
// (a|b)
// =================================================================================================

void coulomb_2c_deriv(const ShellPairData& a, const ShellPairData& b, double omega, Workspace& ws, double* out) {
  const std::size_t blk = sz(a.ncontr_a) * sz(a.nfa) * sz(b.ncontr_a) * sz(b.nfa);
  core2(a, b, omega, ws, out);
  for (std::size_t e = 0; e < 3 * blk; ++e) out[3 * blk + e] = -out[e];
}

void coulomb_2c_deriv(const ShellView& a, const ShellView& b, double omega, Angular ang, Workspace& ws, double* out) {
  if (a.l > deriv_max_l || b.l > deriv_max_l || a.l < 0 || b.l < 0)
    throw std::invalid_argument("bite::kernel::coulomb_2c_deriv: shell l outside [0, deriv_max_l]");
  Workspace::Scope scope(ws);
  const ShellPairData da = make_one_centre_data(a, ang, ws);
  const ShellPairData db = make_one_centre_data(b, ang, ws);
  coulomb_2c_deriv(da, db, omega, ws, out);
}

// =================================================================================================
// (ab|c)
// =================================================================================================

BITE_HOT_ALIGN
void coulomb_3c_deriv(const DerivPair& ab, const ShellPairData& c, double omega, unsigned mask, Workspace& ws,
                      double* out) {
  mask &= 7u;
  if (!mask) return;
  // the C derivative is a Hermite shift of the bra index (no l+1 auxiliary), but the documented limit for
  // differentiated shells is l <= deriv_max_l; an l = 10 auxiliary is fine when C is not differentiated
  if (c.la > deriv_max_l && (mask & kDerivC))
    throw std::invalid_argument("bite::kernel::coulomb_3c_deriv: differentiated auxiliary has l > deriv_max_l");
  const std::size_t nr = sz(ab.base.nrows), ncol = sz(c.ncontr_a) * sz(c.nfa), blk = nr * ncol, b3 = 3 * blk;
  int slot[3] = {-1, -1, -1};
  {
    int s = 0;
    for (int i = 0; i < 3; ++i)
      if ((mask >> i) & 1u) slot[i] = s++;
  }
  auto dst = [&](int i) { return out + sz(slot[i]) * b3; };
  const bool wA = mask & kDerivA, wB = mask & kDerivB, wC = mask & kDerivC;
  if (!wA && !wB) {
    core3(ab.base, nullptr, c, omega, ws, nullptr, dst(2));
    return;
  }
  Workspace::Scope scope(ws);
  const bool haveA = ab.da.E != nullptr, haveB = ab.db.E != nullptr, haveAB = ab.dab.E != nullptr;
  require(haveA || haveB || haveAB, "bite::kernel::coulomb_3c_deriv: derivative pair lacks the bra derivative");
  if (wA && wB && haveAB && !wC) {
    core3(ab.base, &ab.dab, c, omega, ws, out, nullptr);  // slots 0 and 1 = A, B: contiguous [2][3][blk]
    return;
  }
  if (haveA && (wA || !haveB)) {
    // A direct, C by the Hermite shift (if needed), B = -(A + C)
    double* A = wA ? dst(0) : ws.alloc(b3);
    double* C = (wB || wC) ? (wC ? dst(2) : ws.alloc(b3)) : nullptr;
    core3(ab.base, &ab.da, c, omega, ws, A, C, wB ? dst(1) : nullptr);  // B = -(A + C)
    return;
  }
  if (haveB) {
    double* B = wB ? dst(1) : ws.alloc(b3);
    double* C = (wA || wC) ? (wC ? dst(2) : ws.alloc(b3)) : nullptr;
    core3(ab.base, &ab.db, c, omega, ws, B, C, wA ? dst(0) : nullptr);  // A = -(B + C)
    return;
  }
  // only the combined view: A and B direct, C = -(A + B)
  double* AB = ws.alloc(2 * b3);
  core3(ab.base, &ab.dab, c, omega, ws, AB, nullptr);
  if (wA) std::memcpy(dst(0), AB, b3 * sizeof(double));
  if (wB) std::memcpy(dst(1), AB + b3, b3 * sizeof(double));
  if (wC) {
    double* C = dst(2);
    for (std::size_t e = 0; e < b3; ++e) C[e] = -(AB[e] + AB[b3 + e]);
  }
}

void coulomb_3c_deriv(const DerivPair& ab, const ShellView& c, double omega, unsigned mask, Workspace& ws,
                      double* out) {
  // single-use entry: the auxiliary's one-centre data are built per call (DerivEngine::coulomb caches them per shell
  // since i71, backlog row 24); the seeds (Boys) and the Hermite -> AO products are per call in both
  Workspace::Scope scope(ws);
  const ShellPairData dc = make_one_centre_data(c, ab.ang, ws);
  coulomb_3c_deriv(ab, dc, omega, mask, ws, out);
}

void coulomb_3c_deriv(const ShellView& a, const ShellView& b, const ShellView& c, double omega, Angular ang,
                      unsigned mask, Workspace& ws, double* out) {
  mask &= 7u;
  unsigned need = 0;
  if (mask & kDerivA)
    need = kPairNeedA;
  else if (mask & kDerivB)
    need = kPairNeedB;
  // A only or B only: core3 reads just the derivative view (no Hermite shift for C, no B = -(A + C)),
  // so the single-use pair skips the plain Hermite -> AO block
  // shortcut: the derivative block is still formed for one use (about 1.5x the kernel for (ff), backlog K2); a
  // contract-first path with a memory accumulator was slower, one with register accumulators is untested
  if (mask == kDerivA || mask == kDerivB) need |= kPairNoBaseE;
  if (c.l > deriv_max_l && (mask & kDerivC))
    throw std::invalid_argument("bite::kernel::coulomb_3c_deriv: differentiated shell has l > deriv_max_l");
  Workspace::Scope scope(ws);
  const DerivPair ab = make_deriv_pair(a, b, ang, need, ws);
  coulomb_3c_deriv(ab, c, omega, mask, ws, out);
}

// =================================================================================================
// (ab|cd)
// =================================================================================================

void coulomb_4c_deriv(const DerivPair& ab, const DerivPair& cd, double omega, unsigned mask, Workspace& ws,
                      double* out) {
  if (ab.ang != cd.ang) throw std::invalid_argument("bite::kernel: derivative pairs built for different Angular types");
  mask &= 15u;
  if (!mask) return;
  const std::size_t nab = sz(ab.base.nrows), ncd = sz(cd.base.nrows), blk = nab * ncd, b3 = 3 * blk;
  int slot[4] = {-1, -1, -1, -1};
  {
    int s = 0;
    for (int i = 0; i < 4; ++i)
      if ((mask >> i) & 1u) slot[i] = s++;
  }
  auto dst = [&](int i) { return out + sz(slot[i]) * b3; };
  Workspace::Scope scope(ws);
  auto scatter = [&](const double* t, int m, int first, int cen) {  // rows first..first+2 of t -> centre cen
    double* o = dst(cen);
    for (std::size_t r = 0; r < nab; ++r)
      for (int x = 0; x < 3; ++x)
        std::memcpy(o + sz(x) * blk + r * ncd, t + (r * sz(m) + sz(first + x)) * ncd, ncd * sizeof(double));
  };
  if (mask == 15u && ab.dab.E && (cd.da.E || cd.db.E)) {
    // all four centres: (dA dB|cd) in one call, one ket centre directly, the other by translational invariance
    coulomb_4c(ab.dab, cd.base, omega, ws, out);
    const int kc = cd.da.E ? 2 : 3, kd = 5 - kc;
    double* t = ws.alloc(b3);
    coulomb_4c(ab.base, cd.da.E ? cd.da : cd.db, omega, ws, t);
    scatter(t, 3, 0, kc);
    double* D = dst(kd);
    const double* A = dst(0);
    const double* B = dst(1);
    const double* C = dst(kc);
    for (std::size_t e = 0; e < b3; ++e) D[e] = -(A[e] + B[e] + C[e]);
    return;
  }
  // bra centres: kernel output [3 or 6][nab][ncd] is already in the output layout
  const bool wA = mask & kDerivA, wB = mask & kDerivB;
  if (wA && wB && ab.dab.E) {
    coulomb_4c(ab.dab, cd.base, omega, ws, dst(0));  // slots of A and B are consecutive
  } else {
    for (int i = 0; i < 2; ++i) {
      if (!((mask >> i) & 1u)) continue;
      const ShellPairData& v = i == 0 ? ab.da : ab.db;
      if (v.E) {
        coulomb_4c(v, cd.base, omega, ws, dst(i));
      } else {
        require(ab.dab.E != nullptr, "bite::kernel::coulomb_4c_deriv: bra pair lacks the requested derivative");
        double* t = ws.alloc(2 * b3);
        coulomb_4c(ab.dab, cd.base, omega, ws, t);
        std::memcpy(dst(i), t + sz(i) * b3, b3 * sizeof(double));
      }
    }
  }
  // ket centres: kernel output [nab][m][ncd] (m = 3 or 6 derivative rows of the ket view) -> [x][nab][ncd]
  const bool wC = mask & kDerivC, wD = mask & kDerivD;
  if (!wC && !wD) return;
  if (wC && wD && cd.dab.E) {
    double* t = ws.alloc(2 * b3);
    coulomb_4c(ab.base, cd.dab, omega, ws, t);
    scatter(t, 6, 0, 2);
    scatter(t, 6, 3, 3);
    return;
  }
  for (int i = 2; i < 4; ++i) {
    if (!((mask >> i) & 1u)) continue;
    const ShellPairData& v = i == 2 ? cd.da : cd.db;
    if (v.E) {
      double* t = ws.alloc(b3);
      coulomb_4c(ab.base, v, omega, ws, t);
      scatter(t, 3, 0, i);
    } else {
      require(cd.dab.E != nullptr, "bite::kernel::coulomb_4c_deriv: ket pair lacks the requested derivative");
      double* t = ws.alloc(2 * b3);
      coulomb_4c(ab.base, cd.dab, omega, ws, t);
      scatter(t, 6, 3 * (i - 2), i);
    }
  }
}

void coulomb_4c_deriv(const ShellView& a, const ShellView& b, const ShellView& c, const ShellView& d, double omega,
                      Angular ang, unsigned mask, Workspace& ws, double* out) {
  mask &= 15u;
  const unsigned nab = (mask & kDerivA ? kPairNeedA : 0u) | (mask & kDerivB ? kPairNeedB : 0u);
  const unsigned ncd = (mask & kDerivC ? kPairNeedA : 0u) | (mask & kDerivD ? kPairNeedB : 0u);
  Workspace::Scope scope(ws);
  const DerivPair ab = make_deriv_pair(a, b, ang, nab, ws);
  const DerivPair cdp = make_deriv_pair(c, d, ang, ncd, ws);
  coulomb_4c_deriv(ab, cdp, omega, mask, ws, out);
}

// =================================================================================================
// density-contracted (ab|c) gradient (RI-J)
// =================================================================================================

ContractedBra contract_deriv_bra(const DerivPair& ab, const double* w, Workspace& ws) {
  const ShellPairData* v = ab.da.E ? &ab.da : ab.dab.E ? &ab.dab : nullptr;
  require(v != nullptr, "bite::kernel::contract_deriv_bra: pair lacks the A derivative");
  const ShellPairData& B = ab.base;
  const int npp = B.nprim, nhb = B.nherm, nhb1 = v->nherm, nr = B.nrows, nrp = B.nrows_pad, nvp = v->nrows_pad;
  double* DE = ws.alloc(sz(npp) * sz(nhb) + 1);
  double* DEA = ws.alloc(3 * sz(npp) * sz(nhb1) + 1);
  for (int k = 0; k < npp; ++k) {
    for (int h = 0; h < nhb; ++h) {
      const double* __restrict e = B.E + (sz(k) * sz(nhb) + sz(h)) * sz(nrp);
      double s = 0.0;
      for (int r = 0; r < nr; ++r) s += w[r] * e[r];
      DE[sz(k) * sz(nhb) + sz(h)] = s;
    }
    for (int h = 0; h < nhb1; ++h) {
      const double* __restrict e = v->E + (sz(k) * sz(nhb1) + sz(h)) * sz(nvp);
      for (int x = 0; x < 3; ++x) {
        const double* __restrict ex = e + sz(x) * sz(nr);
        double s = 0.0;
        for (int r = 0; r < nr; ++r) s += w[r] * ex[r];
        DEA[(sz(k) * sz(nhb1) + sz(h)) * 3 + sz(x)] = s;
      }
    }
  }
  return ContractedBra{&ab, DE, DEA};
}

void coulomb_3c_deriv_contracted(const ContractedBra& cb, const ShellPairData& c, const double* cvec, double omega,
                                 Workspace& ws, double g[3][3]) {
  const ShellPairData& base = cb.pair->base;
  if (base.one_centre || !c.one_centre)
    throw std::invalid_argument("bite::kernel::coulomb_3c_deriv_contracted: expects a pair and a one-centre shell");
  check_same_ang(base, c);
  const int lc = c.la, Lb = base.L, Lb1 = Lb + 1, L1 = Lb1 + lc;
  const int nf = c.nfa, ncc = c.ncontr_a;
  const int npp = base.nprim, kc_n = c.nprim, nj = c.nj;
  if (npp == 0 || kc_n == 0) return;
  Workspace::Scope scope(ws);
  const KetTable& kt = ket_table(lc, c.ang);
  const GatherPlan& plan = gather_plan(c.ang, lc, Lb1);
  const int nhb = base.nherm, nhb1 = md::nherm(Lb1), nh0 = md::nherm(L1);
  const int ncombo = nj * ncc, ns = L1 + 1;
  const int ngt = plan.ngroups;
  const std::size_t nSd = r8(sz(npp) * sz(ncombo) * sz(ns)), nR = r8(sz(ncombo) * sz(nh0)), nS = r8(sz(nh0)),
                    nK = r8(sz(npp)), nF = r8(sz(ns) * sz(npp)), nV = r8(sz(nhb1)), nGm = r8(sz(ngt) * sz(ncc));
  double* basep = ws.alloc(nSd + nR + nS + 4 * nK + nF + nV + nGm);
  double* seeds = basep;
  double* Rj = seeds + nSd;
  double* S = Rj + nR;
  double* R2 = S + nS;
  double* T = R2 + nK;
  double* sc = T + nK;
  double* m2a = sc + nK;
  double* F = m2a + nK;
  double* __restrict V = F + nF;
  double* gam = V + nV;  // [group][cc]
  // ket functions contracted with cvec, per Hermite group
  {
    int gi = 0;
    for (int j = 0; j < nj; ++j)
      for (int x = 0; x < kt.ngroups[j]; ++x, ++gi) {
        const KetTable::Group& G = kt.groups[j][x];
        for (int cc = 0; cc < ncc; ++cc) {
          double s = 0.0;
          for (int e = G.begin; e < G.end; ++e) s += kt.val[e] * cvec[sz(cc) * sz(nf) + sz(kt.f[e])];
          gam[sz(gi) * sz(ncc) + sz(cc)] = s;
        }
      }
  }
  make_seeds(base, c, omega, L1, seeds, R2, T, sc, m2a, F, ws);
  const int* idx_all = plan.idx.data();
  const int* __restrict sh = shift_plan(Lb).sh.data();
  const double Cx = c.A[0], Cy = c.A[1], Cz = c.A[2];
  double gA[3] = {0, 0, 0}, gC[3] = {0, 0, 0};
  for (int k = 0; k < npp; ++k) {
    const double PC[3] = {base.Px[k] - Cx, base.Py[k] - Cy, base.Pz[k] - Cz};
    const double* sd = seeds + sz(k) * sz(ncombo) * sz(ns);
    for (int j = 0; j < nj; ++j)
      for (int cc = 0; cc < ncc; ++cc) {
        const int ci = j * ncc + cc;
        md::hermite_r_box(L1 - 2 * j, sd + sz(ci) * sz(ns), PC, Rj + sz(ci) * sz(nh0), S);
      }
    for (int h = 0; h < nhb1; ++h) V[h] = 0.0;
    for (int gi = 0; gi < ngt; ++gi) {
      const int j = plan.group_j[sz(gi)];
      const int* __restrict idx = idx_all + sz(gi) * sz(nhb1);
      for (int cc = 0; cc < ncc; ++cc) {
        const double gm = gam[sz(gi) * sz(ncc) + sz(cc)];
        if (gm == 0.0) continue;
        const double* __restrict R = Rj + sz(j * ncc + cc) * sz(nh0);
        for (int h = 0; h < nhb1; ++h) V[h] += gm * R[idx[h]];
      }
    }
    const double* __restrict dea = cb.DEA + sz(k) * sz(nhb1) * 3;
    double a0 = 0.0, a1 = 0.0, a2 = 0.0;
    for (int h = 0; h < nhb1; ++h) {
      a0 += dea[3 * sz(h)] * V[h];
      a1 += dea[3 * sz(h) + 1] * V[h];
      a2 += dea[3 * sz(h) + 2] * V[h];
    }
    gA[0] += a0;
    gA[1] += a1;
    gA[2] += a2;
    const double* __restrict de = cb.DE + sz(k) * sz(nhb);
    for (int x = 0; x < 3; ++x) {
      const int* __restrict s = sh + sz(x) * sz(nhb);
      double t = 0.0;
      for (int h = 0; h < nhb; ++h) t += de[h] * V[s[h]];
      gC[x] -= t;
    }
  }
  for (int x = 0; x < 3; ++x) {
    g[0][x] += gA[x];
    g[2][x] += gC[x];
    g[1][x] -= gA[x] + gC[x];
  }
}

// =================================================================================================
// density-contracted nuclear attraction gradient
// =================================================================================================
//   V_row = sum_k (2 pi / p_k) sum_h E[k][h][row] sum_C (-q_C) R_h(p_k, P_k - C)
//   dA:  E -> E^A (box(L+1));   dC_x: R_h -> -R_{h+e_x};   dB = -(dA + sum_C dC)   (A + B + all C = 0)
void nuclear_deriv_contracted(const ContractedBra& cb, std::span<const PointCharge> q, Workspace& ws,
                              double gAB[2][3], double* gq) {
  const ShellPairData& base = cb.pair->base;
  const int npp = base.nprim, Lb = base.L, L1 = Lb + 1, nhb = base.nherm, nh1 = md::nherm(L1);
  if (npp == 0 || q.empty()) return;
  Workspace::Scope scope(ws);
  double* R = ws.alloc(sz(nh1));
  double* S = ws.alloc(sz(nh1));
  double* Rsum = ws.alloc(sz(nh1));
  const int* __restrict sh = shift_plan(Lb).sh.data();
  double gA[3] = {0, 0, 0}, gCsum[3] = {0, 0, 0};
  double seeds[md::box_max_L + 1];
  for (int k = 0; k < npp; ++k) {
    const double p = base.p[k], pref = 2.0 * md::pi / p;
    for (int h = 0; h < nh1; ++h) Rsum[h] = 0.0;
    const double* __restrict de = cb.DE + sz(k) * sz(nhb);
    for (std::size_t c = 0; c < q.size(); ++c) {
      if (q[c].charge == 0.0) continue;
      const double PC[3] = {base.Px[k] - q[c].position[0], base.Py[k] - q[c].position[1], base.Pz[k] - q[c].position[2]};
      const double R2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
      md::hermite_seeds_scaled(L1, p, R2, 0.0, pref, seeds);
      md::hermite_r_box(L1, seeds, PC, R, S);
      const double mq = -q[c].charge;
      for (int h = 0; h < nh1; ++h) Rsum[h] += mq * R[h];
      // charge position: d/dC_x of (-q) pref sum_h DE[h] R_h = q pref sum_h DE[h] R_{h+e_x}
      for (int x = 0; x < 3; ++x) {
        const int* __restrict s = sh + sz(x) * sz(nhb);
        double t = 0.0;
        for (int h = 0; h < nhb; ++h) t += de[h] * R[s[h]];
        const double v = q[c].charge * t;
        gq[3 * c + sz(x)] += v;
        gCsum[x] += v;
      }
    }
    const double* __restrict dea = cb.DEA + sz(k) * sz(nh1) * 3;
    for (int h = 0; h < nh1; ++h) {
      gA[0] += dea[3 * sz(h)] * Rsum[h];
      gA[1] += dea[3 * sz(h) + 1] * Rsum[h];
      gA[2] += dea[3 * sz(h) + 2] * Rsum[h];
    }
  }
  for (int x = 0; x < 3; ++x) {
    gAB[0][x] += gA[x];
    gAB[1][x] -= gA[x] + gCsum[x];
  }
}

// =================================================================================================
// nuclear attraction first-derivative blocks, charges in groups (nuclear_deriv_atoms)
// =================================================================================================
//   W[g][k][h] = sum_{c in g} (-q_c) (2 pi / p_k) R_h(p_k, P_k - C_c),  h in box(L+1);  W[ngroup]: every charge
//   dA[x][r]   = sum_{k, h} W[ngroup][k][h] E^A[k][h][x nrows + r]          (derivative bra, one product)
//   dC_g[x][r] = -sum_{k, h} W[g][k][h + e_x] E[k][h][r]                    (Hermite shift: d/dC_x R = -R_{+e_x})
//   (g = ngroup with with_all: every charge; without it dA is skipped and so are the charges in no group). Every column of the products sums in the same order whatever the
//   other columns are, so a block does not depend on the grouping of the other charges.
void nuclear_deriv_groups(const DerivPair& ab, std::span<const PointCharge> q, const int* group, int ngroup,
                          bool with_all, Workspace& ws, double* dA, double* dC) {
  const ShellPairData& base = ab.base;
  const ShellPairData& d = ab.da;
  if (d.E == nullptr || base.E == nullptr)
    throw std::logic_error("bite::kernel::nuclear_deriv_groups: pair lacks the A derivative");
  const int nr = base.nrows, npp = base.nprim, ncol = ngroup + (with_all ? 1 : 0);
  std::fill(dA, dA + 3 * sz(nr), 0.0);
  std::fill(dC, dC + 3 * sz(ncol) * sz(nr), 0.0);
  if (npp == 0 || q.empty()) return;
  const int Lb = base.L, L1 = Lb + 1, nhb = base.nherm, nh1 = md::nherm(L1), nrp = base.nrows_pad, nvp = d.nrows_pad;
  if (d.nherm != nh1 || d.nprim != npp)
    throw std::logic_error("bite::kernel::nuclear_deriv_groups: inconsistent derivative view");
  Workspace::Scope scope(ws);
  const std::size_t wst = sz(npp) * sz(nh1);
  double* W = ws.alloc(sz(ngroup + 1) * wst);
  double* R = ws.alloc(r8(sz(nh1)));
  double* S = ws.alloc(r8(sz(nh1)));
  double* XA = ws.alloc(sz(nvp));
  double* XC = ws.alloc(3 * sz(ncol) * sz(nrp) + 1);
  std::fill(W, W + sz(ngroup + 1) * wst, 0.0);
  double* Wall = W + sz(ngroup) * wst;
  double seeds[md::box_max_L + 1];
  bool any = false;
  for (int k = 0; k < npp; ++k) {
    const double p = base.p[k], pref = 2.0 * md::pi / p;
    double* __restrict wa = Wall + sz(k) * sz(nh1);
    for (std::size_t c = 0; c < q.size(); ++c) {
      const int g = group[c];
      if (q[c].charge == 0.0 || (!with_all && g < 0)) continue;
      any = true;
      const double PC[3] = {base.Px[k] - q[c].position[0], base.Py[k] - q[c].position[1], base.Pz[k] - q[c].position[2]};
      const double R2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
      md::hermite_seeds_scaled(L1, p, R2, 0.0, pref, seeds);
      md::hermite_r_box(L1, seeds, PC, R, S);
      const double mq = -q[c].charge;
      if (with_all)
        for (int h = 0; h < nh1; ++h) wa[h] += mq * R[h];
      if (g >= 0) {
        double* __restrict wg = W + sz(g) * wst + sz(k) * sz(nh1);
        for (int h = 0; h < nh1; ++h) wg[h] += mq * R[h];
      }
    }
  }
  if (!any) return;
  if (with_all) {
    gemm_wt_e(1, npp * nh1, Wall, wst, d.E, nvp, XA);
    for (int e = 0; e < 3 * nr; ++e) dA[e] = XA[e];
  }
  if (ncol == 0) return;
  const int* sh = shift_plan(Lb).sh.data();
  for (int x = 0; x < 3; ++x)  // W rows 0..ngroup-1 are the groups, row ngroup every charge
    gemm_wt_e_sh(ncol, npp, nhb, nh1, sh + sz(x) * sz(nhb), W, wst, base.E, nrp, XC + sz(x) * sz(ncol) * sz(nrp));
  for (int g = 0; g < ncol; ++g)
    for (int x = 0; x < 3; ++x) {
      const double* __restrict xc = XC + (sz(x) * sz(ncol) + sz(g)) * sz(nrp);
      double* __restrict o = dC + (3 * sz(g) + sz(x)) * sz(nr);
      for (int r = 0; r < nr; ++r) o[r] = -xc[r];
    }
}

}  // namespace bite::kernel
