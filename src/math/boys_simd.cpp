// SIMD Boys function; see boys_simd.hpp for the contract and the algorithm.
#include "math/boys_simd.hpp"

#include "math/boys.hpp"
#include "math/simd.hpp"

namespace bite::math {

namespace {

using simd::vd;
using simd::vi;
using simd::vmask;
using simd::set1;

// The branch kernels are kept out of line: one copy each instead of one per call site (smaller
// code measured faster and more stable than forced inlining).
#if defined(__clang__) || defined(__GNUC__)
#define BITE_BOYS_NOINLINE __attribute__((noinline))
#else
#define BITE_BOYS_NOINLINE
#endif

constexpr int W = simd::width;
constexpr int kTerms = detail::boys_taylor_terms;  // 10
constexpr int kMaxCols = boys_max_m + kTerms;      // 50 table columns
constexpr double kPiOver4 = 0.78539816339744830962;
constexpr int kAnchorStep = 8;  // fast mode: Taylor at m = mmax and m = 0, 8, 16, ...
constexpr int kFastMinM = 6;    // below this mmax the fast mode uses Taylor at every order
constexpr int kGroup = 4;       // vectors processed together (independent chains interleaved;
                                // measured on Raptor Lake: 4 beats 2 and 1)

struct Tab {
  const double* d;
  int cols;  // row stride
};

// Cache-friendlier copy of the first kLowCols columns of the shared table (64-byte aligned rows
// of exactly two cache lines) used when mmax + 10 <= kLowCols: random T touch 2 instead of 2-3
// lines per row. Same values, so results are unchanged.
constexpr int kLowCols = 16;
constexpr int kMaxRows = 512;
struct LowTable {
  alignas(64) double v[kMaxRows][kLowCols];
  int rows = 0;
  LowTable() noexcept : v{} {
    const detail::BoysTableView tv = detail::boys_table_view();
    rows = tv.rows < kMaxRows ? tv.rows : kMaxRows;
    for (int i = 0; i < rows; ++i)
      for (int j = 0; j < kLowCols; ++j) v[i][j] = tv.data[static_cast<std::size_t>(i) * tv.cols + j];
  }
};
const LowTable& low_table() noexcept {
  static const LowTable t;  // thread-safe one-time initialisation
  return t;
}

// 1/(2m+1), m = 0..boys_max_m (correctly rounded).
struct InvOdd {
  double v[boys_max_m + 1];
  constexpr InvOdd() : v{} {
    for (int m = 0; m <= boys_max_m; ++m) v[m] = 1.0 / (2 * m + 1);
  }
};
constexpr InvOdd kInvOdd{};

// e^{-x} for 0 <= x <= 700 (error ~1 ulp); for larger x a stand-in, see below.
// x = k ln2 - s (Cody-Waite: ln2_hi has 21 trailing zero bits, k*ln2_hi is exact for k < 2^21),
// e^{-x} = 2^{-k} e^{s}, |s| <= ln2/2 + tiny, e^s by its degree-13 Taylor polynomial
// (truncation 0.347^14/14! < 5e-18 relative).
// x > 700 (only used by the large-T recursion, where e^{-x} < 1e-304 is far below half an ulp of
// (2m+1) F_m >= 1e-70): what still matters is whether e is nonzero, because a nonzero e decides
// the rounding of exact ties in fma(2m+1, F_m, -e) (returning 0 would make ~1/16 of the steps
// differ from the scalar boys()). So: DBL_MIN while std::exp(-x) > 0 (x <= 1075 ln2), else 0.
// This keeps every operand normal (subnormal arithmetic costs ~100-cycle microcode assists).
BITE_SIMD_INLINE vd exp_neg(vd x) noexcept {
  const vmask big = simd::gt(x, set1(700.0));
  const vmask zero = simd::gt(x, set1(745.13321910194110842));  // e^{-x} < 2^-1075 -> 0
  const vd xc = simd::min(x, set1(700.0));
  const double magic = 6755399441055744.0;  // 1.5*2^52: adding it rounds to an integer
  const vd t = xc * set1(1.4426950408889634074) + set1(magic);
  const vd kd = t - set1(magic);
  const vi k = simd::as_vi(t) - simd::as_vi(set1(magic));
  const vd s = kd * set1(6.93147180369123816490e-01) - xc + kd * set1(1.90821492927058770002e-10);
  vd p = set1(1.0 / 6227020800.0);  // 1/13!
  p = simd::fmadd(p, s, set1(1.0 / 479001600.0));
  p = simd::fmadd(p, s, set1(1.0 / 39916800.0));
  p = simd::fmadd(p, s, set1(1.0 / 3628800.0));
  p = simd::fmadd(p, s, set1(1.0 / 362880.0));
  p = simd::fmadd(p, s, set1(1.0 / 40320.0));
  p = simd::fmadd(p, s, set1(1.0 / 5040.0));
  p = simd::fmadd(p, s, set1(1.0 / 720.0));
  p = simd::fmadd(p, s, set1(1.0 / 120.0));
  p = simd::fmadd(p, s, set1(1.0 / 24.0));
  p = simd::fmadd(p, s, set1(1.0 / 6.0));
  p = simd::fmadd(p, s, set1(0.5));
  p = simd::fmadd(p, s, set1(1.0));
  p = simd::fmadd(p, s, set1(1.0));
  const vd r = p * simd::pow2i(simd::set1i(0) - k);
  return simd::select(zero, set1(0.0), simd::select(big, set1(2.2250738585072014e-308), r));
}

// Taylor coefficients p_k = (-d)^k / k! and the W table-row pointers for grid lanes T < T_sw.
struct GridPoint {
  vd p[kTerms];  // p[0] unused (= 1)
  const double* row[W];
#ifdef BITE_BOYS_GATHER  // measurement option: AVX2 gather instead of load + transpose
  vi off;
  const double* base;
#endif
};

// (Exactly the scalar operation sequence; an independent-powers variant with a shorter
// dependency chain measured no faster once several vectors are interleaved.)
BITE_SIMD_INLINE void grid_point(const Tab& tab, vd T, GridPoint& g) noexcept {
  const vd fi = simd::floor(T * set1(8.0) + set1(0.5));  // == (int)(T*8 + 0.5) of the scalar code
  const vd md = fi * set1(0.125) - T;                    // -d, exact
  g.p[1] = md;
  g.p[2] = g.p[1] * md * set1(0.5);
  g.p[3] = g.p[2] * md * set1(1.0 / 3.0);
  g.p[4] = g.p[3] * md * set1(0.25);
  g.p[5] = g.p[4] * md * set1(0.2);
  g.p[6] = g.p[5] * md * set1(1.0 / 6.0);
  g.p[7] = g.p[6] * md * set1(1.0 / 7.0);
  g.p[8] = g.p[7] * md * set1(0.125);
  g.p[9] = g.p[8] * md * set1(1.0 / 9.0);
  const vi off = simd::to_int(fi * set1(static_cast<double>(tab.cols)));
#ifdef BITE_BOYS_GATHER
  g.off = off;
  g.base = tab.d;
#endif
  for (int l = 0; l < W; ++l) g.row[l] = tab.d + simd::lane(off, l);
}

// col[j] (lane l) = row_l[j] for j = s, s+1 (s + 1 < cols): two 16-byte loads per lane pair
// + in-register transpose (measured faster than both the AVX2 gather and 4-column blocks).
BITE_SIMD_INLINE void load_cols(const GridPoint& g, int s, vd* col) noexcept {
#ifdef BITE_BOYS_GATHER
  for (int c = 0; c < 2; ++c) col[s + c] = simd::gather(g.base + s + c, g.off);
#else
  const double* ptr[W];
  for (int l = 0; l < W; ++l) ptr[l] = g.row[l] + s;
  simd::load2_transpose(ptr, col + s);
#endif
}

template <bool Fast>
BITE_SIMD_INLINE vd taylor(const GridPoint& g, const vd* c) noexcept {
  if constexpr (Fast) {  // two independent partial sums (shorter dependency chain)
    vd a = g.p[9] * c[9];
    a = simd::fmadd(g.p[8], c[8], a);
    a = simd::fmadd(g.p[7], c[7], a);
    a = simd::fmadd(g.p[6], c[6], a);
    a = simd::fmadd(g.p[5], c[5], a);
    vd b = g.p[4] * c[4];
    b = simd::fmadd(g.p[3], c[3], b);
    b = simd::fmadd(g.p[2], c[2], b);
    b = simd::fmadd(g.p[1], c[1], b);
    return c[0] + (a + b);
  } else {  // same operation order as the scalar boys_one (smallest terms first)
    vd a = g.p[9] * c[9];
    a = simd::fmadd(g.p[8], c[8], a);
    a = simd::fmadd(g.p[7], c[7], a);
    a = simd::fmadd(g.p[6], c[6], a);
    a = simd::fmadd(g.p[5], c[5], a);
    a = simd::fmadd(g.p[4], c[4], a);
    a = simd::fmadd(g.p[3], c[3], a);
    a = simd::fmadd(g.p[2], c[2], a);
    a = simd::fmadd(g.p[1], c[1], a);
    return c[0] + a;
  }
}

// Grid branch for NV vectors (every lane must satisfy T < T_sw(mmax)); vector j -> F + j*W.
// NV > 1 interleaves independent vectors (latency hiding, more table loads in flight).
// Taylor at every order in the scalar operation sequence (exact mode; fast mode for mmax < 6).
// Blend: keep the value already stored in the lanes where keep[j] is set.
template <int NV, bool Blend>
BITE_BOYS_NOINLINE void grid_taylor(const Tab& tab, int mmin, int mmax, const vd* T, double* F, std::size_t ldf,
                                      const vmask* keep) noexcept {
  auto put = [&](int m, int j, vd v) noexcept {
    double* p = F + static_cast<std::size_t>(m - mmin) * ldf + j * W;
    if constexpr (Blend) v = simd::select(keep[j], simd::load(p), v);
    simd::store(p, v);
  };
  GridPoint g[NV];
  for (int j = 0; j < NV; ++j) grid_point(tab, T[j], g[j]);
  vd col[NV][kMaxCols + 4];
  const int ncol = mmax + kTerms;
  for (int s = mmin & ~1; s < ncol; s += 2)
    for (int j = 0; j < NV; ++j) load_cols(g[j], s, col[j]);
  for (int m = mmin; m <= mmax; ++m)
    for (int j = 0; j < NV; ++j) put(m, j, taylor<false>(g[j], col[j] + m));
}

// Fast mode, mmax >= kFastMinM: Taylor at the anchors mmax and the multiples of kAnchorStep
// below it, downward recursion in between.
template <int NV, bool Blend>
BITE_BOYS_NOINLINE void grid_anchors(const Tab& tab, int mmin, int mmax, const vd* T, double* F, std::size_t ldf,
                                       const vmask* keep) noexcept {
  auto put = [&](int m, int j, vd v) noexcept {
    double* p = F + static_cast<std::size_t>(m - mmin) * ldf + j * W;
    if constexpr (Blend) v = simd::select(keep[j], simd::load(p), v);
    simd::store(p, v);
  };
  GridPoint g[NV];
  for (int j = 0; j < NV; ++j) grid_point(tab, T[j], g[j]);
  vd col[NV][kMaxCols + 4];
  vd e[NV], t2[NV], f[NV];
  for (int j = 0; j < NV; ++j) {
    e[j] = exp_neg(T[j]);
    t2[j] = T[j] + T[j];
  }
  int a = mmax;
  for (;;) {
    for (int j = 0; j < NV; ++j) {
      for (int s = a; s < a + kTerms; s += 2) load_cols(g[j], s, col[j]);
      f[j] = taylor<true>(g[j], col[j] + a);
      put(a, j, f[j]);
    }
    if (a <= mmin) break;
    const int lo = ((a - 1) / kAnchorStep) * kAnchorStep;  // next anchor below
    const int stop = lo >= mmin ? lo : mmin - 1;          // orders below mmin are not needed
    for (int m = a - 1; m > stop; --m) {
      const vd inv = set1(kInvOdd.v[m]);
      for (int j = 0; j < NV; ++j) {
        f[j] = simd::fmadd(t2[j], f[j], e[j]) * inv;
        put(m, j, f[j]);
      }
    }
    if (lo < mmin) break;
    a = lo;
  }
}

template <bool Fast, int NV, bool Blend = false>
BITE_SIMD_INLINE void grid_vec(const Tab& tab, int mmin, int mmax, const vd* T, double* F, std::size_t ldf,
                                 const vmask* keep = nullptr) noexcept {
  if (Fast && mmax >= kFastMinM)
    grid_anchors<NV, Blend>(tab, mmin, mmax, T, F, ldf, keep);
  else
    grid_taylor<NV, Blend>(tab, mmin, mmax, T, F, ldf, keep);
}

// Large-T branch (mirror of the scalar code) for NV vectors. Blend: keep the already stored
// value in the lanes where keep[j] is set. Fast: one division (1/T) instead of three (the
// divider is the bottleneck of this branch for small mmax); rhi is unchanged (0.5*(1/T) is
// exactly 0.5/T), F_0 and the tiny correction rlo may differ by an ulp.
template <bool Fast, bool Blend, int NV>
BITE_BOYS_NOINLINE void asym_vec(int mmin, int mmax, const vd* T, double* F, std::size_t ldf, const vmask* keep) noexcept {
  auto put = [&](int m, int j, vd v) noexcept {
    if (m < mmin) return;  // the upward recursion still runs through the orders below mmin
    double* p = F + static_cast<std::size_t>(m - mmin) * ldf + j * W;
    if constexpr (Blend) v = simd::select(keep[j], simd::load(p), v);
    simd::store(p, v);
  };
  vd f[NV], e[NV], rhi[NV], rlo[NV], inv[NV];
  for (int j = 0; j < NV; ++j) {
    if constexpr (Fast) {
      inv[j] = set1(1.0) / T[j];
      f[j] = simd::sqrt(set1(kPiOver4) * inv[j]);
    } else {
      f[j] = simd::sqrt(set1(kPiOver4) / T[j]);
    }
    put(0, j, f[j]);
  }
  if (mmax == 0) return;
  for (int j = 0; j < NV; ++j) {
    e[j] = exp_neg(T[j]);
    if constexpr (Fast) {
      rhi[j] = set1(0.5) * inv[j];
      rlo[j] = simd::fma_exact(set1(0.0) - rhi[j], T[j], set1(0.5)) * inv[j];
    } else {
      rhi[j] = set1(0.5) / T[j];
      rlo[j] = simd::fma_exact(set1(0.0) - rhi[j], T[j], set1(0.5)) / T[j];
    }
  }
  for (int m = 0; m < mmax; ++m) {
    const vd c = set1(2.0 * m + 1.0);
    for (int j = 0; j < NV; ++j) {
      const vd x = simd::fmadd(c, f[j], set1(0.0) - e[j]);
      f[j] = simd::fmadd(x, rhi[j], x * rlo[j]);
      put(m + 1, j, f[j]);
    }
  }
}

template <bool Fast, int NV>
BITE_SIMD_INLINE void boys_group(const Tab& tab, int mmin, int mmax, double tsw, const vd* T, double* F,
                                   std::size_t ldf) noexcept {
  vmask g[NV];
  bool all_grid = true, any_grid = false;
  for (int j = 0; j < NV; ++j) {
    // T < 0 (only from invalid input, e.g. a negative exponent in a hand-built ShellView) takes the large-T branch
    // (NaN) instead of the grid, whose row index would be negative
    g[j] = simd::lt(T[j], set1(tsw)) & simd::mask_not(simd::lt(T[j], set1(0.0)));
    all_grid = all_grid && simd::all(g[j]);
    any_grid = any_grid || simd::any(g[j]);
  }
  if (all_grid) {
    grid_vec<Fast, NV>(tab, mmin, mmax, T, F, ldf);
  } else if (!any_grid) {
    asym_vec<Fast, false, NV>(mmin, mmax, T, F, ldf, g);
  } else {
    // Large-T branch first (its long dependency chains then overlap with the independent grid
    // work), the grid results are blended in.
    vd Tg[NV], Ta[NV];
    vmask a[NV];
    for (int j = 0; j < NV; ++j) {
      Tg[j] = simd::select(g[j], T[j], set1(0.0));  // harmless stand-ins for the other branch
      Ta[j] = simd::select(g[j], set1(tsw), T[j]);
      a[j] = simd::mask_not(g[j]);
    }
    asym_vec<Fast, false, NV>(mmin, mmax, Ta, F, ldf, nullptr);
    grid_vec<Fast, NV, true>(tab, mmin, mmax, Tg, F, ldf, a);
  }
}

template <bool Fast, int Group = kGroup>
void run(int mmin, int mmax, const double* T, std::size_t n, double* F, std::size_t ldf) noexcept {
  const detail::BoysTableView tv = detail::boys_table_view();
  static_assert(kLowCols % 2 == 0, "pairs of columns");
  const bool low = mmax + kTerms <= kLowCols && tv.rows <= kMaxRows;
  const Tab tab = low ? Tab{&low_table().v[0][0], kLowCols} : Tab{tv.data, tv.cols};
  const double tsw = boys_switch_T(mmax);
  std::size_t i = 0;
  for (; i + Group * W <= n; i += Group * W) {
    vd t[Group];
    for (int j = 0; j < Group; ++j) t[j] = simd::load(T + i + j * W);
    boys_group<Fast, Group>(tab, mmin, mmax, tsw, t, F + i, ldf);
  }
  for (; i + W <= n; i += W) {
    const vd t = simd::load(T + i);
    boys_group<Fast, 1>(tab, mmin, mmax, tsw, &t, F + i, ldf);
  }
  if (i < n) {  // partial vector: padded with T = 0, only the valid lanes are copied out
    const std::size_t r = n - i;
    double tt[W] = {};
    for (std::size_t l = 0; l < r; ++l) tt[l] = T[i + l];
    double buf[(boys_max_m + 1) * W];
    const vd t = simd::load(tt);
    boys_group<Fast, 1>(tab, mmin, mmax, tsw, &t, buf, W);
    for (int m = 0; m <= mmax - mmin; ++m)
      for (std::size_t l = 0; l < r; ++l) F[static_cast<std::size_t>(m) * ldf + i + l] = buf[m * W + static_cast<int>(l)];
  }
}

}  // namespace

int boys_simd_width() noexcept { return W; }

void boys_batch_simd(int mmax, const double* T, std::size_t n, double* F) noexcept {
  boys_batch_simd(mmax, T, n, F, boys_simd_padded(n));
}
void boys_batch_simd(int mmax, const double* T, std::size_t n, double* F, std::size_t ldf) noexcept {
#if defined(__GNUC__) && !defined(__clang__) && BITE_SIMD_AVX2_GATHER
  // GCC's four-vector path costs more than a single vector for the short Taylor expansions.
  if (mmax <= 4) {
    run<true, 1>(0, mmax, T, n, F, ldf);
    return;
  }
#endif
  run<true>(0, mmax, T, n, F, ldf);
}
void boys_batch_simd_range(int mmin, int mmax, const double* T, std::size_t n, double* F, std::size_t ldf) noexcept {
#if defined(__GNUC__) && !defined(__clang__) && BITE_SIMD_AVX2_GATHER
  if (mmax <= 4) {
    run<true, 1>(mmin, mmax, T, n, F, ldf);
    return;
  }
#endif
  run<true>(mmin, mmax, T, n, F, ldf);
}
void boys_batch_simd_exact(int mmax, const double* T, std::size_t n, double* F, std::size_t ldf) noexcept {
  run<false>(0, mmax, T, n, F, ldf);
}

}  // namespace bite::math
