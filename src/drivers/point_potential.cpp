// Batched point potentials A[g][mu][nu] = (mu nu | w(|r - r_g|)) and their contraction with F
// (bite/point_potential.hpp: algorithm, screening bound, reproducibility).
//
// Structure: shell pairs (a >= b) surviving the point-independent bound are processed in chunks of bounded
// pair-data memory (chunk boundaries counted over all pairs); per chunk the pair data are built in parallel, then the
// tasks run in parallel in order of decreasing estimated cost (W52 Q24): a task is a point block, or with few blocks
// a segment (consecutive pair range) of a block, looping over its pairs in list order. A G row / A slice is touched
// only by the tasks of its point block; the segments' partial sums are added in segment order. The segment count
// depends on the block count only, the chunk and segment boundaries on the shell structure only: bit-identical for
// any thread count, and the same boundaries whatever the screening or the densities keep (#46).
// Per (pair, block): R tables of every primitive pair, scaled by 2 pi / p_k, in the box layout of the pair data,
// written by md::hermite_r_point_box (SIMD across the points), then one product per (pair, block) turns the
// Hermite-space potentials of all points into the contracted (spherical) AO blocks (dense: A[point][row], BLAS gemm;
// contracted: transposed At[row][point], by tgemm for small products and BLAS gemm otherwise, so that the products
// with F run along the points).
// Screening per (pair, block) first (issue #47, block_screen): skip the block, keep all its points, or test each point
// (flags, then the kept indices); a partly kept block is contracted on the gathered kept points. Both give exactly the
// per-point rule's (pair, point) set and the same operations per G element: bit-identical to the per-point code.
// Several densities (issue #46): the R tables and the gemm of a kept (pair, block) once, then the contraction per
// density on its own transposed F / G; screening with the factor maxima over the densities.
// PointPotentialPlan holds the pair data of EVERY shell pair (packed lower triangle) and the pair envelopes; a
// call with a plan forms the same surviving-pair list and the same chunk boundaries as a call without one and only
// takes the pair data from the plan instead of building them, so the arithmetic is the same: bit-identical.
// PointPotentialGrid (W52 Q42) holds, for a fixed point set, the transposed potentials At of selected (pair, block)s
// for every point of the block (grid_count: the screening of a call with the factor hint; grid_fill: the Hermite
// and tgemm calls of run()); a grid call is run() with the plan whose kept (pair, block)s take their At columns from
// the grid. Column j of hermite_r_point_box and of tgemm depends on point j only, so the gathered columns are the
// bits run() evaluates for the kept points: bit-identical.
// Portable builds (core/isa.hpp): the drivers (drv::pp, point_potential_impl.hpp) also have an AVX2 + FMA copy; the
// public functions, the plan's construction and the test hooks are baseline code and call into it.
#include "bite/point_potential.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

#include "core/result_buffer.hpp"
#include "drivers/contracted_detail.hpp"
#include "drivers/hessian_bounds.hpp"
#include "drivers/linalg.hpp"
#include "drivers/parallel.hpp"
#include "drivers/options_check.hpp"
#include "drivers/point_potential_impl.hpp"
#include "drivers/screening.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"
#include "md/hermite_box.hpp"
#include "md/hermite_point_batch.hpp"
#include "math/simd.hpp"

namespace bite {

/// Pair data of every shell pair (i >= j) at packed index i (i + 1) / 2 + j, built once (see file header).

// The AVX2 + FMA copy of this file (core/isa.hpp) compiles only the drivers (drv::pp, their helpers); the public
// functions, the plan's construction and the test hooks stay baseline code.
#if !defined(BITE_ISA_AVX2_TU)
const PointPotentialPlan::Impl& plan_impl(const PointPotentialPlan& p) {
  if (!p.impl_) throw std::invalid_argument("bite::PointPotentialPlan: empty (moved-from) plan");
  return *p.impl_;
}
#endif

namespace {

using drv::ThreadState;
using drv::ctr::Shells;
using kernel::Workspace;
using std::size_t;
using Plan = PointPotentialPlan::Impl;

constexpr size_t kBlock = drv::kPointPotentialBlock;  // points per task (128)
constexpr size_t kChunkDoubles = size_t{1} << 25;    // estimated pair-data doubles built at a time (256 MiB)
using drv::pp::g_chunk_doubles;  // test hook drv::set_point_potential_chunk_doubles (shared, point_potential_impl.hpp)
using drv::pp::g_block_tests;    // test hook drv::set_point_potential_block_tests
// test hook drv::point_potential_block_stats: (pair, block) outcomes skip / keep / per point, (pair, point)s computed
using drv::pp::g_block_stats;
constexpr size_t kPlanChunkDoubles = size_t{1} << 13;  // estimated pair-data doubles per arena of an unlimited plan
constexpr size_t kPlanChunks = 256;                   // or at most about this many arenas of a kind
constexpr size_t kPlanSlabDoubles = size_t{1} << 21;   // the arenas' first blocks are slices of blocks of this size
constexpr size_t kPlanGrowDoubles = 8;                 // such an arena grows by just the requests beyond it
constexpr double kPi = 3.14159265358979323846;
constexpr int kHessianShifts[][3] = {{2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2}};

inline size_t sz(int n) { return static_cast<size_t>(n); }
/// The value paths pass nprim * nherm of a pair to the BLAS (gemv rows, gemm k); the gradient paths check the same
/// product of their derivative pair data where they build it.
inline void check_blas_rows(const kernel::ShellPairData& d, const char* what) {
  la::blas_int(sz(d.nprim), sz(d.nherm), what);
}
inline size_t packed(size_t i, size_t j) { return i * (i + 1) / 2 + j; }

struct PairInfo {
  std::uint32_t i, j;
  drv::PairEnvelope env;
};

// At[r][j] = sum_k E[k][r] V[k][j] for r < nrows, j < ncol (ncol a multiple of 8): the transposed product of the
// value path (E: pair data, row stride lde; V: Hermite rows of the block, stride ldv). Every element is one chain of
// fused multiply-adds in the order k = 0, 1, ... from +0 (separate multiply and add without hardware FMA): the result
// does not depend on the thread count, the BLAS or its version. Register tiles of kTgemmRows rows by 8 columns.
// Used for small products, K = nprim nherm <= kTgemmMaxK and nrows K <= kTgemmMaxWork (every pair of def2-SVP for
// H to Ne: at most 15 x 60), where the BLAS call overhead (and, on CPUs with AVX-512, its frequency penalty with many
// threads) outweighs its kernel (DUSK decane COSX, 16 threads, energy: 0.79 of w8, 0.91 with tgemm for s-s pairs
// only; docs/optimization-backlog.md row 41, benchmarks.md 2026-12-25). Larger products stay with the BLAS (R29 D1):
// one chain's rounding grows with K (9 x the BLAS error at K = 11375), and the unpacked AVX2 kernel made calls with
// larger shells 1.5-5 x slower than the BLAS's packed (AVX-512) one.
constexpr int kTgemmCols = 8;
constexpr int kTgemmVecs = kTgemmCols / simd::width;
constexpr int kTgemmRows = simd::width >= 4 ? 6 : simd::width == 2 ? 3 : 1;  // 12 (24, 8) accumulators
constexpr int kTgemmMaxK = static_cast<int>(drv::kPointPotentialSmallK);
constexpr size_t kTgemmMaxWork = drv::kPointPotentialSmallWork;
template <int RB>
BITE_SIMD_INLINE void tgemm_tile(int K, const double* E, size_t lde, const double* V, size_t ldv, double* C,
                                 size_t ldc) noexcept {
  simd::vd c[RB][kTgemmVecs];
  BITE_UNROLL_FULL
  for (int a = 0; a < RB; ++a)
    BITE_UNROLL_FULL
    for (int t = 0; t < kTgemmVecs; ++t) c[a][t] = simd::set1(0.0);
  for (int k = 0; k < K; ++k, E += lde, V += ldv) {
    simd::vd v[kTgemmVecs];
    BITE_UNROLL_FULL
    for (int t = 0; t < kTgemmVecs; ++t) v[t] = simd::load(V + t * simd::width);
    BITE_UNROLL_FULL
    for (int a = 0; a < RB; ++a) {
      const simd::vd e = simd::set1(E[a]);
      BITE_UNROLL_FULL
      for (int t = 0; t < kTgemmVecs; ++t) c[a][t] = simd::fmadd(e, v[t], c[a][t]);
    }
  }
  BITE_UNROLL_FULL
  for (int a = 0; a < RB; ++a)
    BITE_UNROLL_FULL
    for (int t = 0; t < kTgemmVecs; ++t) simd::store(C + sz(a) * ldc + sz(t * simd::width), c[a][t]);
}
void tgemm(int nrows, size_t ncol, int K, const double* E, size_t lde, const double* V, size_t ldv, double* C,
           size_t ldc) noexcept {
  // Balanced row tiles: ceil(nrows / kTgemmRows) tiles of nrows / tiles or one more rows (25 rows: five of 5, not
  // four of 6 and one of 1: a one-row tile has two accumulators, each a 4-cycle FMA chain, and costs 1/6 of a full
  // tile for 1/25 of the work). Each element stays one chain k = 0, 1, ...: the tiling changes no bit.
  const int ntile = (nrows + kTgemmRows - 1) / kTgemmRows, rbase = nrows / ntile, rextra = nrows % ntile;
  for (size_t j = 0; j < ncol; j += kTgemmCols) {
    int r = 0;
    for (int t = 0; t < ntile; ++t) {
      const int rows = rbase + (t < rextra ? 1 : 0);
      const double* e = E + r;
      const double* v = V + j;
      double* c = C + sz(r) * ldc + j;
      switch (rows) {
        case 1: tgemm_tile<1>(K, e, lde, v, ldv, c, ldc); break;
        case 2: tgemm_tile<2>(K, e, lde, v, ldv, c, ldc); break;
        case 3: tgemm_tile<3>(K, e, lde, v, ldv, c, ldc); break;
        case 4: tgemm_tile<4>(K, e, lde, v, ldv, c, ldc); break;
        case 5: tgemm_tile<5>(K, e, lde, v, ldv, c, ldc); break;
        default: tgemm_tile<kTgemmRows>(K, e, lde, v, ldv, c, ldc); break;
      }
      r += rows;
    }
  }
}

// Schedule of the point-potential drivers (load balance; see run() and gradient_run()). A task is a point block and
// a range of pairs (a segment of the block's pair list); the tasks run in an order from estimated costs (values:
// decreasing cost; gradient: segment-major, see gradient_run()). The order never changes a bit.
struct PotTask {
  std::uint32_t block = 0, seg = 0;
  std::size_t q0 = 0, q1 = 0;  // pairs [q0, q1)
  double cost = 0.0;
};
// Contracted potentials with fewer blocks than this split each block into two pair segments (run()). The segment
// count depends on the block count only (until W52 q38 also on whether blocks x ndens x nbf x 128 doubles fit 64 MiB,
// so the number of densities could change every density's bits: XREV2 F2).
constexpr std::size_t kSegmentBlocks = 48;
// A second segment that finishes before the first segment of its block keeps its G rows in a buffer of its own until
// the first has added its rows (run(), SegmentSync); such buffers hold at most this many bytes at a time, beyond that
// the second segment waits for the first. Memory only: the sums and their order are the same either way.
constexpr std::size_t kSegmentHoldBytes = std::size_t{64} << 20;
// The gradient splits each block into ceil(kGradTasks / blocks) pair segments, at most kGradMaxSegments
// (gradient_run(); each segment boundary reassociates the sums of the basis gradient).
constexpr std::size_t kGradTasks = 96;
constexpr std::size_t kGradMaxSegments = 4;
// Static cost estimate of a primitive pair's Boys function and seeds per point, in units of one Hermite row entry
// (only the ordering of the tasks and the segment boundaries use it; ab.sh-tuned, any positive value is correct).
constexpr double kCostBoys = 24.0;

/// Segment boundaries of one pair chunk (the same for every point block). The chunk is the range [u0, u1) of ALL
/// shell pairs in natural order (packed index, i >= j); those that survive the point-independent screening are the
/// list positions [q0, q1), with packed indices upk(q) increasing in q. The cuts are taken in the running sum of the
/// static weight w(i, j) > 0 of EVERY pair of [u0, u1) (shell structure only), where it first reaches s / nseg of the
/// chunk's total; segment s is the list positions bound[s] .. bound[s + 1]. A pair the screening drops stays a
/// member without work, so neither the screening nor the densities (whose maxima decide which pairs survive) nor the
/// pair data move a boundary: the boundaries decide the rounding, and G_s of one density must not depend on the
/// others beyond the kept (pair, point) set (issue #46; until W52 q38 they were cuts in the surviving list: XREV2 F3).
template <class W, class U>
void segment_bounds(std::size_t nseg, std::size_t u0, std::size_t u1, W&& w, std::size_t q0, std::size_t q1, U&& upk,
                    std::vector<std::size_t>& bound) {
  bound.assign(nseg + 1, q0);
  bound[nseg] = q1;
  if (nseg == 1) return;
  std::vector<double> wt(u1 - u0);
  std::size_t i = static_cast<std::size_t>((std::sqrt(8.0 * static_cast<double>(u0) + 1.0) - 1.0) / 2.0);
  while (i > 0 && packed(i, 0) > u0) --i;
  while (packed(i + 1, 0) <= u0) ++i;
  std::size_t j = u0 - packed(i, 0);  // (i, j) of packed index u0
  double total = 0.0;
  for (std::size_t u = u0; u < u1; ++u) {
    wt[u - u0] = w(i, j);
    total += wt[u - u0];
    if (++j > i) {
      ++i;
      j = 0;
    }
  }
  std::size_t u = u0, q = q0;
  double acc = 0.0;
  for (std::size_t s = 1; s < nseg; ++s) {
    const double target = total * static_cast<double>(s) / static_cast<double>(nseg);
    while (u < u1 && acc < target) acc += wt[u++ - u0];
    while (q < q1 && upk(q) < u) ++q;
    bound[s] = q;
  }
}

/// The nseg tasks t[0..nseg) of block b: the pair ranges bound[s] .. bound[s + 1] (segment_bounds), cost = their sum
/// of w(q) >= 0 times the block's points. costs = false: no costs (all 0; nothing to order, e.g. one thread).
template <class W>
void segment_block(std::size_t b, std::size_t nseg, const std::vector<std::size_t>& bound, std::size_t npoints,
                   bool costs, W&& w, PotTask* t) {
  for (std::size_t s = 0; s < nseg; ++s) {
    t[s].block = static_cast<std::uint32_t>(b);
    t[s].seg = static_cast<std::uint32_t>(s);
    t[s].q0 = bound[s];
    t[s].q1 = bound[s + 1];
    double c = 0.0;
    if (costs)
      for (std::size_t k = t[s].q0; k < t[s].q1; ++k) c += w(k);
    t[s].cost = c * static_cast<double>(npoints);
  }
}

// run(), two segments: the tasks of a block's segments add their G rows to the output in segment order,
// out = (out + G_first) + G_second, whichever finishes first. The first segment adds under the lock; a second segment
// that finishes earlier leaves its rows in `held` (at most kSegmentHoldBytes over all blocks, else it waits on cv),
// which the first adds after its own. The task order puts every first segment before its second, so a waiting second
// segment waits for a task that is already running.
struct SegmentSync {
  std::mutex m;
  std::condition_variable cv;
  bool first_done = false;
  std::unique_ptr<double[]> held;
  std::size_t held_bytes = 0;
};

// Block tests of the value screening (issue #47). Per point block: a bounding sphere (centre c, radius R) and, per
// shell, the largest and the smallest per-point factor maximum over the block's points (fsh). For a pair with
// envelope (S, P, cap) and fmax / fmin the larger of its two shells' block maxima / minima:
//   Skip      if S fmax cap < tau  or  (S fmax)^2 < tau^2 dn^2   (dn > 0 a lower bound of every |P - r_g|),
//   Keep      if S fmin cap >= tau and (S fmin)^2 >= tau^2 df^2  (df an upper bound of every |P - r_g|),
//   PerPoint  otherwise (the per-point rule of run()).
// The per-point rule (S f_g cap < tau or (S f_g)^2 < tau^2 |P - r_g|^2) is monotone in the factor and the distance,
// so Skip / Keep imply the per-point rule's outcome at every point of the block: the kept (pair, point) set and hence
// the results are BIT-IDENTICAL to the per-point rule alone. dn and df are moved outwards by kBlockMargin (relative)
// and the distance clauses compared with that margin, far more than the rounding of either side (a few ulps of
// tau^2 r^2); the cap clause needs none (fl(S f) is monotone in f). A block with a NaN or infinite coordinate takes
// the per-point rule alone, so the bits match for every input. Below kBlockTestMinTau (tau^2 towards the
// subnormal range, where the per-point comparison loses its relative accuracy) only the per-point rule runs.
constexpr double kBlockMargin = 1e-12;
constexpr double kBlockTestMinTau = 1e-100;
// Fewer points (a call of a few points): the per-point rule alone, the sphere and block maxima would cost more
// than they save (ab.sh: 1-point calls 1.006 [1.000, 1.011] with them).
constexpr size_t kBlockTestMinPoints = 8;

struct BlockSphere {
  double c[3] = {0.0, 0.0, 0.0};
  double r = 0.0;       // every point is within r of c (inflated by kBlockMargin)
  bool finite = true;   // every coordinate finite; else no block tests (std::min / max skip a NaN: the sphere
                        // would miss that point, review R8)
};

/// Centre of the bounding box of the points (xyz per point) and the largest distance from it; finite = false if a
/// coordinate is NaN or infinite (then the sphere is meaningless).
BlockSphere bounding_sphere(const double* p, size_t np) {
  BlockSphere s;
  for (size_t k = 0; k < 3 * np; ++k)
    if (!std::isfinite(p[k])) {
      s.finite = false;
      return s;
    }
  double lo[3] = {p[0], p[1], p[2]}, hi[3] = {p[0], p[1], p[2]};
  for (size_t i = 1; i < np; ++i)
    for (int x = 0; x < 3; ++x) lo[x] = std::min(lo[x], p[3 * i + x]), hi[x] = std::max(hi[x], p[3 * i + x]);
  for (int x = 0; x < 3; ++x) s.c[x] = 0.5 * (lo[x] + hi[x]);
  double r2 = 0.0;
  for (size_t i = 0; i < np; ++i) {
    const double dx = p[3 * i] - s.c[0], dy = p[3 * i + 1] - s.c[1], dz = p[3 * i + 2] - s.c[2];
    r2 = std::max(r2, dx * dx + dy * dy + dz * dz);
  }
  s.r = std::sqrt(r2) * (1.0 + kBlockMargin);
  return s;
}

enum class BlockDecision { Skip, Keep, PerPoint };

inline BlockDecision block_screen(const drv::PairEnvelope& e, double cap, double tau, const BlockSphere& s,
                                  double fmax, double fmin) {
  const double sfmax = e.S * fmax;
  if (sfmax * cap < tau) return BlockDecision::Skip;
  const double dx = e.P[0] - s.c[0], dy = e.P[1] - s.c[1], dz = e.P[2] - s.c[2];
  const double dc = std::sqrt(dx * dx + dy * dy + dz * dz), tau2 = tau * tau;
  const double dn = dc * (1.0 - kBlockMargin) - s.r;
  if (dn > 0.0 && sfmax * sfmax < tau2 * (dn * dn) * (1.0 - kBlockMargin)) return BlockDecision::Skip;
  const double sfmin = e.S * fmin, df = dc * (1.0 + kBlockMargin) + s.r;
  if (sfmin * cap >= tau && sfmin * sfmin >= tau2 * (df * df) * (1.0 + kBlockMargin)) return BlockDecision::Keep;
  return BlockDecision::PerPoint;
}

enum class PointMode { Potential, Hessian, ContractedHessian };

constexpr unsigned kGradNeed = kernel::kPairNeedA | kernel::kPairNeedB | kernel::kPairNeedCombined;

// For Potential, F is an optional grid-by-AO matrix. For ContractedHessian, F is the AO density.
// plan (optional): pair data and envelopes prebuilt for basis == plan->basis.
// nd (contracted Potential only, issue #46): F and out hold nd grid-by-AO matrices one after another ([s][g][mu]).
// The pair integrals of a kept (pair, point) are evaluated once and applied to every density; the screening factors
// are the maxima over the densities (a (pair, point) is skipped only if the rule skips it for every density). Per
// density the operations on its G elements are those of the single-density code: nd = 1 is that code. The calls
// with one density use the instantiation multi = false (nd the constant 1: the density loops fold away; ab.sh: the
// loops alone made 1-point calls 1.05 times slower).
// grid (contracted Potential with plan == grid->plan and pts == grid's points, W52 Q42): a kept (pair, block) the
// grid holds takes its At columns from the grid instead of evaluating them; everything else (screening, schedule,
// contraction, sums) is unchanged. count (contracted Potential, one density): only the screening runs, and every
// (pair, block) with a kept point on the small-product path is recorded in *count; out is not touched.
template <PointMode mode = PointMode::Potential, bool multi = false>
void run(const Basis& basis, size_t npts, const double* pts, const double* F, double* out, const ExecOptions& opt,
         const Plan* plan = nullptr, size_t ndens = 1, const PointPotentialGrid::Impl* grid = nullptr,
         drv::pp::GridCount* count = nullptr) {
  drv::check_exec(opt, mode == PointMode::Potential ? (F ? "bite::contract_point_potential" : "bite::point_potential")
                                                 : (F ? "bite::contract_point_potential_hessian"
                                                      : "bite::point_potential_hessian"));
  std::optional<Shells> own_shells;
  const Shells& S = plan ? plan->S : own_shells.emplace(basis);
  const size_t n = S.nbf, ns = S.size();
  constexpr bool hessian = mode != PointMode::Potential;
  constexpr bool contracted_hessian = mode == PointMode::ContractedHessian;
  const bool dense = hessian || F == nullptr;
  constexpr size_t ncomp = hessian ? 6 : 1;
  const size_t ldo = contracted_hessian ? ncomp : (dense ? ncomp * n * n : n);
  static_assert(!multi || mode == PointMode::Potential);
  const size_t nd = multi && !dense ? ndens : 1;
  const size_t mstride = npts * ldo;  // between the densities' F and G matrices (contracted Potential)
  drv::ctr::require_ptr(pts, npts, "points");
  if (!count) drv::ctr::require_ptr(out, nd * npts * ldo, "output");
  if constexpr (contracted_hessian) drv::ctr::require_ptr(F, n * n, "density");
  if (!dense) drv::ctr::require_ptr(F, nd * npts * n, "F");
  double tau = hessian ? 0.0 : drv::ctr::screen_threshold(opt);
  const size_t nblk = (npts + kBlock - 1) / kBlock;
  if (npts == 0) return;
  if (n == 0) {
    if constexpr (contracted_hessian) std::fill_n(out, npts * ldo, 0.0);
    return;
  }
  // the point-potential Hessians are not covered by the estimate and ignore workspace_bytes_max
  const drv::WorkspaceBudget budget(hessian ? ExecOptions{} : opt, F ? "bite::contract_point_potential" : "bite::point_potential",
                                    [&] {
                                      WorkspaceArgs a;
                                      a.ndens = nd;
                                      return drv::thread_need(Workload::PointPotential, basis, opt, a);
                                    });

  // the paths of issue #47 (block tests, gathered contraction); off only through the test hook
  const bool i47 = g_block_tests.load(std::memory_order_relaxed);
  // Block tests (issue #47), per point block: its bounding sphere and, per shell, the largest and smallest fsh over
  // its points ([block][max, min][shell]; 1 without F), formed once per call in the first pass (the tasks and the
  // cost estimates of the schedule read them). See block_screen for the rule. Dropped again if a non-finite F turns
  // the screening off below.
  const bool want_block_tests = tau >= kBlockTestMinTau && i47;
  std::vector<std::uint8_t> btest(nblk, 0);  // 1: the block's tests apply (enough points, finite coordinates)
  std::vector<BlockSphere> bsph(want_block_tests ? nblk : 0);
  std::vector<double> bext(want_block_tests ? nblk * 2 * ns : 0);

  // zero the output, global max |F| over every density (max is order independent)
  std::vector<double> fblk(nblk, 0.0);
  std::vector<std::uint8_t> fbad(nblk, 0);  // a NaN or infinite F entry in the block (std::max would drop a NaN)
  drv::parallel_for(nblk, opt.nthreads, [&](size_t b, ThreadState&) {
    const size_t g0 = b * kBlock, g1 = std::min(npts, g0 + kBlock), nb = g1 - g0;
    if (!count)
      for (size_t s = 0; s < nd; ++s) std::fill(out + s * mstride + g0 * ldo, out + s * mstride + g1 * ldo, 0.0);
    double fm = 0.0;
    bool bad = false;  // local accumulators: a store through the uint8_t flag could alias F
    if (!dense)
      for (size_t s = 0; s < nd; ++s)
        for (size_t k = s * mstride + g0 * n; k < s * mstride + g1 * n; ++k) {
          const double a = std::fabs(F[k]);
          fm = std::max(fm, a);
          bad |= !(a <= std::numeric_limits<double>::max());
        }
    fblk[b] = fm;
    fbad[b] = bad;
    if (!want_block_tests || nb < kBlockTestMinPoints) return;
    const BlockSphere sphere = bounding_sphere(pts + 3 * g0, nb);
    if (!sphere.finite) return;  // a non-finite coordinate: the per-point rule alone for this block
    btest[b] = 1;
    bsph[b] = sphere;
    double* fext = bext.data() + b * 2 * ns;
    std::fill_n(fext, ns, dense ? 1.0 : 0.0);
    std::fill_n(fext + ns, ns, dense ? 1.0 : std::numeric_limits<double>::infinity());
    if (!dense)
      for (size_t i = 0; i < nb; ++i)
        for (size_t s = 0; s < ns; ++s) {
          double m = 0.0;  // fsh of the task: max |F_d[g][f]| over the shell's functions and the densities
          for (size_t d = 0; d < nd; ++d) {
            const double* f = F + d * mstride + (g0 + i) * n + S.v[s].offset;
            for (size_t x = 0; x < S.dim[s]; ++x) m = std::max(m, std::fabs(f[x]));
          }
          fext[s] = std::max(fext[s], m);
          fext[ns + s] = std::min(fext[ns + s], m);
        }
  });
  // A non-finite F entry must reach the output as in an unscreened call: every screening bound formed with std::max
  // / std::min ignores a NaN, so the whole call then runs unscreened (finite input: unchanged).
  if (tau > 0.0 && std::any_of(fbad.begin(), fbad.end(), [](std::uint8_t v) { return v != 0; })) tau = 0.0;
  const double fglob = dense ? 1.0 : *std::max_element(fblk.begin(), fblk.end());

  // Shell pairs in natural order, with the point-independent bound when screening is active.
  std::vector<drv::Envelope> env(tau > 0.0 && !plan ? ns : 0);
  for (size_t s = 0; s < env.size(); ++s) env[s] = drv::shell_envelope(S.v[s], S.ang);
  std::vector<PairInfo> pairs;
  const size_t chunk_cap = g_chunk_doubles.load(std::memory_order_relaxed);
  // Chunks: ranges [uchunk[c], uchunk[c + 1]) of ALL pairs (packed index) of about chunk_cap pair-data doubles, whose
  // surviving pairs are the list positions [chunk[c], chunk[c + 1]). Counted over every pair, screened or not: the
  // chunks group the G sums, so their boundaries must not depend on the densities (XREV2 F3; a chunk then holds fewer
  // surviving pairs than the cap allows). A chunk without surviving pairs is skipped.
  std::vector<size_t> chunk{0}, uchunk{0};
  size_t acc = 0;
  for (size_t i = 0; i < ns; ++i)
    for (size_t j = 0; j <= i; ++j) {
      const drv::PairEnvelope pe = tau <= 0.0 ? drv::PairEnvelope{}
                                   : plan     ? plan->env[packed(i, j)]
                                              : drv::pair_envelope(env[i], env[j]);
      if (!(tau > 0.0 && pe.S * 2.0 * std::sqrt(pe.p / kPi) * fglob < tau))
        pairs.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), pe});
      acc += sz(S.v[i].nprim * S.v[j].nprim * md::nherm(S.v[i].l + S.v[j].l)) * (S.dim[i] * S.dim[j] + 4);
      if (acc >= chunk_cap) {
        chunk.push_back(pairs.size());
        uchunk.push_back(packed(i, j) + 1);
        acc = 0;
      }
    }
  if (uchunk.back() != packed(ns, 0)) {
    chunk.push_back(pairs.size());
    uchunk.push_back(packed(ns, 0));
  }

  if (tau < kBlockTestMinTau) std::fill(btest.begin(), btest.end(), std::uint8_t{0});  // screening turned off

  // Schedule (load balance): tasks of point blocks, or with few blocks (block, pair segment), handed out in order of
  // decreasing estimated cost. The cost of a (pair, block) is a static estimate of the pair's work times the
  // fraction of points the block test leaves (all, none, or half for a per-point block). Contracted potentials with
  // 2 .. kSegmentBlocks - 1 blocks (too few tasks for a team; DUSK's COSX gradient calls have 24) split every block
  // into two segments, consecutive pair ranges of about equal estimated cost; the segment count depends on the
  // block count only, never on the thread count. With one segment (kSegmentBlocks blocks or more, e.g. DUSK's COSX
  // energy calls of 8192 points) every G element receives its pair terms in one chain as before: bit-identical to
  // the unscheduled code. With two, out = (out + G_first) + G_second per chunk (SegmentSync), which depends on the
  // segment boundary (segment_bounds: shell structure only), not on the thread count, the densities or on the order
  // the tasks ran in.
  const int nthreads = drv::resolve_threads(opt.nthreads);
  const size_t nseg = !dense && nblk >= 2 && nblk < kSegmentBlocks ? 2 : 1;
  const double omega = opt.omega;
  // static weight of a pair for the segment boundaries (shell structure only; the pw below with the pair data of the
  // surviving pairs orders the tasks)
  auto seg_weight = [&](size_t i, size_t j) {
    const double rows = static_cast<double>(S.dim[i] * S.dim[j]);
    return static_cast<double>(S.v[i].nprim * S.v[j].nprim) *
               (kCostBoys + static_cast<double>(md::nherm(S.v[i].l + S.v[j].l)) * (2.0 + rows)) +
           rows * (i == j ? 2.0 : 4.0);
  };
  std::vector<size_t> sbound;
  for (size_t c = 0; c + 1 < chunk.size(); ++c) {
    const size_t c0 = chunk[c], c1 = chunk[c + 1];
    if (c0 == c1) continue;
    // Without a plan the pair data are rebuilt per call and chunk (benzene / def2-SVP, 1 thread: about half of a
    // one-point call, 2 % at 512 points); PointPotentialPlan keeps them across calls.
    // A plan with a memory budget holds only a prefix of the pairs: the others are built here, as without a plan.
    std::vector<const kernel::ShellPairData*> pd(c1 - c0, nullptr);
    size_t nmiss = c1 - c0;
    if (plan) {
      nmiss = 0;
      for (size_t q = 0; q < c1 - c0; ++q)
        if (!(pd[q] = plan->pd_at(packed(pairs[c0 + q].i, pairs[c0 + q].j)))) ++nmiss;
    }
    std::vector<drv::PooledArena> arena(nmiss ? static_cast<size_t>(drv::resolve_threads(opt.nthreads)) : 0);
    std::vector<kernel::ShellPairData> own(nmiss ? c1 - c0 : 0);
    std::vector<std::vector<double>> density_h(contracted_hessian ? c1 - c0 : 0);
    if (nmiss || contracted_hessian) drv::parallel_for(c1 - c0, opt.nthreads, [&](size_t q, ThreadState& st) {
      const PairInfo& p = pairs[c0 + q];
      if (!pd[q]) {
        own[q] = kernel::make_shell_pair_data(S.v[p.i], S.v[p.j], S.ang, *arena[static_cast<size_t>(st.tid)]);
        check_blas_rows(own[q], "bite::point_potential: shell pair nprim * nherm");
        pd[q] = &own[q];
      }
      if constexpr (contracted_hessian) {
        const auto& d = *pd[q];
        if (d.nprim == 0) return;
        const size_t oa = S.v[p.i].offset, ob = S.v[p.j].offset, da = S.dim[p.i], db = S.dim[p.j];
        const bool diag = p.i == p.j;
        // ThreadState::fit_zero written out: clang -O2 leaves it a weak symbol of the AVX2 copy (tests/isa_dispatch_objs.sh)
        if (st.limit != 0 && st.tmp.capacity() < sz(d.nrows)) st.tmp.reserve(sz(d.nrows));
        st.tmp.assign(sz(d.nrows), 0.0);
        for (size_t x = 0; x < da; ++x)
          for (size_t y = 0; y < (diag ? x + 1 : db); ++y) {
            const size_t mu = oa + x, nu = ob + y;
            st.tmp[x * db + y] = mu == nu ? F[mu * n + nu] : F[mu * n + nu] + F[nu * n + mu];
          }
        if (std::none_of(st.tmp.begin(), st.tmp.end(), [](double v) { return v != 0.0; })) return;
        // Change basis on the density once per pair. Subsequent points contract only Hermite rows.
        auto& weights = density_h[q];
        weights.resize(sz(d.nprim) * sz(d.nherm));
        la::gemv(false, static_cast<int>(weights.size()), d.nrows, 1.0, d.E, d.nrows_pad, st.tmp.data(), 0.0,
                 weights.data(), 1);
      }
    });

    // tasks: block, pair range [q0, q1) of the chunk, segment index; estimated cost (only for the order)
    const size_t ntask = nblk * nseg;
    std::vector<PotTask> tasks(ntask);
    // costs only to order the tasks (several threads)
    const bool order_tasks = nthreads > 1 && nblk > 1 && (nseg > 1 || tau > 0.0);
    const bool estimate = order_tasks;
    segment_bounds(nseg, uchunk[c], uchunk[c + 1], seg_weight, c0, c1,
                   [&](size_t q) { return packed(pairs[q].i, pairs[q].j); }, sbound);
    std::vector<double> pw(estimate ? c1 - c0 : 0);  // static cost estimate per pair (per point)
    for (size_t q = 0; q < pw.size(); ++q) {
      const kernel::ShellPairData& d = *pd[q];
      const PairInfo& p = pairs[c0 + q];
      pw[q] = static_cast<double>(d.nprim) * (kCostBoys + static_cast<double>(d.nherm) * (2.0 + d.nrows)) +
              static_cast<double>(S.dim[p.i] * S.dim[p.j]) * (p.i == p.j ? 2.0 : 4.0);
    }
    drv::parallel_for(nblk, estimate ? opt.nthreads : 1, [&](size_t b, ThreadState&) {
      const size_t g0 = b * kBlock, nb = std::min(npts, g0 + kBlock) - g0;
      // fraction of the block's points a (pair, block) is expected to compute
      auto frac = [&](size_t q) {
        if (!btest[b]) return tau > 0.0 ? 0.5 : 1.0;
        const PairInfo& pi = pairs[q];
        const double* fext = bext.data() + b * 2 * ns;
        const BlockDecision bd = block_screen(pi.env, 2.0 * std::sqrt(pi.env.p / kPi), tau, bsph[b],
                                              std::max(fext[pi.i], fext[pi.j]),
                                              std::max(fext[ns + pi.i], fext[ns + pi.j]));
        return bd == BlockDecision::Skip ? 0.0 : bd == BlockDecision::Keep ? 1.0 : 0.5;
      };
      // boundaries sbound (block tests on or off: the same); the cost, which only orders the tasks, with the block
      // screening outcome, every fourth pair (times 4) of a block that is not split
      const size_t stride = nseg == 1 ? 4 : 1;
      segment_block(
          b, nseg, sbound, nb, order_tasks,
          [&](size_t q) { return (q - c0) % stride ? 0.0 : pw[q - c0] * frac(q) * static_cast<double>(stride); },
          tasks.data() + b * nseg);
    });
    std::vector<std::uint32_t> order(ntask);  // task k runs tasks[order[k]]: decreasing cost, ties in list order
    for (size_t k = 0; k < ntask; ++k) order[k] = static_cast<std::uint32_t>(k);
    if (order_tasks)
      std::stable_sort(order.begin(), order.end(),
                       [&](std::uint32_t a, std::uint32_t b) { return tasks[a].cost > tasks[b].cost; });
    // two segments: the first segment of every block runs before its second (SegmentSync: a second segment that
    // waits, waits for a task that is already running); a swap of the two positions keeps the order of the costs
    // apart from the pair (the order changes no bit)
    if (nseg == 2 && order_tasks) {
      std::vector<size_t> pos(ntask);
      for (size_t k = 0; k < ntask; ++k) pos[order[k]] = k;
      for (size_t b = 0; b < nblk; ++b)
        if (pos[2 * b + 1] < pos[2 * b]) std::swap(order[pos[2 * b]], order[pos[2 * b + 1]]);
    }
    std::unique_ptr<SegmentSync[]> ssync(nseg > 1 ? new SegmentSync[nblk] : nullptr);
    std::atomic<size_t> held_bytes{0};  // over all blocks' SegmentSync::held

    drv::parallel_tasks(ntask, opt.nthreads, [&](size_t k, ThreadState& st) {
      const PotTask& task = tasks[order[k]];
      const size_t b = task.block;
      // a first segment marks itself done when it ends, also by an exception (a waiting second segment goes on)
      struct FirstDone {
        SegmentSync* s;
        ~FirstDone() {
          if (!s) return;
          {
            std::lock_guard<std::mutex> lk(s->m);
            s->first_done = true;
          }
          s->cv.notify_all();
        }
      } first_done{nseg > 1 && task.seg == 0 ? &ssync[b] : nullptr};
      Workspace& ws = st.ws;
      Workspace::Scope scope(ws);
      const size_t g0 = b * kBlock, nb = std::min(npts, g0 + kBlock) - g0;
      double* fsh = nullptr;  // max |F_d[g][f]| over the shell's functions and the densities d ([shell][point])
      if (!dense && tau > 0.0) {
        fsh = ws.alloc(nb * ns);
        for (size_t i = 0; i < nb; ++i)
          for (size_t s = 0; s < ns; ++s) {
            double m = 0.0;
            for (size_t d = 0; d < nd; ++d) {
              const double* f = F + d * mstride + (g0 + i) * n + S.v[s].offset;
              for (size_t x = 0; x < S.dim[s]; ++x) m = std::max(m, std::fabs(f[x]));
            }
            fsh[s * nb + i] = m;
          }
      }
      // block tests (issue #47): the block's sphere and factor extremes, formed before the tasks
      const bool block_tests = btest[b] != 0;
      size_t stats[4] = {0, 0, 0, 0};
      const BlockSphere sphere = block_tests ? bsph[b] : BlockSphere{};
      const double* fext = block_tests ? bext.data() + b * 2 * ns : nullptr;
      // contraction layout: F and G of the block transposed to [function][point] so that the per-pair products run
      // along the points (unit stride); G is written back to [point][function] after the last pair. One such
      // matrix per density ([density][function][point]).
      double *Ft = nullptr, *Gt = nullptr;
      const size_t tstride = n * nb;
      if (!dense && !count) {
        Ft = ws.alloc(nd * tstride);
        Gt = ws.alloc_zero(nd * tstride);
        for (size_t d = 0; d < nd; ++d)
          for (size_t i = 0; i < nb; ++i)
            for (size_t f = 0; f < n; ++f) Ft[d * tstride + f * nb + i] = F[d * mstride + (g0 + i) * n + f];
      }
      // per-point rule: the block's coordinates by axis, factor 1 without F (S * 1.0, as before), keep flags
      double *bx = nullptr, *by = nullptr, *bz = nullptr, *ones = nullptr;
      std::uint8_t kept[kBlock];
      if (tau > 0.0) {
        bx = ws.alloc(4 * nb);
        by = bx + nb;
        bz = by + nb;
        ones = bz + nb;
        for (size_t i = 0; i < nb; ++i) {
          bx[i] = pts[3 * (g0 + i)];
          by[i] = pts[3 * (g0 + i) + 1];
          bz[i] = pts[3 * (g0 + i) + 2];
          ones[i] = 1.0;
        }
      }
      st.fit(st.ibuf, kBlock);
      std::uint32_t* idx = st.ibuf.data();
      // the grid's entries of this block from the task's first pair on (packed indices increase along the pairs)
      size_t gcur = 0, gend = 0;
      if (grid && task.q0 < task.q1) {
        const size_t* ep = grid->epair.data();
        gend = grid->bstart[b + 1];
        gcur = static_cast<size_t>(std::lower_bound(ep + grid->bstart[b], ep + gend,
                                                    packed(pairs[task.q0].i, pairs[task.q0].j)) - ep);
      }
      std::vector<size_t> counted;  // count: the packed indices recorded by this task
      for (size_t q = task.q0; q < task.q1; ++q) {
        const PairInfo& pi = pairs[q];
        const double cap = tau > 0.0 ? 2.0 * std::sqrt(pi.env.p / kPi) : 0.0;
        const kernel::ShellPairData& d = *pd[q - c0];
        if (d.nprim == 0) continue;
        if constexpr (contracted_hessian)
          if (density_h[q - c0].empty()) continue;
        size_t m = 0;
        const BlockDecision bd =
            block_tests ? block_screen(pi.env, cap, tau, sphere, std::max(fext[pi.i], fext[pi.j]),
                                       std::max(fext[ns + pi.i], fext[ns + pi.j]))
                        : BlockDecision::PerPoint;
        ++stats[static_cast<int>(bd)];
        if (bd == BlockDecision::Skip) continue;
        if (bd == BlockDecision::Keep) {
          for (size_t i = 0; i < nb; ++i) idx[i] = static_cast<std::uint32_t>(i);
          m = nb;
        } else if (tau > 0.0) {
          // pair_bound(...) * fmax < tau without the sqrt and the division (same rule, rearranged):
          // S fmax min(cap, 1/r) < tau  <=>  S fmax cap < tau  or  (S fmax)^2 < tau^2 r^2
          // As flags first (no branch per point, vectorises), then the indices of the kept points.
          const double *fa = fsh ? fsh + pi.i * nb : ones, *fb = fsh ? fsh + pi.j * nb : ones;
          const double Px = pi.env.P[0], Py = pi.env.P[1], Pz = pi.env.P[2], Se = pi.env.S;
          for (size_t i = 0; i < nb; ++i) {
            const double dx = Px - bx[i], dy = Py - by[i], dz = Pz - bz[i];
            const double sf = Se * std::max(fa[i], fb[i]);
            kept[i] = !((sf * cap < tau) | (sf * sf < tau * tau * (dx * dx + dy * dy + dz * dz)));
          }
          for (size_t i = 0; i < nb; ++i) {
            idx[m] = static_cast<std::uint32_t>(i);
            m += kept[i];
          }
        } else {
          for (size_t i = 0; i < nb; ++i) idx[i] = static_cast<std::uint32_t>(i);
          m = nb;
        }
        if (m == 0) continue;
        stats[3] += m;

        Workspace::Scope s2(ws);
        const int L = d.L, nh = d.nherm, nk = d.nprim, nrows = d.nrows;
        const int order = L + (hessian ? 2 : 0), nh_full = md::nherm(order);
        const size_t ldh = sz(nk) * sz(nh), ldr = (m + 7) & ~size_t{7};
        if (count) {  // the grid caches the (pair, block)s of the small-product path (the column-wise tgemm)
          if (ldh <= sz(kTgemmMaxK) && sz(nrows) * ldh <= kTgemmMaxWork) counted.push_back(packed(pi.i, pi.j));
          continue;
        }
        // the grid's At of this (pair, block), all its points (rows of ld = nb rounded up to 8), if it holds them
        const double* Ac = nullptr;
        if (grid) {
          const size_t pk = packed(pi.i, pi.j);
          while (gcur < gend && grid->epair[gcur] < pk) ++gcur;
          if (gcur < gend && grid->epair[gcur] == pk) Ac = grid->data.get() + grid->eoff[gcur];
        }
        // The Hermite rows (Vt, full) are ldv apart: ldr, but for a tgemm product one cache line more when ldr is a
        // multiple of 32 (256 B), else the K rows it reads (1 KiB apart at 128 points) share 4 L1 sets and
        // thrash at K > 32. Only the stride changes, never a result.
        const bool use_tgemm = !dense && ldh <= sz(kTgemmMaxK) && sz(nrows) * ldh <= kTgemmMaxWork;
        const size_t ldv = use_tgemm && (ldr & 31) == 0 ? ldr + 8 : ldr;
        double *Vt = nullptr, *full = nullptr;
        if (!Ac) {
          Vt = contracted_hessian ? nullptr : ws.alloc(ldh * ldv);
          full = hessian ? ws.alloc(sz(nk) * sz(nh_full) * ldv) : Vt;
          // Gather once for all primitives. Padding repeats the first point. Each primitive writes its
          // scaled Hermite rows straight into Vt in box order.
          // (a whole block of a multiple of 8 points with the per-point rule's coordinates by axis: those directly)
          const double *rx = bx, *ry = by, *rz = bz;
          double* scr = ws.alloc(md::hermite_r_point_box_scratch(order, m));
          if (!(bx && m == nb && ldr == nb)) {
            double* r3 = ws.alloc(3 * ldr);
            for (size_t j = 0; j < ldr; ++j) {
              const double* r = pts + 3 * (g0 + idx[j < m ? j : 0]);
              r3[j] = r[0];
              r3[ldr + j] = r[1];
              r3[2 * ldr + j] = r[2];
            }
            rx = r3, ry = r3 + ldr, rz = r3 + 2 * ldr;
          }
          for (int k = 0; k < nk; ++k) {
            const double P[3] = {d.Px[k], d.Py[k], d.Pz[k]};
            md::hermite_r_point_box(order, m, d.p[k], 2.0 * kPi / d.p[k], omega, P, rx, ry, rz,
                                    full + sz(k) * sz(nh_full) * ldv, ldv, scr);
          }
        }
        if constexpr (contracted_hessian) {
          double* G = ws.alloc_zero(ncomp * ldr);
          const auto& weights = density_h[q - c0];
          for (int k = 0; k < nk; ++k) {
            size_t h = 0;
            const double* R = full + sz(k) * sz(nh_full) * ldv;
            for (int t = 0; t <= L; ++t)
              for (int u = 0; u <= L - t; ++u)
                for (int v = 0; v <= L - t - u; ++v, ++h) {
                  const double w = weights[sz(k) * sz(nh) + h];
                  for (size_t component = 0; component < ncomp; ++component) {
                    const auto& shift = kHessianShifts[component];
                    const auto hp = sz(md::box_index(order, t + shift[0], u + shift[1], v + shift[2]));
                    double* dst = G + component * ldr;
                    const double* row = R + hp * ldv;
                    for (size_t j = 0; j < m; ++j) dst[j] += w * row[j];
                  }
                }
          }
          for (size_t j = 0; j < m; ++j)
            for (size_t component = 0; component < ncomp; ++component)
              out[(g0 + idx[j]) * ldo + component] += G[component * ldr + j];
          continue;
        }
        // A[point][row] = sum_{kh} Vt[kh][point] E[kh][row]: one product per (pair, block) instead of the loop nest
        // of kernel::hermite_apply (BLAS gemm, single-threaded inside the task; small contracted products: tgemm). Same
        // block shape for any thread count, so the result does not depend on it.
        const size_t oa = S.v[pi.i].offset, ob = S.v[pi.j].offset, da = S.dim[pi.i], db = S.dim[pi.j];
        const bool diag = pi.i == pi.j;
        if (dense) {
          double* A = ws.alloc(m * sz(nrows));
          for (size_t component = 0; component < ncomp; ++component) {
            if constexpr (hessian) {
              // Each point derivative shifts the Hermite index and contributes a minus sign.
              // The two signs cancel. E is independent of the point.
              const auto& shift = kHessianShifts[component];
              size_t h = 0;
              for (int t = 0; t <= L; ++t)
                for (int u = 0; u <= L - t; ++u)
                  for (int v = 0; v <= L - t - u; ++v, ++h) {
                    const size_t hp = sz(md::box_index(order, t + shift[0], u + shift[1], v + shift[2]));
                    for (int k = 0; k < nk; ++k)
                      std::copy_n(full + (sz(k) * sz(nh_full) + hp) * ldv, m,
                                  Vt + (sz(k) * sz(nh) + h) * ldv);
                  }
            }
            la::gemm(true, false, static_cast<int>(m), nrows, static_cast<int>(ldh), 1.0, Vt, static_cast<int>(ldv), d.E,
                     d.nrows_pad, 0.0, A, nrows, 1);
            for (size_t j = 0; j < m; ++j) {
              const size_t g = g0 + idx[j];
              const double* a = A + j * sz(nrows);
              double* o = out + g * ldo + component * n * n;
              for (size_t x = 0; x < da; ++x)
                for (size_t y = 0; y < (diag ? x + 1 : db); ++y) {
                  const double v = a[x * db + y];
                  o[(oa + x) * n + ob + y] = v;
                  o[(ob + y) * n + oa + x] = v;
                }
            }
          }
        } else {
          // transposed product At[row][point] = sum_kh E[kh][row] Vt[kh][point]
          // (tgemm writes all ldr columns: the padding columns repeat the first point and are not read)
          // From the grid (W52 Q42): the kept points' columns of its At, which grid_fill evaluated by the same calls
          // for all points of the block. Every column of hermite_r_point_box and tgemm depends on its own point only
          // (SIMD lanes, one fused multiply-add chain per element), so they are the bits evaluated here.
          // Some points kept (issue #47): gather the kept points' F rows of both shells and each G row once,
          // accumulate along the compact points, scatter the G row back. Each G element receives the same products
          // in the same order as with fma_pts below: bit-identical, with (da + db) instead of da db indexed rows.
          const bool gathered = i47 && m < nb && da * db > da + db;
          // Some points kept, a small pair (not gathered): A spread over the whole block (zero columns at the points
          // not kept), then the contiguous products of all nb points. Bit-identical to the indexed products of the
          // kept points: a G element never holds -0 (it starts at +0, and a rounded sum is -0 only if both terms
          // are), so adding 0 * f = +-0 leaves it unchanged (F is finite whenever points are screened, see above).
          const bool spread = i47 && m < nb && !gathered;
          const double* A = nullptr;
          const double* Ap = nullptr;  // the A rows fma_pts reads, stride lda_p
          size_t lda_p = ldr;
          if (Ac) {
            const size_t ldc = (nb + 7) & ~size_t{7};
            if (m == nb) {  // ldr == ldc
              A = Ac;
            } else if (spread) {  // the kept columns of the grid's rows in place, zeros elsewhere
              double* As = ws.alloc(sz(nrows) * nb);
              for (int r = 0; r < nrows; ++r) {
                double* dst = As + sz(r) * nb;
                const double* src = Ac + sz(r) * ldc;
                std::fill_n(dst, nb, 0.0);
                for (size_t j = 0; j < m; ++j) dst[idx[j]] = src[idx[j]];
              }
              Ap = As;
              lda_p = nb;
            } else {
              double* Ag = ws.alloc(sz(nrows) * ldr);
              for (int r = 0; r < nrows; ++r) {
                const double* src = Ac + sz(r) * ldc;
                double* dst = Ag + sz(r) * ldr;
                for (size_t j = 0; j < m; ++j) dst[j] = src[idx[j]];
              }
              A = Ag;
            }
          } else {
            double* Aw = ws.alloc(sz(nrows) * ldr);
            if (use_tgemm)
              tgemm(nrows, ldr, static_cast<int>(ldh), d.E, sz(d.nrows_pad), Vt, ldv, Aw, ldr);
            else  // the BLAS (single-threaded in the task: its result does not depend on the thread count)
              la::gemm(true, false, nrows, static_cast<int>(m), static_cast<int>(ldh), 1.0, d.E, d.nrows_pad, Vt,
                       static_cast<int>(ldv), 0.0, Aw, static_cast<int>(ldr), 1);
            A = Aw;
          }
          if (!Ap) Ap = A;
          if (spread && A) {
            double* As = ws.alloc(sz(nrows) * nb);
            for (int r = 0; r < nrows; ++r) {
              double* dst = As + sz(r) * nb;
              const double* src = A + sz(r) * ldr;
              std::fill_n(dst, nb, 0.0);
              for (size_t j = 0; j < m; ++j) dst[idx[j]] = src[j];
            }
            Ap = As;
            lda_p = nb;
          }
          // gt[idx[j]] += a[j] * f[idx[j]]; all points kept (m == nb) or A spread: the identity, the loop vectorises
          auto fma_pts = [&](double* gt, const double* a, const double* f) {
            if (m == nb || spread)
              for (size_t j = 0; j < nb; ++j) gt[j] += a[j] * f[j];
            else
              for (size_t j = 0; j < m; ++j) gt[idx[j]] += a[j] * f[idx[j]];
          };
          double* fg = gathered ? ws.alloc((da + db) * m) : nullptr;  // [F rows of a (if not diag), of b][kept point]
          double* gg = gathered ? ws.alloc(m) : nullptr;
          // the same A for every density (issue #46); per density exactly the single-density operations
          auto contract = [&](const double* Fs, double* Gs) {
            if (gathered) {
              auto gather = [&](double* dst, const double* row) {
                for (size_t j = 0; j < m; ++j) dst[j] = row[idx[j]];
              };
              for (size_t y = 0; y < db; ++y) gather(fg + (da + y) * m, Fs + (ob + y) * nb);
              if (!diag)
                for (size_t x = 0; x < da; ++x) gather(fg + x * m, Fs + (oa + x) * nb);
              for (size_t x = 0; x < da; ++x) {
                double* gt = Gs + (oa + x) * nb;
                gather(gg, gt);
                for (size_t y = 0; y < db; ++y) {
                  const double *a = A + (x * db + y) * ldr, *f = fg + (da + y) * m;
                  for (size_t j = 0; j < m; ++j) gg[j] += a[j] * f[j];
                }
                for (size_t j = 0; j < m; ++j) gt[idx[j]] = gg[j];
              }
              if (!diag)
                for (size_t y = 0; y < db; ++y) {
                  double* gt = Gs + (ob + y) * nb;
                  gather(gg, gt);
                  for (size_t x = 0; x < da; ++x) {
                    const double *a = A + (x * db + y) * ldr, *f = fg + x * m;
                    for (size_t j = 0; j < m; ++j) gg[j] += a[j] * f[j];
                  }
                  for (size_t j = 0; j < m; ++j) gt[idx[j]] = gg[j];
                }
              return;
            }
            for (size_t x = 0; x < da; ++x)
              for (size_t y = 0; y < db; ++y) fma_pts(Gs + (oa + x) * nb, Ap + (x * db + y) * lda_p, Fs + (ob + y) * nb);
            if (!diag)
              for (size_t x = 0; x < da; ++x)
                for (size_t y = 0; y < db; ++y) fma_pts(Gs + (ob + y) * nb, Ap + (x * db + y) * lda_p, Fs + (oa + x) * nb);
          };
          if (nd == 1)
            contract(Ft, Gt);
          else
            for (size_t den = 0; den < nd; ++den) contract(Ft + den * tstride, Gt + den * tstride);
        }
      }
      if (count) {
        if (!counted.empty()) {
          std::lock_guard<std::mutex> lk(count->m[b]);
          count->blk[b].insert(count->blk[b].end(), counted.begin(), counted.end());
        }
        return;  // no output, no statistics
      }
      if (!dense) {
        // += (out was zeroed): with more than one pair chunk every chunk adds its pairs (an = kept only the last)
        auto add_rows = [&](const double* Gr) {
          for (size_t den = 0; den < nd; ++den)
            for (size_t i = 0; i < nb; ++i)
              for (size_t f = 0; f < n; ++f) out[den * mstride + (g0 + i) * n + f] += Gr[den * tstride + f * nb + i];
        };
        if (nseg == 1) {
          add_rows(Gt);
        } else {  // (out + G_first) + G_second, whichever task ends first (SegmentSync)
          SegmentSync& sy = ssync[b];
          std::unique_lock<std::mutex> lk(sy.m);
          if (task.seg == 0) {
            add_rows(Gt);
            if (sy.held) {
              add_rows(sy.held.get());
              sy.held.reset();
              held_bytes.fetch_sub(sy.held_bytes, std::memory_order_relaxed);
            }
            sy.first_done = true;
          } else if (sy.first_done) {
            add_rows(Gt);
          } else {
            const size_t bytes = nd * tstride * sizeof(double);
            if (held_bytes.fetch_add(bytes, std::memory_order_relaxed) + bytes <= kSegmentHoldBytes) {
              sy.held.reset(new double[nd * tstride]);
              std::copy_n(Gt, nd * tstride, sy.held.get());
              sy.held_bytes = bytes;
            } else {
              held_bytes.fetch_sub(bytes, std::memory_order_relaxed);
              sy.cv.wait(lk, [&] { return sy.first_done; });
              add_rows(Gt);
            }
          }
        }
      }
      for (int k = 0; k < 4; ++k) g_block_stats[k].fetch_add(stats[k], std::memory_order_relaxed);
    });
  }
}

// ---- contracted potentials of one density with ExecOptions::single_below > 0 ----------------------------------------
constexpr size_t kGroup = 8;  // points kept or dropped together (a divisor of kBlock)

// Vector of T for the products below: BITE's for double, 8 floats
template <class T>
struct Vec {
  using type = simd::vd;
  static constexpr int n = simd::width;
  static BITE_SIMD_INLINE type set1(double x) { return simd::set1(x); }
  static BITE_SIMD_INLINE type fma(type a, type b, type c) { return simd::fmadd(a, b, c); }
};
#if BITE_HERMITE_FLOAT
typedef float vf __attribute__((vector_size(32)));
template <>
struct Vec<float> {
  using type = vf;
  static constexpr int n = 8;
  static BITE_SIMD_INLINE type set1(float x) { return vf{} + x; }
  static BITE_SIMD_INLINE type fma(type a, type b, type c) {
#if BITE_SIMD_HW_FMA && BITE_SIMD_HAS_BUILTIN(__builtin_elementwise_fma)
    return __builtin_elementwise_fma(a, b, c);
#else
    return a * b + c;
#endif
  }
};
#endif
template <class T>
BITE_SIMD_INLINE typename Vec<T>::type vload(const T* p) {
  typename Vec<T>::type r;
  std::memcpy(&r, p, sizeof r);
  return r;
}
template <class T>
BITE_SIMD_INLINE void vstore(T* p, typename Vec<T>::type v) {
  std::memcpy(p, &v, sizeof v);
}

// A[row][point] = sum_k E[k][row] V[k][point] over a tile of NR rows and NG groups of points
template <int NR, int NG, class T>
inline void tile(size_t nk, const T* E, size_t ldE, const T* V, size_t ldv, T* A) {
  constexpr int W = Vec<T>::n, NV = NG * static_cast<int>(kGroup) / W;
  typename Vec<T>::type acc[NR][NV];
  BITE_UNROLL_FULL
  for (int r = 0; r < NR; ++r)
    BITE_UNROLL_FULL
    for (int v = 0; v < NV; ++v) acc[r][v] = Vec<T>::set1(0);
  for (size_t k = 0; k < nk; ++k, E += ldE, V += ldv)
    BITE_UNROLL_FULL
    for (int r = 0; r < NR; ++r) {
      const auto e = Vec<T>::set1(E[r]);
      BITE_UNROLL_FULL
      for (int v = 0; v < NV; ++v) acc[r][v] = Vec<T>::fma(e, vload(V + v * W), acc[r][v]);
    }
  for (int r = 0; r < NR; ++r)
    for (int v = 0; v < NV; ++v) vstore(A + static_cast<size_t>(r) * ldv + v * W, acc[r][v]);
}

// A = E^T V for the few rows of a shell pair, np a multiple of kGroup. A BLAS call per (pair, block) spent most of its
// time outside the arithmetic (8 GFlop/s per core for def2-SVP).
template <class T>
inline void et_v(size_t nrows, size_t np, size_t nk, const T* E, size_t ldE, const T* V, size_t ldv, T* A) {
  constexpr size_t G2 = 2 * kGroup;
  for (size_t r = 0; r < nrows;) {
    const size_t left = nrows - r, nr = left >= 4 ? 4 : left;
    auto go = [&]<int NR>() {
      size_t p = 0;
      if constexpr (NR == 1)
        for (; p + 2 * G2 <= np; p += 2 * G2) tile<NR, 4>(nk, E + r, ldE, V + p, ldv, A + r * ldv + p);
      if constexpr (sizeof(T) == 4)
        for (; p + G2 <= np; p += G2) tile<NR, 2>(nk, E + r, ldE, V + p, ldv, A + r * ldv + p);
      for (; p < np; p += kGroup) tile<NR, 1>(nk, E + r, ldE, V + p, ldv, A + r * ldv + p);
    };
    nr == 4 ? go.template operator()<4>() : nr == 3 ? go.template operator()<3>() : nr == 2 ? go.template operator()<2>() : go.template operator()<1>();
    r += nr;
  }
}

// G_x += sum_y A_xy F_y and, unless the pair is diagonal, G_y += sum_x A_xy F_x at the points of the groups kept
template <class T>
inline void digest(size_t da, size_t db, bool diag, const std::uint32_t* grp, size_t ng, const T* A, size_t lda,
                   const T* Fa, const T* Fb, T* Ga, T* Gb, size_t ld) {
  constexpr size_t W = Vec<T>::n;
  for (size_t g = 0; g < ng; ++g)
    for (size_t l = 0; l < kGroup; l += W) {
      const size_t o = grp[g] + l;
      const T* a = A + g * kGroup + l;
      for (size_t x = 0; x < da; ++x) {
        auto gx = vload(Ga + x * ld + o);
        const auto fx = vload(Fa + x * ld + o);
        for (size_t y = 0; y < db; ++y) {
          const auto v = vload(a + (x * db + y) * lda);
          gx = Vec<T>::fma(v, vload(Fb + y * ld + o), gx);
          if (!diag) vstore(Gb + y * ld + o, Vec<T>::fma(v, fx, vload(Gb + y * ld + o)));
        }
        vstore(Ga + x * ld + o, gx);
      }
    }
}

// Bound of the Hermite potentials (2 pi / p) R_tuv(p, r) of order n = t + u + v at distances >= d, n <= kPrimL:
//   (2 pi / p) min(near_n (2 p)^(n/2), sqrt(pi / p) / 2 far_n n! / d^(n+1)),
// near_n and far_n the suprema over r and the components, computed numerically and rounded up
constexpr int kPrimL = 8;
constexpr double kPrimFrac = 0.3;
constexpr double kNear[kPrimL + 1] = {1.0, 0.269, 0.334, 0.330, 0.601, 0.942, 2.144, 4.39, 11.7};
constexpr double kFar[kPrimL + 1] = {1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 1.25 * 5040.0, 1.7 * 40320.0};  // far_n n!
inline double prim_bound(int L, double p, double d, const double* w) {
  const double s2p = std::sqrt(2.0 * p), hf = 0.5 * std::sqrt(kPi / p), id = d > 0.0 ? 1.0 / d : std::numeric_limits<double>::infinity();
  double sum = 0.0, nf = 1.0, ff = hf * id;
  for (int n = 0; n <= L; ++n, nf *= s2p, ff *= id) sum += w[n] * std::min(kNear[n] * nf, kFar[n] * ff);
  return 2.0 * kPi / p * sum;
}

#if BITE_HERMITE_FLOAT
using Store = PointPotentialStore::Impl;
typedef std::int16_t vs8 __attribute__((vector_size(16)));
typedef std::int32_t vi8 __attribute__((vector_size(32)));
// 8 potentials as 16-bit integers; returns the scale
BITE_SIMD_INLINE float store_row(const float* a, std::int16_t* out) {
  const vi8 sign = vi8{} + std::numeric_limits<std::int32_t>::min();
  const vf v = vload(a);
  const vi8 vb = (vi8)v;  // the same bits; a call that returns a vector does not compile without AVX (System V ABI)
  const vf av = (vf)(vb & ~sign);
  float m = 0;
  for (int i = 0; i < 8; ++i) m = av[i] > m ? av[i] : m;
  const float f = m > 1e-30f ? 32767.0f / m : 0.0f;
  const vf half = (vf)((vb & sign) | (vi8)(vf{} + 0.5f));  // 0.5 with the sign of v
  const vs8 q = __builtin_convertvector(__builtin_convertvector(v * f + half, vi8), vs8);
  std::memcpy(out, &q, sizeof q);
  return m > 1e-30f ? m / 32767.0f : 0.0f;
}
// digest() of one stored pair at one group: F and G are [function][8 points]
template <bool diag>
BITE_SIMD_INLINE void digest_row(size_t da, size_t db, const std::int16_t* a, const float* sc, const vf* Fa, const vf* Fb, vf* Ga, vf* Gb) {
  for (size_t x = 0; x < da; ++x, a += 8 * db, sc += db) {
    vf gx = Ga[x];
    const vf fx = Fa[x];
    for (size_t y = 0; y < db; ++y) {
      vs8 q;
      std::memcpy(&q, a + 8 * y, sizeof q);
      const vf v = __builtin_convertvector(q, vf) * sc[y];
      gx = Vec<float>::fma(v, Fb[y], gx);
      if constexpr (!diag) Gb[y] = Vec<float>::fma(v, fx, Gb[y]);
    }
    Ga[x] = gx;
  }
}
#endif
// A pair with work in a block: its groups as bits, sp: in single precision
struct Kept {
  std::uint32_t q;
  std::uint16_t groups;
  bool sp;
};
static_assert(kBlock / kGroup == 16, "Kept::groups");
inline void prefetch(const void* p, size_t bytes) {
#if defined(__clang__) || defined(__GNUC__)
  for (size_t o = 0; o < bytes; o += 64) __builtin_prefetch(static_cast<const char*>(p) + o);
#else
  (void)p, (void)bytes;
#endif
}


// full_part / r + omega_part (erf | erfc)(omega r) / r = A / r + B erf(omega r) / r
struct Operator {
  double A, B, omega, top;  // top: |operator| <= top / r
  explicit Operator(const ExecOptions& o) : A(1.0), B(0.0), omega(std::fabs(o.omega)) {
    if (omega > 0.0) A = o.full_part + (o.omega < 0.0 ? o.omega_part : 0.0), B = o.omega < 0.0 ? -o.omega_part : o.omega_part;
    top = std::max({std::fabs(A), std::fabs(A + B), std::numeric_limits<double>::min()});
  }
  // erf(omega r) / r with a Gaussian of exponent p is 1 / r with one of p omega^2 / (p + omega^2)
  double exponent(double p) const { return p * (omega * omega / (p + omega * omega)); }
};

// G = contract_point_potential of one density, screening on: run() with
//   - points kept in groups of kGroup, so that the digestion runs over whole vectors,
//   - primitive pairs left out whose bound in the block is below kPrimFrac tau,
//   - the point-charge formula for the primitive pairs far from the whole block,
//   - single precision for the pairs whose bound in the block is below opt.single_below.
// The screening of (pair, block) and (pair, point) is that of run(), rounded towards keeping. Every block is one task
// summed in pair order: the result does not depend on the thread count.
// False, nothing done: a non-finite F or point or an F near the largest float.
bool run_mixed(const Basis& basis, size_t npts, const double* pts, const double* F, double* out, const ExecOptions& opt,
               const Plan* plan, double tau) {
  const Operator op(opt);
  tau /= op.top;
  const double single_below = opt.single_below / op.top;
  std::optional<Shells> own_shells;
  const Shells& S = plan ? plan->S : own_shells.emplace(basis);
  const size_t n = S.nbf, ns = S.size(), nblk = (npts + kBlock - 1) / kBlock;
  const double* const left = opt.pp_left;
  // F and out are larger than the caches (gigabytes for 200 atoms): as few passes over them as possible
  std::vector<double> fblk(nblk, 0.0), lblk(left ? nblk : 0, 0.0);
  drv::parallel_for(nblk, opt.nthreads, [&](size_t b, ThreadState&) {
    const size_t g0 = b * kBlock, g1 = std::min(npts, g0 + kBlock);
    double fm = 0.0;
    bool ok = true;
    for (size_t k = 3 * g0; k < 3 * g1; ++k) ok &= std::fabs(pts[k]) <= std::numeric_limits<double>::max();
    for (size_t k = g0 * n; k < g1 * n; ++k) ok &= std::fabs(F[k]) <= 1e37, fm = std::max(fm, std::fabs(F[k]));
    for (size_t k = g0 * n; left && k < g1 * n; ++k) ok &= std::fabs(left[k]) <= 1e37, lblk[b] = std::max(lblk[b], std::fabs(left[k]));
    fblk[b] = ok ? fm : std::numeric_limits<double>::infinity();
  });
  double fglob = *std::max_element(fblk.begin(), fblk.end());
  const double lglob = left ? *std::max_element(lblk.begin(), lblk.end()) : 1.0;
  if (std::isinf(fglob)) return false;
  const auto clear = [&] {
    drv::parallel_for(nblk, opt.nthreads, [&](size_t b, ThreadState&) { std::fill(out + b * kBlock * n, out + std::min(npts, (b + 1) * kBlock) * n, 0.0); });
  };
  bool stored = false;  // with a store all pairs in one chunk (their data are in the plan)
#if BITE_HERMITE_FLOAT
  // only when every pair is a candidate for the store (all in single precision) and no pair data are rebuilt per call
  Store* store = opt.pp_store && !left && plan && plan->pd.size() == plan->npairs && std::isinf(single_below) && !opt.pp_store->impl->off ? opt.pp_store->impl.get() : nullptr;
  if (store) {
    std::uint64_t key = 14695981039346656037u;
    const auto add = [&key](std::uint64_t v) { key = (key ^ v) * 1099511628211u, key ^= key >> 32; };
    const auto add3 = [&](const double* x) { for (int k = 0; k < 3; ++k) add(std::bit_cast<std::uint64_t>(x[k] + 0.0)); };  // -0 as 0
    add(npts), add(ns), add(std::bit_cast<std::uint64_t>(op.A)), add(std::bit_cast<std::uint64_t>(op.B)), add(std::bit_cast<std::uint64_t>(op.omega));
    for (size_t s = 0; s < ns; ++s) {
      const ShellView& v = S.v[s];
      add(S.dim[s]), add(sz(v.nprim)), add(sz(v.ncontr)), add3(v.center);
      for (size_t k = 0; k < sz(v.nprim); ++k) add(std::bit_cast<std::uint64_t>(v.exps[k]));
      for (size_t k = 0; k < sz(v.nprim * v.ncontr); ++k) add(std::bit_cast<std::uint64_t>(v.coefs[k]));
    }
    for (size_t p = 0; p < npts; ++p) add3(pts + 3 * p);
    if (store->blk.empty()) store->blk.resize(nblk), store->key = key;
    if (store->key != key) throw std::invalid_argument("bite::contract_point_potential: pp_store of other points, another basis or another operator");
  }
  const bool collect = store && store->collect;
  stored = store != nullptr;
  if (stored) clear();
  // which blocks store in this call: all in the first one, later those with an F or a threshold beyond what their pairs cover
  std::vector<std::uint8_t> fillb(nblk, 0);
  struct Unfinished {  // a call that throws while it stores leaves its blocks empty, not half written
    Store* store;
    const std::vector<std::uint8_t>& fillb;
    ~Unfinished() {
      for (size_t b = 0; store && b < fillb.size(); ++b)
        if (fillb[b]) store->blk[b].clear();
    }
  } unfinished{store, fillb};
  if (store) {
    drv::parallel_tasks(nblk, opt.nthreads, [&](size_t b, ThreadState&) {
      Store::Block& sb = store->blk[b];
      const size_t g0 = b * kBlock * n, g1 = std::min(npts, (b + 1) * kBlock) * n;
      std::vector<float> m(ns, 0.0f);
      for (size_t p = g0; p < g1; p += n)
        for (size_t s = 0; s < ns; ++s) {
          double x = 0;
          for (size_t f = 0; f < S.dim[s]; ++f) x = std::max(x, std::fabs(F[p + S.v[s].offset + f]));
          m[s] = std::max(m[s], static_cast<float>(x * (1 + 1e-6)));
        }
      if (sb.cap.empty()) sb.cap.assign(ns, 0.0f);
      if (collect || sb.e0.empty()) {
        for (size_t s = 0; s < ns; ++s) sb.cap[s] = std::max(sb.cap[s], m[s]);
        fillb[b] = !collect;
      } else {
        // a shell whose F was negligible may grow as long as it stays so against the block's largest
        const float big = *std::max_element(sb.cap.begin(), sb.cap.end());
        for (size_t s = 0; s < ns; ++s) fillb[b] |= m[s] > 5 * sb.cap[s] && m[s] > 1e-6f * big;  // a pair not stored is then below 5 tau
        fillb[b] |= tau < sb.tau;
        if (fillb[b])
          for (size_t s = 0; s < ns; ++s) sb.cap[s] = std::max(sb.cap[s], m[s]);
      }
      if (fillb[b]) {
        for (float& c : sb.cap) c *= 1.5f;
        sb.clear(), sb.tau = tau;
      }
    });
  }
  bool any_fill = false, any_use = false;
  for (size_t b = 0; b < nblk; ++b) any_fill |= fillb[b] != 0, any_use |= store && !collect && !fillb[b];
  if (any_use) {
    drv::parallel_tasks(nblk, opt.nthreads, [&](size_t b, ThreadState& st) {
      if (fillb[b]) return;
      Store::Block& sb = store->blk[b];
      if (sb.e0.empty() || sb.e0.back() == 0) return;
      const size_t g0 = b * kBlock, nb = std::min(npts, g0 + kBlock) - g0;
      Workspace::Scope scope(st.ws);
      vf* Fg = static_cast<vf*>(static_cast<void*>(st.ws.alloc(8 * n + 8)));  // F, then G of a group; aligned below
      Fg = reinterpret_cast<vf*>((reinterpret_cast<std::uintptr_t>(Fg) + 31) & ~std::uintptr_t{31});
      vf* Gg = Fg + n;
      float* fs = static_cast<float*>(static_cast<void*>(st.ws.alloc(ns / 2 + 1)));
      for (size_t g = 0; g + 1 < sb.e0.size(); ++g) {
        if (sb.e0[g] == sb.e0[g + 1]) continue;
        const size_t p0 = g0 + g * kGroup, m = std::min(kGroup, g0 + nb - p0);
        // in units of the largest |F| of the group (tiny values 0: no denormals)
        double fm = 0;
        for (size_t k = 0; k < m * n; ++k) fm = std::max(fm, std::fabs(F[p0 * n + k]));
        if (fm < std::numeric_limits<double>::min()) continue;  // 1 / fm overflows for subnormal values
        const double fi = 1 / fm;
        std::memset(static_cast<void*>(Fg), 0, 2 * n * sizeof(vf));
        float* ff = reinterpret_cast<float*>(Fg);
        for (size_t i = 0; i < m; ++i) {
          const double* f = F + (p0 + i) * n;
          for (size_t u = 0; u < n; ++u) {
            const float v = static_cast<float>(f[u] * fi);
            ff[8 * u + i] = std::fabs(v) < 1e-20f ? 0.0f : v;
          }
        }
        for (size_t s = 0; s < ns; ++s) {
          float x = 0;
          const float* f = ff + 8 * S.v[s].offset;
          for (size_t k = 0; k < 8 * S.dim[s]; ++k) x = std::max(x, std::fabs(f[k]));
          fs[s] = x;
        }
        const float t = static_cast<float>(tau * fi);
        const std::int16_t* a = sb.a.get() + 8 * size_t{sb.r0[g]};
        const float* sc = sb.scale.get() + sb.r0[g];
        for (size_t e = sb.e0[g]; e < sb.e0[g + 1]; ++e) {
          const Store::Entry& en = sb.e[e];
          if (en.bound * std::max(fs[en.i], fs[en.j]) >= t) {
            const size_t oa = S.v[en.i].offset, ob = S.v[en.j].offset;
            en.i == en.j ? digest_row<true>(S.dim[en.i], S.dim[en.j], a, sc, Fg + oa, Fg + ob, Gg + oa, Gg + ob)
                         : digest_row<false>(S.dim[en.i], S.dim[en.j], a, sc, Fg + oa, Fg + ob, Gg + oa, Gg + ob);
          }
          a += 8 * size_t{en.rows}, sc += en.rows;
        }
        const float* gg = reinterpret_cast<const float*>(Gg);
        for (size_t i = 0; i < m; ++i)
          for (size_t u = 0; u < n; ++u) out[(p0 + i) * n + u] += fm * gg[8 * u + i];
      }
    });
  }
  bool rest = !store || collect || any_fill;
  if (!rest)
    for (const Store::Block& sb : store->blk) rest |= !sb.all;
  if (!rest) return true;
  for (size_t b = 0; b < nblk; ++b)
    if (fillb[b]) fglob = std::max(fglob, static_cast<double>(*std::max_element(store->blk[b].cap.begin(), store->blk[b].cap.end())));
#endif

  // the shell pairs that matter anywhere, in natural order (listed by row in parallel), in chunks of bounded pair data
  std::vector<drv::Envelope> env(plan ? 0 : ns);
  for (size_t s = 0; s < env.size(); ++s) env[s] = drv::shell_envelope(S.v[s], S.ang);
  std::vector<std::vector<PairInfo>> rows(ns);  // the list of 200 atoms has 26 MB
  drv::parallel_for(ns, opt.nthreads, [&](size_t i, ThreadState&) {
    for (size_t j = 0; j <= i; ++j) {
      const drv::PairEnvelope pe = plan ? plan->env[packed(i, j)] : drv::pair_envelope(env[i], env[j]);
      if (pe.S * 2.0 * std::sqrt(pe.p / kPi) * fglob * lglob < tau) continue;
      rows[i].push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), pe});
    }
  });
  std::vector<size_t> row0(ns + 1, 0);
  for (size_t i = 0; i < ns; ++i) row0[i + 1] = row0[i] + rows[i].size();
  const auto pairs = std::make_unique_for_overwrite<PairInfo[]>(row0[ns]);
  drv::parallel_for(ns, opt.nthreads, [&](size_t i, ThreadState&) { std::copy(rows[i].begin(), rows[i].end(), &pairs[row0[i]]); });
  const size_t chunk_cap = g_chunk_doubles.load(std::memory_order_relaxed);
  std::vector<size_t> chunk{0};
  size_t acc = 0, at = 0;
  for (const auto& row : rows)
    for (const PairInfo& p : row) {
      ++at;
      acc += sz(S.v[p.i].nprim * S.v[p.j].nprim * md::nherm(S.v[p.i].l + S.v[p.j].l)) * (S.dim[p.i] * S.dim[p.j] + 4);
      if (acc >= chunk_cap && !stored) chunk.push_back(at), acc = 0;
    }
  if (chunk.back() != at) chunk.push_back(at);
  const bool once = chunk.size() == 2 && !stored;
  if (!once && !stored) clear();

  const double ptau = kPrimFrac * tau;
  for (size_t c = 0; c + 1 < chunk.size(); ++c) {
    const size_t c0 = chunk[c], np = chunk[c + 1] - c0;
    std::vector<const kernel::ShellPairData*> pd(np, nullptr);
    size_t nmiss = np;
    if (plan) {
      nmiss = 0;
      for (size_t q = 0; q < np; ++q)
        if (!(pd[q] = plan->pd_at(packed(pairs[c0 + q].i, pairs[c0 + q].j)))) ++nmiss;
    }
    std::vector<drv::PooledArena> arena(nmiss ? static_cast<size_t>(drv::resolve_threads(opt.nthreads)) : 0);
    std::vector<kernel::ShellPairData> own(nmiss ? np : 0);
    if (nmiss) drv::parallel_for(np, opt.nthreads, [&](size_t q, ThreadState& st) {
      if (pd[q]) return;
      const PairInfo& p = pairs[c0 + q];
      own[q] = kernel::make_shell_pair_data(S.v[p.i], S.v[p.j], S.ang, *arena[static_cast<size_t>(st.tid)]);
      pd[q] = &own[q];
    });

    // per primitive pair and Hermite order the largest sum of |E| of a row, for prim_bound.
    // kPrimFrac: C40H56O4 def2-TZVP, tau 1e-11: max |dK| 2.6e-9, where the screening of whole pairs leaves 4.5e-8, for
    // 7 % (full K) to 20 % (coarse grid) less time.
    std::vector<size_t> ew0(np + 1, 0);
    for (size_t q = 0; q < np; ++q) ew0[q + 1] = ew0[q] + (pd[q]->L <= kPrimL ? sz(pd[q]->nprim * (pd[q]->L + 1)) : 0);
    std::vector<double> ew(ew0.back(), 0.0);
    drv::parallel_for(np, opt.nthreads, [&](size_t q, ThreadState&) {
      const auto& d = *pd[q];
      if (ew0[q + 1] == ew0[q]) return;
      for (int k = 0; k < d.nprim; ++k)
        for (int r = 0; r < d.nrows; ++r) {
          double sum[kPrimL + 1] = {};
          int h = 0;
          for (int t = 0; t <= d.L; ++t)
            for (int u = 0; u <= d.L - t; ++u)
              for (int v = 0; v <= d.L - t - u; ++v, ++h)
                sum[t + u + v] += std::fabs(d.E[(sz(k) * sz(d.nherm) + sz(h)) * sz(d.nrows_pad) + sz(r)]);
          double* w = ew.data() + ew0[q] + sz(k * (d.L + 1));
          for (int m = 0; m <= d.L; ++m) w[m] = std::max(w[m], sum[m]);
        }
    });

    std::vector<std::vector<Kept>> kept_t(static_cast<size_t>(drv::resolve_threads(opt.nthreads)));
    // count: only what the block would store (Block::need)
    const auto block = [&](size_t b, ThreadState& st, [[maybe_unused]] bool count) {
#if BITE_HERMITE_FLOAT
      Store::Block* sb_ = store && !collect ? &store->blk[b] : nullptr;
      const bool fill = fillb[b] != 0;
      if ((sb_ && sb_->all && !fill) || (count && !fill)) return;
#endif
      Workspace& ws = st.ws;
      Workspace::Scope scope(ws);
      const size_t g0 = b * kBlock, nb = std::min(npts, g0 + kBlock) - g0;
      const size_t nbp = (nb + kGroup - 1) / kGroup * kGroup;  // the block in whole groups (padding: last point, F = 0)
      // F and G of the block transposed to [function][point]: the per-pair products run along the points
      double *Ft = ws.alloc_zero(n * nbp), *Gt = nullptr;  // Gt: once a pair needs double precision
      for (size_t i = 0; i < nb; ++i)
        for (size_t f = 0; f < n; ++f) Ft[f * nbp + i] = F[(g0 + i) * n + f];
      // screening: max |F| per shell and point, its maximum over the block, the points and a sphere around them
      double *fsh = ws.alloc_zero(ns * nbp), *fmx = ws.alloc_zero(ns), *px = ws.alloc(3 * nbp), ctr[3], rad = 0.0;
      double *lsh = left ? ws.alloc_zero(ns * nbp) : nullptr, *lmx = left ? ws.alloc_zero(ns) : nullptr;  // the same of pp_left
      for (size_t i = 0; left && i < nb; ++i)
        for (size_t s = 0; s < ns; ++s) {
          double& m = lsh[s * nbp + i];
          for (size_t x = 0; x < S.dim[s]; ++x) m = std::max(m, std::fabs(left[(g0 + i) * n + S.v[s].offset + x]));
          lmx[s] = std::max(lmx[s], m);
        }
      for (size_t s = 0; s < ns; ++s) {
        double* m = fsh + s * nbp;
        for (size_t x = 0; x < S.dim[s]; ++x) {
          const double* f = Ft + (S.v[s].offset + x) * nbp;
          for (size_t i = 0; i < nbp; ++i) m[i] = std::max(m[i], std::fabs(f[i]));
        }
        for (size_t i = 0; i < nbp; ++i) fmx[s] = std::max(fmx[s], m[i]);
      }
#if BITE_HERMITE_FLOAT
      // what is stored must be complete for every F up to cap
      if (fill)
        for (size_t s = 0; s < ns; ++s) fmx[s] = sb_->cap[s], std::fill_n(fsh + s * nbp, nbp, static_cast<double>(sb_->cap[s]));
#endif
      for (size_t k = 0; k < 3; ++k) {
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (size_t i = 0; i < nbp; ++i) {
          const double v = px[k * nbp + i] = pts[3 * (g0 + std::min(i, nb - 1)) + k];
          lo = std::min(lo, v), hi = std::max(hi, v);
        }
        ctr[k] = 0.5 * (lo + hi);
      }
      for (size_t i = 0; i < nbp; ++i) {
        const double x = px[i] - ctr[0], y = px[nbp + i] - ctr[1], z = px[2 * nbp + i] - ctr[2];
        rad = std::max(rad, std::sqrt(x * x + y * y + z * z));
      }
      rad *= 1.0 + 1e-12;
      auto floats = [&](size_t k) { return static_cast<float*>(static_cast<void*>(ws.alloc((k + 1) / 2))); };
      // fsh / fscale and the points from the centre of the sphere in single precision
      float *fsf = floats(ns * nbp), *pxf = floats(3 * nbp), *lsf = floats(ns * nbp);
      const double fscale = std::max(*std::max_element(fmx, fmx + ns), std::numeric_limits<double>::min());
      for (size_t i = 0; i < ns * nbp; ++i) fsf[i] = static_cast<float>(fsh[i] / fscale);
      const double lscale = left ? std::max(*std::max_element(lmx, lmx + ns), std::numeric_limits<double>::min()) : 1.0;
      // ones without pp_left: a condition in the loop below becomes masked loads from a null pointer at -O2, each a slow trap of the CPU
      std::fill_n(lsf, ns * nbp, 1.0f);
      for (size_t i = 0; left && i < ns * nbp; ++i) lsf[i] = static_cast<float>(lsh[i] / lscale);
      // the largest |F| a pair meets, with pp_left the largest |L| |F|
      const auto fmax = [&](const PairInfo& p) { return left ? std::max(fmx[p.i] * lmx[p.j], fmx[p.j] * lmx[p.i]) : std::max(fmx[p.i], fmx[p.j]); };
      for (size_t i = 0; i < 3 * nbp; ++i) pxf[i] = static_cast<float>(px[i] - ctr[i / nbp]);
#if BITE_HERMITE_FLOAT
      // F / fscale (tiny values 0: no denormals) and its G
      float *Ff = floats(n * nbp), *Gf = floats(n * nbp);
      for (size_t i = 0; i < n * nbp; ++i) {
        const double f = Ft[i] / fscale;
        Ff[i] = std::fabs(f) < 1e-20 ? 0.0f : static_cast<float>(f), Gf[i] = 0.0f;
      }
#endif
      // The pairs with work first, then the integrals with the data of the next pairs on their way: the pair data of a
      // large molecule (7 GB for 476 atoms) lie scattered in memory.
      std::vector<Kept>& kept = kept_t[static_cast<size_t>(st.tid)];
      kept.clear();
      for (size_t q = 0; q < np; ++q) {
        // the rule of run(): S fmax cap < tau or (S fmax)^2 < tau^2 r^2, first for the block (largest F, smallest
        // distance), then per point; a group stays when one of its points does
        const PairInfo& pi = pairs[c0 + q];
#if BITE_HERMITE_FLOAT
        if (sb_ && !fill && S.dim[pi.i] * S.dim[pi.j] <= sb_->rows_max && pd[q]->L <= kPrimL) continue;
#endif
        const double cap = 2.0 * std::sqrt(pi.env.p / kPi), sb = pi.env.S * fmax(pi);
        const double cx = pi.env.P[0] - ctr[0], cy = pi.env.P[1] - ctr[1], cz = pi.env.P[2] - ctr[2];
        const double dm = std::max(0.0, std::sqrt(cx * cx + cy * cy + cz * cz) * (1.0 - 1e-12) - rad);
        if (sb * cap < tau || sb < tau * dm) continue;
        // in single precision with F in units of fscale; the factor on S keeps what rounding could lose
        const float *fi = fsf + pi.i * nbp, *fj = fsf + pi.j * nbp, *li = lsf + pi.i * nbp, *lj = lsf + pi.j * nbp;
        const float s = static_cast<float>(pi.env.S / tau * fscale * lscale * (1.0 + 1e-5)), sc = static_cast<float>(cap);
        const float x = static_cast<float>(cx), y = static_cast<float>(cy), z = static_cast<float>(cz);
        unsigned bits = 0;
        for (size_t g = 0; g < nbp; g += kGroup) {
          int any = 0;
          for (size_t i = g; i < g + kGroup; ++i) {
            const float dx = x - pxf[i], dy = y - pxf[nbp + i], dz = z - pxf[2 * nbp + i];
            const float a = fi[i] * lj[i], b = fj[i] * li[i], sf = s * (a > b ? a : b);
            any |= static_cast<int>(sf * sc >= 1.0f) & static_cast<int>(sf * sf >= dx * dx + dy * dy + dz * dz);
          }
          bits |= static_cast<unsigned>(any) << (g / kGroup);
        }
        if (bits) kept.push_back({static_cast<std::uint32_t>(q), static_cast<std::uint16_t>(bits), sb * std::min(cap, 1.0 / dm) < single_below});
      }
#if BITE_HERMITE_FLOAT
      if (count) {
        sb_->need.assign(1, 0), sb_->other = false;
        for (const Kept& k : kept) {
          const PairInfo& pi = pairs[c0 + k.q];
          const size_t r = S.dim[pi.i] * S.dim[pi.j];
          if (!k.sp || pd[k.q]->L > kPrimL) {
            sb_->other = true;
            continue;
          }
          if (sb_->need.size() <= r) sb_->need.resize(r + 1, 0);
          sb_->need[r] += static_cast<size_t>(std::popcount(k.groups)) * (20 * r + sizeof(Store::Entry));
        }
        return;
      }
      // the layout of the store: where in the groups the pairs of up to rows_max rows go
      std::uint32_t epos[kBlock / kGroup], rpos[kBlock / kGroup];
      if (fill) {
        const size_t rmax = sb_->rows_max, ngr = nbp / kGroup;
        sb_->all = !sb_->other && rmax + 1 >= sb_->need.size();
        sb_->e0.assign(ngr + 1, 0), sb_->r0.assign(ngr + 1, 0);
        for (const Kept& k : kept) {
          const PairInfo& pi = pairs[c0 + k.q];
          const size_t r = S.dim[pi.i] * S.dim[pi.j];
          if (r > rmax || !k.sp || pd[k.q]->L > kPrimL) continue;
          for (unsigned m = k.groups; m; m &= m - 1) ++sb_->e0[size_t(std::countr_zero(m)) + 1], sb_->r0[size_t(std::countr_zero(m)) + 1] += static_cast<std::uint32_t>(r);
        }
        for (size_t g = 0; g < ngr; ++g) sb_->e0[g + 1] += sb_->e0[g], sb_->r0[g + 1] += sb_->r0[g], epos[g] = sb_->e0[g], rpos[g] = sb_->r0[g];
        sb_->e.reset(new Store::Entry[sb_->e0.back()]);
        sb_->a.reset(new std::int16_t[8 * size_t{sb_->r0.back()}]), sb_->scale.reset(new float[sb_->r0.back()]);
      }
#endif
      bool dbl = !BITE_HERMITE_FLOAT;
      for (const Kept& k : kept) dbl |= !k.sp || pd[k.q]->L > kPrimL;
      if (dbl) Gt = ws.alloc_zero(n * nbp);
      for (size_t e = 0; e < kept.size(); ++e) {
        if (e + 12 < kept.size()) prefetch(pd[kept[e + 12].q], sizeof(kernel::ShellPairData));
        if (e + 4 < kept.size()) {
          const kernel::ShellPairData& nx = *pd[kept[e + 4].q];
          const size_t bytes = sz(nx.nprim) * sizeof(double);
          prefetch(nx.E, bytes * sz(nx.nherm) * sz(nx.nrows_pad));
          prefetch(nx.p, bytes), prefetch(nx.Px, bytes), prefetch(nx.Py, bytes), prefetch(nx.Pz, bytes);
        }
        const size_t q = kept[e].q;
        const PairInfo& pi = pairs[c0 + q];
        const kernel::ShellPairData& d = *pd[q];
        if (d.nprim == 0) continue;
        std::uint32_t grp[kBlock / kGroup];  // first points of the groups kept
        size_t ng = 0;
        for (size_t g = 0; g < kBlock / kGroup; ++g)
          if (kept[e].groups >> g & 1) grp[ng++] = static_cast<std::uint32_t>(g * kGroup);

        Workspace::Scope s2(ws);
        const int L = d.L;
        const size_t nh = sz(d.nherm), nrows = sz(d.nrows), pad = sz(d.nrows_pad), m = ng * kGroup;
        // the primitive pairs that matter in this block, and their distance from it
        int* ks = static_cast<int*>(static_cast<void*>(ws.alloc(sz(d.nprim))));
        double* dist = ws.alloc(sz(d.nprim));
        const double fb = fmax(pi);
        size_t nk = 0;
        for (int k = 0; k < d.nprim; ++k) {
          const double cx = d.Px[k] - ctr[0], cy = d.Py[k] - ctr[1], cz = d.Pz[k] - ctr[2];
          dist[nk] = std::max(0.0, std::sqrt(cx * cx + cy * cy + cz * cz) * (1.0 - 1e-12) - rad);
          if (L > kPrimL || prim_bound(L, d.p[k], dist[nk], ew.data() + ew0[q] + sz(k * (L + 1))) * fb >= ptau) ks[nk++] = k;
        }
#if BITE_HERMITE_FLOAT
        const size_t srows = S.dim[pi.i] * S.dim[pi.j];
        const bool keep = fill && srows <= sb_->rows_max && kept[e].sp && L <= kPrimL;
        if (keep && nk == 0)
          for (size_t g = 0; g < ng; ++g) {
            const size_t h = grp[g] / kGroup;
            sb_->e[epos[h]++] = {pi.i, pi.j, 0.0f, static_cast<std::uint32_t>(srows)}, rpos[h] += static_cast<std::uint32_t>(srows);
          }
#endif
        if (nk == 0) continue;
        const size_t oa = S.v[pi.i].offset, ob = S.v[pi.j].offset, da = S.dim[pi.i], db = S.dim[pi.j];
#if BITE_HERMITE_FLOAT
        if (kept[e].sp && L <= kPrimL) {
          float *rf = floats(3 * m), *V = floats(nk * nh * m), *Ef = floats(nk * nh * nrows), *A = floats(nrows * m);
          for (size_t g = 0; g < ng; ++g)
            for (size_t x = 0; x < 3; ++x) std::copy_n(pxf + x * nbp + grp[g], kGroup, rf + x * m + g * kGroup);
          for (size_t j = 0; j < nk; ++j) {
            const int k = ks[j];
            const float C[3] = {static_cast<float>(d.Px[k] - ctr[0]), static_cast<float>(d.Py[k] - ctr[1]), static_cast<float>(d.Pz[k] - ctr[2])};
            const double p = d.p[k], pe = op.exponent(p), c = 2.0 * kPi / p, ce = op.B == 0.0 ? 0.0 : op.B * c * std::sqrt(pe / p);
            if (op.A == 0.0) md::hermite_r_point_box(L, m, pe, ce, C, rf, rf + m, rf + 2 * m, V + j * nh * m, m);
            else md::hermite_r_point_box(L, m, p, op.A * c, C, rf, rf + m, rf + 2 * m, V + j * nh * m, m, pe, ce);
            const double* Ek = d.E + sz(k) * nh * pad;
            for (size_t h = 0; h < nh; ++h)
              for (size_t r = 0; r < nrows; ++r) {
                const double v = Ek[h * pad + r];
                Ef[(j * nh + h) * nrows + r] = std::fabs(v) < 1e-25 ? 0.0f : static_cast<float>(v);
              }
          }
          et_v(nrows, m, nk * nh, Ef, nrows, V, m, A);
          if (keep) {
            const double cap = 2.0 * std::sqrt(pi.env.p / kPi);
            for (size_t g = 0; g < ng; ++g) {
              const size_t h = grp[g] / kGroup;
              double d2 = std::numeric_limits<double>::infinity();
              for (size_t i = 0; i < kGroup; ++i) {
                const double x = pi.env.P[0] - px[grp[g] + i], y = pi.env.P[1] - px[nbp + grp[g] + i], z = pi.env.P[2] - px[2 * nbp + grp[g] + i];
                d2 = std::min(d2, x * x + y * y + z * z);
              }
              sb_->e[epos[h]++] = {pi.i, pi.j, static_cast<float>(pi.env.S * std::min(cap, 1.0 / std::sqrt(d2)) * (1 + 1e-6)), static_cast<std::uint32_t>(srows)};
              for (size_t r = 0; r < nrows; ++r, ++rpos[h]) sb_->scale[rpos[h]] = store_row(A + r * m + g * kGroup, sb_->a.get() + 8 * size_t{rpos[h]});
            }
          }
          digest(da, db, pi.i == pi.j, grp, ng, A, m, Ff + oa * nbp, Ff + ob * nbp, Gf + oa * nbp, Gf + ob * nbp, nbp);
          continue;
        }
#endif
        double *r3 = ws.alloc(3 * m), *V = ws.alloc(nk * nh * m), *A = ws.alloc(nrows * m), *Ek = ws.alloc(nk * nh * pad), *V2 = op.B != 0.0 ? ws.alloc(nh * m) : nullptr;
        double* scr = ws.alloc(md::hermite_r_point_box_scratch(L, m));
        for (size_t g = 0; g < ng; ++g)
          for (size_t x = 0; x < 3; ++x) std::copy_n(px + x * nbp + grp[g], kGroup, r3 + x * m + g * kGroup);
        for (size_t j = 0; j < nk; ++j) {
          const int k = ks[j];
          const double P[3] = {d.Px[k], d.Py[k], d.Pz[k]};
          const auto term = [&](double p, double scale, double* out) {
            if (L <= kPrimL && p * dist[j] * dist[j] >= md::kHermiteFarT) md::hermite_r_point_box_far(L, m, p, scale, P, r3, r3 + m, r3 + 2 * m, out, m, scr);
            else md::hermite_r_point_box(L, m, p, scale, 0.0, P, r3, r3 + m, r3 + 2 * m, out, m, scr);
          };
          const double p = d.p[k], c = 2.0 * kPi / p;
          double* Vj = V + j * nh * m;
          term(p, op.A * c, Vj);
          if (op.B != 0.0) {
            const double pe = op.exponent(p);
            term(pe, op.B * c * std::sqrt(pe / p), V2);
            for (size_t x = 0; x < nh * m; ++x) Vj[x] += V2[x];
          }
          std::copy_n(d.E + sz(k) * nh * pad, nh * pad, Ek + j * nh * pad);
        }
        et_v(nrows, m, nk * nh, Ek, pad, V, m, A);
        digest(da, db, pi.i == pi.j, grp, ng, A, m, Ft + oa * nbp, Ft + ob * nbp, Gt + oa * nbp, Gt + ob * nbp, nbp);
      }
      for (size_t i = 0; i < nb; ++i)
        for (size_t f = 0; f < n; ++f) {
          double g = Gt ? Gt[f * nbp + i] : 0.0;
#if BITE_HERMITE_FLOAT
          g += fscale * Gf[f * nbp + i];
#endif
          double& o = out[(g0 + i) * n + f];
          o = once ? g : o + g;  // several chunks of pairs add up
        }
    };
#if BITE_HERMITE_FLOAT
    if (any_fill) {
      // the memory goes to the pairs with the fewest rows of all blocks (they cost the most per element), what is left for
      // the next size to the first blocks
      drv::parallel_tasks(nblk, opt.nthreads, [&](size_t b, ThreadState& st) { block(b, st, true); });
      std::vector<size_t> need;
      size_t held = 0, total = 0, have = 0, r = 0;
      for (size_t b = 0; b < nblk; ++b) {
        Store::Block& sb = store->blk[b];
        if (!fillb[b]) {
          held += sb.bytes();
          continue;
        }
        if (need.size() < sb.need.size()) need.resize(sb.need.size(), 0);
        for (size_t k = 0; k < sb.need.size(); ++k) need[k] += sb.need[k], total += sb.need[k];
      }
      const size_t room = store->max_bytes > held ? store->max_bytes - held : 0;
      while (r + 1 < need.size() && have + need[r + 1] <= room) have += need[++r];
      for (size_t b = 0; b < nblk; ++b) {
        Store::Block& sb = store->blk[b];
        if (!fillb[b]) continue;
        sb.rows_max = r;
        if (r + 1 < sb.need.size() && have + sb.need[r + 1] <= room) have += sb.need[r + 1], sb.rows_max = r + 1;
      }
      // with less than a quarter the time to store is not won back
      if (held == 0 && have < total / 4) store->off = true, store->blk.clear(), store->blk.resize(nblk), std::fill(fillb.begin(), fillb.end(), std::uint8_t{0});
    }
#endif
    drv::parallel_tasks(nblk, opt.nthreads, [&](size_t b, ThreadState& st) { block(b, st, false); });
  }
#if BITE_HERMITE_FLOAT
  unfinished.store = nullptr;
#endif
  return true;
}

// out = omega_part out + full_part (the same call with 1 / r) for the general path
template <class Call>
void add_full_part(size_t n, double* out, const ExecOptions& opt, Call&& call) {
  if (opt.omega == 0.0 || (opt.full_part == 0.0 && opt.omega_part == 1.0)) return;
  for (size_t i = 0; i < n; ++i) out[i] *= opt.omega_part;
  if (opt.full_part == 0.0) return;
  ExecOptions o = opt;
  o.omega = 0.0;
  std::vector<double> g(n);
  call(g.data(), o);
  for (size_t i = 0; i < n; ++i) out[i] += opt.full_part * g[i];
}

#if !defined(BITE_ISA_AVX2_TU)
size_t npoints(std::span<const double> points) {
  if (points.size() % 3 != 0) throw std::invalid_argument("bite::point_potential: points.size() must be a multiple of 3");
  return points.size() / 3;
}
#endif

}  // namespace

#if BITE_ISA_DISPATCH
namespace drv::pp::avx2 {  // the AVX2 + FMA copies (core/isa.hpp)
void potential(const Basis& basis, size_t npts, const double* points, const double* F, double* out,
               const ExecOptions& opt, const Plan* plan);
void potential_multi(const Basis& basis, size_t npts, const double* points, const double* F, double* out,
                     const ExecOptions& opt, const Plan* plan, size_t ndens);
void hessian(const Basis& basis, size_t npts, const double* points, double* out, const ExecOptions& opt);
void contracted_hessian(const Basis& basis, size_t npts, const double* points, const double* D, double* out,
                        const ExecOptions& opt);
void gradient(const Basis& basis, std::span<const double> points, std::span<const double> left,
              std::span<const double> right, std::span<double> basis_gradient, std::span<double> point_gradient,
              const ExecOptions& opt, const Plan* plan, size_t nd);
void potential_grid(const PointPotentialGrid::Impl& grid, const double* F, double* out, const ExecOptions& opt,
                    size_t ndens);
void grid_count(const PointPotentialGrid::Impl& grid, const double* F, const ExecOptions& opt, GridCount& gc);
void grid_fill(PointPotentialGrid::Impl& grid, const ExecOptions& opt);
}  // namespace drv::pp::avx2
#endif

namespace drv::pp {
BITE_ISA_BEGIN
void potential(const Basis& basis, size_t npts, const double* points, const double* F, double* out,
               const ExecOptions& opt, const Plan* plan) {
  BITE_ISA_TRY_AVX2(potential(basis, npts, points, F, out, opt, plan));
  if (F) drv::check_parts(opt, "bite::contract_point_potential");
  // a scratch cap (workspace_bytes_max), a non-finite F or one near the largest float: the general path
  if (F && opt.single_below > 0.0 && opt.workspace_bytes_max == 0) {
    drv::check_exec(opt, "bite::contract_point_potential");
    drv::ctr::require_ptr(points, npts, "points");
    drv::ctr::require_ptr(out, npts * basis.nbf(), "output");
    const double tau = drv::ctr::screen_threshold(opt);
    if (tau > 0.0 && run_mixed(basis, npts, points, F, out, opt, plan, tau)) return;
  }
  run(basis, npts, points, F, out, opt, plan);
  if (F) add_full_part(npts * basis.nbf(), out, opt, [&](double* g, const ExecOptions& o) { run(basis, npts, points, F, g, o, plan); });
}
void potential_multi(const Basis& basis, size_t npts, const double* points, const double* F, double* out,
                     const ExecOptions& opt, const Plan* plan, size_t ndens) {
  BITE_ISA_TRY_AVX2(potential_multi(basis, npts, points, F, out, opt, plan, ndens));
  drv::check_parts(opt, "bite::contract_point_potential");
  run<PointMode::Potential, true>(basis, npts, points, F, out, opt, plan, ndens);
  add_full_part(ndens * npts * basis.nbf(), out, opt, [&](double* g, const ExecOptions& o) { run<PointMode::Potential, true>(basis, npts, points, F, g, o, plan, ndens); });
}
void hessian(const Basis& basis, size_t npts, const double* points, double* out, const ExecOptions& opt) {
  BITE_ISA_TRY_AVX2(hessian(basis, npts, points, out, opt));
  run<PointMode::Hessian>(basis, npts, points, nullptr, out, opt);
}
void contracted_hessian(const Basis& basis, size_t npts, const double* points, const double* D, double* out,
                        const ExecOptions& opt) {
  BITE_ISA_TRY_AVX2(contracted_hessian(basis, npts, points, D, out, opt));
  run<PointMode::ContractedHessian>(basis, npts, points, D, out, opt);
}
// PointPotentialGrid (W52 Q42): the calls of the plan with the grid's entries; ndens = 1 takes the single-density
// instantiation (bit-identical to the multi-density one with one density, see the header)
void potential_grid(const PointPotentialGrid::Impl& grid, const double* F, double* out, const ExecOptions& opt,
                    size_t ndens) {
  BITE_ISA_TRY_AVX2(potential_grid(grid, F, out, opt, ndens));
  const Plan* plan = grid.plan;
  if (ndens == 1)
    run(plan->basis, grid.npts, grid.pts.data(), F, out, opt, plan, 1, &grid);
  else
    run<PointMode::Potential, true>(plan->basis, grid.npts, grid.pts.data(), F, out, opt, plan, ndens, &grid);
}
void grid_count(const PointPotentialGrid::Impl& grid, const double* F, const ExecOptions& opt, GridCount& gc) {
  BITE_ISA_TRY_AVX2(grid_count(grid, F, opt, gc));
  run(grid.plan->basis, grid.npts, grid.pts.data(), F, nullptr, opt, grid.plan, 1, nullptr, &gc);
}
// Every entry: At of all points of its block by the calls of run() for a (pair, block) whose points are all kept
// (hermite_r_point_box per primitive pair into Vt, then tgemm; coordinates by axis, padded with the block's first
// point to a multiple of 8 as run() pads with its first kept point). Blocks in parallel, entries of a block in order.
// The allocations are mirrored by point_potential_pair_need (workspace.cpp): keep both in step.
void grid_fill(PointPotentialGrid::Impl& grid, const ExecOptions& opt) {
  BITE_ISA_TRY_AVX2(grid_fill(grid, opt));
  const Plan& plan = *grid.plan;
  const Shells& S = plan.S;
  const size_t nblk = grid.nblocks(), npts = grid.npts;
  const double* pts = grid.pts.data();
  const drv::WorkspaceBudget budget(opt, "bite::PointPotentialGrid", [&] {
    return drv::thread_need(Workload::PointPotential, plan.basis, opt, WorkspaceArgs{});
  });
  drv::parallel_for(nblk, opt.nthreads, [&](size_t b, ThreadState& st) {
    const size_t e0 = grid.bstart[b], e1 = grid.bstart[b + 1];
    if (e0 == e1) return;
    Workspace& ws = st.ws;
    Workspace::Scope scope(ws);
    const size_t g0 = b * kBlock, nb = std::min(npts, g0 + kBlock) - g0, ldc = (nb + 7) & ~size_t{7};
    double* r3 = ws.alloc(3 * ldc);
    for (size_t j = 0; j < ldc; ++j) {
      const double* r = pts + 3 * (g0 + (j < nb ? j : 0));
      r3[j] = r[0];
      r3[ldc + j] = r[1];
      r3[2 * ldc + j] = r[2];
    }
    for (size_t e = e0; e < e1; ++e) {
      Workspace::Scope s2(ws);
      const size_t pk = grid.epair[e];
      size_t i = static_cast<size_t>((std::sqrt(8.0 * static_cast<double>(pk) + 1.0) - 1.0) / 2.0);
      while (i > 0 && packed(i, 0) > pk) --i;
      while (packed(i + 1, 0) <= pk) ++i;
      const size_t j = pk - packed(i, 0);
      kernel::ShellPairData own;
      const kernel::ShellPairData* dp = plan.pd_at(pk);
      if (!dp) {
        own = kernel::make_shell_pair_data(S.v[i], S.v[j], S.ang, ws);
        dp = &own;
      }
      const kernel::ShellPairData& d = *dp;
      const int nh = d.nherm, nk = d.nprim;
      const size_t ldh = sz(nk) * sz(nh);
      // the Hermite rows are ldv apart as in run(): off one L1 set when ldc is a multiple of 32 (W52 Q44)
      const size_t ldv = (ldc & 31) == 0 ? ldc + 8 : ldc;
      double* Vt = ws.alloc(ldh * ldv);
      double* scr = ws.alloc(md::hermite_r_point_box_scratch(d.L, nb));
      for (int k = 0; k < nk; ++k) {
        const double P[3] = {d.Px[k], d.Py[k], d.Pz[k]};
        md::hermite_r_point_box(d.L, nb, d.p[k], 2.0 * kPi / d.p[k], grid.omega, P, r3, r3 + ldc, r3 + 2 * ldc,
                                Vt + sz(k) * sz(nh) * ldv, ldv, scr);
      }
      tgemm(d.nrows, ldc, static_cast<int>(ldh), d.E, sz(d.nrows_pad), Vt, ldv, grid.data.get() + grid.eoff[e], ldc);
    }
  });
}
BITE_ISA_END
}  // namespace drv::pp

#if !defined(BITE_ISA_AVX2_TU)
void point_potential(const Basis& basis, std::size_t npts, const double* points, double* out, const ExecOptions& opt) {
  drv::pp::potential(basis, npts, points, nullptr, out, opt, nullptr);
}

void contract_point_potential(const Basis& basis, std::size_t npts, const double* points, const double* F, double* G,
                              const ExecOptions& opt) {
  if (F == nullptr && npts * basis.nbf() != 0) throw std::invalid_argument("bite: F pointer is null");
  if (npts * basis.nbf() == 0) return;
  drv::pp::potential(basis, npts, points, F, G, opt, nullptr);
}

void contract_point_potential(const Basis& basis, std::size_t npts, const double* points, std::size_t ndens,
                              const double* F, double* G, const ExecOptions& opt) {
  const size_t total = detail::result_size({ndens, npts, basis.nbf()});
  if (F == nullptr && total != 0) throw std::invalid_argument("bite: F pointer is null");
  if (total == 0) return;
  drv::pp::potential_multi(basis, npts, points, F, G, opt, nullptr, ndens);
}

std::vector<double> point_potential(const Basis& basis, std::span<const double> points, const ExecOptions& opt) {
  const size_t np = npoints(points);
  auto r = detail::result_buffer({np, basis.nbf(), basis.nbf()});
  point_potential(basis, np, points.data(), r.data(), opt);
  return r;
}

void point_potential_hessian(const Basis& basis, std::size_t npts, const double* points, double* out,
                             const ExecOptions& opt) {
  (void)detail::result_size({npts, 6, basis.nbf(), basis.nbf()});
  drv::pp::hessian(basis, npts, points, out, opt);
}

std::vector<double> point_potential_hessian(const Basis& basis, std::span<const double> points, const ExecOptions& opt) {
  const size_t np = npoints(points);
  auto r = detail::result_buffer({np, 6, basis.nbf(), basis.nbf()});
  point_potential_hessian(basis, np, points.data(), r.data(), opt);
  return r;
}

void contract_point_potential_hessian(const Basis& basis, std::size_t npts, const double* points, const double* D,
                                      double* out, const ExecOptions& opt) {
  (void)detail::result_size({npts, 6});
  (void)detail::result_size({basis.nbf(), basis.nbf()});
  drv::pp::contracted_hessian(basis, npts, points, D, out, opt);
}

std::vector<double> contract_point_potential_hessian(const Basis& basis, std::span<const double> points,
                                                     std::span<const double> D, const ExecOptions& opt) {
  const size_t np = npoints(points);
  if (D.size() != detail::result_size({basis.nbf(), basis.nbf()}))
    throw std::invalid_argument("bite::contract_point_potential_hessian: D.size() must be nbf * nbf");
  auto out = detail::result_buffer({np, 6});
  contract_point_potential_hessian(basis, np, points.data(), D.data(), out.data(), opt);
  return out;
}

std::vector<double> contract_point_potential(const Basis& basis, std::span<const double> points,
                                             std::span<const double> F, const ExecOptions& opt) {
  const size_t np = npoints(points);
  if (F.size() != detail::result_size({np, basis.nbf()}))
    throw std::invalid_argument("bite::contract_point_potential: F.size() must be npts * nbf");
  auto r = detail::result_buffer({np, basis.nbf()});
  contract_point_potential(basis, np, points.data(), F.data(), r.data(), opt);
  return r;
}
#endif  // !BITE_ISA_AVX2_TU

namespace {

using GradEnv = drv::hbound::PointGradEnvelope;

/// Derivative envelopes of every shell pair (packed index), see drivers/hessian_bounds.hpp point_grad_envelope.
std::vector<GradEnv> grad_envelopes(const Shells& S, int nthreads) {
  const size_t ns = S.size();
  std::vector<drv::Envelope> e(ns), ed(ns);
  drv::parallel_for(ns, nthreads, [&](size_t s, ThreadState& st) {
    e[s] = drv::shell_envelope(S.v[s], S.ang);
    ed[s] = drv::hbound::first_deriv_envelope(S.v[s], S.ang, st.ws);
  });
  std::vector<GradEnv> g(ns * (ns + 1) / 2);
  for (size_t i = 0; i < ns; ++i)
    for (size_t j = 0; j <= i; ++j) g[packed(i, j)] = drv::hbound::point_grad_envelope(e[i], ed[i], e[j], ed[j]);
  return g;
}

// Screening rule of the gradient (bite/point_potential.hpp): term k of the bound (A or B derivative) at distance
// dist from its centre is min(cap_k, S_k / dist); (pair, point) is skipped if lr * term_k < tau for both terms,
// lr = max(max|left_a| max|right_b|, max|left_b| max|right_a|). Without the sqrt and the division (same rule):
// lr min(cap, S/dist) < tau  <=>  lr cap < tau  or  (lr S)^2 < tau^2 dist^2.
inline bool grad_term_small(const drv::PairEnvelope& p, double cap, double lr, double tau, const double* r) {
  const double dx = p.P[0] - r[0], dy = p.P[1] - r[1], dz = p.P[2] - r[2];
  const double ls = lr * p.S;
  return lr * cap < tau || ls * ls < tau * tau * (dx * dx + dy * dy + dz * dz);
}

// Whole-block tests of the gradient: the bound term at the smallest / largest distance of the block's sphere (sp:
// centre xyz, radius) from the term's centre.
inline double grad_near(const drv::PairEnvelope& p, double cap, const double* sp) {
  const double dx = p.P[0] - sp[0], dy = p.P[1] - sp[1], dz = p.P[2] - sp[2];
  const double dist = std::sqrt(dx * dx + dy * dy + dz * dz) - sp[3];
  return dist > 0.0 && dist * cap > p.S ? p.S / dist : cap;
}
inline double grad_far(const drv::PairEnvelope& p, double cap, const double* sp) {
  const double dx = p.P[0] - sp[0], dy = p.P[1] - sp[1], dz = p.P[2] - sp[2];
  const double dist = std::sqrt(dx * dx + dy * dy + dz * dz) + sp[3];
  return dist * cap > p.S ? p.S / dist : cap;
}

// plan (optional, built with_gradient): derivative pair data and envelopes at the packed pair index.
// nd factor pairs (issue #46): left / right hold nd grid-by-AO matrices one after another, basis_gradient nd
// [atom][xyz] and point_gradient nd [point][xyz] blocks. The derivative integrals of a kept (pair, point) are
// evaluated once and contracted with every pair of factors; a (pair, point) is skipped only if the rule skips it for
// every factor pair (the largest lr of the densities). Per density the operations are those of nd = 1.
void gradient_run(const Basis& basis, std::span<const double> points, std::span<const double> left,
                  std::span<const double> right, std::span<double> basis_gradient, std::span<double> point_gradient,
                  const ExecOptions& opt, const Plan* plan, size_t nd = 1) {
  drv::check_exec(opt, "bite::contract_point_potential_gradient");
  std::optional<Shells> own_shells;
  const Shells& S = plan ? plan->S : own_shells.emplace(basis);
  if (nd == 0) {
    if (points.size() % 3 || !left.empty() || !right.empty() || !basis_gradient.empty() || !point_gradient.empty())
      throw std::invalid_argument("bite::contract_point_potential_gradient: ndens 0 needs empty factors and outputs");
    return;
  }
  const size_t n = S.nbf, np = points.size() / 3, nbg = basis_gradient.size() / nd, natom = nbg / 3;
  const size_t factor_size = detail::result_size({np, n}), npg = points.size();
  if (points.size() % 3 || basis_gradient.size() % nd || nbg % 3 ||
      point_gradient.size() != detail::result_size({nd, npg}) || left.size() != detail::result_size({nd, factor_size}) ||
      right.size() != nd * factor_size)
    throw std::invalid_argument("bite::contract_point_potential_gradient: wrong point, factor or output size");
  for (const ShellView& shell : S.v) {
    if (shell.atom < 0 || static_cast<size_t>(shell.atom) >= natom)
      throw std::invalid_argument("bite::contract_point_potential_gradient: shell atom outside the output range");
    if (shell.l > kernel::deriv_max_l)
      throw std::invalid_argument("bite::contract_point_potential_gradient: shell angular momentum exceeds derivative limit");
  }
  if (np == 0 || n == 0) {
    std::fill(basis_gradient.begin(), basis_gradient.end(), 0.0);
    std::fill(point_gradient.begin(), point_gradient.end(), 0.0);
    return;
  }
  // the cap is checked before the outputs are cleared: a refused call leaves them as they were
  const drv::WorkspaceBudget budget(opt, "bite::contract_point_potential_gradient", [&] {
    WorkspaceArgs a;
    a.gradient = true;
    a.ndens = nd;
    return drv::thread_need(Workload::PointPotential, basis, opt, a);
  });
  std::fill(basis_gradient.begin(), basis_gradient.end(), 0.0);
  std::fill(point_gradient.begin(), point_gradient.end(), 0.0);

  const size_t ns = S.size(), nblocks = 1 + (np - 1) / kBlock;
  // Screening data (tau > 0): per point block, density and shell max |left| and max |right| over the block's points
  // and the shell's functions ([block][density][left, right][shell]), their maxima over all points ([density][left,
  // right][shell]), the pair envelopes.
  // a NaN or infinite factor entry: std::max in the bounds below would drop a NaN, so the call runs unscreened and the
  // value reaches the output as in Screening::off (finite factors: unchanged)
  const auto all_finite = [](std::span<const double> v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::fabs(x) <= std::numeric_limits<double>::max(); });
  };
  const double tau = drv::ctr::screen_threshold(opt) > 0.0 && !(all_finite(left) && all_finite(right))
                         ? 0.0
                         : drv::ctr::screen_threshold(opt);
  const size_t lrs = 2 * ns;  // stride of the densities in these tables
  std::vector<double> bmax, gmax;
  std::vector<double> bsph;  // per block: centre of the bounding box of its points, radius of a sphere holding them
  std::vector<GradEnv> own_env;
  const GradEnv* genv = nullptr;
  if (tau > 0.0) {
    bmax.assign(nblocks * nd * lrs, 0.0);
    bsph.assign(4 * nblocks, 0.0);
    drv::parallel_for(nblocks, opt.nthreads, [&](size_t blk, ThreadState&) {
      const size_t g0 = blk * kBlock, mb = std::min(kBlock, np - g0);
      double* sp = bsph.data() + 4 * blk;
      for (size_t axis = 0; axis < 3; ++axis) {  // the first smallest / largest, as std::min_element / max_element
        double lo = points[3 * g0 + axis], hi = lo;
        for (size_t g = 1; g < mb; ++g) {
          const double v = points[3 * (g0 + g) + axis];
          if (v < lo) lo = v;
          if (hi < v) hi = v;
        }
        sp[axis] = 0.5 * (lo + hi);
      }
      for (size_t g = 0; g < mb; ++g) {
        const double* r = points.data() + 3 * (g0 + g);
        const double dx = r[0] - sp[0], dy = r[1] - sp[1], dz = r[2] - sp[2];
        sp[3] = std::max(sp[3], std::sqrt(dx * dx + dy * dy + dz * dz));
      }
      sp[3] *= 1.0 + 1e-12;  // the sphere holds every point despite the rounding of the distances
      for (size_t den = 0; den < nd; ++den) {
        double* lm = bmax.data() + (blk * nd + den) * lrs;
        double* rm = lm + ns;
        const double *L = left.data() + den * factor_size, *R = right.data() + den * factor_size;
        for (size_t g = g0; g < g0 + mb; ++g) {
          for (size_t s = 0; s < ns; ++s) {
            double ml = 0.0, mr = 0.0;
            for (size_t x = S.v[s].offset; x < S.v[s].offset + S.dim[s]; ++x) {
              ml = std::max(ml, std::fabs(L[g * n + x]));
              mr = std::max(mr, std::fabs(R[g * n + x]));
            }
            lm[s] = std::max(lm[s], ml);
            rm[s] = std::max(rm[s], mr);
          }
        }
      }
    });
    gmax.assign(nd * lrs, 0.0);
    for (size_t blk = 0; blk < nblocks; ++blk)
      for (size_t k = 0; k < nd * lrs; ++k) gmax[k] = std::max(gmax[k], bmax[blk * nd * lrs + k]);
    if (plan) {
      genv = plan->genv.data();
    } else {
      own_env = grad_envelopes(S, opt.nthreads);
      genv = own_env.data();
    }
  }
  // lr of the rule (grad_term_small) from a [left, right][shell] table with stride ns, largest over the densities
  // (nd such tables, stride lrs; the first one alone for nd = 1)
  auto pair_lr = [ns, nd, lrs](const double* lm, size_t i, size_t j) {
    double lr = std::max(lm[i] * lm[ns + j], lm[j] * lm[ns + i]);
    for (size_t den = 1; den < nd; ++den) {
      const double* t = lm + den * lrs;
      lr = std::max(lr, std::max(t[i] * t[ns + j], t[j] * t[ns + i]));
    }
    return lr;
  };

  std::vector<ShellPair> pairs;
  const size_t chunk_cap = g_chunk_doubles.load(std::memory_order_relaxed);
  // chunks: ranges [uchunks[c], uchunks[c + 1]) of ALL pairs (packed index), surviving pairs at the list positions
  // [chunks[c], chunks[c + 1]); counted over every pair, screened or not, as in run() (XREV2 F3)
  std::vector<size_t> chunks{0}, uchunks{0};
  size_t used = 0;
  for (size_t i = 0; i < ns; ++i)
    for (size_t j = 0; j <= i; ++j) {
      const auto a = S.v[i], b = S.v[j];
      // Approximate storage for the base pair and combined derivative view.
      const size_t cost = detail::result_size(
          {sz(a.nprim), sz(b.nprim), sz(md::nherm(a.l + b.l + 1)), 7, S.dim[i] * S.dim[j] + 8});
      if (used && cost > chunk_cap - used) {
        chunks.push_back(pairs.size());
        uchunks.push_back(packed(i, j));
        used = 0;
      }
      used += std::min(cost, chunk_cap);
      // point-independent bound: the largest factors of any point at distance 0
      if (tau > 0.0) {
        const GradEnv& e = genv[packed(i, j)];
        if (std::max(e.capa, e.capb) * pair_lr(gmax.data(), i, j) < tau) continue;
      }
      pairs.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
    }
  chunks.push_back(pairs.size());
  uchunks.push_back(packed(ns, 0));
  if (pairs.empty()) return;

  // Schedule (load balance, as in run()): tasks of a point block and a segment of the chunk's pairs. Every block has
  // ceil(kGradTasks / nblocks) segments, at most kGradMaxSegments (the block count alone decides, never the thread
  // count), consecutive pair ranges of about equal static weight (segment_bounds: shell structure only, over every
  // pair of the chunk, so neither the screening nor the densities move a boundary). A block's first segment adds to
  // the block's partial atom gradient and to point_gradient directly (one chain over the chunks, as before), a later
  // segment to partials of its own that are added after the chunk's tasks in segment order; the blocks' partials are
  // summed in block order at the end. The result therefore depends on the segment boundaries, not on the thread count
  // or on the order the tasks ran in.
  const size_t nseg = std::clamp<size_t>((kGradTasks + nblocks - 1) / nblocks, 1, kGradMaxSegments);
  const size_t ng = basis_gradient.size();             // nd * nbg
  const size_t lstride = ng + nd * 3 * kBlock;        // a later segment's partials: atoms, then [density][point][xyz]
  auto partial = detail::result_buffer({nblocks, ng});  // per block
  const bool order_tasks = drv::resolve_threads(opt.nthreads) > 1;
  // static weight of a pair for the segment boundaries (shell structure only; the derivative view has nherm(L + 1)
  // Hermite components and 6 x the function pairs as rows)
  auto seg_weight = [&](size_t i, size_t j) {
    const double rows = static_cast<double>(S.dim[i] * S.dim[j]);
    return static_cast<double>(S.v[i].nprim * S.v[j].nprim) *
               (kCostBoys + static_cast<double>(md::nherm(S.v[i].l + S.v[j].l + 1)) * (2.0 + 6.0 * rows)) +
           8.0 * rows;
  };
  std::vector<size_t> sbound;
  for (size_t chunk = 0; chunk + 1 < chunks.size(); ++chunk) {
    const size_t first = chunks[chunk], count = chunks[chunk + 1] - first;
    if (count == 0) continue;
    std::vector<const kernel::ShellPairData*> deriv(count, nullptr);  // null: not held by a budgeted plan
    size_t nmiss = count;
    if (plan) {
      nmiss = 0;
      for (size_t q = 0; q < count; ++q)
        if (!(deriv[q] = plan->deriv_at(packed(pairs[first + q].i, pairs[first + q].j)))) ++nmiss;
    }
    std::vector<drv::PooledArena> arena(nmiss ? static_cast<size_t>(drv::resolve_threads(opt.nthreads)) : 0);
    std::vector<kernel::ShellPairData> own(nmiss ? count : 0);
    if (nmiss) drv::parallel_for(count, opt.nthreads, [&](size_t q, ThreadState& st) {
      if (deriv[q]) return;
      const auto [i, j] = pairs[first + q];
      own[q] = kernel::make_deriv_pair(S.v[i], S.v[j], S.ang, kGradNeed, *arena[static_cast<size_t>(st.tid)]).dab;
      if (detail::result_size({sz(own[q].nprim), sz(own[q].nherm)}) > sz(std::numeric_limits<int>::max()))
        throw std::length_error("bite::contract_point_potential_gradient: shell pair exceeds BLAS integer range");
      deriv[q] = &own[q];
    });

    // segment boundaries (the same for every block); static cost estimate per pair and point for the task order:
    // R tables, gemm, contraction with every density
    segment_bounds(nseg, uchunks[chunk], uchunks[chunk + 1], seg_weight, 0, count,
                   [&](size_t q) { return packed(pairs[first + q].i, pairs[first + q].j); }, sbound);
    std::vector<double> pw(order_tasks ? count : 0);
    for (size_t q = 0; q < pw.size(); ++q) {
      const kernel::ShellPairData& d = *deriv[q];
      const auto [i, j] = pairs[first + q];
      const double boys_herm =
          static_cast<double>(d.nprim) * (kCostBoys + static_cast<double>(d.nherm) * (2.0 + d.nrows));
      pw[q] = boys_herm + 8.0 * static_cast<double>(S.dim[i] * S.dim[j] * nd);
    }
    const size_t ntask = nblocks * nseg;
    std::vector<PotTask> tasks(ntask);
    drv::parallel_for(nblocks, opt.nthreads, [&](size_t blk, ThreadState&) {
      const double* sp = tau > 0.0 ? bsph.data() + 4 * blk : nullptr;
      const double* blm = tau > 0.0 ? bmax.data() + blk * nd * lrs : nullptr;
      const size_t mb = std::min(kBlock, np - blk * kBlock);
      segment_block(blk, nseg, sbound, mb, order_tasks, [&](size_t q) {
        if (tau > 0.0) {  // the whole-block skip test of the task
          const auto [i, j] = pairs[first + q];
          const GradEnv& e = genv[packed(i, j)];
          if (pair_lr(blm, i, j) * std::max(grad_near(e.da, e.capa, sp), grad_near(e.db, e.capb, sp)) < tau) return 0.0;
        }
        return pw[q];
      }, tasks.data() + blk * nseg);
    });
    // task k runs tasks[order[k]]: segment after segment, within a segment the blocks in decreasing estimated cost
    // (ties in block order). The per-pair estimate misses the cost of a segment's pairs by up to about 20 % in either
    // direction, but alike for every block: segment-major order hands each thread about one segment of each kind,
    // whose sum is a block, so equal blocks stay balanced (a cost-sorted order mixed them: 11 % slower on 16
    // scattered blocks, 16 threads).
    std::vector<double> bcost(nblocks, 0.0);
    for (size_t t = 0; t < ntask; ++t) bcost[tasks[t].block] += tasks[t].cost;
    std::vector<std::uint32_t> order(ntask);
    for (size_t k = 0; k < ntask; ++k) order[k] = static_cast<std::uint32_t>(k);
    if (order_tasks)
      std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        if (tasks[a].seg != tasks[b].seg) return tasks[a].seg < tasks[b].seg;
        return bcost[tasks[a].block] > bcost[tasks[b].block];
      });
    std::vector<double> seg_part(nseg > 1 ? (nseg - 1) * nblocks * lstride : 0, 0.0);

    drv::parallel_tasks(ntask, opt.nthreads, [&](size_t tk, ThreadState& st) {
      const PotTask& task = tasks[order[tk]];
      const size_t block = task.block;
      Workspace& ws = st.ws;
      Workspace::Scope scope(ws);
      const size_t g0 = block * kBlock, mb = std::min(kBlock, np - g0), ldb = (mb + 7) & ~size_t{7};
      // where the task's terms go: the block's partial and point_gradient (first segment) or its own partials
      double* sp_own = task.seg == 0 ? nullptr : seg_part.data() + ((task.seg - 1) * nblocks + block) * lstride;
      double* atom = sp_own ? sp_own : partial.data() + block * ng;
      auto pg_row = [&](size_t den, size_t g) {
        return sp_own ? sp_own + ng + (den * kBlock + g) * 3 : point_gradient.data() + den * npg + 3 * (g0 + g);
      };
      double* xyzb = ws.alloc(3 * ldb);
      for (size_t axis = 0; axis < 3; ++axis)
        for (size_t g = 0; g < ldb; ++g)
          xyzb[axis * ldb + g] = points[3 * (g0 + (g < mb ? g : 0)) + axis];
      // screening: per point and shell max |left|, max |right| ([left, right][shell][point]); the block's bounding
      // sphere (bsph), block maxima for a test of the whole block first and block minima (over the points of the
      // per-point maxima) for a test that keeps the whole block
      // (per density: [density][left, right][shell][point] and [density][left, right][shell])
      double *pmax = nullptr, *pmin = nullptr;
      const double* blm = tau > 0.0 ? bmax.data() + block * nd * lrs : nullptr;
      const double* sphere = tau > 0.0 ? bsph.data() + 4 * block : nullptr;
      if (tau > 0.0) {
        pmax = ws.alloc(nd * lrs * mb);
        pmin = ws.alloc(nd * lrs);
        // point after point (each factor row read contiguously once; the shell-outer order touched every row once
        // per shell, a cache miss per (shell, point) once the block's rows exceed the L2)
        std::fill_n(pmin, nd * lrs, std::numeric_limits<double>::infinity());
        for (size_t den = 0; den < nd; ++den) {
          double* pm = pmax + den * lrs * mb;
          double* pn = pmin + den * lrs;
          for (size_t g = 0; g < mb; ++g) {
            const double* l = left.data() + den * factor_size + (g0 + g) * n;
            const double* r = right.data() + den * factor_size + (g0 + g) * n;
            for (size_t s = 0; s < ns; ++s) {
              double ml = 0.0, mr = 0.0;
              for (size_t x = S.v[s].offset; x < S.v[s].offset + S.dim[s]; ++x) {
                ml = std::max(ml, std::fabs(l[x]));
                mr = std::max(mr, std::fabs(r[x]));
              }
              pm[s * mb + g] = ml;
              pm[(ns + s) * mb + g] = mr;
              pn[s] = std::min(pn[s], ml);
              pn[ns + s] = std::min(pn[ns + s], mr);
            }
          }
        }
      }
      st.fit(st.ibuf, kBlock);
      std::uint32_t* idx = st.ibuf.data();
      for (size_t q = task.q0; q < task.q1; ++q) {
        const auto& d = *deriv[q];
        if (d.nprim == 0) continue;
        Workspace::Scope pair_scope(ws);
        const auto [i, j] = pairs[first + q];
        // kept points: m of them, idx (only when m < mb) maps them to the block; xyz / ld their coordinates
        size_t m = mb, ld = ldb;
        const double* xyz = xyzb;
        if (tau > 0.0) {
          const GradEnv& e = genv[packed(i, j)];
          // whole block: the bound at the smallest distance from the sphere times the block's largest factors
          if (pair_lr(blm, i, j) * std::max(grad_near(e.da, e.capa, sphere), grad_near(e.db, e.capb, sphere)) < tau)
            continue;
          // whole block kept: the bound at the largest distance times the block's smallest factors (every point's
          // lr is at least that) passes; keeping a point the per-point rule would skip is always within the contract
          const bool keep_all =
              pair_lr(pmin, i, j) * std::max(grad_far(e.da, e.capa, sphere), grad_far(e.db, e.capb, sphere)) >= tau;
          m = keep_all ? mb : 0;
          if (!keep_all) for (size_t g = 0; g < mb; ++g) {
            double lr = std::max(pmax[i * mb + g] * pmax[(ns + j) * mb + g],
                                 pmax[j * mb + g] * pmax[(ns + i) * mb + g]);
            for (size_t den = 1; den < nd; ++den) {
              const double* pm = pmax + den * lrs * mb;
              lr = std::max(lr, std::max(pm[i * mb + g] * pm[(ns + j) * mb + g], pm[j * mb + g] * pm[(ns + i) * mb + g]));
            }
            const double* r = points.data() + 3 * (g0 + g);
            if (grad_term_small(e.da, e.capa, lr, tau, r) && grad_term_small(e.db, e.capb, lr, tau, r)) continue;
            idx[m++] = static_cast<std::uint32_t>(g);
          }
          if (m == 0) continue;
          if (m < mb) {  // gather the kept points; padding repeats the first one
            ld = (m + 7) & ~size_t{7};
            double* gx = ws.alloc(3 * ld);
            for (size_t axis = 0; axis < 3; ++axis)
              for (size_t g = 0; g < ld; ++g) gx[axis * ld + g] = points[3 * (g0 + idx[g < m ? g : 0]) + axis];
            xyz = gx;
          }
        }
        const bool all = m == mb;
        const auto a = S.v[i], b = S.v[j];
        const size_t da = S.dim[i], db = S.dim[j], rows = da * db;
        const size_t nk = sz(d.nprim) * sz(d.nherm);
        double* R = ws.alloc(detail::result_size({nk, ld}));
        double* scratch = ws.alloc(md::hermite_r_point_box_scratch(d.L, m));
        for (int k = 0; k < d.nprim; ++k) {
          const double P[3] = {d.Px[k], d.Py[k], d.Pz[k]};
          md::hermite_r_point_box(d.L, m, d.p[k], 2.0 * kPi / d.p[k], opt.omega, P, xyz, xyz + ld,
                                  xyz + 2 * ld, R + sz(k) * sz(d.nherm) * ld, ld, scratch);
        }
        double* block_deriv = ws.alloc(detail::result_size({m, sz(d.nrows)}));
        la::gemm(true, false, static_cast<int>(m), d.nrows, static_cast<int>(nk), 1.0, R, static_cast<int>(ld),
                 d.E, d.nrows_pad, 0.0, block_deriv, d.nrows, 1);
        for (size_t den = 0; den < nd; ++den)  // the same derivative integrals for every density (issue #46)
          for (size_t k = 0; k < m; ++k) {
            const size_t g = all ? k : idx[k];
            const double* l = left.data() + den * factor_size + (g0 + g) * n;
            const double* r = right.data() + den * factor_size + (g0 + g) * n;
            const double* v = block_deriv + k * sz(d.nrows);
            double grad[6]{};
            for (size_t x = 0; x < da; ++x)
              for (size_t y = 0; y < db; ++y) {
                const size_t mu = a.offset + x, nu = b.offset + y;
                const double w = l[mu] * r[nu] + (i == j ? 0.0 : l[nu] * r[mu]);
                for (size_t c = 0; c < 6; ++c) grad[c] += w * v[c * rows + x * db + y];
              }
            double* at = atom + den * nbg;
            double* pg = pg_row(den, g);
            for (size_t axis = 0; axis < 3; ++axis) {
              at[3 * sz(a.atom) + axis] += grad[axis];
              at[3 * sz(b.atom) + axis] += grad[axis + 3];
              pg[axis] -= grad[axis] + grad[axis + 3];
            }
          }
      }
    });
    // the later segments' partials, in segment order
    if (nseg > 1) drv::parallel_for(nblocks, opt.nthreads, [&](size_t blk, ThreadState&) {
      const size_t g0 = blk * kBlock, mb = std::min(kBlock, np - g0);
      double* atom = partial.data() + blk * ng;
      for (size_t s = 1; s < nseg; ++s) {
        const double* sp = seg_part.data() + ((s - 1) * nblocks + blk) * lstride;
        for (size_t k = 0; k < ng; ++k) atom[k] += sp[k];
        for (size_t den = 0; den < nd; ++den)
          for (size_t g = 0; g < mb; ++g)
            for (size_t axis = 0; axis < 3; ++axis)
              point_gradient[den * npg + 3 * (g0 + g) + axis] += sp[ng + (den * kBlock + g) * 3 + axis];
      }
    });
  }
  for (size_t blk = 0; blk < nblocks; ++blk)
    for (size_t i = 0; i < ng; ++i) basis_gradient[i] += partial[blk * ng + i];
}

}  // namespace

namespace drv::pp {
BITE_ISA_BEGIN
void gradient(const Basis& basis, std::span<const double> points, std::span<const double> left,
              std::span<const double> right, std::span<double> basis_gradient, std::span<double> point_gradient,
              const ExecOptions& opt, const Plan* plan, size_t nd) {
  BITE_ISA_TRY_AVX2(gradient(basis, points, left, right, basis_gradient, point_gradient, opt, plan, nd));
  gradient_run(basis, points, left, right, basis_gradient, point_gradient, opt, plan, nd);
}
BITE_ISA_END
}  // namespace drv::pp

#if !defined(BITE_ISA_AVX2_TU)
std::atomic<size_t> drv::pp::g_chunk_doubles{kChunkDoubles};
std::atomic<bool> drv::pp::g_block_tests{true};
std::atomic<size_t> drv::pp::g_block_stats[4] = {};

void contract_point_potential_gradient(const Basis& basis, std::span<const double> points,
                                       std::span<const double> left, std::span<const double> right,
                                       std::span<double> basis_gradient, std::span<double> point_gradient,
                                       const ExecOptions& opt) {
  drv::pp::gradient(basis, points, left, right, basis_gradient, point_gradient, opt, nullptr, 1);
}

void contract_point_potential_gradient(const Basis& basis, std::span<const double> points, std::size_t ndens,
                                       std::span<const double> left, std::span<const double> right,
                                       std::span<double> basis_gradient, std::span<double> point_gradient,
                                       const ExecOptions& opt) {
  drv::pp::gradient(basis, points, left, right, basis_gradient, point_gradient, opt, nullptr, ndens);
}

// ---- PointPotentialPlan ------------------------------------------------------------------------------------------

PointPotentialPlan::Impl::Impl(const Basis& b, bool with_gradient, const ExecOptions& opt, size_t budget_bytes)
    : basis(b), S(basis), gradient(with_gradient) {
  const size_t ns = S.size(), np = ns * (ns + 1) / 2;
  npairs = np;
  if (with_gradient)
    for (const ShellView& shell : S.v)
      if (shell.l > kernel::deriv_max_l)
        throw std::invalid_argument("bite::PointPotentialPlan: shell angular momentum exceeds derivative limit");
  std::vector<drv::Envelope> e(ns);
  for (size_t s = 0; s < ns; ++s) e[s] = drv::shell_envelope(S.v[s], S.ang);
  env.resize(np);
  for (size_t i = 0; i < ns; ++i)
    for (size_t j = 0; j <= i; ++j) env[packed(i, j)] = drv::pair_envelope(e[i], e[j]);
  if (with_gradient) genv = grad_envelopes(S, opt.nthreads);
  std::vector<std::uint32_t> row(np);  // shell i of packed pair k
  for (size_t i = 0, k = 0; i < ns; ++i)
    for (size_t j = 0; j <= i; ++j) row[k++] = static_cast<std::uint32_t>(i);

  // Upper bound (doubles) of what the builders put in a pair's workspace: the candidate arrays (7 per primitive
  // pair, 2 int, E1) plus E (and Eu, wc for general contractions); a too small value only lets the workspace
  // grow, the accounting below uses the capacity actually held.
  const auto pad4 = [](size_t r) { return (r + 3) & ~size_t{3}; };
  const auto pad8 = [](size_t r) { return (r + 7) & ~size_t{7}; };
  const auto est_value = [&](size_t k) {
    const size_t i = row[k], j = k - packed(i, 0);
    const ShellView &a = S.v[i], &c = S.v[j];
    const size_t nc = sz(a.nprim) * sz(c.nprim), nh = sz(md::nherm(a.l + c.l));
    const size_t nrp = pad4(S.dim[i] * S.dim[j]);
    const size_t e1 = md::e_size(a.l, c.l);
    size_t d = 8 * 12 + (sz(a.nprim + c.nprim) + 1) / 2 + nc * (7 + 1 + 3 * e1 + nh * nrp);
    if (a.ncontr * c.ncontr > 1)  // Eu (nfa * nfb rows) and wc
      d += nc * (nh * ((S.dim[i] / sz(a.ncontr)) * (S.dim[j] / sz(c.ncontr)) + 4) + sz(a.ncontr) * sz(c.ncontr));
    return d;
  };
  // Gradient data (make_deriv_pair) of a pair of m primitive pairs whose value data take `value` doubles: its own
  // copy of the value data and E of the combined A + B derivative (6 nrows rows, padded to 4); scratch: what it
  // allocates and releases again, the tables of one primitive pair (the point count of its recipe taken as
  // nh1 * pad4(3 nfa nfb); more only lets the workspace grow).
  const auto grad_held = [&](size_t k, size_t value, size_t m) {
    const size_t i = row[k], j = k - packed(i, 0);
    return value + pad8(m * sz(md::nherm(S.v[i].l + S.v[j].l + 1)) * pad4(6 * S.dim[i] * S.dim[j]) + 1);
  };
  const auto grad_scratch = [&](size_t k) {
    const size_t i = row[k], j = k - packed(i, 0);
    const ShellView &a = S.v[i], &c = S.v[j];
    const size_t nh1 = sz(md::nherm(a.l + c.l + 1));
    const size_t nru = pad4(3 * (S.dim[i] / sz(a.ncontr)) * (S.dim[j] / sz(c.ncontr)));
    const size_t tsz = md::e_size(a.l + 1, c.l + 1) + 2 * sz(a.l + 1) * sz(c.l + 1) * sz(a.l + c.l + 2);
    return pad8(nh1 * pad4(3 * S.dim[i] * S.dim[j])) + pad8(3 * tsz) + 2 * pad8(nh1 * nru + 1);
  };
  const auto est_doubles = [&](size_t k) {
    const size_t i = row[k], j = k - packed(i, 0);
    const size_t v = est_value(k);
    return with_gradient ? grad_held(k, v, sz(S.v[i].nprim) * sz(S.v[j].nprim)) + grad_scratch(k) + v : v;
  };
  const size_t per_pair = sizeof(kernel::ShellPairData) * (with_gradient ? 2 : 1);
  const bool capped = budget_bytes != std::numeric_limits<size_t>::max();
  size_t ncache = np;
  if (capped) {  // longest prefix whose estimated size fits; trimmed below by the size actually held
    size_t acc = 0;
    ncache = 0;
    while (ncache < np) {
      const size_t add = est_doubles(ncache) * sizeof(double) + per_pair;
      if (add > budget_bytes - acc) break;
      acc += add;
      ++ncache;
    }
  }
  pd.resize(ncache);
  deriv.resize(with_gradient ? ncache : 0);
  const auto build_value = [&](size_t k, Workspace& ws) {
    const size_t i = row[k], j = k - packed(i, 0);
    pd[k] = kernel::make_shell_pair_data(S.v[i], S.v[j], S.ang, ws);
    check_blas_rows(pd[k], "bite::PointPotentialPlan: shell pair nprim * nherm");
  };
  const auto build_grad = [&](size_t k, Workspace& ws) {
    const size_t i = row[k], j = k - packed(i, 0);
    deriv[k] = kernel::make_deriv_pair(S.v[i], S.v[j], S.ang, kGradNeed, ws).dab;
    if (detail::result_size({sz(deriv[k].nprim), sz(deriv[k].nherm)}) > sz(std::numeric_limits<int>::max()))
      throw std::length_error("bite::PointPotentialPlan: shell pair exceeds BLAS integer range");
  };
  if (capped) {  // one workspace per pair, so that the size held is known per pair
    store.resize(ncache);
    drv::parallel_for(ncache, opt.nthreads, [&](size_t k, ThreadState&) {
      store[k] = Workspace(est_doubles(k));
      build_value(k, store[k]);
      if (with_gradient) build_grad(k, store[k]);
    });
    size_t acc = 0, keep = 0;  // actual capacities (independent of the thread count)
    while (keep < ncache) {
      const size_t add = store[keep].capacity() * sizeof(double) + per_pair;
      if (add > budget_bytes - acc) break;
      acc += add;
      ++keep;
    }
    store.resize(keep);
    pd.resize(keep);
    if (with_gradient) deriv.resize(keep);
    store.shrink_to_fit();
    pd.shrink_to_fit();
    deriv.shrink_to_fit();
    return;
  }
  // Unlimited: the pairs in fixed chunks of consecutive pairs (kPlanChunkDoubles or 1 / kPlanChunks of the total,
  // whichever is more), each built by one thread, in pair order, into its own arena of the chunk's size: slices
  // of blocks of about kPlanSlabDoubles (a build allocates about as often as per-thread arenas would, and blocks
  // of this size are reused by the allocator when plans are rebuilt), growing by blocks of just the request beyond
  // it. The value data first, sized by the estimate; then the gradient data, sized from the value data built (their
  // primitive-pair counts and sizes): the estimate counts every primitive pair and would leave much of the larger
  // gradient data untouched. The chunks depend on the basis only, so the layout and memory_bytes() do not depend
  // on opt.nthreads nor on how the OpenMP runtime hands the chunks to the threads. (One growing arena per build
  // thread did: under load a thread that got no pair kept an empty arena, so two plans of one basis and thread
  // count could differ by a whole block, i74.)
  const auto chunked = [&](const std::vector<size_t>& held, const std::vector<size_t>& scratch, auto&& build) {
    size_t total = 0;
    for (const size_t h : held) total += h;
    const size_t target = std::max(kPlanChunkDoubles, total / kPlanChunks);
    std::vector<size_t> first{0}, len;  // chunk c: pairs [first[c], first[c + 1]) in an arena of len[c] doubles
    for (size_t k = 0, acc = 0, peak = 0; k < np; ++k) {
      peak = std::max(peak, acc + held[k] + scratch[k]);
      acc += held[k];
      if (acc >= target || k + 1 == np) {
        first.push_back(k + 1);
        len.push_back(pad8(peak));  // slices stay 64-byte aligned
        acc = peak = 0;
      }
    }
    const size_t c0 = store.size();
    for (size_t a = 0; a < len.size();) {  // a block: consecutive chunks up to kPlanSlabDoubles, or one chunk
      size_t b = a, n = 0;
      while (b < len.size() && (b == a || n + len[b] <= kPlanSlabDoubles)) n += len[b++];
      double* p = slabs.emplace_back(n).alloc(n);
      for (; a < b; p += len[a++]) store.emplace_back(p, len[a], kPlanGrowDoubles);
    }
    drv::parallel_for(len.size(), opt.nthreads, [&](size_t c, ThreadState&) {
      for (size_t k = first[c]; k < first[c + 1]; ++k) build(k, store[c0 + c]);
    });
  };
  std::vector<size_t> held(np), scratch(np, 0), value(np);
  for (size_t k = 0; k < np; ++k) held[k] = est_value(k);
  chunked(held, scratch, [&](size_t k, Workspace& ws) {
    const Workspace::Mark m0 = ws.mark();
    build_value(k, ws);
    const Workspace::Mark m1 = ws.mark();
    value[k] = m1.block == m0.block ? m1.used - m0.used : held[k];  // the size the builder took
  });
  if (with_gradient) {
    for (size_t k = 0; k < np; ++k) {
      held[k] = grad_held(k, value[k], sz(pd[k].nprim));
      scratch[k] = grad_scratch(k);
    }
    chunked(held, scratch, build_grad);
  }
}

PointPotentialPlan::PointPotentialPlan(const Basis& basis, bool with_gradient, const ExecOptions& opt,
                                       std::size_t budget_bytes)
    : impl_(std::make_shared<const Impl>(basis, with_gradient, opt, budget_bytes)) {}
PointPotentialPlan::~PointPotentialPlan() = default;
PointPotentialStore::PointPotentialStore(std::size_t max_bytes) : impl(std::make_unique<Impl>()) { impl->max_bytes = max_bytes; }
PointPotentialStore::~PointPotentialStore() = default;
void PointPotentialStore::begin() { impl->collect = false; }
std::size_t PointPotentialStore::memory_bytes() const noexcept {
  std::size_t b = 0;
  for (const auto& k : impl->blk) b += k.bytes();
  return b;
}
PointPotentialPlan::PointPotentialPlan(PointPotentialPlan&&) noexcept = default;
PointPotentialPlan& PointPotentialPlan::operator=(PointPotentialPlan&&) noexcept = default;

const Basis& PointPotentialPlan::basis() const { return plan_impl(*this).basis; }
bool PointPotentialPlan::has_gradient() const noexcept { return impl_ && impl_->gradient; }
std::size_t PointPotentialPlan::num_pairs() const noexcept { return impl_ ? impl_->npairs : 0; }
std::size_t PointPotentialPlan::cached_pairs() const noexcept { return impl_ ? impl_->pd.size() : 0; }
std::size_t PointPotentialPlan::memory_bytes() const noexcept {
  if (!impl_) return 0;
  size_t d = 0;
  for (const auto& w : impl_->store) d += w.capacity();
  return sizeof(double) * d + sizeof(drv::PairEnvelope) * impl_->env.size() + sizeof(GradEnv) * impl_->genv.size() +
         sizeof(kernel::ShellPairData) * (impl_->pd.size() + impl_->deriv.size());
}

void point_potential(const PointPotentialPlan& plan, std::size_t npts, const double* points, double* out,
                     const ExecOptions& opt) {
  const Plan& p = plan_impl(plan);
  drv::pp::potential(p.basis, npts, points, nullptr, out, opt, &p);
}

std::vector<double> point_potential(const PointPotentialPlan& plan, std::span<const double> points,
                                    const ExecOptions& opt) {
  const size_t np = npoints(points), n = plan.basis().nbf();
  auto r = detail::result_buffer({np, n, n});
  point_potential(plan, np, points.data(), r.data(), opt);
  return r;
}

void contract_point_potential(const PointPotentialPlan& plan, std::size_t npts, const double* points, const double* F,
                              double* G, const ExecOptions& opt) {
  const Plan& p = plan_impl(plan);
  if (F == nullptr && npts * p.basis.nbf() != 0) throw std::invalid_argument("bite: F pointer is null");
  if (npts * p.basis.nbf() == 0) return;
  drv::pp::potential(p.basis, npts, points, F, G, opt, &p);
}

void contract_point_potential(const PointPotentialPlan& plan, std::size_t npts, const double* points,
                              std::size_t ndens, const double* F, double* G, const ExecOptions& opt) {
  const Plan& p = plan_impl(plan);
  const size_t total = detail::result_size({ndens, npts, p.basis.nbf()});
  if (F == nullptr && total != 0) throw std::invalid_argument("bite: F pointer is null");
  if (total == 0) return;
  drv::pp::potential_multi(p.basis, npts, points, F, G, opt, &p, ndens);
}

std::vector<double> contract_point_potential(const PointPotentialPlan& plan, std::span<const double> points,
                                             std::span<const double> F, const ExecOptions& opt) {
  const size_t np = npoints(points), n = plan.basis().nbf();
  if (F.size() != detail::result_size({np, n}))
    throw std::invalid_argument("bite::contract_point_potential: F.size() must be npts * nbf");
  auto r = detail::result_buffer({np, n});
  contract_point_potential(plan, np, points.data(), F.data(), r.data(), opt);
  return r;
}

void contract_point_potential_gradient(const PointPotentialPlan& plan, std::span<const double> points,
                                       std::span<const double> left, std::span<const double> right,
                                       std::span<double> basis_gradient, std::span<double> point_gradient,
                                       const ExecOptions& opt) {
  const Plan& p = plan_impl(plan);
  if (!p.gradient)
    throw std::invalid_argument("bite::contract_point_potential_gradient: plan built without with_gradient");
  drv::pp::gradient(p.basis, points, left, right, basis_gradient, point_gradient, opt, &p, 1);
}

void contract_point_potential_gradient(const PointPotentialPlan& plan, std::span<const double> points,
                                       std::size_t ndens, std::span<const double> left, std::span<const double> right,
                                       std::span<double> basis_gradient, std::span<double> point_gradient,
                                       const ExecOptions& opt) {
  const Plan& p = plan_impl(plan);
  if (!p.gradient)
    throw std::invalid_argument("bite::contract_point_potential_gradient: plan built without with_gradient");
  drv::pp::gradient(p.basis, points, left, right, basis_gradient, point_gradient, opt, &p, ndens);
}

// ---- PointPotentialGrid (W52 Q42) ----
// Construction: grid_count runs the screening of a contract call with the factor hint (ones without one) and records
// the (pair, block)s it would evaluate on the small-product path; per block those sorted by packed index; the entries
// in block order, then pair order, are kept while the bytes (data plus two index words per entry) fit the budget (a
// prefix: depends on the points, the hint, the threshold and the budget only); grid_fill evaluates them.
PointPotentialGrid::Impl::Impl(std::shared_ptr<const Plan> sp, size_t n, const double* points, const double* hint,
                               const ExecOptions& opt, size_t budget_bytes)
    : plan(sp.get()), keep(std::move(sp)), npts(n), omega(opt.omega) {
  const Plan& p = *plan;
  drv::check_exec(opt, "bite::PointPotentialGrid");
  drv::ctr::require_ptr(points, n, "points");
  const size_t nbf = p.S.nbf, nblk = (n + kBlock - 1) / kBlock;
  pts.assign(points, points + detail::result_size({n, 3}));
  bstart.assign(nblk + 1, 0);
  if (n == 0 || nbf == 0) return;
  std::vector<double> ones;
  if (!hint) {
    ones.assign(detail::result_size({n, nbf}), 1.0);
    hint = ones.data();
  }
  drv::pp::GridCount gc;
  gc.blk.resize(nblk);
  gc.m.reset(new std::mutex[nblk]);
  drv::pp::grid_count(*this, hint, opt, gc);
  const auto unpack = [](size_t pk) {
    size_t i = static_cast<size_t>((std::sqrt(8.0 * static_cast<double>(pk) + 1.0) - 1.0) / 2.0);
    while (i > 0 && packed(i, 0) > pk) --i;
    while (packed(i + 1, 0) <= pk) ++i;
    return std::pair<size_t, size_t>{i, pk - packed(i, 0)};
  };
  const auto ld_of = [n](size_t b) { return ((std::min(n, (b + 1) * kBlock) - b * kBlock) + 7) & ~size_t{7}; };
  const auto bytes_of = [&](size_t pk, size_t b) {
    const auto [i, j] = unpack(pk);
    return p.S.dim[i] * p.S.dim[j] * ld_of(b) * sizeof(double) + 2 * sizeof(size_t);
  };
  size_t total = 0;
  for (size_t b = 0; b < nblk; ++b) {
    std::sort(gc.blk[b].begin(), gc.blk[b].end());
    requested += gc.blk[b].size();
    for (size_t pk : gc.blk[b]) total += bytes_of(pk, b);
  }
  if (total > budget_bytes) {
    // Over the budget: keep the entries that save the most evaluation per byte, i.e. in order of decreasing static
    // cost per row nprim_a nprim_b (kCostBoys + nherm (2 + rows)) / rows (contracted pairs first; the estimate of
    // the schedule), then packed pair index, then block, while they fit (a prefix of that order).
    struct Cand {
      double w;
      size_t pk, b;
    };
    std::vector<Cand> cand;
    cand.reserve(requested);
    for (size_t b = 0; b < nblk; ++b)
      for (size_t pk : gc.blk[b]) {
        const auto [i, j] = unpack(pk);
        const double rows = static_cast<double>(p.S.dim[i] * p.S.dim[j]);
        const double w = static_cast<double>(p.S.v[i].nprim * p.S.v[j].nprim) *
                         (kCostBoys + static_cast<double>(md::nherm(p.S.v[i].l + p.S.v[j].l)) * (2.0 + rows)) / rows;
        cand.push_back({w, pk, b});
      }
    std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& c) {
      return a.w != c.w ? a.w > c.w : a.pk != c.pk ? a.pk < c.pk : a.b < c.b;
    });
    for (auto& v : gc.blk) v.clear();
    size_t bytes = 0;
    for (const Cand& c : cand) {
      const size_t eb = bytes_of(c.pk, c.b);
      if (eb > budget_bytes - bytes) break;  // bytes <= budget_bytes always
      bytes += eb;
      gc.blk[c.b].push_back(c.pk);
    }
    for (auto& v : gc.blk) std::sort(v.begin(), v.end());
  }
  size_t doubles = 0;
  for (size_t b = 0; b < nblk; ++b) {
    for (size_t pk : gc.blk[b]) {
      epair.push_back(pk);
      eoff.push_back(doubles);
      doubles += (bytes_of(pk, b) - 2 * sizeof(size_t)) / sizeof(double);
    }
    bstart[b + 1] = epair.size();
    std::vector<size_t>().swap(gc.blk[b]);
  }
  ndata = doubles;
  if (ndata) data.reset(new double[ndata]);  // first touched by grid_fill's threads
  drv::pp::grid_fill(*this, opt);
}

const PointPotentialGrid::Impl& grid_impl(const PointPotentialGrid& g) {
  if (!g.impl_) throw std::invalid_argument("bite::PointPotentialGrid: empty (moved-from) grid");
  return *g.impl_;
}

PointPotentialGrid::PointPotentialGrid(const PointPotentialPlan& plan, std::size_t npts, const double* points,
                                       std::size_t budget_bytes, const double* factor_hint, const ExecOptions& opt)
{
  (void)plan_impl(plan);  // std::invalid_argument for a moved-from plan
  impl_ = std::make_unique<const Impl>(plan.impl_, npts, points, factor_hint, opt, budget_bytes);
}
PointPotentialGrid::~PointPotentialGrid() = default;
PointPotentialGrid::PointPotentialGrid(PointPotentialGrid&&) noexcept = default;
PointPotentialGrid& PointPotentialGrid::operator=(PointPotentialGrid&&) noexcept = default;

std::size_t PointPotentialGrid::npts() const noexcept { return impl_ ? impl_->npts : 0; }
std::span<const double> PointPotentialGrid::points() const noexcept {
  return impl_ ? std::span<const double>(impl_->pts) : std::span<const double>();
}
std::size_t PointPotentialGrid::nbf() const noexcept { return impl_ ? impl_->plan->S.nbf : 0; }
std::size_t PointPotentialGrid::num_entries() const noexcept { return impl_ ? impl_->epair.size() : 0; }
std::size_t PointPotentialGrid::requested_entries() const noexcept { return impl_ ? impl_->requested : 0; }
std::size_t PointPotentialGrid::memory_bytes() const noexcept {
  if (!impl_) return 0;
  return sizeof(double) * (impl_->ndata + impl_->pts.size()) +
         sizeof(size_t) * (impl_->epair.size() + impl_->eoff.size() + impl_->bstart.size());
}

namespace {
const PointPotentialGrid::Impl& grid_for_call(const PointPotentialGrid& grid, const ExecOptions& opt) {
  const PointPotentialGrid::Impl& g = grid_impl(grid);
  if (!(opt.omega == g.omega))
    throw std::invalid_argument("bite::contract_point_potential: ExecOptions::omega differs from the grid's");
  if (opt.omega != 0.0 && !(opt.full_part == 0.0 && opt.omega_part == 1.0))
    throw std::invalid_argument("bite::contract_point_potential: a PointPotentialGrid has one operator; full_part and omega_part need the call with points");
  return g;
}
}  // namespace

void contract_point_potential(const PointPotentialGrid& grid, const double* F, double* G, const ExecOptions& opt) {
  const PointPotentialGrid::Impl& g = grid_for_call(grid, opt);
  if (F == nullptr && g.npts * g.plan->basis.nbf() != 0) throw std::invalid_argument("bite: F pointer is null");
  if (g.npts * g.plan->basis.nbf() == 0) return;
  drv::pp::potential_grid(g, F, G, opt, 1);
}

void contract_point_potential(const PointPotentialGrid& grid, std::size_t ndens, const double* F, double* G,
                              const ExecOptions& opt) {
  const PointPotentialGrid::Impl& g = grid_for_call(grid, opt);
  const size_t total = detail::result_size({ndens, g.npts, g.plan->basis.nbf()});
  if (F == nullptr && total != 0) throw std::invalid_argument("bite: F pointer is null");
  if (total == 0) return;
  drv::pp::potential_grid(g, F, G, opt, ndens);
}

void drv::set_point_potential_chunk_doubles(std::size_t doubles) {
  g_chunk_doubles.store(doubles ? doubles : kChunkDoubles, std::memory_order_relaxed);
}

void drv::set_point_potential_block_tests(bool on) { g_block_tests.store(on, std::memory_order_relaxed); }

drv::PointPotentialBlockStats drv::point_potential_block_stats(bool reset) {
  size_t v[4];
  for (int k = 0; k < 4; ++k) v[k] = reset ? g_block_stats[k].exchange(0) : g_block_stats[k].load();
  return {v[0], v[1], v[2], v[3]};
}
#endif  // !BITE_ISA_AVX2_TU

}  // namespace bite
