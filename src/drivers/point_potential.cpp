// Batched point potentials A[g][mu][nu] = (mu nu | w(|r - r_g|)) and their contraction with F
// (bite/point_potential.hpp: algorithm, screening bound, reproducibility).
//
// Structure: shell pairs (a >= b) surviving the point-independent bound are processed in chunks of bounded
// pair-data memory; per chunk the pair data are built in parallel, then the point blocks are processed in
// parallel, each task looping over the chunk's pairs in list order. A G row / A slice is touched only by the task
// owning its point block, always in the same pair order: bit-identical for any thread count.
// Per (pair, block): R tables of every primitive pair, scaled by 2 pi / p_k, in the box layout of the pair data,
// written by md::hermite_r_point_box (SIMD across the points), then one gemm per (pair, block) turns the
// Hermite-space potentials of all points into the
// contracted (spherical) AO blocks (dense: A[point][row]; contracted: transposed At[row][point], so that the
// products with F run along the points).
// PointPotentialPlan holds the pair data of EVERY shell pair (packed lower triangle) and the pair envelopes; a
// call with a plan forms the same surviving-pair list and the same chunk boundaries as a call without one and only
// takes the pair data from the plan instead of building them, so the arithmetic is the same: bit-identical.
#include "bite/point_potential.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "core/result_buffer.hpp"
#include "drivers/contracted_detail.hpp"
#include "drivers/linalg.hpp"
#include "drivers/parallel.hpp"
#include "drivers/options_check.hpp"
#include "drivers/screening.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"
#include "md/hermite_box.hpp"
#include "md/hermite_point_batch.hpp"

namespace bite {

/// Pair data of every shell pair (i >= j) at packed index i (i + 1) / 2 + j, built once (see file header).
struct PointPotentialPlan::Impl {
  Basis basis;
  drv::ctr::Shells S;  // views into basis (Impl is never moved: it lives behind a unique_ptr)
  std::vector<drv::PairEnvelope> env;
  // The pair data of the first pd.size() packed pairs (all of them without a budget); the other pairs are built per
  // call like the calls without a plan. Storage: one arena per fixed chunk of pairs (value data, then gradient
  // data), starting in a slice of a block of slabs (no budget), or one workspace per pair (budget).
  std::vector<kernel::Workspace> slabs;  // own the memory the chunk arenas of store start in (counted there)
  std::vector<kernel::Workspace> store;
  std::vector<kernel::ShellPairData> pd;
  std::vector<kernel::ShellPairData> deriv;  // empty unless built with_gradient, else same length as pd
  bool gradient = false;
  size_t npairs = 0;

  Impl(const Basis& b, bool with_gradient, const ExecOptions& opt, size_t budget_bytes);
  const kernel::ShellPairData* pd_at(size_t k) const noexcept { return k < pd.size() ? &pd[k] : nullptr; }
  const kernel::ShellPairData* deriv_at(size_t k) const noexcept { return k < deriv.size() ? &deriv[k] : nullptr; }
};

const PointPotentialPlan::Impl& plan_impl(const PointPotentialPlan& p) {
  if (!p.impl_) throw std::invalid_argument("bite::PointPotentialPlan: empty (moved-from) plan");
  return *p.impl_;
}

namespace {

using drv::ThreadState;
using drv::ctr::Shells;
using kernel::Workspace;
using std::size_t;
using Plan = PointPotentialPlan::Impl;

constexpr size_t kBlock = 128;                       // points per task
constexpr size_t kChunkDoubles = size_t{1} << 25;    // estimated pair-data doubles built at a time (256 MiB)
std::atomic<size_t> g_chunk_doubles{kChunkDoubles};  // test hook drv::set_point_potential_chunk_doubles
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

enum class PointMode { Potential, Hessian, ContractedHessian };

constexpr unsigned kGradNeed = kernel::kPairNeedA | kernel::kPairNeedB | kernel::kPairNeedCombined;

// For Potential, F is an optional grid-by-AO matrix. For ContractedHessian, F is the AO density.
// plan (optional): pair data and envelopes prebuilt for basis == plan->basis.
template <PointMode mode = PointMode::Potential>
void run(const Basis& basis, size_t npts, const double* pts, const double* F, double* out, const ExecOptions& opt,
         const Plan* plan = nullptr) {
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
  drv::ctr::require_ptr(pts, npts, "points");
  drv::ctr::require_ptr(out, npts * ldo, "output");
  if constexpr (contracted_hessian) drv::ctr::require_ptr(F, n * n, "density");
  if (!dense) drv::ctr::require_ptr(F, npts * n, "F");
  const double tau = hessian ? 0.0 : drv::ctr::screen_threshold(opt);
  const size_t nblk = (npts + kBlock - 1) / kBlock;
  if (npts == 0) return;
  if (n == 0) {
    if constexpr (contracted_hessian) std::fill_n(out, npts * ldo, 0.0);
    return;
  }

  // zero the output, global max |F| (max is order independent)
  std::vector<double> fblk(nblk, 0.0);
  drv::parallel_for(nblk, opt.nthreads, [&](size_t b, ThreadState&) {
    const size_t g0 = b * kBlock, g1 = std::min(npts, g0 + kBlock);
    std::fill(out + g0 * ldo, out + g1 * ldo, 0.0);
    if (!dense)
      for (size_t k = g0 * n; k < g1 * n; ++k) fblk[b] = std::max(fblk[b], std::fabs(F[k]));
  });
  const double fglob = dense ? 1.0 : *std::max_element(fblk.begin(), fblk.end());

  // Shell pairs in natural order, with the point-independent bound when screening is active.
  std::vector<drv::Envelope> env(tau > 0.0 && !plan ? ns : 0);
  for (size_t s = 0; s < env.size(); ++s) env[s] = drv::shell_envelope(S.v[s], S.ang);
  std::vector<PairInfo> pairs;
  const size_t chunk_cap = g_chunk_doubles.load(std::memory_order_relaxed);
  std::vector<size_t> chunk{0};
  size_t acc = 0;
  for (size_t i = 0; i < ns; ++i)
    for (size_t j = 0; j <= i; ++j) {
      const drv::PairEnvelope pe = tau <= 0.0 ? drv::PairEnvelope{}
                                   : plan     ? plan->env[packed(i, j)]
                                              : drv::pair_envelope(env[i], env[j]);
      if (tau > 0.0 && pe.S * 2.0 * std::sqrt(pe.p / kPi) * fglob < tau) continue;
      pairs.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), pe});
      acc += sz(S.v[i].nprim * S.v[j].nprim * md::nherm(S.v[i].l + S.v[j].l)) * (S.dim[i] * S.dim[j] + 4);
      if (acc >= chunk_cap) {
        chunk.push_back(pairs.size());
        acc = 0;
      }
    }
  if (chunk.back() != pairs.size()) chunk.push_back(pairs.size());

  const double omega = opt.omega;
  for (size_t c = 0; c + 1 < chunk.size(); ++c) {
    const size_t c0 = chunk[c], c1 = chunk[c + 1];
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

    drv::parallel_tasks(nblk, opt.nthreads, [&](size_t b, ThreadState& st) {
      Workspace& ws = st.ws;
      Workspace::Scope scope(ws);
      const size_t g0 = b * kBlock, nb = std::min(npts, g0 + kBlock) - g0;
      double* fsh = nullptr;  // max |F[g][f]| per point and shell
      if (!dense && tau > 0.0) {
        fsh = ws.alloc(nb * ns);
        for (size_t i = 0; i < nb; ++i)
          for (size_t s = 0; s < ns; ++s) {
            const double* f = F + (g0 + i) * n + S.v[s].offset;
            double m = 0.0;
            for (size_t x = 0; x < S.dim[s]; ++x) m = std::max(m, std::fabs(f[x]));
            fsh[i * ns + s] = m;
          }
      }
      // contraction layout: F and G of the block transposed to [function][point] so that the per-pair products run
      // along the points (unit stride); G is written back to [point][function] after the last pair.
      double *Ft = nullptr, *Gt = nullptr;
      if (!dense) {
        Ft = ws.alloc(n * nb);
        Gt = ws.alloc_zero(n * nb);
        for (size_t i = 0; i < nb; ++i)
          for (size_t f = 0; f < n; ++f) Ft[f * nb + i] = F[(g0 + i) * n + f];
      }
      st.ibuf.resize(kBlock);
      std::uint32_t* idx = st.ibuf.data();
      for (size_t q = c0; q < c1; ++q) {
        const PairInfo& pi = pairs[q];
        const double cap = tau > 0.0 ? 2.0 * std::sqrt(pi.env.p / kPi) : 0.0;
        const kernel::ShellPairData& d = *pd[q - c0];
        if (d.nprim == 0) continue;
        if constexpr (contracted_hessian)
          if (density_h[q - c0].empty()) continue;
        size_t m = 0;
        for (size_t i = 0; i < nb; ++i) {
          if (tau > 0.0) {
            // pair_bound(...) * fmax < tau without the sqrt and the division (same rule, rearranged):
            // S fmax min(cap, 1/r) < tau  <=>  S fmax cap < tau  or  (S fmax)^2 < tau^2 r^2
            const double* r = pts + 3 * (g0 + i);
            const double dx = pi.env.P[0] - r[0], dy = pi.env.P[1] - r[1], dz = pi.env.P[2] - r[2];
            const double sf = pi.env.S * (fsh ? std::max(fsh[i * ns + pi.i], fsh[i * ns + pi.j]) : 1.0);
            if (sf * cap < tau || sf * sf < tau * tau * (dx * dx + dy * dy + dz * dz)) continue;
          }
          idx[m++] = static_cast<std::uint32_t>(i);
        }
        if (m == 0) continue;

        Workspace::Scope s2(ws);
        const int L = d.L, nh = d.nherm, nk = d.nprim, nrows = d.nrows;
        const int order = L + (hessian ? 2 : 0), nh_full = md::nherm(order);
        const size_t ldh = sz(nk) * sz(nh), ldr = (m + 7) & ~size_t{7};
        double* Vt = contracted_hessian ? nullptr : ws.alloc(ldh * ldr);
        double* full = hessian ? ws.alloc(sz(nk) * sz(nh_full) * ldr) : Vt;
        // Gather once for all primitives. Padding repeats the first point. Each primitive writes its
        // scaled Hermite rows straight into Vt in box order.
        double* rx = ws.alloc(3 * ldr);
        double* ry = rx + ldr;
        double* rz = ry + ldr;
        double* scr = ws.alloc(md::hermite_r_point_box_scratch(order, m));
        for (size_t j = 0; j < ldr; ++j) {
          const double* r = pts + 3 * (g0 + idx[j < m ? j : 0]);
          rx[j] = r[0];
          ry[j] = r[1];
          rz[j] = r[2];
        }
        for (int k = 0; k < nk; ++k) {
          const double P[3] = {d.Px[k], d.Py[k], d.Pz[k]};
          md::hermite_r_point_box(order, m, d.p[k], 2.0 * kPi / d.p[k], omega, P, rx, ry, rz,
                                  full + sz(k) * sz(nh_full) * ldr, ldr, scr);
        }
        if constexpr (contracted_hessian) {
          double* G = ws.alloc_zero(ncomp * ldr);
          const auto& weights = density_h[q - c0];
          for (int k = 0; k < nk; ++k) {
            size_t h = 0;
            const double* R = full + sz(k) * sz(nh_full) * ldr;
            for (int t = 0; t <= L; ++t)
              for (int u = 0; u <= L - t; ++u)
                for (int v = 0; v <= L - t - u; ++v, ++h) {
                  const double w = weights[sz(k) * sz(nh) + h];
                  for (size_t component = 0; component < ncomp; ++component) {
                    const auto& shift = kHessianShifts[component];
                    const auto hp = sz(md::box_index(order, t + shift[0], u + shift[1], v + shift[2]));
                    double* dst = G + component * ldr;
                    const double* row = R + hp * ldr;
                    for (size_t j = 0; j < m; ++j) dst[j] += w * row[j];
                  }
                }
          }
          for (size_t j = 0; j < m; ++j)
            for (size_t component = 0; component < ncomp; ++component)
              out[(g0 + idx[j]) * ldo + component] += G[component * ldr + j];
          continue;
        }
        // A[point][row] = sum_{kh} Vt[kh][point] E[kh][row]: one gemm per (pair, block) instead of the loop nest of
        // kernel::hermite_apply. Single-threaded inside the task (the tasks are the parallelism); same block shape for
        // any thread count, so the result does not depend on it.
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
                      std::copy_n(full + (sz(k) * sz(nh_full) + hp) * ldr, m,
                                  Vt + (sz(k) * sz(nh) + h) * ldr);
                  }
            }
            la::gemm(true, false, static_cast<int>(m), nrows, static_cast<int>(ldh), 1.0, Vt, static_cast<int>(ldr), d.E,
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
          double* A = ws.alloc(sz(nrows) * ldr);
          la::gemm(true, false, nrows, static_cast<int>(m), static_cast<int>(ldh), 1.0, d.E, d.nrows_pad, Vt,
                   static_cast<int>(ldr), 0.0, A, static_cast<int>(ldr), 1);
          // gt[idx[j]] += a[j] * f[idx[j]]; all points kept (m == nb): idx is the identity, the loop vectorises
          auto fma_pts = [&](double* gt, const double* a, const double* f) {
            if (m == nb)
              for (size_t j = 0; j < m; ++j) gt[j] += a[j] * f[j];
            else
              for (size_t j = 0; j < m; ++j) gt[idx[j]] += a[j] * f[idx[j]];
          };
          for (size_t x = 0; x < da; ++x)
            for (size_t y = 0; y < db; ++y) fma_pts(Gt + (oa + x) * nb, A + (x * db + y) * ldr, Ft + (ob + y) * nb);
          if (!diag)
            for (size_t x = 0; x < da; ++x)
              for (size_t y = 0; y < db; ++y) fma_pts(Gt + (ob + y) * nb, A + (x * db + y) * ldr, Ft + (oa + x) * nb);
        }
      }
      if (!dense)
        for (size_t i = 0; i < nb; ++i)
          // += (out was zeroed): with more than one pair chunk every chunk adds its pairs (an = kept only the last)
          for (size_t f = 0; f < n; ++f) out[(g0 + i) * n + f] += Gt[f * nb + i];
    });
  }
}

size_t npoints(std::span<const double> points) {
  if (points.size() % 3 != 0) throw std::invalid_argument("bite::point_potential: points.size() must be a multiple of 3");
  return points.size() / 3;
}

}  // namespace

void point_potential(const Basis& basis, std::size_t npts, const double* points, double* out, const ExecOptions& opt) {
  run(basis, npts, points, nullptr, out, opt);
}

void contract_point_potential(const Basis& basis, std::size_t npts, const double* points, const double* F, double* G,
                              const ExecOptions& opt) {
  if (F == nullptr && npts * basis.nbf() != 0) throw std::invalid_argument("bite: F pointer is null");
  if (npts * basis.nbf() == 0) return;
  run(basis, npts, points, F, G, opt);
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
  run<PointMode::Hessian>(basis, npts, points, nullptr, out, opt);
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
  run<PointMode::ContractedHessian>(basis, npts, points, D, out, opt);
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

namespace {

// plan (optional, built with_gradient): derivative pair data at the packed pair index (= the position in pairs).
void gradient_run(const Basis& basis, std::span<const double> points, std::span<const double> left,
                  std::span<const double> right, std::span<double> basis_gradient, std::span<double> point_gradient,
                  const ExecOptions& opt, const Plan* plan) {
  drv::check_exec(opt, "bite::contract_point_potential_gradient");
  std::optional<Shells> own_shells;
  const Shells& S = plan ? plan->S : own_shells.emplace(basis);
  const size_t n = S.nbf, np = points.size() / 3, natom = basis_gradient.size() / 3;
  const size_t factor_size = detail::result_size({np, n});
  if (points.size() % 3 || basis_gradient.size() % 3 || point_gradient.size() != points.size() ||
      left.size() != factor_size || right.size() != factor_size)
    throw std::invalid_argument("bite::contract_point_potential_gradient: wrong point, factor or output size");
  for (const ShellView& shell : S.v) {
    if (shell.atom < 0 || static_cast<size_t>(shell.atom) >= natom)
      throw std::invalid_argument("bite::contract_point_potential_gradient: shell atom outside the output range");
    if (shell.l > kernel::deriv_max_l)
      throw std::invalid_argument("bite::contract_point_potential_gradient: shell angular momentum exceeds derivative limit");
  }
  std::fill(basis_gradient.begin(), basis_gradient.end(), 0.0);
  std::fill(point_gradient.begin(), point_gradient.end(), 0.0);
  if (np == 0 || n == 0) return;

  std::vector<ShellPair> pairs;
  const size_t chunk_cap = g_chunk_doubles.load(std::memory_order_relaxed);
  std::vector<size_t> chunks{0};
  size_t used = 0;
  for (size_t i = 0; i < S.size(); ++i)
    for (size_t j = 0; j <= i; ++j) {
      const auto a = S.v[i], b = S.v[j];
      // Approximate storage for the base pair and combined derivative view.
      const size_t cost = detail::result_size(
          {sz(a.nprim), sz(b.nprim), sz(md::nherm(a.l + b.l + 1)), 7, S.dim[i] * S.dim[j] + 8});
      if (used && cost > chunk_cap - used) {
        chunks.push_back(pairs.size());
        used = 0;
      }
      used += std::min(cost, chunk_cap);
      pairs.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
    }
  chunks.push_back(pairs.size());

  const size_t nblocks = 1 + (np - 1) / kBlock;
  const size_t partitions = std::min<size_t>(nblocks, 32);
  auto partial = detail::result_buffer({partitions, basis_gradient.size()});
  for (size_t chunk = 0; chunk + 1 < chunks.size(); ++chunk) {
    const size_t first = chunks[chunk], count = chunks[chunk + 1] - first;
    std::vector<const kernel::ShellPairData*> deriv(count, nullptr);  // null: not held by a budgeted plan
    size_t nmiss = count;
    if (plan) {
      nmiss = 0;
      for (size_t q = 0; q < count; ++q)
        if (!(deriv[q] = plan->deriv_at(first + q))) ++nmiss;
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

    drv::parallel_tasks(partitions, opt.nthreads, [&](size_t task, ThreadState& st) {
      Workspace& ws = st.ws;
      Workspace::Scope scope(ws);
      double* atom = partial.data() + task * basis_gradient.size();
      const size_t block_first = task * nblocks / partitions, block_end = (task + 1) * nblocks / partitions;
      for (size_t block = block_first; block < block_end; ++block) {
        Workspace::Scope block_scope(ws);
        const size_t g0 = block * kBlock, m = std::min(kBlock, np - g0), ld = (m + 7) & ~size_t{7};
        double* xyz = ws.alloc(3 * ld);
        for (size_t axis = 0; axis < 3; ++axis)
          for (size_t g = 0; g < ld; ++g)
            xyz[axis * ld + g] = points[3 * (g0 + (g < m ? g : 0)) + axis];
        for (size_t q = 0; q < count; ++q) {
          const auto& d = *deriv[q];
          if (d.nprim == 0) continue;
          Workspace::Scope pair_scope(ws);
          const auto [i, j] = pairs[first + q];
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
          for (size_t g = 0; g < m; ++g) {
            const double* l = left.data() + (g0 + g) * n;
            const double* r = right.data() + (g0 + g) * n;
            const double* v = block_deriv + g * sz(d.nrows);
            double grad[6]{};
            for (size_t x = 0; x < da; ++x)
              for (size_t y = 0; y < db; ++y) {
                const size_t mu = a.offset + x, nu = b.offset + y;
                const double w = l[mu] * r[nu] + (i == j ? 0.0 : l[nu] * r[mu]);
                for (size_t c = 0; c < 6; ++c) grad[c] += w * v[c * rows + x * db + y];
              }
            for (size_t axis = 0; axis < 3; ++axis) {
              atom[3 * sz(a.atom) + axis] += grad[axis];
              atom[3 * sz(b.atom) + axis] += grad[axis + 3];
              point_gradient[3 * (g0 + g) + axis] -= grad[axis] + grad[axis + 3];
            }
          }
        }
      }
    });
  }
  for (size_t task = 0; task < partitions; ++task)
    for (size_t i = 0; i < basis_gradient.size(); ++i)
      basis_gradient[i] += partial[task * basis_gradient.size() + i];
}

}  // namespace

void contract_point_potential_gradient(const Basis& basis, std::span<const double> points,
                                       std::span<const double> left, std::span<const double> right,
                                       std::span<double> basis_gradient, std::span<double> point_gradient,
                                       const ExecOptions& opt) {
  gradient_run(basis, points, left, right, basis_gradient, point_gradient, opt, nullptr);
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
    : impl_(std::make_unique<const Impl>(basis, with_gradient, opt, budget_bytes)) {}
PointPotentialPlan::~PointPotentialPlan() = default;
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
  return sizeof(double) * d + sizeof(drv::PairEnvelope) * impl_->env.size() +
         sizeof(kernel::ShellPairData) * (impl_->pd.size() + impl_->deriv.size());
}

void point_potential(const PointPotentialPlan& plan, std::size_t npts, const double* points, double* out,
                     const ExecOptions& opt) {
  const Plan& p = plan_impl(plan);
  run(p.basis, npts, points, nullptr, out, opt, &p);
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
  run(p.basis, npts, points, F, G, opt, &p);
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
  gradient_run(p.basis, points, left, right, basis_gradient, point_gradient, opt, &p);
}

void drv::set_point_potential_chunk_doubles(std::size_t doubles) {
  g_chunk_doubles.store(doubles ? doubles : kChunkDoubles, std::memory_order_relaxed);
}

}  // namespace bite
