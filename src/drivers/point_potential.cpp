// Batched point potentials A[g][mu][nu] = (mu nu | w(|r - r_g|)) and their contraction with F
// (gtoint/point_potential.hpp: algorithm, screening bound, reproducibility).
//
// Structure: shell pairs (a >= b) surviving the point-independent bound are processed in chunks of bounded
// pair-data memory; per chunk the pair data are built in parallel, then the point blocks are processed in
// parallel, each task looping over the chunk's pairs in list order. A G row / A slice is touched only by the task
// owning its point block, always in the same pair order: bit-identical for any thread count.
// Per (pair, block): R tables of every primitive pair from md::hermite_r_batch_common_alpha (SIMD across the
// points, unsummed per-point variant of the nuclear batch), scaled by 2 pi / p_k and permuted to the box layout of
// the pair data, then kernel::hermite_apply gives the contracted (spherical) AO block of every point.
#include "gtoint/point_potential.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "drivers/contracted_detail.hpp"
#include "drivers/parallel.hpp"
#include "drivers/screening.hpp"
#include "integrals/kernels.hpp"
#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"
#include "md/hermite_box.hpp"

namespace gtoint {
namespace {

using drv::ThreadState;
using drv::ctr::Shells;
using kernel::Workspace;
using std::size_t;

constexpr size_t kBlock = 128;                       // points per task
constexpr size_t kChunkDoubles = size_t{1} << 25;    // estimated pair-data doubles built at a time (256 MiB)
constexpr double kPi = 3.14159265358979323846;

inline size_t sz(int n) { return static_cast<size_t>(n); }

struct PairInfo {
  std::uint32_t i, j;
  drv::PairEnvelope env;
};

// perm[box_index(L,t,u,v)] = herm_index(t,u,v): batch R tables are in herm order, pair data E in box order.
const std::vector<int>& box_to_herm(int L) {
  static const auto tab = [] {
    std::array<std::vector<int>, 2 * max_angular_momentum + 1> t;
    for (int l = 0; l <= 2 * max_angular_momentum; ++l) {
      t[sz(l)].resize(sz(md::nherm(l)));
      for (int a = 0; a <= l; ++a)
        for (int b = 0; b <= l - a; ++b)
          for (int c = 0; c <= l - a - b; ++c) t[sz(l)][sz(md::box_index(l, a, b, c))] = md::herm_index(a, b, c);
    }
    return t;
  }();
  return tab[sz(L)];
}

// |A[g][mu][nu]| <= S min(2 sqrt(p/pi), 1/|P - r_g|) (see header)
inline double pair_bound(const drv::PairEnvelope& e, const double* c) {
  const double dx = e.P[0] - c[0], dy = e.P[1] - c[1], dz = e.P[2] - c[2];
  const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
  const double cap = 2.0 * std::sqrt(e.p / kPi);
  return e.S * (r * cap > 1.0 ? 1.0 / r : cap);
}

// F == nullptr: dense out[g][mu][nu]; else out = G[g][mu].
void run(const Basis& basis, size_t npts, const double* pts, const double* F, double* out, const ExecOptions& opt) {
  const Shells S(basis);
  const size_t n = S.nbf, ns = S.size();
  const bool dense = F == nullptr;
  const size_t ldo = dense ? n * n : n;
  drv::ctr::require_ptr(pts, npts, "points");
  drv::ctr::require_ptr(out, npts * ldo, "output");
  if (!dense) drv::ctr::require_ptr(F, npts * n, "F");
  const double tau = drv::ctr::screen_threshold(opt);
  const size_t nblk = (npts + kBlock - 1) / kBlock;
  if (npts == 0 || n == 0) return;

  // zero the output, global max |F| (max is order independent)
  std::vector<double> fblk(nblk, 0.0);
  drv::parallel_for(nblk, opt.nthreads, [&](size_t b, ThreadState&) {
    const size_t g0 = b * kBlock, g1 = std::min(npts, g0 + kBlock);
    std::fill(out + g0 * ldo, out + g1 * ldo, 0.0);
    if (!dense)
      for (size_t k = g0 * n; k < g1 * n; ++k) fblk[b] = std::max(fblk[b], std::fabs(F[k]));
  });
  const double fglob = dense ? 1.0 : *std::max_element(fblk.begin(), fblk.end());

  // significant pairs (point-independent bound), natural order
  std::vector<drv::Envelope> env(ns);
  for (size_t s = 0; s < ns; ++s) env[s] = drv::shell_envelope(S.v[s], S.ang);
  std::vector<PairInfo> pairs;
  std::vector<size_t> chunk{0};
  size_t acc = 0;
  for (size_t i = 0; i < ns; ++i)
    for (size_t j = 0; j <= i; ++j) {
      const drv::PairEnvelope pe = drv::pair_envelope(env[i], env[j]);
      if (tau > 0.0 && pe.S * 2.0 * std::sqrt(pe.p / kPi) * fglob < tau) continue;
      pairs.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), pe});
      acc += sz(S.v[i].nprim * S.v[j].nprim * md::nherm(S.v[i].l + S.v[j].l)) * (S.dim[i] * S.dim[j] + 4);
      if (acc >= kChunkDoubles) {
        chunk.push_back(pairs.size());
        acc = 0;
      }
    }
  if (chunk.back() != pairs.size()) chunk.push_back(pairs.size());

  const double omega = opt.omega;
  for (size_t c = 0; c + 1 < chunk.size(); ++c) {
    const size_t c0 = chunk[c], c1 = chunk[c + 1];
    // shortcut: pair data are rebuilt per call and chunk; a caller-held pair table would save it across SCF steps.
    std::vector<drv::PooledArena> arena(static_cast<size_t>(drv::resolve_threads(opt.nthreads)));
    std::vector<kernel::ShellPairData> pd(c1 - c0);
    drv::parallel_for(c1 - c0, opt.nthreads, [&](size_t q, ThreadState& st) {
      const PairInfo& p = pairs[c0 + q];
      pd[q] = kernel::make_shell_pair_data(S.v[p.i], S.v[p.j], S.ang, *arena[static_cast<size_t>(st.tid)]);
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
      st.ibuf.resize(kBlock);
      std::uint32_t* idx = st.ibuf.data();
      for (size_t q = c0; q < c1; ++q) {
        const PairInfo& pi = pairs[q];
        const kernel::ShellPairData& d = pd[q - c0];
        if (d.nprim == 0) continue;
        size_t m = 0;
        for (size_t i = 0; i < nb; ++i) {
          if (tau > 0.0) {
            double bnd = pair_bound(pi.env, pts + 3 * (g0 + i));
            if (fsh) bnd *= std::max(fsh[i * ns + pi.i], fsh[i * ns + pi.j]);
            if (bnd < tau) continue;
          }
          idx[m++] = static_cast<std::uint32_t>(i);
        }
        if (m == 0) continue;

        Workspace::Scope s2(ws);
        const int L = d.L, nh = d.nherm, nk = d.nprim, nrows = d.nrows;
        const size_t ldh = sz(nk) * sz(nh), ldr = (m + 7) & ~size_t{7};
        double* Vh = ws.alloc(m * ldh);
        double* R = ws.alloc(sz(nh) * ldr);
        double* scr = ws.alloc(md::hermite_r_batch_scratch_size(L));
        double* PCx = ws.alloc(m);
        double* PCy = ws.alloc(m);
        double* PCz = ws.alloc(m);
        const int* perm = box_to_herm(L).data();
        for (int k = 0; k < nk; ++k) {
          for (size_t j = 0; j < m; ++j) {
            const double* r = pts + 3 * (g0 + idx[j]);
            PCx[j] = d.Px[k] - r[0];
            PCy[j] = d.Py[k] - r[1];
            PCz[j] = d.Pz[k] - r[2];
          }
          md::hermite_r_batch_common_alpha(L, m, d.p[k], PCx, PCy, PCz, omega, R, ldr, scr);
          const double s = 2.0 * kPi / d.p[k];
          for (size_t j = 0; j < m; ++j) {
            double* v = Vh + j * ldh + sz(k) * sz(nh);
            for (int h = 0; h < nh; ++h) v[h] = s * R[sz(perm[h]) * ldr + j];
          }
        }
        // shortcut: hermite_apply is a plain loop nest (m x nprim*nherm x nrows); a dgemm would be faster for big blocks.
        double* A = ws.alloc_zero(m * sz(nrows));
        kernel::hermite_apply(d, m, Vh, ldh, A);

        const size_t oa = S.v[pi.i].offset, ob = S.v[pi.j].offset, da = S.dim[pi.i], db = S.dim[pi.j];
        const bool diag = pi.i == pi.j;
        for (size_t j = 0; j < m; ++j) {
          const size_t g = g0 + idx[j];
          const double* a = A + j * sz(nrows);
          if (dense) {
            double* o = out + g * ldo;
            for (size_t x = 0; x < da; ++x)
              for (size_t y = 0; y < (diag ? x + 1 : db); ++y) {
                const double v = a[x * db + y];
                o[(oa + x) * n + ob + y] = v;
                o[(ob + y) * n + oa + x] = v;
              }
          } else {
            // shortcut: per-point matrix-vector products; batching the points into one small gemm would be faster.
            const double* f = F + g * n;
            double* G = out + g * n;
            for (size_t x = 0; x < da; ++x) {
              double s = 0.0;
              for (size_t y = 0; y < db; ++y) s += a[x * db + y] * f[ob + y];
              G[oa + x] += s;
            }
            if (!diag)
              for (size_t y = 0; y < db; ++y) {
                double s = 0.0;
                for (size_t x = 0; x < da; ++x) s += a[x * db + y] * f[oa + x];
                G[ob + y] += s;
              }
          }
        }
      }
    });
  }
}

size_t npoints(std::span<const double> points) {
  if (points.size() % 3 != 0) throw std::invalid_argument("gtoint::point_potential: points.size() must be a multiple of 3");
  return points.size() / 3;
}

}  // namespace

void point_potential(const Basis& basis, std::size_t npts, const double* points, double* out, const ExecOptions& opt) {
  run(basis, npts, points, nullptr, out, opt);
}

void contract_point_potential(const Basis& basis, std::size_t npts, const double* points, const double* F, double* G,
                              const ExecOptions& opt) {
  if (F == nullptr && npts * basis.nbf() != 0) throw std::invalid_argument("gtoint: F pointer is null");
  if (npts * basis.nbf() == 0) return;
  run(basis, npts, points, F, G, opt);
}

std::vector<double> point_potential(const Basis& basis, std::span<const double> points, const ExecOptions& opt) {
  const size_t np = npoints(points);
  std::vector<double> r(np * basis.nbf() * basis.nbf());
  point_potential(basis, np, points.data(), r.data(), opt);
  return r;
}

std::vector<double> contract_point_potential(const Basis& basis, std::span<const double> points,
                                             std::span<const double> F, const ExecOptions& opt) {
  const size_t np = npoints(points);
  if (F.size() != np * basis.nbf())
    throw std::invalid_argument("gtoint::contract_point_potential: F.size() must be npts * nbf");
  std::vector<double> r(np * basis.nbf());
  contract_point_potential(basis, np, points.data(), F.data(), r.data(), opt);
  return r;
}

}  // namespace gtoint
