// Nuclear-Hessian accumulation shared by the second-derivative drivers (internal header, bite/hessians.hpp).
//
// Layout of the result: out[(3 A + x) * 3 natom + 3 B + y], 3 natom x 3 natom row-major, exactly symmetric.
// Two schemes, both bit-identical for every thread count:
//   (1) HessianAccumulator: fixed chunks of work items, one upper-triangle buffer per chunk. General: any
//       number of centres, contributions on arbitrary atom pairs. coulomb_2c_hessian, coulomb_3c_hessian,
//       nuclear_hessian.
//   (2) hessian_2c_invariant: one task per atom pair with a slot of six doubles. Only for two-centre classes
//       X(A - B) (contributions h, -h on one atom pair). overlap_hessian, kinetic_hessian.
// Why (2) is not expressed through (1): (1) sums an element first within a chunk, then over the chunks
// ((h1 + h2) + (h3 + h4)); (2) sums the diagonal blocks atom pair by atom pair (((h1 + h2) + h3) + h4) and
// writes the off-diagonal blocks as -h directly (no 0 + -h: the sign of a zero is kept). The two orders differ
// in the last bits, and (1) can only reproduce (2) with one chunk per item (memory 9 natom^2 / 2 per atom
// pair) or a single chunk (no parallelism). (2) also needs 3 natom^2 doubles against up to kMaxChunks upper
// triangles. Moving the one-electron drivers to (1), or coulomb_2c_hessian (also of form (2)) to (2), would
// change their results in the last bits; both stay as introduced.
//
// Component order of a symmetric 3 x 3 block given as six numbers: xx, xy, xz, yy, yz, zz (kernel::kHessComp,
// inverse kernel::kHessSym; integrals/deriv_kernels.hpp). sym9() expands it.
//
// ---- (1) HessianAccumulator --------------------------------------------------------------------------------
// Reproducibility: the work items of a driver (shell tuples, in a fixed order) are cut into FIXED chunks of
// about equal estimated cost. The cut depends on the item costs and natom only, never on the thread count.
// Every chunk adds its items, in item order, into its own upper-triangle buffer; finish() sums the buffers in
// chunk order (element by element, rows in parallel) and mirrors the upper triangle into the lower one
// (bit-identical mirror elements). Which thread runs a chunk does not matter, so the result is bit-identical
// for every thread count (the scheme of build_jk / coulomb_4c_gradient, with a Hessian buffer per chunk
// instead of a gradient slot per task).
//
// Use:
//   HessianAccumulator acc(natom, cost);                          // cost[i]: estimated cost of item i
//   parallel_tasks(acc.nchunk(), nthreads, [&](size_t k, ThreadState& st) {
//     double* s = acc.slot(k);                                    // zeroed here: call once per chunk
//     for (size_t i = acc.begin(k); i < acc.end(k); ++i) { ... acc.add_self(s, A, blk); acc.add_pair(s, A, B, blk); }
//   });
//   acc.finish(out, nthreads);
// Contributions are 3 x 3 blocks of the full Hessian:
//   add_self(s, A, blk)     H[A][A] += blk         blk symmetric, only x <= y is read (d2/dC dC of one centre C)
//   add_pair(s, A, B, blk)  H[A][B] += blk and H[B][A] += blk^T  (mixed term d2/dC1 dC2 of two different centres,
//                           C1 on atom A, C2 on atom B; A == B allowed: H[A][A] += blk + blk^T)
// Memory: nchunk upper triangles of 3 natom (3 natom + 1) / 2 doubles, nchunk <= kMaxChunks and capped so that
// they stay below kBudgetDoubles (natom > ~400 means fewer than 128 chunks, hence less parallelism).
//
// ---- (2) hessian_2c_invariant ------------------------------------------------------------------------------
// For a translationally invariant TWO-centre class X(A - B) contracted with fixed weights and a shell pair
// (i on atom a, j on atom b != a) with h = sum w d2X/dA_u dA_v (6 components, u <= v):
//     H[a a] += h,  H[b b] += h,  H[a b] = H[b a] -= h;   pairs on one atom contribute nothing.
// One task per atom pair (a > b) that has shells on both atoms; the task sums its shell pairs (i in a, j in b,
// both in basis order) into its own slot of six doubles, independent of the thread that runs it. The result is
// assembled serially from the slots in a fixed order, every off-diagonal element written together with its
// mirror image. Memory: 3 natom^2 doubles of slots.
#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"
#include "drivers/parallel.hpp"
#include "integrals/deriv_kernels.hpp"

namespace bite::drv {

/// b9 (3 x 3 row-major) = m * the symmetric block c6 (xx, xy, xz, yy, yz, zz).
inline void sym9(const double* c6, double m, double* b9) noexcept {
  for (int u = 0; u < 3; ++u)
    for (int v = 0; v < 3; ++v) b9[3 * u + v] = m * c6[kernel::kHessSym[u][v]];
}

class HessianAccumulator {
 public:
  static constexpr std::size_t kMaxChunks = 128;
  static constexpr std::size_t kBudgetDoubles = std::size_t{1} << 24;  // 128 MiB of chunk buffers at most

  /// natom >= 0 atoms; cost[i] >= 0: estimated cost of item i. Items are visited in index order.
  HessianAccumulator(int natom, std::span<const double> cost)
      : n_(3 * static_cast<std::size_t>(natom > 0 ? natom : 0)), tri_(n_ * (n_ + 1) / 2), row_(n_) {
    if (natom < 0) throw std::invalid_argument("bite: natom must be >= 0");
    for (std::size_t r = 0; r < n_; ++r) row_[r] = r * n_ - r * (r + 1) / 2;  // packed (r, c) = row_[r] + c, c >= r
    const std::size_t nitem = cost.size();
    std::size_t nchunk = 0;
    if (nitem > 0 && tri_ > 0) nchunk = std::min({nitem, kMaxChunks, std::max<std::size_t>(1, kBudgetDoubles / tri_)});
    bounds_.assign(nchunk + 1, nitem);
    if (nchunk > 0) {
      double total = 0.0;
      for (double c : cost) total += c;
      bounds_[0] = 0;
      std::size_t k = 1;
      double acc = 0.0;
      // chunk k - 1 ends after the item that reaches k / nchunk of the total cost (every chunk non-empty)
      for (std::size_t i = 0; i < nitem && k < nchunk; ++i) {
        acc += cost[i];
        if (acc >= total * static_cast<double>(k) / static_cast<double>(nchunk) || nitem - (i + 1) == nchunk - k)
          bounds_[k++] = i + 1;
      }
      buf_.reset(new double[nchunk * tri_]);  // zeroed per chunk by slot() (first touch by the working thread)
    }
  }

  std::size_t nchunk() const noexcept { return bounds_.size() - 1; }
  std::size_t begin(std::size_t k) const noexcept { return bounds_[k]; }
  std::size_t end(std::size_t k) const noexcept { return bounds_[k + 1]; }

  /// Upper-triangle buffer of chunk k, zeroed by this call (call it once per chunk, before adding).
  double* slot(std::size_t k) noexcept {
    double* s = buf_.get() + k * tri_;
    std::fill(s, s + tri_, 0.0);
    return s;
  }

  void add_self(double* s, int A, const double* blk) const noexcept {
    const std::size_t a = 3 * static_cast<std::size_t>(A);
    for (std::size_t x = 0; x < 3; ++x)
      for (std::size_t y = x; y < 3; ++y) s[at(a + x, a + y)] += blk[3 * x + y];
  }
  void add_pair(double* s, int A, int B, const double* blk) const noexcept {
    const std::size_t a = 3 * static_cast<std::size_t>(A), b = 3 * static_cast<std::size_t>(B);
    if (A < B) {
      for (std::size_t x = 0; x < 3; ++x)
        for (std::size_t y = 0; y < 3; ++y) s[at(a + x, b + y)] += blk[3 * x + y];
    } else if (A > B) {
      for (std::size_t x = 0; x < 3; ++x)
        for (std::size_t y = 0; y < 3; ++y) s[at(b + y, a + x)] += blk[3 * x + y];
    } else {
      for (std::size_t x = 0; x < 3; ++x)
        for (std::size_t y = x; y < 3; ++y) s[at(a + x, a + y)] += blk[3 * x + y] + blk[3 * y + x];
    }
  }

  /// out (9 natom^2 doubles, overwritten) = sum of the chunk buffers in chunk order, mirrored. Every chunk's
  /// slot() must have been called. Rows are summed in parallel; the per-element order is fixed.
  void finish(double* out, int nthreads) const {
    const std::size_t n = n_, nk = nchunk();
    parallel_for(n, nthreads, [&](std::size_t r, ThreadState&) {
      double* o = out + r * n;
      std::fill(o + r, o + n, 0.0);
      for (std::size_t k = 0; k < nk; ++k) {
        const double* s = buf_.get() + k * tri_ + row_[r];
        for (std::size_t c = r; c < n; ++c) o[c] += s[c];
      }
      for (std::size_t c = r + 1; c < n; ++c) out[c * n + r] = o[c];
    });
  }

 private:
  std::size_t at(std::size_t r, std::size_t c) const noexcept { return row_[r] + c; }  // r <= c
  std::size_t n_, tri_;
  std::vector<std::size_t> row_;
  std::vector<std::size_t> bounds_;
  std::unique_ptr<double[]> buf_;
};

/// Scheme (2): assembles out[3 natom][3 natom] (overwritten) from slots hp[a (a - 1) / 2 + b][6], a > b.
inline void assemble_hessian_2c(std::size_t natom, const double* hp, double* out) {
  const std::size_t n3 = 3 * natom;
  std::fill(out, out + n3 * n3, 0.0);
  std::vector<double> diag(6 * natom, 0.0);
  for (std::size_t a = 1; a < natom; ++a)
    for (std::size_t b = 0; b < a; ++b) {
      const double* h = hp + 6 * (a * (a - 1) / 2 + b);
      for (std::size_t c = 0; c < 6; ++c) {
        diag[6 * a + c] += h[c];
        diag[6 * b + c] += h[c];
      }
      for (std::size_t u = 0; u < 3; ++u)
        for (std::size_t v = 0; v < 3; ++v) {
          const double x = -h[kernel::kHessSym[u][v]];
          out[(3 * a + u) * n3 + 3 * b + v] = x;
          out[(3 * b + v) * n3 + 3 * a + u] = x;
        }
    }
  for (std::size_t a = 0; a < natom; ++a)
    for (std::size_t u = 0; u < 3; ++u)
      for (std::size_t v = 0; v < 3; ++v) out[(3 * a + u) * n3 + 3 * a + v] = diag[6 * a + kernel::kHessSym[u][v]];
}

/// Scheme (2). pair_h(i, j, st, h): h[0..5] += sum_{mu in i, nu in j} w_{mu nu} d2X_{mu nu}/dA_u dA_v for shell i
/// (centre A, atom a) and shell j (atom b < a); the weights of both orders (mu nu) and (nu mu) are the caller's
/// business. Shell atoms must already be checked (0 <= atom < natom). out: 9 natom^2 doubles, overwritten.
template <class PairH>
void hessian_2c_invariant(const Basis& basis, int natom, double* out, const ExecOptions& opt, PairH&& pair_h) {
  const std::size_t N = static_cast<std::size_t>(natom);
  if (N == 0) return;
  std::vector<std::vector<std::size_t>> on(N);
  std::vector<double> cost(N, 0.0);
  for (std::size_t s = 0; s < basis.nshell(); ++s) {
    const ShellView v = basis.shell(s);
    on[static_cast<std::size_t>(v.atom)].push_back(s);
    cost[static_cast<std::size_t>(v.atom)] += shell_cost(v);
  }
  struct T {
    unsigned a, b;
    double cost;
  };
  std::vector<T> tasks;
  for (std::size_t a = 1; a < N; ++a)
    for (std::size_t b = 0; b < a; ++b)
      if (!on[a].empty() && !on[b].empty())
        tasks.push_back({static_cast<unsigned>(a), static_cast<unsigned>(b), cost[a] * cost[b]});
  // largest first (load balance only: every task writes its own slot, so the order does not affect the result)
  std::stable_sort(tasks.begin(), tasks.end(), [](const T& x, const T& y) { return x.cost > y.cost; });
  std::vector<double> hp(3 * N * (N - 1), 0.0);
  parallel_tasks(tasks.size(), opt.nthreads, [&](std::size_t t, ThreadState& st) {
    const std::size_t a = tasks[t].a, b = tasks[t].b;
    double* h = hp.data() + 6 * (a * (a - 1) / 2 + b);
    for (std::size_t i : on[a])
      for (std::size_t j : on[b]) pair_h(i, j, st, h);
  });
  assemble_hessian_2c(N, hp.data(), out);
}

}  // namespace bite::drv
