// Nuclear-Hessian accumulator shared by the second-derivative drivers (internal header, bite/hessians.hpp).
//
// Layout of the result: out[(3 A + x) * 3 natom + 3 B + y], 3 natom x 3 natom row-major, exactly symmetric.
//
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
#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "drivers/parallel.hpp"

namespace bite::drv {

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

}  // namespace bite::drv
