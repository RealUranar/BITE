// Shared helpers of the density-contracted drivers (contracted_3c.cpp, density_fit.cpp, jk_direct.cpp);
// internal header.
//
// Replicated minimally from drivers.cpp (file-local there): the shell table (Shells), screen_threshold,
// the shell-pair / one-centre data tables (PairTable / OneCentreTable). Same construction: data built in
// parallel into one arena per thread; the data do not depend on which thread built them.
//
// New here:
//   * fixed_chunks(cost, nchunk): contiguous partition of a cost sequence into about nchunk pieces of
//     equal cost. Depends only on the costs (NOT on the thread count), so a chunk always contains the same
//     work and is processed in the same order.
//   * OrderedFold: partial results of the chunks (one buffer per chunk in flight) are added into the
//     target in chunk order 0, 1, 2, ... as soon as all earlier chunks are done, so the summation order
//     -- and hence every bit of the result -- is independent of the thread count. Buffers are recycled
//     (a few per thread alive at a time).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "drivers/parallel.hpp"
#include "drivers/screening.hpp"
#include "bite/basis.hpp"
#include "bite/drivers.hpp"
#include "integrals/kernels.hpp"

namespace bite::drv::ctr {

using std::size_t;

struct Shells {
  std::vector<ShellView> v;
  std::vector<size_t> dim;
  size_t nbf = 0;
  size_t maxdim = 0;
  Angular ang;

  explicit Shells(const Basis& b) : ang(b.angular()) {
    v.reserve(b.nshell());
    dim.reserve(b.nshell());
    for (size_t i = 0; i < b.nshell(); ++i) {
      v.push_back(b.shell(i));
      dim.push_back(static_cast<size_t>(kernel::block_dim(v.back(), ang)));
      maxdim = std::max(maxdim, dim.back());
    }
    nbf = b.nbf();
  }
  size_t size() const { return v.size(); }
  /// Relative cost weight of a shell; the estimated cost of a shell tuple is the product of its shells'
  /// weights (drv::shell_cost, fitted to measured kernel times: ~1.7x per unit of angular momentum,
  /// about linear in the primitives plus a per-contraction overhead).
  double cost(size_t i) const { return drv::shell_cost(v[i]); }
};

inline void require_same_angular(const Shells& a, const Shells& b) {
  if (a.ang != b.ang)
    throw std::invalid_argument("bite: bases combined in one call must have the same Angular (cartesian/spherical)");
}

inline void require_ptr(const void* p, size_t n, const char* what) {
  if (n != 0 && p == nullptr) throw std::invalid_argument(std::string("bite: ") + what + " pointer is null");
}

/// Effective screening threshold: 0 = screening off.
inline double screen_threshold(const ExecOptions& opt) {
  const Screening& s = opt.screening;
  return (s.enabled && s.threshold > 0.0 && std::isfinite(s.threshold)) ? s.threshold : 0.0;
}

struct PairIJ {
  std::uint32_t i, j;
};

/// kernel::ShellPairData of a list of pairs (+ exact Schwarz factors on request).
struct PairTable {
  std::vector<PooledArena> arena;
  std::vector<kernel::ShellPairData> d;
  std::vector<double> q;
  PairTable(const Shells& O, const std::vector<PairIJ>& pairs, int nthreads, bool want_q, double omega)
      : d(pairs.size()), q(want_q ? pairs.size() : 0) {
    arena.resize(static_cast<size_t>(resolve_threads(nthreads)));
    parallel_for(pairs.size(), nthreads, [&](size_t p, ThreadState& st) {
      d[p] = kernel::make_shell_pair_data(O.v[pairs[p].i], O.v[pairs[p].j], O.ang, *arena[static_cast<size_t>(st.tid)]);
      if (want_q) q[p] = schwarz_pair(d[p], omega, st.ws);
    });
  }
};

/// One-centre (auxiliary) data of every shell (+ Schwarz factors on request).
struct OneCentreTable {
  std::vector<PooledArena> arena;
  std::vector<kernel::ShellPairData> d;
  std::vector<double> q;
  OneCentreTable(const Shells& s, int nthreads, bool want_q, double omega) : d(s.size()), q(want_q ? s.size() : 0) {
    arena.resize(static_cast<size_t>(resolve_threads(nthreads)));
    parallel_for(s.size(), nthreads, [&](size_t k, ThreadState& st) {
      d[k] = kernel::make_one_centre_data(s.v[k], s.ang, *arena[static_cast<size_t>(st.tid)]);
      if (want_q) q[k] = schwarz_aux(d[k], omega, st.ws);
    });
  }
};

/// Boundaries b[0] = 0 < b[1] < ... < b[m] = cost.size() of about nchunk contiguous pieces of roughly
/// equal total cost (a piece ends once it reaches total / nchunk). Thread-count independent.
inline std::vector<size_t> fixed_chunks(const std::vector<double>& cost, size_t nchunk) {
  std::vector<size_t> b{0};
  if (cost.empty()) return b;
  double total = 0.0;
  for (double c : cost) total += c;
  const double target = total / static_cast<double>(std::max<size_t>(nchunk, 1));
  double acc = 0.0;
  for (size_t i = 0; i < cost.size(); ++i) {
    acc += cost[i];
    if (acc >= target || i + 1 == cost.size()) {
      b.push_back(i + 1);
      acc = 0.0;
    }
  }
  return b;
}

/// Ordered reduction of per-chunk buffers of `len` doubles into `target` (see header).
class OrderedFold {
 public:
  OrderedFold(size_t nchunks, size_t len, double* target) : len_(len), target_(target), slot_(nchunks, nullptr) {}

  /// A zeroed buffer of len doubles. A new buffer is allocated (and its pages faulted in) outside the lock: under
  /// it, every thread handing in or taking a buffer waited for the page faults of another's allocation.
  double* acquire() {
    double* b = nullptr;
    {
      std::lock_guard<std::mutex> lk(m_);
      if (!free_.empty()) {
        b = free_.back();
        free_.pop_back();
      }
    }
    if (b) {
      std::fill(b, b + len_, 0.0);
      return b;
    }
    auto fresh = std::make_unique<double[]>(len_);  // value-initialised: zero
    b = fresh.get();
    std::lock_guard<std::mutex> lk(m_);
    store_.push_back(std::move(fresh));
    return b;
  }

  /// Hands in the finished buffer of chunk c; folds every chunk whose predecessors are all folded. One
  /// thread at a time folds (outside the lock, so other threads only deposit their buffer and go on); it
  /// keeps folding while the next chunk in order is available. The order of the additions is fixed.
  void submit(size_t c, double* buf) {
    std::unique_lock<std::mutex> lk(m_);
    slot_[c] = buf;
    if (folding_) return;  // the active folder picks it up when its turn comes
    folding_ = true;
    while (next_ < slot_.size() && slot_[next_] != nullptr) {
      double* s = slot_[next_];
      lk.unlock();
      for (size_t i = 0; i < len_; ++i) target_[i] += s[i];
      lk.lock();
      free_.push_back(s);
      slot_[next_] = nullptr;
      ++next_;
    }
    folding_ = false;
  }

  bool complete() const { return next_ == slot_.size(); }

 private:
  size_t len_;
  double* target_;
  std::mutex m_;
  std::vector<double*> slot_;
  size_t next_ = 0;
  bool folding_ = false;
  std::vector<std::unique_ptr<double[]>> store_;
  std::vector<double*> free_;
};

inline bool nonsymmetric(const double* D, size_t n) {
  for (size_t a = 0; a < n; ++a)
    for (size_t b = 0; b < a; ++b)
      if (D[a * n + b] != D[b * n + a]) return true;
  return false;
}

// The first ndens planes hold the symmetric parts. Additional planes hold only the nonzero
// antisymmetric parts, in density order. J uses the first ndens planes and K uses all of them.
// shortcut: a non-symmetric density costs a second K plane and four more K updates per integral (backlog row 3;
// one loop over the block for both parts was tried on 2026-12-11 and gave no speed-up).
struct JKDensityParts {
  static constexpr size_t symmetric_only = SIZE_MAX;
  size_t count;
  std::vector<double> values;
  std::vector<size_t> antisymmetric_planes;

  JKDensityParts(const double* D, size_t ndens, size_t n, bool need_antisymmetric) : count(ndens) {
    const size_t n2 = n * n;
    if (need_antisymmetric)
      for (size_t d = 0; d < ndens; ++d)
        if (nonsymmetric(D + d * n2, n)) {
          if (antisymmetric_planes.empty()) antisymmetric_planes.assign(ndens, symmetric_only);
          antisymmetric_planes[d] = count++;
        }
    values.resize(count * n2);
    for (size_t d = 0; d < ndens; ++d) {
      const size_t plane = antisymmetric_plane(d);
      double* const symmetric = values.data() + d * n2;
      double* const antisymmetric = plane == symmetric_only ? nullptr : values.data() + plane * n2;
      const double* const original = D + d * n2;
      // two loops: with the null test inside, clang (x86-64-v3) vectorises the antisymmetric store as a masked
      // store (vmaskmovpd) with an all-false mask to the null pointer, a microcode assist per vector on Intel
      // (2026-12-13, I73: 1.4 ms instead of 0.07 ms for nbf 280, every JK call)
      if (antisymmetric) {
        for (size_t a = 0; a < n; ++a)
          for (size_t b = 0; b < n; ++b) {
            const double ab = original[a * n + b], ba = original[b * n + a];
            symmetric[a * n + b] = 0.5 * (ab + ba);
            antisymmetric[a * n + b] = 0.5 * (ab - ba);
          }
      } else {
        for (size_t a = 0; a < n; ++a)
          for (size_t b = 0; b < n; ++b) symmetric[a * n + b] = 0.5 * (original[a * n + b] + original[b * n + a]);
      }
    }
  }

  size_t antisymmetric_plane(size_t d) const noexcept {
    return antisymmetric_planes.empty() ? symmetric_only : antisymmetric_planes[d];
  }
};

}  // namespace bite::drv::ctr
