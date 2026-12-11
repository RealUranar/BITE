// Hessian accumulator for translationally invariant TWO-centre classes X(A - B) contracted with fixed weights
// (internal header; bite/hessians.hpp). Used by overlap_hessian / kinetic_hessian (hessian_1e.cpp); it fits any
// class whose shell-pair block depends on the centre difference only (e.g. (P|Q)).
//
// For a shell pair (i on atom a, j on atom b != a) with h = sum w d2X/dA_u dA_v (6 components, u <= v):
//     H[a a] += h,  H[b b] += h,  H[a b] = H[b a] -= h;   pairs on one atom contribute nothing.
// Determinism: one task per atom pair (a > b) that has shells on both atoms; the task sums its shell pairs
// (i in a, j in b, both in basis order) into its own slot of six doubles, independent of the thread that runs it.
// The 3 natom x 3 natom result is assembled serially from the slots in a fixed order, every off-diagonal element
// written together with its mirror image (exact symmetry). Memory: 3 natom^2 doubles of slots.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"
#include "drivers/parallel.hpp"

namespace bite::drv {

/// Component index of (u, v) in the 6-vector xx, xy, xz, yy, yz, zz.
inline constexpr int kHessSym[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};

/// Assembles out[3 natom][3 natom] (overwritten) from slots hp[a (a - 1) / 2 + b][6], a > b.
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
          const double x = -h[kHessSym[u][v]];
          out[(3 * a + u) * n3 + 3 * b + v] = x;
          out[(3 * b + v) * n3 + 3 * a + u] = x;
        }
    }
  for (std::size_t a = 0; a < natom; ++a)
    for (std::size_t u = 0; u < 3; ++u)
      for (std::size_t v = 0; v < 3; ++v) out[(3 * a + u) * n3 + 3 * a + v] = diag[6 * a + kHessSym[u][v]];
}

/// pair_h(i, j, st, h): h[0..5] += sum_{mu in i, nu in j} w_{mu nu} d2X_{mu nu}/dA_u dA_v for shell i (centre A,
/// atom a) and shell j (atom b < a); the weights of both orders (mu nu) and (nu mu) are the caller's business.
/// Shell atoms must already be checked (0 <= atom < natom). out: 9 natom^2 doubles, overwritten.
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
