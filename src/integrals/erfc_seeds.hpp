// Batched erfc Hermite seeds of all primitive pairs of a shell-pair x shell (internal header).
#pragma once

#include <cmath>
#include <cstddef>

#include "integrals/workspace.hpp"
#include "md/hermite_box.hpp"

namespace gtoint::kernel {

/// omega < 0: g[(k*nq + kk)*(L+1) + m] = md::hermite_seeds_scaled(L, p_k q_kk / (p_k + q_kk), R2_k, omega,
/// pref / (p_k q_kk) sqrt(1/(p_k + q_kk)))[m] for all k < np, kk < nq (R2_k = R2k[k], or R2c if R2k is null),
/// bit-identical to those scalar calls but vectorised across the pairs (math::boys_erfc_batch). Allocated from
/// ws (the caller's scope). omega >= 0: nullptr (the callers keep their scalar / plain-Boys paths).
inline const double* erfc_seeds_all(const double* p, int np, const double* q, int nq, const double* R2k, double R2c,
                                    double pref, int L, double omega, Workspace& ws) {
  if (!(omega < 0.0)) return nullptr;
  const std::size_t n = static_cast<std::size_t>(np) * static_cast<std::size_t>(nq);
  const std::size_t ns = static_cast<std::size_t>(L) + 1;
  double* al = ws.alloc(3 * n + n * ns);
  double* r2 = al + n;
  double* sc = r2 + n;
  double* g = sc + n;
  std::size_t i = 0;
  for (int k = 0; k < np; ++k)
    for (int kk = 0; kk < nq; ++kk, ++i) {
      const double pk = p[k], qk = q[kk];
      const double s = 1.0 / (pk + qk);
      al[i] = pk * qk * s;
      r2[i] = R2k ? R2k[k] : R2c;
      sc[i] = pref / (pk * qk) * std::sqrt(s);
    }
  md::hermite_seeds_scaled_erfc_batch(L, n, al, r2, omega, sc, g, ns);
  return g;
}

}  // namespace gtoint::kernel
