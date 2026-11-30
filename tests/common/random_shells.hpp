// Deterministic random shell / basis generators for tests (header-only).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include "common/portable_random.hpp"
#include <vector>

#include "bite/basis.hpp"

namespace bite::testing {

struct ShellSpec {
  int l;
  int nprim;
  int ncontr;
};

/// Exponents log-uniform in [0.08, 60], pairwise ratio at least 5% apart; coefficients in
/// [-1,1] with |c| >= 0.05; centre uniform in [-box, box]^3.
inline Shell random_shell(std::mt19937_64& rng, int l, int nprim, int ncontr, double box = 2.0) {
  bite::testing::uniform_real_distribution<double> ulog(std::log(0.08), std::log(60.0));
  bite::testing::uniform_real_distribution<double> uc(-1.0, 1.0);
  bite::testing::uniform_real_distribution<double> ux(-box, box);
  Shell s;
  s.l = l;
  s.ncontr = ncontr;
  while (static_cast<int>(s.exponents.size()) < nprim) {
    const double a = std::exp(ulog(rng));
    bool ok = true;
    for (double b : s.exponents)
      if (std::max(a, b) / std::min(a, b) < 1.05) { ok = false; break; }
    if (ok) s.exponents.push_back(a);
  }
  s.coefficients.resize(static_cast<std::size_t>(nprim) * static_cast<std::size_t>(ncontr));
  for (double& c : s.coefficients) {
    do { c = uc(rng); } while (std::abs(c) < 0.05);
  }
  s.center = {ux(rng), ux(rng), ux(rng)};
  return s;
}

/// For a spec that is itself drawn: random_shell(rng, {l, unp(rng), unc(rng)}). The braces fix the order of the
/// draws (left to right); as separate call arguments their order is the compiler's choice, and GCC and clang
/// then test different shells (tools/check_rng_order.py finds such statements).
inline Shell random_shell(std::mt19937_64& rng, ShellSpec sp, double box = 2.0) {
  return random_shell(rng, sp.l, sp.nprim, sp.ncontr, box);
}

inline Basis random_basis(std::mt19937_64& rng, const std::vector<ShellSpec>& specs, Angular angular,
                          double box = 2.0, Normalization norm = Normalization::Unit) {
  std::vector<Shell> shells;
  for (const ShellSpec& sp : specs) shells.push_back(random_shell(rng, sp.l, sp.nprim, sp.ncontr, box));
  return Basis(std::move(shells), angular, norm);
}

}  // namespace bite::testing
