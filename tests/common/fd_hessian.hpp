// Finite-difference and structural checks of nuclear Hessians (test helper, header-only; S6 Hessian pieces).
//
//   displace_atom(b, A, x, d)   copy of basis b with every shell of atom A moved by d bohr along axis x
//   fd_hessian(natom, h, grad)  5-point central difference of an analytic gradient [natom][3]:
//                               H_FD[(3A+x) 3natom + 3B+y] = (g(-2h) - 8 g(-h) + 8 g(h) - g(2h))_{B,y} / (12 h),
//                               g(d) = grad(A, x, d): the gradient with every centre of atom A (shells, point
//                               charges, ...) displaced by d along x. Truncation error O(h^4 g^(5)): about 1e-12
//                               relative at h = 1e-3 bohr (design probe); rounding ~ eps |g| / h.
//   fd_hessian_shells(shells, natom, h, grad)   the same for a gradient of the shells only, grad(moved shells)
//   max_asymmetry(H, natom)     max |H[r][c] - H[c][r]| (bit-exact drivers give 0)
//   translation_residual(H, natom)  max over rows r and y of |sum_B H[r][3B+y]|
//   max_abs / max_abs_diff
//   hessian_test_basis(ang)     synthetic contracted basis with l = 0..8, several shells per atom
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "bite/basis.hpp"
#include "common/portable_random.hpp"
#include "common/random_shells.hpp"

namespace bite::testing {

inline Basis displace_atom(const Basis& b, int atom, int x, double d) {
  std::vector<Shell> sh(b.input_shells().begin(), b.input_shells().end());
  for (Shell& s : sh)
    if (s.atom == atom) s.center[static_cast<std::size_t>(x)] += d;
  return Basis(sh, b.angular(), b.normalization());
}

/// Synthetic contracted basis, l = 0..8 (every l at least once): four atoms with two or three shells each, general
/// contractions, moderate exponents (0.25..4) so that the FD reference is accurate for every l. Shell::atom set.
inline Basis hessian_test_basis(Angular ang) {
  std::mt19937_64 rng(20261211);
  bite::testing::uniform_real_distribution<double> ue(std::log(0.25), std::log(4.0));
  const std::array<double, 3> pos[4] = {{0.0, 0.0, 0.0}, {2.1, 0.3, -0.4}, {-0.5, 1.9, 0.8}, {0.7, -1.2, 2.2}};
  const ShellSpec spec[4][3] = {{{0, 3, 2}, {5, 2, 2}, {1, 1, 1}},
                                {{3, 3, 2}, {8, 1, 1}, {-1, 0, 0}},
                                {{6, 2, 1}, {2, 3, 2}, {-1, 0, 0}},
                                {{7, 1, 1}, {4, 2, 2}, {0, 1, 1}}};
  std::vector<Shell> sh;
  for (int a = 0; a < 4; ++a)
    for (const ShellSpec& sp : spec[a]) {
      if (sp.l < 0) continue;
      Shell s = random_shell(rng, sp);
      for (double& e : s.exponents) e = std::exp(ue(rng));
      s.center = pos[a];
      s.atom = a;
      sh.push_back(s);
    }
  return Basis(sh, ang);
}

template <class Grad>
std::vector<double> fd_hessian(int natom, double h, Grad&& grad) {
  const std::size_t n = 3 * static_cast<std::size_t>(natom);
  std::vector<double> H(n * n, 0.0);
  const double step[4] = {-2 * h, -h, h, 2 * h}, wt[4] = {1.0, -8.0, 8.0, -1.0};
  for (int a = 0; a < natom; ++a)
    for (int x = 0; x < 3; ++x) {
      const std::size_t r = 3 * static_cast<std::size_t>(a) + static_cast<std::size_t>(x);
      for (int s = 0; s < 4; ++s) {
        const std::vector<double> g = grad(a, x, step[s]);
        for (std::size_t c = 0; c < n; ++c) H[r * n + c] += wt[s] * g[c];
      }
      for (std::size_t c = 0; c < n; ++c) H[r * n + c] /= 12.0 * h;
    }
  return H;
}

/// fd_hessian of a gradient that depends on the shells only: grad(shells) is called with every shell of atom A
/// (Shell::atom == A) moved.
template <class GradOfShells>
std::vector<double> fd_hessian_shells(const std::vector<Shell>& shells, int natom, double h, GradOfShells&& grad) {
  return fd_hessian(natom, h, [&](int atom, int x, double d) {
    std::vector<Shell> moved = shells;
    for (Shell& s : moved)
      if (s.atom == atom) s.center[static_cast<std::size_t>(x)] += d;
    return grad(moved);
  });
}

inline double max_abs(const std::vector<double>& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

inline double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = a.size() == b.size() ? 0.0 : INFINITY;
  for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

inline double max_asymmetry(const std::vector<double>& H, int natom) {
  const std::size_t n = 3 * static_cast<std::size_t>(natom);
  double m = 0.0;
  for (std::size_t r = 0; r < n; ++r)
    for (std::size_t c = 0; c < r; ++c) m = std::max(m, std::abs(H[r * n + c] - H[c * n + r]));
  return m;
}

inline double translation_residual(const std::vector<double>& H, int natom) {
  const std::size_t n = 3 * static_cast<std::size_t>(natom);
  double m = 0.0;
  for (std::size_t r = 0; r < n; ++r)
    for (std::size_t y = 0; y < 3; ++y) {
      double s = 0.0;
      for (std::size_t b = 0; b < static_cast<std::size_t>(natom); ++b) s += H[r * n + 3 * b + y];
      m = std::max(m, std::abs(s));
    }
  return m;
}

}  // namespace bite::testing
