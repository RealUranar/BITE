// Finite-difference Hessian of an atom-position gradient (test helper, header-only; one-electron Hessians).
#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "bite/basis.hpp"

namespace bite::testing {

using GradientOfShells = std::function<std::vector<double>(const std::vector<Shell>&)>;
/// grad(A, x, step): the gradient [natom][3] with every centre that belongs to atom A (shells, point charges, ...)
/// moved by step along x.
using GradientDisplaced = std::function<std::vector<double>(int atom, int x, double step)>;

/// 5-point central difference of a gradient (result [natom][3]) with respect to every atom coordinate, step h:
/// H[(3 B + y) * 3 natom + 3 A + x] = d grad[3 B + y] / dR_{A, x}. Truncation O(h^4 g^(5)), rounding ~ eps |g| / h.
inline std::vector<double> fd_hessian_of_gradient(int natom, double h, const GradientDisplaced& grad) {
  const std::size_t n3 = 3 * static_cast<std::size_t>(natom);
  std::vector<double> H(n3 * n3, 0.0);
  const double step[4] = {-2 * h, -h, h, 2 * h}, coef[4] = {1.0, -8.0, 8.0, -1.0};
  for (int A = 0; A < natom; ++A)
    for (std::size_t x = 0; x < 3; ++x) {
      std::vector<double> d(n3, 0.0);
      for (int k = 0; k < 4; ++k) {
        const std::vector<double> g = grad(A, static_cast<int>(x), step[k]);
        for (std::size_t e = 0; e < n3; ++e) d[e] += coef[k] * g[e];
      }
      const std::size_t col = 3 * static_cast<std::size_t>(A) + x;
      for (std::size_t e = 0; e < n3; ++e) H[e * n3 + col] = d[e] / (12 * h);
    }
  return H;
}

/// The same for gradients of the shells only: moving atom A moves the centre of every shell with Shell::atom == A.
inline std::vector<double> fd_hessian_of_gradient(std::vector<Shell> shells, int natom, double h,
                                                  const GradientOfShells& grad) {
  return fd_hessian_of_gradient(natom, h, [&](int A, int x, double st) {
    std::vector<Shell> moved = shells;
    for (Shell& s : moved)
      if (s.atom == A) s.center[static_cast<std::size_t>(x)] += st;
    return grad(moved);
  });
}

}  // namespace bite::testing
