// Internal helpers (not installed).
#pragma once

#include <cmath>

namespace gtoint::detail {

/// (2l-1)!! as double, with (-1)!! = 1.
inline double odd_double_factorial(int l) {
  double r = 1.0;
  for (int n = 2 * l - 1; n > 1; n -= 2) r *= n;
  return r;
}

/// Gamma(l + 3/2) = (2l+1)!! sqrt(pi) / 2^(l+1), exact to rounding.
inline double gamma_l_plus_3half(int l) {
  constexpr double sqrt_pi = 1.7724538509055160273;
  return odd_double_factorial(l + 1) * sqrt_pi / std::ldexp(1.0, l + 1);
}

/// Radial normalisation for spherical shells: sqrt(2 (2a)^(l+3/2) / Gamma(l+3/2)).
inline double n_rad(int l, double a) {
  return std::sqrt(2.0 * std::pow(2.0 * a, l + 1.5) / gamma_l_plus_3half(l));
}

/// Cartesian normalisation of x^l exp(-a r^2): (2a/pi)^(3/4) (4a)^(l/2) / sqrt((2l-1)!!).
inline double n_cart(int l, double a) {
  constexpr double pi = 3.14159265358979323846;
  return std::pow(2.0 * a / pi, 0.75) * std::pow(4.0 * a, 0.5 * l) /
         std::sqrt(odd_double_factorial(l));
}

}  // namespace gtoint::detail
