// gtoint_stress: oracle helpers.
#pragma once

#include <initializer_list>
#include <vector>

#include "math/cart2sph.hpp"
#include "oracle/kernels.hpp"
#include "stress_common.hpp"

namespace stress {

/// Oracle block in `ang`: the prototype forms spherical blocks as cart2sph of the cartesian block, whose
/// rounding is relative to the CARTESIAN block (which can exceed the spherical one by many orders when the
/// transformation cancels). Computes the cartesian block, transforms it if needed, and returns the
/// rounding floor 1e-2 * max|cartesian block| (spherical; 0 for cartesian) to be folded into the scale:
/// with tol 1e-11 this allows 1e-13 of the cartesian block for the oracle's own rounding (measured with
/// hp_ref.py: up to ~1e-14 for l = 8..10 transforms).
template <class F>
double oracle_block(F f, std::initializer_list<ShellView> sv, int ncomp, Angular ang, double* out) {
  if (ang == Angular::Cartesian) {
    f(Angular::Cartesian, out);
    return 0.0;
  }
  std::size_t nc = static_cast<std::size_t>(ncomp);
  std::vector<int> l, k;
  for (const ShellView& s : sv) {
    nc *= static_cast<std::size_t>(ndim(s, Angular::Cartesian));
    l.push_back(s.l);
    k.push_back(s.ncontr);
  }
  std::vector<double> cart(nc);
  f(Angular::Cartesian, cart.data());
  gtoint::oracle::Workspace ws;
  gtoint::oracle::cart_to_sph(ncomp, l, k, cart.data(), out, ws);
  // the transformation amplifies the cartesian rounding by up to the product of its max row sums
  double amp = 1.0;
  for (int li : l) {
    if (li < 2) continue;
    const double* m = gtoint::math::cart2sph_matrix(li);
    double best = 0;
    for (int i = 0; i < nsph(li); ++i) {
      double s = 0;
      for (int c = 0; c < ncart(li); ++c) s += std::abs(m[i * ncart(li) + c]);
      best = std::max(best, s);
    }
    amp *= best;
  }
  return 1e-2 * amp * max_abs(cart.data(), nc);
}

/// Rigorous sup-norm bound of every function of shell s: sum_p |c_kp| max_r r^l e^{-a_p r^2} times the
/// largest absolute row sum of the cart->sph matrix (spherical).
inline double sup_bound(const ShellView& s, Angular ang) {
  double rowsum = 1.0;
  if (ang == Angular::Spherical && s.l > 0) {
    const double* m = gtoint::math::cart2sph_matrix(s.l);
    rowsum = 0;
    for (int i = 0; i < nsph(s.l); ++i) {
      double t = 0;
      for (int c = 0; c < ncart(s.l); ++c) t += std::abs(m[i * ncart(s.l) + c]);
      rowsum = std::max(rowsum, t);
    }
  }
  double best = 0;
  for (int k = 0; k < s.ncontr; ++k) {
    double t = 0;
    for (int p = 0; p < s.nprim; ++p) {
      const double a = s.exps[p];
      const double m = s.l == 0 ? 1.0 : std::pow(s.l / (2.0 * 2.718281828459045 * a), 0.5 * s.l);
      t += std::abs(s.coefs[static_cast<std::size_t>(k) * s.nprim + p]) * m;
    }
    best = std::max(best, t);
  }
  return best * rowsum;
}

inline double self_overlap_max(const ShellView& s, Angular ang) {
  gtoint::oracle::Workspace ows;
  const int n = ndim(s, ang);
  std::vector<double> x(static_cast<std::size_t>(n) * n);
  gtoint::oracle::overlap(s, s, ang, ows, x.data());
  double m = 0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::abs(x[static_cast<std::size_t>(i) * n + i]));
  return m;
}

/// min over the three choices of the sup-normed function of sup|x| sqrt(S_yy S_zz)  (rigorous)
inline double ovl3_scale(const ShellView& a, const ShellView& b, const ShellView& c, Angular ang) {
  const double sa = self_overlap_max(a, ang), sb = self_overlap_max(b, ang), sc = self_overlap_max(c, ang);
  const double ua = sup_bound(a, ang), ub = sup_bound(b, ang), uc = sup_bound(c, ang);
  return std::min({uc * std::sqrt(sa * sb), ua * std::sqrt(sb * sc), ub * std::sqrt(sa * sc)});
}

}  // namespace stress
